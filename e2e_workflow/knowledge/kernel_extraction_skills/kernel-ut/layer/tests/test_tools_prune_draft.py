"""layer/tools/prune_checkpoint.py drafter vehicle (MKDRAFT G1; DRAFT_RUNBOOK precondition 2, DRAFTER_DESIGN 3.1 / R6):
the target's decoder layers 0..P-1 + the checkpoint's one draft layer renamed to P (a NextN loader reads
``layers.{num_hidden_layers}``), num_hidden_layers = P, per-layer lists cut, config layer names renamed; refusals when
the draft layer cannot be determined; every draft=False cut unchanged (key formula, bytes == the OLD v2 cut, which
writes v1's bytes where nothing nested is cut); prune_select / prune_cache / checkpoint_fact on drafter tasks.
CPU (torch + safetensors), synthetic checkpoints only."""
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys

import pytest

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(LAYER, "tools")
FX = os.path.join(LAYER, "tests", "fixtures", "prune_v2")

torch = pytest.importorskip("torch")
st = pytest.importorskip("safetensors.torch")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


PC = _load("_t_draft_pc", os.path.join(TOOLS, "prune_checkpoint.py"))
PC2 = _load("_t_draft_pc2", os.path.join(TOOLS, "prune_v2", "prune_checkpoint.py"))
PS = _load("_t_draft_ps", os.path.join(TOOLS, "prune_select.py"))

N = 6
DRAFT_ENTRY = ("eh_proj.weight", "enorm.weight", "hnorm.weight", "shared_head.norm.weight")


def _layer(i, draft=False, seed=0):
    g = torch.Generator().manual_seed(1000 * seed + i)
    t = {f"model.layers.{i}.input_layernorm.weight": torch.randn(8, generator=g, dtype=torch.float32).bfloat16(),
         f"model.layers.{i}.self_attn.o_proj.weight": torch.randn(8, 8, generator=g).bfloat16(),
         f"model.layers.{i}.mlp.gate.weight": torch.randn(4, 8, generator=g),
         # an MXFP4 expert: packed uint8 nibbles + e8m0 scales (uint8)
         f"model.layers.{i}.mlp.experts.0.down_proj.weight": torch.randint(0, 255, (8, 4), generator=g,
                                                                          dtype=torch.uint8),
         f"model.layers.{i}.mlp.experts.0.down_proj.weight_scale": torch.randint(0, 255, (8, 1), generator=g,
                                                                                dtype=torch.uint8)}
    if draft:
        for e in DRAFT_ENTRY:
            shape = (8, 16) if e.startswith("eh_proj") else (8,)
            t[f"model.layers.{i}.{e}"] = torch.randn(*shape, generator=g).bfloat16()
    return t


def make_model(root, *, name="Model-D", n=N, draft_layers=(N,), nextn=1, extra=None, cfg_extra=None,
               files=3, drop=None):
    """A synthetic HF checkpoint: n target layers (layer kinds: 0..1 dense, then sparse; indexer full / shared),
    ``draft_layers`` carrying the NextN entry tensors, embed / norm / lm_head, the layers spread over ``files``
    shards, a quark-like quantization_config naming layers."""
    model = root / name
    model.mkdir()
    tensors = {"model.embed_tokens.weight": torch.arange(32 * 8, dtype=torch.float32).reshape(32, 8).bfloat16(),
               "model.norm.weight": torch.ones(8).bfloat16(),
               "lm_head.weight": torch.full((32, 8), 0.5).bfloat16()}
    for i in range(n):
        tensors.update(_layer(i))
    for i in draft_layers:
        tensors.update(_layer(i, draft=True))
    tensors.update(extra or {})
    for k in list(drop or []):
        tensors.pop(k)
    names = sorted(tensors)
    weight_map = {}
    for fi in range(files):
        fname = f"model-{fi + 1:05d}-of-{files:05d}.safetensors"
        part = {k: tensors[k] for j, k in enumerate(names) if j % files == fi}
        st.save_file(part, str(model / fname), metadata={"format": "pt"})
        weight_map.update({k: fname for k in part})
    (model / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 1},
                                                                     "weight_map": weight_map}))
    layers = sorted({int(k.split(".")[2]) for k in tensors if k.startswith("model.layers.")})
    q_layers = [i for i in layers]
    cfg = {"model_type": "synthetic_dsa", "num_hidden_layers": n, "num_nextn_predict_layers": nextn,
           "hidden_size": 8, "mlp_layer_types": ["dense", "dense"] + ["sparse"] * (n - 2),
           "indexer_types": ["full", "full", "full", "shared"] + ["shared", "full"] * ((n - 4) // 2),
           "with_draft_entry": ["a"] * n + ["d"] * nextn,
           "quantization_config": {
               "quant_method": "quark",
               "exclude": ["lm_head"] + [f"model.layers.{i}.mlp.gate" for i in q_layers]
               + [f"model.layers.{i}.eh_proj" for i in draft_layers],
               "layer_quant_config": {f"model.layers.{i}.self_attn.o_proj": {"w": f"fp8-{i}"} for i in q_layers},
               "global_quant_config": {"dtype": "fp4"}}}
    cfg["indexer_types"] = cfg["indexer_types"][:n] + ["full"] * max(0, n - len(cfg["indexer_types"]))
    cfg.update(cfg_extra or {})
    (model / "config.json").write_text(json.dumps(cfg, indent=2))
    (model / "tokenizer.json").write_text("{}")
    return model


def _read(d):
    idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))
    out = {}
    for name, f in idx["weight_map"].items():
        with st.safe_open(os.path.join(d, f), framework="pt") as s:
            out[name] = s.get_tensor(name)
    return idx, out


# ---------------------------------------------------------------------------------------------------------------------
# the drafter vehicle
# ---------------------------------------------------------------------------------------------------------------------

def test_draft_vehicle_cut(tmp_path):
    model = make_model(tmp_path)
    cfg = json.load(open(model / "config.json"))
    p = PC.draft_keep(cfg)
    assert p == 4                     # layers 0..3 hold dense / sparse and full / shared
    info = PC.prune(str(model), p, str(tmp_path / "cache"), draft=True, log=open(os.devnull, "w"))
    assert info["draft_layer"] == {"src": N, "dst": p} and info["num_hidden_layers"] == p and not info["cached"]
    out = info["model_dir"]
    c = json.load(open(os.path.join(out, "config.json")))
    assert c["num_hidden_layers"] == p and c["num_nextn_predict_layers"] == 1
    assert c["mlp_layer_types"] == ["dense", "dense", "sparse", "sparse"]
    assert c["indexer_types"] == ["full", "full", "full", "shared"]
    assert c["with_draft_entry"] == ["a"] * p + ["d"]          # the draft layer's entry stays after the P kept
    q = c["quantization_config"]
    assert q["exclude"] == ["lm_head"] + [f"model.layers.{i}.mlp.gate" for i in range(p)] + \
        [f"model.layers.{p}.mlp.gate", f"model.layers.{p}.eh_proj"]
    assert q["layer_quant_config"] == {**{f"model.layers.{i}.self_attn.o_proj": {"w": f"fp8-{i}"} for i in range(p)},
                                       f"model.layers.{p}.self_attn.o_proj": {"w": f"fp8-{N}"}}
    assert os.path.islink(os.path.join(out, "tokenizer.json"))
    idx, got = _read(out)
    _, src = _read(str(model))
    layers = {PC.decoder_layer(k) for k in got} - {None}
    assert layers == set(range(p + 1))
    for k in ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"):
        assert torch.equal(got[k], src[k])
    for k, t in src.items():
        i = PC.decoder_layer(k)
        if i is not None and i < p:
            assert torch.equal(got[k], t) and got[k].dtype == t.dtype
        if i == N:      # every draft tensor, renamed, byte-equal (eh_proj, the MXFP4 expert and its scale too)
            nk = k.replace(f"model.layers.{N}.", f"model.layers.{p}.")
            assert got[nk].dtype == t.dtype and torch.equal(got[nk], t), k
    assert f"model.layers.{p}.eh_proj.weight" in got
    assert not any(k.startswith(f"model.layers.{p}.") and k.replace(f".{p}.", f".{N}.", 1) not in src for k in got)
    assert len(got) == len(idx["weight_map"]) == info["tensors"]
    assert idx["metadata"]["total_size"] == info["nbytes"] == sum(t.numel() * t.element_size() for t in got.values())
    again = PC.prune(str(model), p, str(tmp_path / "cache"), draft=True, log=open(os.devnull, "w"))
    assert again["cached"] and again["model_dir"] == out and again["draft_layer"] == {"src": N, "dst": p}
    # a larger P keeps more of the prefix
    info5 = PC.prune(str(model), 5, str(tmp_path / "cache"), draft=True, log=open(os.devnull, "w"))
    _, got5 = _read(info5["model_dir"])
    assert {PC.decoder_layer(k) for k in got5} - {None} == set(range(6))
    assert torch.equal(got5["model.layers.5.eh_proj.weight"], src[f"model.layers.{N}.eh_proj.weight"])


def test_draft_and_target_cuts_never_share_a_dir(tmp_path):
    model = make_model(tmp_path)
    cache = tmp_path / "cache"
    t = PC.prune(str(model), 4, str(cache), log=open(os.devnull, "w"))
    d = PC.prune(str(model), 4, str(cache), draft=True, log=open(os.devnull, "w"))
    assert t["model_dir"] != d["model_dir"] and "draft_layer" not in t
    assert PC.cache_key(str(model), 4, False) != PC.cache_key(str(model), 4, False, draft=True)
    _, gt = _read(t["model_dir"])
    assert not any(PC.decoder_layer(k) == 4 for k in gt)      # the target cut keeps no draft layer


def test_target_cache_key_formula_unchanged(tmp_path):
    """draft=False: the key is the frozen formula (frozen tasks reuse their caches by this name)."""
    model = make_model(tmp_path)
    for k, mtp in ((3, False), (4, True)):
        h = hashlib.sha256()
        for f in ("model.safetensors.index.json", "config.json"):
            h.update((model / f).read_bytes())
        h.update(f"k={k};mtp={int(mtp)};v=1".encode())
        assert PC.cache_key(str(model), k, mtp) == h.hexdigest()[:12] == PC2._cache_key_v1(str(model), k, mtp)


def test_target_cut_bytes_equal_the_old_cut(tmp_path):
    """draft=False writes what the OLD code writes: the v2 cut (OLD bytes, test_prune_v2_is_old_bytes) is v1's for a
    config without nested per-layer lists (same dir name, same files)."""
    model = make_model(tmp_path)
    a = PC.prune(str(model), 3, str(tmp_path / "new"), log=open(os.devnull, "w"))
    b = PC2.prune(str(model), 3, str(tmp_path / "old"), log=open(os.devnull, "w"))
    assert os.path.basename(a["model_dir"]) == os.path.basename(b["model_dir"])

    def files(d):
        return {f: hashlib.sha256(open(os.path.join(d, f), "rb").read()).hexdigest()
                for f in sorted(os.listdir(d)) if not os.path.islink(os.path.join(d, f)) and f != ".prune_done.json"}
    assert files(a["model_dir"]) == files(b["model_dir"])
    da = json.load(open(os.path.join(a["model_dir"], ".prune_done.json")))
    db = json.load(open(os.path.join(b["model_dir"], ".prune_done.json")))
    da.pop("model_dir"), db.pop("model_dir")
    assert da == db and list(a) == list(b)


def _refused(tmp_path, k, match, **kw):
    model = make_model(tmp_path, **kw)
    with pytest.raises(PC.DraftError, match=match):
        PC.prune(str(model), k, str(tmp_path / "cache"), draft=True, log=open(os.devnull, "w"))
    assert not (tmp_path / "cache").exists() or not [f for f in os.listdir(tmp_path / "cache")
                                                       if not f.startswith(".")]


@pytest.mark.parametrize("k,match,kw", [
    (3, "outside", {}),                                         # below draft_keep: a layer kind missing
    (1, "outside", {}),
    (N, "outside", {}),                                         # P >= num_hidden_layers
    (N + 1, "outside", {}),
    (4, "0 or more than 1", {"draft_layers": ()}),               # no draft layer
    (4, "0 or more than 1", {"draft_layers": (N, N + 1)}),       # two draft layers
    (4, "num_nextn_predict_layers", {"nextn": 2, "draft_layers": (N, N + 1)}),
    (4, "num_nextn_predict_layers", {"nextn": 0}),
    (4, "lacks the draft entry", {"drop": [f"model.layers.{N}.eh_proj.weight"]}),
    (4, "missing", {"drop": [k for k in _layer(2)]}),
    (4, "carry draft entry", {"extra": {"model.layers.1.enorm.weight": torch.ones(8)}}),
    (4, "mtp", {"extra": {"mtp.0.eh_proj.weight": torch.ones(8)}}),
    (4, "pattern", {"cfg_extra": {"quantization_config": {"exclude": ["re:model.layers.*.mlp.gate"]}}}),
    (4, "draft layout", {"cfg_extra": {"num_mtp_layers": 1}}),
])
def test_draft_refusals(tmp_path, k, match, kw):
    _refused(tmp_path, k, match, **kw)


def test_draft_refuses_keep_mtp(tmp_path):
    model = make_model(tmp_path)
    with pytest.raises(PC.DraftError, match="keep_mtp"):
        PC.prune(str(model), 4, str(tmp_path / "cache"), keep_mtp=True, draft=True)


def test_draft_cli(tmp_path):
    model = make_model(tmp_path)
    r = subprocess.run([sys.executable, "-B", os.path.join(TOOLS, "prune_checkpoint.py"), "--model", str(model),
                        "--keep-layers", "4", "--cache-dir", str(tmp_path / "c"), "--draft-vehicle"],
                       capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert got["draft_layer"] == {"src": N, "dst": 4} and got["num_hidden_layers"] == 4
    r = subprocess.run([sys.executable, "-B", os.path.join(TOOLS, "prune_checkpoint.py"), "--model", str(model),
                        "--keep-layers", "2", "--cache-dir", str(tmp_path / "c"), "--draft-vehicle"],
                       capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    assert r.returncode != 0 and "DraftError" in r.stderr


# ---------------------------------------------------------------------------------------------------------------------
# prune_select / prune_cache / checkpoint_fact on drafter tasks
# ---------------------------------------------------------------------------------------------------------------------

def _draft_task(tmp_path, model, draft=True):
    task = tmp_path / "task"
    (task / "hooks").mkdir(parents=True)
    meta = {"model_path": str(model), "representative_index": N, "tp": 2,
            "regime": {"framework": "sglang", "env": {}, "serve_flags": [], "engine": {}},
            "framework": {"name": "sglang"}}
    if draft:
        meta.update(phases=["draft_extend", "draft_decode"],
                    mt={"schema": "mk.mt/2", "phases": ["draft_extend", "draft_decode"]})
    (task / "meta.json").write_text(json.dumps(meta))
    for f in ("prefix_live.py", "prefix_live_sglang.py"):
        shutil.copyfile(os.path.join(LAYER, "examples", "shared" if f == "prefix_live.py" else "sglang", "hooks", f),
                        task / "hooks" / f)
    shutil.copyfile(os.path.join(TOOLS, "prune_checkpoint.py"), task / "hooks" / "prune_checkpoint.py")
    return task


def _run(tool, *args, env=None):
    e = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", **(env or {}))
    return subprocess.run([sys.executable, "-B", os.path.join(TOOLS, tool)] + list(args), capture_output=True,
                          text=True, env=e)


def test_prune_select_drafter_task_selects_v1(tmp_path):
    model = make_model(tmp_path)
    task = _draft_task(tmp_path, model)
    (task / "freeze_spec.json").write_text(json.dumps({"prune": "v2"}))
    r = _run("prune_select.py", "--task", str(task), "--vendor")
    assert r.returncode == 0, r.stdout + r.stderr
    d = json.loads(r.stdout.split("PRUNE_SELECT: ", 1)[1])
    assert d["draft"] is True and d["version"] == 1 and d["keep"] == 4
    assert open(task / "hooks" / "prune_checkpoint.py", "rb").read() == \
        open(os.path.join(TOOLS, "prune_checkpoint.py"), "rb").read()
    assert "prune" not in json.load(open(task / "freeze_spec.json"))
    assert PS.is_drafter(json.load(open(task / "meta.json")))
    assert not PS.is_drafter({"phases": ["decode", "target_verify"], "mt": {"phases": ["target_verify"]}})


def test_prune_select_drafter_refused_for_a_v2_model(tmp_path):
    mm = json.load(open(os.path.join(FX, "MiniMax-M3-MXFP8.config.json")))
    d = PS.decide_draft(mm)
    assert d["version"] is None and d["source"] is None and "prune_v3" in d["refused"]
    model = tmp_path / "MM"
    model.mkdir()
    (model / "config.json").write_text(json.dumps(mm))
    r = _run("prune_select.py", "--model", str(model), "--draft")
    assert r.returncode == 1 and "REFUSED" in r.stdout


def test_prune_select_target_unchanged():
    qw = json.load(open(os.path.join(FX, "Qwen3-32B.config.json")))
    d = PS.decide(qw, 1, "sglang")
    assert "draft" not in d and d["version"] == 1


def test_prune_cache_refuses_drafter_tasks_checkpoint_fact_pins_the_vehicle(tmp_path):
    """prune_cache (target cut tool) refuses a drafter task; checkpoint_fact pins a drafter task's VEHICLE (MKDRAFT5:
    the vehicle pin must exist before the capture: it is in the reference cache key) through the task's own drafter
    harness (``vehicle``: the drafter cut, P = draft_keep), and refuses when that harness is not vendored."""
    model = make_model(tmp_path)
    task = _draft_task(tmp_path, model)
    env = {"MK_PRUNE_CACHE": str(tmp_path / "pc")}
    r = _run("prune_cache.py", "explain", "--task", str(task), env=env)
    assert r.returncode != 0 and "drafter task" in r.stderr
    r = _run("prune_cache.py", "rebuild", "--task", str(task), env=env)
    assert r.returncode != 0 and "drafter task" in r.stderr
    r = _run("checkpoint_fact.py", "--task", str(task), env=env)
    assert r.returncode != 0 and "draft_harness_sglang.py missing" in (r.stdout + r.stderr)
    assert not (tmp_path / "pc").exists()
    for f in ("draft_harness_sglang.py", "draft_capture_sglang.py", "fw_sglang_draft.py"):
        shutil.copyfile(os.path.join(LAYER, "examples", "sglang", "hooks", f), task / "hooks" / f)
    shutil.copyfile(os.path.join(LAYER, "judge", "mt_cases.py"), task / "hooks" / "mt_cases_draft.py")
    r = _run("checkpoint_fact.py", "--task", str(task), env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    pin = json.load(open(task / "facts" / "checkpoint.json"))
    assert pin["keep_layers"] == 4 and pin["draft_layer"] == {"src": N, "dst": 4} and "_draft_" in pin["pruned_name"]
    assert pin["shards"] and all(v.get("sha256") for v in pin["shards"].values())
    r = _run("checkpoint_fact.py", "--task", str(task), "--check", env=env)
    assert r.returncode == 0 and "SAME" in r.stdout, r.stdout + r.stderr


def test_draft_config_keeps_nulls_and_list_positions():
    """kfix m1: draft_config removes only a list item naming a dropped layer; a JSON null (or any other value) keeps
    its position (a per-layer list must not shrink / shift: the draft layer would read another layer's entry)"""
    cfg = {"num_hidden_layers": 4, "num_nextn_predict_layers": 1, "layer_types": [None, "a", None, "b", None],
           "x": [1, None, 2], "nested": {"y": [None, [None, "model.layers.4.mlp"]]},
           "skip": ["model.layers.0.attn", "model.layers.2.attn", None, "model.layers.4.attn", 0, 1]}
    got = PC.draft_config(cfg, 2, 4, 4)
    want = PC.prune_config(cfg, 2)
    assert got["layer_types"] == want["layer_types"] == [None, "a", None]
    assert got["x"] == [1, None, 2]
    assert got["nested"]["y"] == [None, [None, "model.layers.2.mlp"]]
    # not a per-layer list (6 items): only the dropped layer 2's name is cut, the draft layer 4's renamed to 2
    assert got["skip"] == ["model.layers.0.attn", None, "model.layers.2.attn", 0, 1]
