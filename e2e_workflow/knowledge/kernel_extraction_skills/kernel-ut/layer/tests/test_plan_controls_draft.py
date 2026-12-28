"""MKDRAFT5-ctl: tools/plan_controls.py renders EVERY required control of family sglang_dsa_draft for a drafter task
(meta.family.id sglang_dsa_draft), from the SGLang example's FAMILY_CONTROLS (examples/sglang/control_bodies_sglang.py).

On CPU with a FAKE entry owner whose forward follows the drafter replay interface (SGLang ca4 DeepseekModelNextN:
``forward(input_ids, positions, forward_batch, input_embeds=None)``; h = ``forward_batch.spec_info.hidden_states``; the
reused seed = ``spec_info.dsa_topk_indices`` iff ``forward_batch.reuse_dsa_topk_indices``, handed to the decoder as
``prev_topk_indices``; a draft extend publishes its seed rows into ``spec_info.dsa_seed_topk_capture``; the decoder
writes the draft pools named by the task hook ``kv_rows``):

* the plan: the family controls whose ``when`` holds, with the family's checks / params / category, the generic
  tp_allreduce / norm / router / kv_scale controls on the inner decoder (paths under ``decoder.``), every required
  category of the family covered; target tasks get nothing new; refusals (missing body, drifted family, missing facts);
* each rendered adapter imports and its bug changes the input / output its category names and nothing else.
Fails before MKDRAFT5-ctl (no FAMILY_CONTROLS / family_control_plan / render_call_control)."""
import importlib.util
import json
import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(LAYER, "tools", "plan_controls.py")
FAM = os.path.join(LAYER, "families", "sglang_dsa_draft.json")
H = 4


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


@pytest.fixture()
def P(monkeypatch):
    monkeypatch.delenv("MK_CONTROLS_FW_DIR", raising=False)
    m = _load("_t_pc_draft5", TOOL)
    m._FW_CACHE.clear()
    return m


FAKE_SRC = '''
import torch
from torch import nn

POOL = {}          # kv.json key -> uint8 buffer (the draft pools)
LOG = []           # what each call saw


class Norm(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.weight = nn.Parameter(w)

    def forward(self, x):
        return x * self.weight


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.arange(8 * 4, dtype=torch.float32).view(8, 4) / 10.0)


class Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = Gate()


class Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.v_scale = torch.tensor(1.0)
        self.layer_id = 0


class SelfAttn(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn_mqa = Attn()


class Dec(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm = Norm(torch.full((8,), 1.0))
        self.post_attention_layernorm = Norm(torch.full((8,), 1.0))
        self.mlp = Mlp()
        self.self_attn = SelfAttn()

    def forward(self, positions, x, forward_batch, zero_allocator, prev_topk_indices=None):
        fb = forward_batch
        rope = positions.to(torch.float32)[:, None] * 0.01
        y = self.input_layernorm(x) + rope
        y = self.post_attention_layernorm(y) + self.mlp.gate.weight.sum() * 1e-3
        LOG.append({"positions": positions.clone(), "fb_positions": fb.positions.clone(),
                    "prev": None if prev_topk_indices is None else prev_topk_indices.clone(),
                    "x": x.clone(), "w_in": self.input_layernorm.weight.detach().clone(),
                    "gate": self.mlp.gate.weight.detach().clone()})
        # the draft KV write: one latent row per token (slot out_cache_loc), index-K pages on an extend
        k = POOL["decoder.self_attn.attn_mqa"]
        k[fb.out_cache_loc.long()] = (positions.to(torch.int64)[:, None] % 251).to(torch.uint8) + 1
        if fb.forward_mode.is_draft_extend_v2():
            POOL["decoder.self_attn.attn_mqa.index_k"][fb.index_pages.long()] = 7
        T = positions.shape[0]
        if prev_topk_indices is not None:
            topk = prev_topk_indices
        else:
            topk = torch.full((T, 6), -1, dtype=torch.int32)
            for t in range(T):
                n = min(int(positions[t]) + 1, 6)
                topk[t, :n] = torch.arange(n, dtype=torch.int32) + (int(positions[t]) % 3)
        return y, topk


class Mode:
    def __init__(self, extend):
        self.extend = extend

    def is_draft_extend_v2(self):
        return self.extend


class NextN(nn.Module):
    def __init__(self):
        super().__init__()
        self.enorm = Norm(torch.full((H,), 2.0))
        self.hnorm = Norm(torch.full((H,), 3.0))
        self.decoder = Dec()

    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        fb = forward_batch
        e, h = input_embeds, fb.spec_info.hidden_states
        x = torch.cat((self.enorm(e), self.hnorm(h)), dim=-1)
        seed = fb.spec_info.dsa_topk_indices if fb.reuse_dsa_topk_indices else None
        y, topk = self.decoder(positions, x, fb, None, prev_topk_indices=seed)
        fb.complete = (y.clone(), x.clone())        # (branch partial, residual): what the judge compares
        if fb.reuse_dsa_topk_indices:
            fb.spec_info.dsa_topk_indices = topk
        buf = fb.spec_info.dsa_seed_topk_capture
        if fb.forward_mode.is_draft_extend_v2() and buf is not None:
            sel = fb.spec_info.dsa_seed_topk_select
            src = topk[sel]
            buf[: src.shape[0]].copy_(src)
        return y
'''.replace("(H,)", f"({H},)")


HOOKS_SRC = '''
import sys


def kv_rows(layer, args, kwargs):
    fake = sys.modules["_mk_fake_nextn5"]
    fb = args[2] if len(args) > 2 else kwargs["forward_batch"]
    out = {"decoder.self_attn.attn_mqa": (fake.POOL["decoder.self_attn.attn_mqa"], 0, fb.out_cache_loc)}
    if fb.forward_mode.is_draft_extend_v2():
        out["decoder.self_attn.attn_mqa.index_k"] = (fake.POOL["decoder.self_attn.attn_mqa.index_k"], 0,
                                                     fb.index_pages)
    if getattr(fb, "no_pool", False):
        return {"other.pool": out["decoder.self_attn.attn_mqa"]}
    return out
'''


@pytest.fixture()
def fake(monkeypatch):
    mod = types.ModuleType("_mk_fake_nextn5")
    exec(compile(FAKE_SRC, "_mk_fake_nextn5", "exec"), mod.__dict__)
    monkeypatch.setitem(sys.modules, "_mk_fake_nextn5", mod)
    mod.POOL["decoder.self_attn.attn_mqa"] = torch.zeros(64, 3, dtype=torch.uint8)
    mod.POOL["decoder.self_attn.attn_mqa.index_k"] = torch.zeros(8, 5, dtype=torch.uint8)
    return mod


PARAMS = {
    "embed_tokens.weight": [[100, H], "bfloat16"], "enorm.weight": [[H], "bfloat16"], "hnorm.weight": [[H], "bfloat16"],
    "eh_proj.weight": [[H, 2 * H], "bfloat16"], "shared_head.norm.weight": [[H], "bfloat16"],
    "decoder.input_layernorm.weight": [[8], "bfloat16"], "decoder.post_attention_layernorm.weight": [[8], "bfloat16"],
    "decoder.self_attn.kv_a_layernorm.weight": [[8], "bfloat16"], "decoder.mlp.gate.weight": [[8, 4], "float32"],
    "decoder.mlp.experts.w13_weight": [[8, 4, 4], "bfloat16"], "decoder.self_attn.o_proj.weight": [[8, 8], "bfloat16"],
    "decoder.self_attn.attn_mqa.k_scale": [[], "float32"], "decoder.self_attn.attn_mqa.v_scale": [[], "float32"],
}


def _task(tmp_path, phases=("draft_extend", "draft_decode"), reuse=True, family="sglang_dsa_draft", facts=True,
          topk_out=True):
    t = tmp_path / "task"
    (t / "layer_weights").mkdir(parents=True)
    (t / "facts").mkdir()
    (t / "run").mkdir()
    meta = {"family": {"id": family}, "phases": list(phases), "framework": {"name": "sglang"}, "tp": 2,
            "mt": {"schema": "mk.mt/2", "phases": list(phases), "draft": {"seed": {"reuse": reuse, "width": 6}}},
            "candidate_bind": {"target": "_mk_fake_nextn5:NextN", "impl_module": "mk_adapter",
                               "impl_attr": "MkNextN"},
            "regime": {"kv_cache_dtype": "fp8_e4m3", "cuda_graph": True}}
    if topk_out:
        meta["compare"] = {"form": "decoder_residual", "topk_out": {"width": 6}}
    (t / "meta.json").write_text(json.dumps(meta))
    (t / "layer_weights" / "rank0.json").write_text(json.dumps({"params": PARAMS, "buffers": {}, "attrs": {}}))
    if facts:
        (t / "facts" / "draft.json").write_text(json.dumps({"seed": {"reuse": reuse, "width": 6}}))
    (t / "run" / "layer_iface.json").write_text(json.dumps({"tp": 2, "norms": 2, "router": "softmax", "kv_fp8": True}))
    (t / "layer_hooks.py").write_text(HOOKS_SRC)
    return str(t), meta


def _generate(P, task, meta, graph=True):
    return P.generate(task, framework="sglang", target=meta["candidate_bind"]["target"], tp=2, graph=graph,
                      kv_cache_dtype="fp8_e4m3", loaded=json.load(open(os.path.join(task, "layer_weights",
                                                                                     "rank0.json"))),
                      ref={}, model_cfg={}, meta=meta)


FAMILY_IDS = [c["id"] for c in json.load(open(FAM))["negative_controls"]["controls"]]


# ---------------------------------------------------------------------------------------------------- the plan
def test_plan_renders_every_family_control_and_generic_on_the_decoder(P, tmp_path, fake):
    task, meta = _task(tmp_path)
    written, kept, notes = _generate(P, task, meta)
    assert set(FAMILY_IDS) <= set(written), sorted(set(FAMILY_IDS) - set(written))
    assert {"skip_all_reduce", "scale_input_layernorm", "scale_post_attention_layernorm", "wrong_experts",
            "wrong_v_scale"} <= set(written)
    assert not [n for n in notes if n.startswith("WARNING: family")], notes
    specs = json.load(open(os.path.join(task, "controls", "controls.json")))
    fam = {c["id"]: c for c in json.load(open(FAM))["negative_controls"]["controls"]}
    for cid, c in fam.items():
        want = [x[:-1] if x.endswith("?") else x for x in c["checks"]]          # graph True: optional kept
        assert specs[cid]["checks"] == want and specs[cid]["category"] == c["category"], cid
    assert specs["skip_all_reduce"]["category"] == "tp_allreduce"
    assert specs["scale_input_layernorm"]["category"] == "norm"
    assert specs["wrong_experts"]["category"] == "router" and specs["wrong_v_scale"]["category"] == "kv_scale"
    src = open(os.path.join(task, "controls", "scale_input_layernorm", "mk_adapter.py")).read()
    assert "'decoder.input_layernorm.weight'" in src and "decoder.input_layernorm.weight scaled" in specs[
        "scale_input_layernorm"]["bug"]
    assert "'decoder.mlp.gate.weight'" in open(os.path.join(task, "controls", "wrong_experts", "mk_adapter.py")).read()
    assert "'decoder.self_attn.attn_mqa'" in open(os.path.join(task, "controls", "wrong_v_scale",
                                                                 "mk_adapter.py")).read()
    # the entry's own norms are not the generic norm controls (swap_entry_norms stands for them)
    assert not [n for n in written if n in ("scale_enorm", "scale_hnorm")]


def test_every_required_category_has_a_planned_control(P, tmp_path, fake):
    """J-F5 naming only: with every planned control given a caught verdict (a FAKE result, not a claim that any is
    caught on GPU), category_problems finds no category without a control."""
    task, meta = _task(tmp_path)
    written, _, _ = _generate(P, task, meta)
    CT = _load("_t_judge_controls5", os.path.join(LAYER, "judge", "controls.py"))
    F = _load("_t_judge_family5", os.path.join(LAYER, "judge", "family.py"))
    fam = json.load(open(FAM))
    specs = json.load(open(os.path.join(task, "controls", "controls.json")))
    env = F.family_env(task, meta, fam, {"tp": 2, "norms": 2, "router": "softmax", "kv_fp8": True})
    fake_results = {n: {"verdict": "ok"} for n in written}
    assert CT.category_problems(fam, {}, fake_results, specs, {}, env=env) == []
    missing = CT.category_problems(fam, {}, {n: v for n, v in fake_results.items() if n != "stale_seed"}, specs, {},
                                   env=env)
    assert any("seed_fresh" in p for p in missing)


def test_graph_optional_checks_dropped_without_graph(P, tmp_path, fake):
    task, meta = _task(tmp_path)
    _generate(P, task, meta, graph=False)
    specs = json.load(open(os.path.join(task, "controls", "controls.json")))
    assert specs["stale_seed"]["checks"] == ["sequence"]


def test_when_by_phase_and_seed_reuse(P, tmp_path, fake):
    task, meta = _task(tmp_path, phases=("draft_extend",))
    written, _, _ = _generate(P, task, meta)
    assert "corrupt_seed_out" in written
    assert not {"seed_row0", "seed_count_by_position", "stale_seed"} & set(written)
    task2, meta2 = _task(tmp_path / "b", phases=("draft_decode",))
    written2, _, _ = _generate(P, task2, meta2)
    assert "corrupt_seed_out" not in written2 and {"seed_row0", "seed_count_by_position", "stale_seed"} <= set(written2)
    task3, meta3 = _task(tmp_path / "c", reuse=False)
    written3, _, _ = _generate(P, task3, meta3)
    assert not {"seed_row0", "seed_count_by_position", "stale_seed"} & set(written3)
    for t, w in ((task, written), (task2, written2), (task3, written3)):
        assert {"swap_entry_norms", "rope_shift_4096", "rope_shift_1", "hidden_off_by_one",
                "skip_draft_kv_write"} <= set(w), t


def test_missing_facts_refused_not_read_as_false(P, tmp_path, fake):
    task, meta = _task(tmp_path, facts=False)
    with pytest.raises(SystemExit, match="facts.draft"):
        _generate(P, task, meta)


def test_missing_body_or_drift_refused(P, tmp_path, fake, monkeypatch):
    task, meta = _task(tmp_path)
    fw = P.framework_controls("sglang")
    ent = fw["module"].FAMILY_CONTROLS["sglang_dsa_draft"]
    lack = dict(ent, controls={k: v for k, v in ent["controls"].items() if k != "rope_shift_1"})
    monkeypatch.setitem(fw["module"].FAMILY_CONTROLS, "sglang_dsa_draft", lack)
    with pytest.raises(SystemExit, match="rope_shift_1"):
        P.family_control_plan(task, fw, meta, True)
    drift = dict(ent, controls=dict(ent["controls"], rope_shift_1=dict(ent["controls"]["rope_shift_1"], kind="roll")))
    monkeypatch.setitem(fw["module"].FAMILY_CONTROLS, "sglang_dsa_draft", drift)
    with pytest.raises(SystemExit, match="differ"):
        P.family_control_plan(task, fw, meta, True)


def test_target_tasks_get_nothing_new(P, tmp_path, fake):
    fw = P.framework_controls("sglang")
    for fam in ("sglang_dsa_decoder", "decoder_residual_1pool", None):
        meta = {"family": {"id": fam}} if fam else {}
        assert P.family_controls_entry(fw, meta) is None
        assert P.family_control_plan(str(tmp_path), fw, meta, True) == ({}, {})
    loaded = {"params": PARAMS}
    assert P.inner_view(loaded, "") is loaded and P.prefix_paths({"a": {"path": "x"}}, "") == {"a": {"path": "x"}}


# ---------------------------------------------------------------------------------------------------- the adapters
def _fb(fake, T, R, extend, seed=None, slots=None, h=None, p0=10):
    pos = torch.arange(p0, p0 + T)
    si = types.SimpleNamespace(hidden_states=h if h is not None else torch.arange(T * H, dtype=torch.float32).view(T, H),
                               dsa_topk_indices=seed, dsa_seed_topk_capture=torch.full((T + 2, 6), 77, dtype=torch.int32),
                               dsa_seed_topk_select=(torch.arange(R) * (T // R) + (T // R) - 1) if extend else None)
    fb = types.SimpleNamespace(spec_info=si, reuse_dsa_topk_indices=seed is not None, positions=pos,
                               forward_mode=fake.Mode(extend), input_ids=torch.zeros(T, dtype=torch.int64),
                               out_cache_loc=slots if slots is not None else torch.arange(T) + 3,
                               index_pages=torch.tensor([1, 2]))
    return fb


def _seed(R=3):
    s = torch.full((R, 6), -1, dtype=torch.int32)
    for r in range(R):
        s[r, :3 + r % 3] = torch.arange(3 + r % 3, dtype=torch.int32) + r
    return s


def _adapter(P, task, name):
    m = _load(f"_t_ctl5_{name}", os.path.join(task, "controls", name, "mk_adapter.py"))
    return m.MkNextN


def _call(owner, fb, e=None):
    T = fb.positions.shape[0]
    e = e if e is not None else torch.ones(T, H)
    return type(owner).forward(owner, fb.input_ids, fb.positions, fb, input_embeds=e)


@pytest.fixture()
def rendered(P, tmp_path, fake, monkeypatch):
    task, meta = _task(tmp_path)
    _generate(P, task, meta)
    monkeypatch.setenv("MK_TASK_DIR", task)
    return task


def _pair(P, rendered, fake, name, mkfb):
    """(native log / fb / pools, control log / fb / pools) of one call on the same fresh inputs."""
    res = []
    for cls in (fake.NextN, _adapter(P, rendered, name)):
        fake.POOL["decoder.self_attn.attn_mqa"].zero_()
        fake.POOL["decoder.self_attn.attn_mqa.index_k"].zero_()
        fake.LOG.clear()
        fb = mkfb()
        out = _call(cls(), fb)
        res.append({"log": fake.LOG[-1], "fb": fb, "out": out,
                    "pool": {k: v.clone() for k, v in fake.POOL.items()}})
    return res


@pytest.mark.parametrize("name,amount", [("rope_shift_4096", 4096), ("rope_shift_1", 1)])
def test_rope_shift(P, rendered, fake, name, amount):
    for extend in (True, False):
        n, c = _pair(P, rendered, fake, name, lambda: _fb(fake, 6 if extend else 3, 3, extend,
                                                          seed=None if extend else _seed()))
        assert torch.equal(c["log"]["positions"], n["log"]["positions"] + amount)
        assert torch.equal(c["log"]["fb_positions"], n["log"]["fb_positions"] + amount)   # the same input everywhere
        assert torch.equal(c["fb"].positions, n["fb"].positions)                          # restored after the call
        assert torch.equal(c["log"]["x"], n["log"]["x"])                                  # entry untouched
        assert (n["log"]["prev"] is None) == (c["log"]["prev"] is None)
        assert not torch.equal(c["out"], n["out"])


def test_rope_shift_once_when_fb_positions_is_the_arg(P, rendered, fake):
    fb = _fb(fake, 6, 3, True)
    fake.LOG.clear()
    _call(_adapter(P, rendered, "rope_shift_1")(), fb)       # fb.positions IS the positions argument
    assert torch.equal(fake.LOG[-1]["positions"], torch.arange(11, 17))
    assert torch.equal(fb.positions, torch.arange(10, 16))


def test_hidden_off_by_one(P, rendered, fake):
    n, c = _pair(P, rendered, fake, "hidden_off_by_one", lambda: _fb(fake, 6, 3, True))
    h = n["fb"].spec_info.hidden_states
    assert torch.equal(c["log"]["x"][:, :H], n["log"]["x"][:, :H])                       # e side unchanged
    assert torch.equal(c["log"]["x"][:, H:], torch.roll(h, 1, 0) * 3.0)                   # h row t-1
    assert torch.equal(c["fb"].spec_info.hidden_states, h)                                # framework tensor kept
    assert torch.equal(c["log"]["positions"], n["log"]["positions"])
    fb = _fb(fake, 3, 3, False, seed=_seed())
    h0 = fb.spec_info.hidden_states
    _call(_adapter(P, rendered, "hidden_off_by_one")(), fb)
    assert fb.spec_info.hidden_states is h0


def test_corrupt_seed_out(P, rendered, fake):
    n, c = _pair(P, rendered, fake, "corrupt_seed_out", lambda: _fb(fake, 6, 3, True, p0=0))
    nb, cb = n["fb"].spec_info.dsa_seed_topk_capture, c["fb"].spec_info.dsa_seed_topk_capture
    R = 3
    assert torch.equal(cb[:R], torch.where(nb[:R] >= 0, nb[:R] + 1, nb[:R]))             # published rows shifted
    assert bool((nb[:R] == -1).any())                                                     # pads present and kept
    assert torch.equal(cb[R:], nb[R:]) and bool((cb[R:6] == 77).all())                    # rows not written: as before
    assert torch.equal(c["fb"].complete[0], n["fb"].complete[0])                          # branch exact
    assert torch.equal(c["fb"].complete[1], n["fb"].complete[1])                          # residual exact
    assert torch.equal(c["pool"]["decoder.self_attn.attn_mqa"], n["pool"]["decoder.self_attn.attn_mqa"])
    # a draft decode: its published seed (dsa_topk_indices) untouched
    n2, c2 = _pair(P, rendered, fake, "corrupt_seed_out", lambda: _fb(fake, 3, 3, False, seed=_seed()))
    assert torch.equal(c2["fb"].spec_info.dsa_topk_indices, n2["fb"].spec_info.dsa_topk_indices)
    assert torch.equal(c2["fb"].spec_info.dsa_seed_topk_capture, n2["fb"].spec_info.dsa_seed_topk_capture)


def test_corrupt_seed_out_without_buffer_raises(P, rendered, fake):
    fb = _fb(fake, 6, 3, True)
    fb.spec_info.dsa_seed_topk_capture = None
    with pytest.raises(RuntimeError, match="dsa_seed_topk_capture"):
        _call(_adapter(P, rendered, "corrupt_seed_out")(), fb)


def test_skip_draft_kv_write(P, rendered, fake):
    n, c = _pair(P, rendered, fake, "skip_draft_kv_write", lambda: _fb(fake, 6, 3, True))
    for k in ("decoder.self_attn.attn_mqa", "decoder.self_attn.attn_mqa.index_k"):
        assert not bool((n["pool"][k] == 0).all()), k                                     # native writes it
        assert bool((c["pool"][k] == 0).all()), k                                         # the control: never written
    assert torch.equal(c["out"], n["out"]) and torch.equal(c["fb"].complete[1], n["fb"].complete[1])
    assert torch.equal(c["fb"].spec_info.dsa_seed_topk_capture, n["fb"].spec_info.dsa_seed_topk_capture)
    # draft decode: the latent rows of the call skipped (kv_rows names no index_k there)
    n2, c2 = _pair(P, rendered, fake, "skip_draft_kv_write", lambda: _fb(fake, 3, 3, False, seed=_seed()))
    assert not bool((n2["pool"]["decoder.self_attn.attn_mqa"] == 0).all())
    assert bool((c2["pool"]["decoder.self_attn.attn_mqa"] == 0).all())
    # a row written earlier, outside this call's rows, is kept
    fake.POOL["decoder.self_attn.attn_mqa"].zero_()
    fake.POOL["decoder.self_attn.attn_mqa"][40] = 9
    _call(_adapter(P, rendered, "skip_draft_kv_write")(), _fb(fake, 3, 3, False, seed=_seed()))
    assert bool((fake.POOL["decoder.self_attn.attn_mqa"][40] == 9).all())


def test_skip_draft_kv_write_without_pool_raises(P, rendered, fake):
    fb = _fb(fake, 3, 3, False, seed=_seed())
    fb.no_pool = True
    with pytest.raises(RuntimeError, match="no draft pool"):
        _call(_adapter(P, rendered, "skip_draft_kv_write")(), fb)


def test_stale_seed(P, rendered, fake):
    Mk = _adapter(P, rendered, "stale_seed")
    m = Mk()
    a, b = _seed(), _seed() + 5
    seen = []
    for s in (a, a, b, b, a):
        fake.LOG.clear()
        _call(m, _fb(fake, 3, 3, False, seed=s.clone()))
        seen.append(fake.LOG[-1]["prev"])
    # first call of the shape native; then always the previous call's seed
    assert torch.equal(seen[0], a) and torch.equal(seen[1], a)
    assert torch.equal(seen[2], a)              # new cycle, stale seed of the previous one
    assert torch.equal(seen[3], b) and torch.equal(seen[4], b)
    assert "forward" not in vars(m.decoder)
    # another seed shape: its own first call is native
    fake.LOG.clear()
    _call(m, _fb(fake, 2, 2, False, seed=_seed(2) + 9))
    assert torch.equal(fake.LOG[-1]["prev"], _seed(2) + 9)
    # a draft extend: no seed, untouched
    fake.LOG.clear()
    _call(m, _fb(fake, 6, 3, True))
    assert fake.LOG[-1]["prev"] is None


def test_custom_seed_and_entry_controls_rendered(P, rendered, fake):
    n, c = _pair(P, rendered, fake, "seed_row0", lambda: _fb(fake, 3, 3, False, seed=_seed()))
    assert torch.equal(c["log"]["prev"], _seed()[:1].expand(3, 6)) and torch.equal(n["log"]["prev"], _seed())
    n, c = _pair(P, rendered, fake, "seed_count_by_position", lambda: _fb(fake, 3, 3, False, seed=_seed()))
    assert not torch.equal(c["log"]["prev"], n["log"]["prev"])
    assert torch.equal(c["log"]["positions"], n["log"]["positions"]) and torch.equal(c["log"]["x"], n["log"]["x"])
    n, c = _pair(P, rendered, fake, "swap_entry_norms", lambda: _fb(fake, 6, 3, True))
    assert torch.equal(c["log"]["x"][:, :H], n["log"]["x"][:, :H] * 1.5)                 # e * 3 instead of e * 2
    assert torch.equal(c["log"]["x"][:, H:], n["log"]["x"][:, H:] / 1.5)


def test_generic_controls_act_on_the_decoder(P, rendered, fake):
    n, c = _pair(P, rendered, fake, "scale_input_layernorm", lambda: _fb(fake, 6, 3, True))
    assert torch.equal(c["log"]["w_in"], n["log"]["w_in"] * 1.5) and torch.equal(c["log"]["x"], n["log"]["x"])
    n, c = _pair(P, rendered, fake, "wrong_experts", lambda: _fb(fake, 6, 3, True))
    assert torch.equal(c["log"]["gate"], torch.roll(n["log"]["gate"], 1, 0))


def test_skip_all_reduce_on_a_fake_group(P, rendered, fake, monkeypatch):
    """The SGLang body imports sglang.srt.distributed.parallel_state: with a fake one, the rendered drafter control
    turns the TP group's all_reduce into identity for the forward and restores it."""
    calls = []
    grp = types.SimpleNamespace(all_reduce=lambda x, *a, **k: calls.append("real") or x * 2)
    ps = types.SimpleNamespace(get_tp_group=lambda: grp)
    for name in ("sglang", "sglang.srt", "sglang.srt.distributed"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["sglang.srt.distributed"].parallel_state = ps
    Mk = _adapter(P, rendered, "skip_all_reduce")
    orig_fwd = fake.Dec.forward

    def fwd(self, positions, x, fb, za, prev_topk_indices=None):
        y, t = orig_fwd(self, positions, x, fb, za, prev_topk_indices=prev_topk_indices)
        return ps.get_tp_group().all_reduce(y), t
    monkeypatch.setattr(fake.Dec, "forward", fwd)
    out_c = _call(Mk(), _fb(fake, 6, 3, True))
    assert calls == []
    out_n = _call(fake.NextN(), _fb(fake, 6, 3, True))
    assert calls == ["real"] and torch.equal(out_n, out_c * 2)


# ---------------------------------------------------------------------------------------------------- corrupt_topk_out
def test_corrupt_topk_out_planned_iff_declared(P, tmp_path, fake):
    task, meta = _task(tmp_path)
    written, _, notes = _generate(P, task, meta)
    specs = json.load(open(os.path.join(task, "controls", "controls.json")))
    assert "corrupt_topk_out" in written and "corrupt_seed_out" in written                # both kept
    assert specs["corrupt_topk_out"]["category"] == "topk_out"
    assert specs["corrupt_topk_out"]["checks"] == ["eager", "random", "sequence", "graph_replay"]
    assert "render_call_control" in open(os.path.join(task, "controls", "corrupt_topk_out", "mk_adapter.py")).read()
    task2, meta2 = _task(tmp_path / "b", topk_out=False)
    written2, _, _ = _generate(P, task2, meta2, graph=False)
    assert "corrupt_topk_out" not in written2
    # --topk-out (the target renderer, out[1]) never overwrites it on a drafter task
    w3, _, n3 = P.generate(task, framework="sglang", target=meta["candidate_bind"]["target"], tp=2, graph=True,
                           kv_cache_dtype="fp8_e4m3", loaded=json.load(open(os.path.join(task, "layer_weights",
                                                                                          "rank0.json"))),
                           ref={}, model_cfg={}, meta=meta, topk_out=True)
    assert "render_call_control" in open(os.path.join(task, "controls", "corrupt_topk_out", "mk_adapter.py")).read()
    assert not {"drop_topk_out", "unsort_topk_out"} & set(w3) and any("--topk-out ignored" in n for n in n3)


def test_corrupt_topk_out_missing_body_refused(P, tmp_path, fake, monkeypatch):
    task, meta = _task(tmp_path)
    fw = P.framework_controls("sglang")
    ent = fw["module"].FAMILY_CONTROLS["sglang_dsa_draft"]
    monkeypatch.setitem(fw["module"].FAMILY_CONTROLS, "sglang_dsa_draft", dict(ent, topk_out_controls={}))
    with pytest.raises(SystemExit, match="corrupt_topk_out"):
        P.family_control_plan(task, fw, meta, True)


def _corrupted(t):
    t = t.clone()
    for r in range(t.shape[0]):
        v = int((t[r] >= 0).sum())
        if v >= 2:
            t[r, 0] = t[r, 1]
        elif v == 1:
            t[r, 0] = -1
    return t


def test_corrupt_topk_out_extend(P, rendered, fake):
    def mk():
        fb = _fb(fake, 6, 3, True, p0=0)
        fb.spec_info.dsa_seed_topk_capture[:6].fill_(-7)          # the replay's sentinel before each call
        return fb
    n, c = _pair(P, rendered, fake, "corrupt_topk_out", mk)
    nb, cb = n["fb"].spec_info.dsa_seed_topk_capture, c["fb"].spec_info.dsa_seed_topk_capture
    assert torch.equal(cb, torch.cat([_corrupted(nb[:6]), nb[6:]])) and not torch.equal(cb, nb)
    assert bool((cb[3:6] == -7).all())                            # rows not published: untouched
    assert torch.equal(c["fb"].complete[0], n["fb"].complete[0]) and torch.equal(c["fb"].complete[1], n["fb"].complete[1])
    assert torch.equal(c["pool"]["decoder.self_attn.attn_mqa"], n["pool"]["decoder.self_attn.attn_mqa"])


def test_corrupt_topk_out_decode(P, rendered, fake):
    seed = _seed()
    fb = _fb(fake, 3, 3, False, seed=seed)
    fake.LOG.clear()
    out_c = _call(_adapter(P, rendered, "corrupt_topk_out")(), fb)
    assert torch.equal(fake.LOG[-1]["prev"], _seed())                                       # the decoder got the seed
    assert torch.equal(fb.spec_info.dsa_topk_indices, _corrupted(_seed()))                  # handed-on seed corrupted
    assert torch.equal(seed, _seed())                                                       # caller's tensor not written
    fbn = _fb(fake, 3, 3, False, seed=_seed())
    assert torch.equal(_call(fake.NextN(), fbn), out_c) and torch.equal(fbn.spec_info.dsa_topk_indices, _seed())


def test_corrupt_topk_out_neither_phase_raises(P, rendered, fake):
    fb = _fb(fake, 3, 3, False, seed=None)
    with pytest.raises(RuntimeError, match="neither"):
        _call(_adapter(P, rendered, "corrupt_topk_out")(), fb)
