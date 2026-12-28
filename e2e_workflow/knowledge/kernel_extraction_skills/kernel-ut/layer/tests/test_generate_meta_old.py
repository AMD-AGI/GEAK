"""examples/tools/generate_meta.py against the OLD frozen tasks (CPU): on each OLD task's own inputs (its cached live
reference rank 0 / 1, layer_weights/rank0.json, model config, meta) the ported generate step reproduces OLD's
``meta.compare`` / ``meta.io`` / ``meta.topk_io`` exactly, the CLI on a new-layout copy reproduces them through the
call-name fallbacks, the generate-time facts (act_stats pools, topk_out.json) equal OLD's, and plan_controls renders
OLD T07's 9 task controls byte for byte. The OLD data tests skip when the OLD tree / model config is absent.

Plus synthetic unit tests that run everywhere: io_roles / carried_spec (increment over a fold base, own outputs),
the refusals (no compare form, a returned top-k without the top-k harness, a vLLM tv task without its guard), the
source call-name parse, the facts_writer kv_format merge and generate_facts."""
import glob
import importlib.util
import json
import os
import shutil
import sys

import pytest

import example_hooks

torch = pytest.importorskip("torch")
LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EX = os.path.join(LAYER, "examples")
T = os.environ.get("MK_OLD_RUNS", "/nfs/data/dev_ji/avo/monokernel_dev/_scratch/w300_eval/dev_t0fix")
OLD = {
    "T03": (f"{T}/p3s/mk/la_ds_fl_vnta_swa_hash/eval/layers/la_ds_fl_vnta_swa_hash_swa_hash_tp2_task", "vllm",
            "dsv4_hc_vllm/vllm_mt/layer_hooks.py"),
    "T05": (f"{T}/p3s/mk/la_ds_fl_s5d9_csa_hash/eval/layers/la_ds_fl_s5d9_csa_hash_csa_hash_tp2_task", "sglang",
            "decoder_residual_1pool/sglang_mt/layer_hooks.py"),
    "T07": (f"{T}/p3/mk/la_glm_53ca4_d2m/eval/layers/la_glm_53ca4_d2m_dense_topk_tp2_task", "sglang",
            "sglang_dsa_decoder/sglang_mt/layer_hooks.py"),
    "T26": (f"{T}/p3/mk/la_vtv_G1_q4/eval/layers/la_vtv_G1_q4_dense_tp2_task", "vllm",
            "decoder_attn_indexer_2pool/vllm_mt/layer_hooks.py"),
}
# vLLM forward signatures (the OLD capture records none; OLD read inspect.signature(Class.forward))
VLLM_NAMES = {"T03": ["x", "positions", "input_ids", "post_mix", "res_mix", "residual"],
              "T26": ["positions", "hidden_states", "residual"]}


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


@pytest.fixture
def G():
    m = _load("_t_gmo", os.path.join(EX, "tools", "generate_meta.py"))
    m.set_context()
    yield m
    m.set_context()


def _old(row):
    d, fw, shim = OLD[row]
    pts = sorted(glob.glob(os.path.join(d, "cache", "ref.rank0.*.pt")))
    if not os.path.isdir(d) or not pts:
        pytest.skip(f"OLD task {row} not found at {d}")
    meta = json.load(open(os.path.join(d, "meta.json")))
    if not os.path.isfile(os.path.join(meta["model_path"], "config.json")):
        pytest.skip(f"{row}: model config {meta['model_path']} not found")
    return d, fw, shim, meta


def _ref(d, rank=0):
    p = sorted(glob.glob(os.path.join(d, "cache", f"ref.rank{rank}.*.pt")))[0]
    return torch.load(p, map_location="cpu", weights_only=False)


def _no_read(rel):
    raise AssertionError(f"no router expected: read {rel}")


# ---------------------------------------------------------------------------------------------------------------
# OLD equivalence: compare_meta on the OLD task's own inputs
# ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("row", sorted(OLD))
def test_compare_io_topk_io_equal_old(G, row):
    d, fw, shim, meta = _old(row)
    ref = _ref(d)
    loaded = json.load(open(os.path.join(d, "layer_weights", "rank0.json")))
    cfg = G.model_config(meta["model_path"])
    names = VLLM_NAMES.get(row) or ref["call_names"]
    if row in VLLM_NAMES:     # the names OLD's carried io recorded (T03) / its compare indices (T26) agree
        for a in (meta.get("io") or {}).get("args") or []:
            assert names[a["index"]] == a["name"]
    G.set_context(read=_no_read, loaded=loaded)
    with open(example_hooks.shim(shim)) as fh:
        shim_src = fh.read()
    hooks = example_hooks.hooks_dir(fw)
    cmp, io, tio, own = G.compare_meta(None, names, ref, loaded, cfg, meta, hooks=hooks, shim_src=shim_src, fw=fw,
                                       tv=G.VLLM_TV_META_KEY in meta)
    assert cmp == meta["compare"]
    assert io == meta.get("io")
    assert tio == meta.get("topk_io")
    assert own == bool((meta["compare"]).get("topk_out"))


# ---------------------------------------------------------------------------------------------------------------
# OLD equivalence: the CLI on a new-layout copy of the OLD task (+ the generate-time facts)
# ---------------------------------------------------------------------------------------------------------------

def _new_layout(tmp_path, row, G):
    """A new-layout task from the OLD one: mk_ut/ (judge), hooks/ (example package), layer_hooks.py (the family
    example shim), meta.json without the generate-step keys, cases.json = OLD ut_manifest.json, layer_weights,
    facts/{index_sets,act_stats,topk_out?}.json, baseline_ref/; the OLD references linked under the new cache key."""
    d, fw, shim, meta = _old(row)
    task = tmp_path / "task"
    (task / "mk_ut").mkdir(parents=True)
    for f in ("synth_ref.py", "compare.py", "CONSTANTS.json", "integrity.py"):
        shutil.copyfile(os.path.join(LAYER, "judge", f), task / "mk_ut" / f)
    example_hooks.copy(fw, task / "hooks")
    shutil.copyfile(example_hooks.shim(shim), task / "layer_hooks.py")
    shutil.copyfile(os.path.join(d, "ut_manifest.json"), task / "cases.json")
    shutil.copytree(os.path.join(d, "layer_weights"), task / "layer_weights")
    if os.path.isdir(os.path.join(d, "baseline_ref")):
        shutil.copytree(os.path.join(d, "baseline_ref"), task / "baseline_ref")
    (task / "facts").mkdir()
    for f in ("index_sets.json", "act_stats.json"):
        shutil.copyfile(os.path.join(d, "facts", f), task / "facts" / f)
    m = {k: v for k, v in meta.items() if k not in ("compare", "io", "topk_io", "stage_boundaries_captured",
                                                    "loaded_formats", "index_sets", "integrity")}
    m["framework"] = dict(m.get("framework") or {}, name=fw)
    (task / "meta.json").write_text(json.dumps(m))
    _link(task, d, int(meta["tp"]))
    return task, d, meta


def _link(task, d, tp):
    """The OLD references linked under the task's current cache key (re-run after a cache-key input changed)."""
    shutil.rmtree(task / "cache", ignore_errors=True)
    SR = _load("_t_gmo_sr", str(task / "mk_ut" / "synth_ref.py"))
    key, _ = SR.cache_key(str(task))
    for r in range(tp):
        src = sorted(glob.glob(os.path.join(d, "cache", f"ref.rank{r}.*.pt")))[0]
        dst = SR.cache_path(str(task), r, key)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        os.symlink(src, dst)


def test_cli_t03_carried_source_names_and_pools(G, tmp_path):
    """T03 (vLLM DSv4, carried): the CLI resolves the call names from the saved layer source (vLLM is not importable
    here), writes meta.compare / meta.io = OLD, and rewrites facts/act_stats.json pools = OLD's."""
    task, d, meta = _new_layout(tmp_path, "T03", G)
    pools_capture = json.load(open(task / "facts" / "act_stats.json"))
    pools_capture["pools"] = {}            # what the capture writes before meta.io exists
    (task / "facts" / "act_stats.json").write_text(json.dumps(pools_capture))
    G.set_context()
    out, fact, summary = G.generate(str(task), read=_no_read)
    assert summary["call_names_from"].startswith("baseline_ref source")
    assert out["compare"] == meta["compare"] and out["io"] == meta["io"] and "topk_io" not in out
    assert out["stage_boundaries_captured"] == meta["stage_boundaries_captured"]
    assert out["loaded_formats"] == meta["loaded_formats"]
    assert fact is None and out["agent"]["hidden_partial_detection"]["detected"] is False
    (task / "meta.json").write_text(json.dumps(out))
    assert G.write_generate_facts(str(task), out) == ["act_stats"]
    new = json.load(open(task / "facts" / "act_stats.json"))
    old = json.load(open(os.path.join(d, "facts", "act_stats.json")))
    assert new["pools"] == old["pools"] and sorted(new["pools"]) == ["3", "4"]


def test_cli_t07_topk_out_topk_io_and_facts(G, tmp_path):
    """T07 (SGLang DSA, returned top-k): the CLI on the example shim writes meta.compare incl. topk_out and
    meta.topk_io = OLD and facts/topk_out.json = OLD's; without the top-k harness in the shim it refuses."""
    task, d, meta = _new_layout(tmp_path, "T07", G)
    G.set_context()
    out, fact, summary = G.generate(str(task), read=_no_read)
    assert summary["call_names_from"].startswith("the reference's call_names")
    assert out["compare"] == meta["compare"] and out["topk_io"] == meta["topk_io"] and "io" not in out
    assert out["stage_boundaries_captured"] == meta["stage_boundaries_captured"]
    (task / "meta.json").write_text(json.dumps(out))
    assert G.write_generate_facts(str(task), out) == ["topk_out"]
    new = json.load(open(task / "facts" / "topk_out.json"))
    old = json.load(open(os.path.join(d, "facts", "topk_out.json")))
    assert new == old
    # OLD unchecked_topk: a shim that loads neither the top-k harness nor the MT harness -> refused
    (task / "layer_hooks.py").write_text("# a hand-written shim\n")
    _link(task, d, int(meta["tp"]))
    G.set_context()
    with pytest.raises(SystemExit, match="does not load cases_sglang_topk"):
        G.generate(str(task), read=_no_read)


def test_plan_controls_reproduces_old_t07(tmp_path):
    """plan_controls.py --topk-out --ref on OLD T07's own inputs renders OLD's 9 task controls: byte-identical
    adapters, the same checks / bug per control (+ the new category key)."""
    d, fw, shim, meta = _old("T07")
    RS = _load("_t_gmo_rs", os.path.join(LAYER, "tools", "ref_summary.py"))
    PC = _load("_t_gmo_pc", os.path.join(LAYER, "tools", "plan_controls.py"))
    task = tmp_path / "task"
    (task / "layer_weights").mkdir(parents=True)
    shutil.copyfile(os.path.join(d, "meta.json"), task / "meta.json")
    shutil.copyfile(os.path.join(d, "layer_weights", "rank0.json"), task / "layer_weights" / "rank0.json")
    (tmp_path / "ref.json").write_text(json.dumps(RS.summarize(_ref(d))))
    assert PC.main(["--task", str(task), "--ref", str(tmp_path / "ref.json"), "--topk-out"]) == 0
    old = json.load(open(os.path.join(d, "controls", "controls.json")))
    new = json.load(open(task / "controls" / "controls.json"))
    assert sorted(new) == sorted(old) and len(old) == 9
    for name, spec in old.items():
        assert {k: v for k, v in new[name].items() if k != "category"} == spec, name
        assert new[name].get("category"), name
        with open(os.path.join(d, "controls", name, "mk_adapter.py"), "rb") as a, \
                open(task / "controls" / name / "mk_adapter.py", "rb") as b:
            assert a.read() == b.read(), name


@pytest.mark.parametrize("row", ["T03", "T07"])
def test_write_cases_with_the_new_shims_equals_old(tmp_path, row):
    """write_cases.py on a new-layout copy (the family's new example shim + the example hooks/) gives OLD's
    ut_manifest.json: every key equal, generator stamps equal apart from the hooks/ file shas (T07: the shim's
    TOPK_HARNESS makes write_cases stamp generator.sglang_topk as OLD did)."""
    d, fw, shim, meta = _old(row)
    task = tmp_path / "task"
    (task / "mk_ut").mkdir(parents=True)
    example_hooks.copy(fw, task / "hooks")
    for f in ("synth_ref.py", "CONSTANTS.json"):
        shutil.copyfile(os.path.join(LAYER, "judge", f), task / "mk_ut" / f)
    shutil.copyfile(example_hooks.shim(shim), task / "layer_hooks.py")
    m = {k: meta[k] for k in ("context_buckets", "widths", "tp", "mt", "layer_harness", "framework", "regime",
                              "sgl_fix") if k in meta}
    (task / "meta.json").write_text(json.dumps(m))
    fs = json.load(open(os.path.join(d, "freeze_spec.json")))
    (task / "freeze_spec.json").write_text(json.dumps({"steps": fs["steps"], "contexts": m["context_buckets"]}))
    WC = _load("_t_gmo_wc", os.path.join(LAYER, "tools", "write_cases.py"))
    new = WC.generate(str(task))
    old = json.load(open(os.path.join(d, "ut_manifest.json")))
    assert {k: v for k, v in new.items() if k != "generator"} == {k: v for k, v in old.items() if k != "generator"}
    gn, go = new["generator"], old["generator"]
    assert sorted(gn) == sorted(go)
    for k, v in go.items():
        if isinstance(v, dict):
            assert sorted(gn[k]) == sorted(v), k
            assert {x: y for x, y in gn[k].items() if x != "files" and not x.endswith(".py")} == \
                {x: y for x, y in v.items() if x != "files" and not x.endswith(".py")}, k
        else:
            assert gn[k] == v, k


# ---------------------------------------------------------------------------------------------------------------
# synthetic (everywhere)
# ---------------------------------------------------------------------------------------------------------------

def _mhc_steps(n=4, tokens=3, H=8, hc=4, seed=0):
    """A DeepSeek-V4-like carried layer: forward(x, positions, input_ids, post_mix, res_mix, residual) returns
    (x', residual', post_mix', res_mix'); residual' = fold(residual) + small, the fold a captured boundary."""
    g = torch.Generator().manual_seed(seed)
    steps = []
    for i in range(n):
        x = torch.randn(tokens, H, generator=g).to(torch.bfloat16)
        pos = torch.tensor([100 + i] * tokens)
        ids = torch.randint(0, 1000, (tokens,), generator=g)
        post = torch.rand(tokens, hc, 1, generator=g)
        res = torch.rand(tokens, hc, hc, generator=g)
        res = res / res.sum(-2, keepdim=True)             # column-stochastic: resample + sum_dim -2
        resid = torch.randn(tokens, hc, H, generator=g).to(torch.bfloat16)
        fold = (resid.float() * 1.01).to(torch.bfloat16)
        out = (torch.randn(tokens, H, generator=g).to(torch.bfloat16),
               (fold.float() + 0.01 * torch.randn(tokens, hc, H, generator=g)).to(torch.bfloat16),
               torch.rand(tokens, hc, 1, generator=g), torch.rand(tokens, hc, hc, generator=g))
        steps.append({"args": [x, pos, ids, post, res, resid], "out": out,
                      "extra": {"seq_lens": [101 + i] * tokens},
                      "boundaries": {"hc_pre": [{"args": [x, post, res, resid], "out": fold}]}})
    return steps


NAMES = ["x", "positions", "input_ids", "post_mix", "res_mix", "residual"]


def test_io_roles_and_carried_spec(G):
    steps = _mhc_steps()
    io = G.io_roles(NAMES, steps)
    roles = {a["name"]: (a["role"], a.get("sub"), a.get("out")) for a in io["args"]}
    assert roles == {"x": ("carried", None, 0), "positions": ("context", "positions", None),
                     "input_ids": ("context", "ids", None), "post_mix": ("carried", None, 2),
                     "res_mix": ("carried", None, 3), "residual": ("carried", None, 1)}
    draws = {a["name"]: a["draw"] for a in io["args"] if a["role"] == "carried"}
    assert draws["x"] == {"kind": "gauss"} and draws["post_mix"] == {"kind": "resample", "sigma": 0.1}
    assert draws["res_mix"] == {"kind": "resample", "sigma": 0.1, "sum_dim": -2}
    spec = G.compare_spec(None, None, steps, {"params": {}}, {}, names=NAMES)
    assert spec["form"] == "carried"
    rules = {o["name"]: (o["rule"], o.get("base")) for o in spec["outputs"]}
    assert rules["residual"] == ("increment", {"module": "hc_pre", "call": 0, "out": 0})
    assert rules["x"][0] == rules["post_mix"][0] == rules["res_mix"][0] == "own"
    assert spec["io"] == io and "router" not in spec


def test_no_compare_form_refused(G):
    steps = [{"args": [torch.randn(2, 4)], "out": (torch.randn(2, 4), torch.randn(2, 5))}]
    with pytest.raises(RuntimeError, match="no compare form"):
        G.compare_meta(None, ["hidden"], {"steps": steps}, {"params": {}}, {}, {}, fw="vllm")


def _topk_steps(own=True):
    pos = torch.tensor([[0, 1, -1, -1], [0, 2, 3, -1]], dtype=torch.int32)
    rec = {"kind": "own", "positions": pos, "shape": [2, 4], "dtype": "int32", "n_valid": [2, 3]} if own else None
    h = torch.randn(2, 8).to(torch.bfloat16)
    return [{"args": [torch.tensor([3, 4]), h, h.clone()], "out": (h.clone(), h.clone()),
             "extra": {"topk_out": rec, "kv_window": [{"seq_len": 4}, {"seq_len": 4}]}}]


def test_add_topk_out_and_refusals(G, tmp_path):
    ref = {"steps": _topk_steps(), "call_names": ["positions", "hidden_states", "residual"]}
    cfg = {"num_hidden_layers": 6, "indexer_types": ["full", "full", "full", "shared", "shared", "full"]}
    assert G.topk_consumers(cfg, [2]) == [3, 4] and G.returns_own_topk(cfg, [2]) is True
    with pytest.raises(RuntimeError, match="no meta.compare"):
        G.add_topk_out({}, ref, cfg, [2])
    cmp = {"form": "decoder_residual"}
    assert G.add_topk_out(cmp, ref, cfg, [2]) is True
    assert cmp["topk_out"]["width"] == 4 and cmp["topk_out"]["consumer"]["layers"] == [3, 4]
    # unchecked_topk: the shim must load the top-k harness (or the MT harness with hooks/ holding the files)
    task = tmp_path / "task"
    (task / "hooks").mkdir(parents=True)
    (task / "layer_hooks.py").write_text("import cases_sglang_mt\n")
    assert "does not load cases_sglang_topk" in G.unchecked_topk(str(task / "layer_hooks.py"), True)
    for f in ("topk_out.py", "cases_sglang_topk.py"):
        shutil.copyfile(os.path.join(example_hooks.hooks_dir("sglang"), f), task / "hooks" / f)
    assert G.unchecked_topk(str(task / "layer_hooks.py"), True) is None
    assert G.unchecked_topk(str(task / "layer_hooks.py"), False) is None
    # compare_meta: topk_io only when the shim names the top-k harness (the vendored test) on an MT SGLang task
    meta = {"mt": {"phases": ["decode"]}, "layer_indices": [2], "layer_harness": "cases_sglang_mt"}
    G.set_context()
    cmp, io, tio, own = G.compare_meta(str(task), ref["call_names"], ref, {"params": {}}, cfg, meta,
                                       shim_src="cases_sglang_mt cases_sglang_topk", fw="sglang")
    assert own and tio == {"prev_topk_in": False, "topk_out": "own", "consumers": [3, 4]}
    G.set_context()
    _, _, tio2, _ = G.compare_meta(str(task), ref["call_names"], ref, {"params": {}}, cfg, meta,
                                   shim_src="cases_sglang_mt", fw="sglang")
    assert tio2 is None
    G.set_context()
    ref_none = {"steps": _topk_steps(own=False), "call_names": ref["call_names"]}
    cmp3, _, _, own3 = G.compare_meta(str(task), ref["call_names"], ref_none, {"params": {}}, cfg, meta, fw="sglang")
    assert not own3 and "topk_out" not in cmp3


def test_vllm_tv_carried_needs_the_guard(G, tmp_path):
    task = tmp_path / "task"
    task.mkdir()
    ref = {"steps": _mhc_steps(), "mk_cases": []}
    with pytest.raises(SystemExit, match="vllm_tv_guard.py"):
        G.carried_spec(str(task), NAMES, ref["steps"], {"params": {}}, {}, vllm_tv_ref=ref)
    # with the OLD tv1 guard (T26 vendored it): no verify step -> the decode-step roles are the plain ones
    guard = os.path.join(OLD["T26"][0], "vllm_tv_guard.py")
    if not os.path.isfile(guard):
        pytest.skip("OLD T26 vllm_tv_guard.py not found")
    (task / "hooks").mkdir()
    shutil.copyfile(guard, task / "hooks" / "vllm_tv_guard.py")
    spec = G.carried_spec(str(task), NAMES, ref["steps"], {"params": {}}, {}, vllm_tv_ref=ref)
    assert spec["io"] == G.io_roles(NAMES, ref["steps"])


def test_source_forward_names(G, tmp_path):
    task = tmp_path / "task"
    (task / "baseline_ref").mkdir(parents=True)
    (task / "baseline_ref" / "model.py.orig").write_text(
        "class Other:\n    def forward(self, a):\n        pass\n\n"
        "class Layer(Base):\n    def forward(self, x, positions, *rest, residual=None, **kw):\n        pass\n")
    assert G.source_forward_names(str(task), "pkg.mod:Layer") == ["x", "positions", "rest", "residual", "kw"]
    assert G.source_forward_names(str(task), "pkg.mod:Missing") is None
    names, src = G.call_names(str(task), {"target_callable": "nowhere_pkg.mod:Layer.forward"}, {}, "vllm")
    assert names[:2] == ["x", "positions"] and src.startswith("baseline_ref source")
    assert G.call_names(str(task), {}, {"call_names": ["p", "h", "r"]}, "sglang")[0] == ["p", "h", "r"]
    assert G.call_names(str(task), {}, {}, "vllm", override=["a", "b"]) == (["a", "b"], "--call-names")


def test_facts_writer_kv_format_merge():
    FW = _load("_t_gmo_fw", os.path.join(example_hooks.hooks_dir("vllm"), "facts_writer.py"))
    kv = {"caches": [{"key": "model.layers.1.attn.swa_cache", "path": "attn.swa_cache_layer", "spec": None,
                      "value_format": "fp8_e4m3fnuz", "value_profile": {"rms": [1.0]}}]}
    out = FW.merge_kv_format(json.loads(json.dumps(kv)), {"kv_format": {"model.layers.1.attn.swa_cache":
                                                                        "bytes:fp8_ds_mla"}})
    c = out["caches"][0]
    assert c["value_format"] == "bytes:fp8_ds_mla" and c["value_format_capture"] == "fp8_e4m3fnuz"
    assert "value_profile" not in c
    out = FW.merge_kv_format(json.loads(json.dumps(kv)), {"kv_format": "bytes:fp8_ds_mla"})    # one cache: str
    assert out["caches"][0]["value_format"] == "bytes:fp8_ds_mla"
    assert FW.merge_kv_format(json.loads(json.dumps(kv)), {"kv_format": "fp8_e4m3fnuz"}) == kv      # agrees
    with pytest.raises(RuntimeError, match="the harness judges 'bf16'"):          # never to a coarser / other code
        FW.merge_kv_format(json.loads(json.dumps(kv)), {"kv_format": "bf16"})
    spec_kv = json.loads(json.dumps(kv))
    spec_kv["caches"][0]["spec"] = {"cache_dtype_str": "fp8"}
    with pytest.raises(RuntimeError, match="spec present"):                       # the capture saw a spec: error
        FW.merge_kv_format(spec_kv, {"kv_format": "bytes:fp8_ds_mla"})
    with pytest.raises(RuntimeError, match="no single"):
        FW.merge_kv_format(json.loads(json.dumps(kv)), {"kv_format": {"nope": "bytes:x"}})
    with open(os.path.join(example_hooks.hooks_dir("vllm"), "facts_writer.py"), "rb") as a, \
            open(os.path.join(example_hooks.hooks_dir("sglang"), "facts_writer.py"), "rb") as b:
        assert a.read() == b.read()


def test_generate_facts_pools(tmp_path):
    FW = _load("_t_gmo_fw2", os.path.join(example_hooks.hooks_dir("vllm"), "facts_writer.py"))
    task = tmp_path / "task"
    (task / "facts").mkdir(parents=True)
    steps = _mhc_steps()
    meta = {"context_buckets": [128], "io": {"args": [
        {"name": "res_mix", "index": 4, "role": "carried", "out": 3, "draw": {"kind": "resample", "sigma": 0.1}}]}}
    (task / "meta.json").write_text(json.dumps(meta))
    assert FW.generate_facts(str(task), [{"steps": steps}]) == ["act_stats"]
    act = json.load(open(task / "facts" / "act_stats.json"))
    assert act["pools"]["4"]["row_shape"] == [4, 4] and len(act["pools"]["4"]["rows"]) == 4 * 3
    (task / "meta.json").write_text(json.dumps({"context_buckets": [128]}))
    assert FW.generate_facts(str(task), [{"steps": steps}]) == []
