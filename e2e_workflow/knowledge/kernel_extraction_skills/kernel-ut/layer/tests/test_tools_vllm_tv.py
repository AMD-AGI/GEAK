"""vLLM target_verify generation tv1 (OLD row T26 la_vtv_G1_q4: vLLM 0.32 GLM-5.1-FP8 dense layer 1, MTP Q 4), CPU.

On OLD T26's inputs (tests/fixtures/old_tasks/T26, copied from the frozen OLD task; _source.json) the branch tools
reproduce what OLD ``freeze_layer`` wrote for the tv parts:

* ``tools/write_cases.py`` == OLD ut_manifest.json (every key; ``generator.vllm_tv`` / ``mt`` same keys, file shas =
  the task's own hooks/ bytes);
* ``tools/deploy_meta.py`` ``meta.vllm_tv`` == OLD meta.vllm_tv minus the keys generate wrote, plus OLD init's
  ``cases_vllm_tv.init_problems`` refusals;
* ``tools/plan_controls.py`` == OLD controls/ (names, checks, bug, cache, adapter bytes; ``category`` is the branch's
  D-8 addition) and OLD meta.vllm_tv.{controls_not_applicable, control_template_sha};
* the ported hooks/ tv files: KNOWN_SHA lists the shipped hooks/ bytes, the registry / write_cases / deploy_meta
  constants agree, and the adopted T26 shim installs the generation on CPU.
"""
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys

import pytest

import example_hooks

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = os.path.join(LAYER, "tests", "fixtures", "old_tasks", "T26")
EX = os.path.join(LAYER, "examples")
HOOKS = example_hooks.proven_dir("vllm")      # tv1: retired from the tree (MKSLIM2 WP-D1)
SHIM = example_hooks.shim("decoder_attn_indexer_2pool/vllm_tv")
TV_FILES = ("cases_vllm_tv.py", "vllm_tv_guard.py", "fw_vllm_tv.py", "prefix_live_vllm_tv.py")
GENERATE_KEYS = ("controls_not_applicable", "control_template_sha")      # written by OLD generate (plan_controls)
OLD_TASK = ("/nfs/data/dev_ji/avo/monokernel_dev/_scratch/w300_eval/dev_t0fix/p3/mk/la_vtv_G1_q4/eval/layers/"
            "la_vtv_G1_q4_dense_tp2_task")


def _j(*p):
    with open(os.path.join(*p)) as fh:
        return json.load(fh)


def _sha(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _old_meta():
    return _j(FIX, "meta.json")


def make_task(tmp_path, meta_keys=("context_buckets", "widths", "tp", "mt", "layer_harness", "framework", "regime",
                                   "prefix_topk", "vllm_tv", "model_path"), steps=8):
    """A new-layout task on T26's inputs: hooks/ (examples/vllm/hooks), the tv shim, mk_ut/synth_ref.py."""
    old = _old_meta()
    task = tmp_path / "T26"
    (task / "mk_ut").mkdir(parents=True)
    (task / "facts").mkdir()
    (task / "controls").mkdir()
    shutil.copytree(HOOKS, task / "hooks")
    for f in ("synth_ref.py", "CONSTANTS.json"):
        shutil.copyfile(os.path.join(LAYER, "judge", f), task / "mk_ut" / f)
    shutil.copyfile(SHIM, task / "layer_hooks.py")
    meta = {k: old[k] for k in meta_keys if k in old}
    if "vllm_tv" in meta:
        meta["vllm_tv"] = {k: v for k, v in meta["vllm_tv"].items() if k not in GENERATE_KEYS}
    (task / "meta.json").write_text(json.dumps(meta))
    (task / "freeze_spec.json").write_text(json.dumps({"steps": steps, "contexts": meta.get("context_buckets")}))
    shutil.copyfile(os.path.join(FIX, "facts", "kv.json"), task / "facts" / "kv.json")
    (task / "controls" / "controls.json").write_text("{}")
    return task


# ---------------------------------------------------------------------------------------------------------------
# write_cases
# ---------------------------------------------------------------------------------------------------------------

def _write_cases(task, *extra):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, "-B", os.path.join(LAYER, "tools", "write_cases.py"), "--task", str(task)]
                          + list(extra), capture_output=True, text=True, env=env)


def test_write_cases_equals_old_t26_manifest(tmp_path):
    task = make_task(tmp_path)
    r = _write_cases(task)
    assert r.returncode == 0, r.stdout + r.stderr
    new, old = _j(task, "cases.json"), _j(FIX, "cases.json")
    assert {k: v for k, v in new.items() if k != "generator"} == {k: v for k, v in old.items() if k != "generator"}
    gn, go = new["generator"], old["generator"]
    assert list(gn) == list(go) == ["script", "version", "synth_ref", "mt", "vllm_tv", "prefix_topk"]
    for k in ("script", "version", "synth_ref", "prefix_topk"):
        assert gn[k] == go[k], k
    for stamp in ("mt", "vllm_tv"):
        assert {k: v for k, v in gn[stamp].items() if k != "files"} == \
               {k: v for k, v in go[stamp].items() if k != "files"}, stamp
        for f, h in gn[stamp]["files"].items():     # the task's own hooks/ bytes
            assert h == _sha(task / "hooks" / f), (stamp, f)
    assert sorted(gn["vllm_tv"]["files"]) == sorted(go["vllm_tv"]["files"]) == sorted(TV_FILES)
    # mt: OLD stamped the SGLang MT files too (its scripts tree held them); a vLLM hooks/ package has the vLLM ones
    assert set(gn["mt"]["files"]) <= set(go["mt"]["files"])


def test_write_cases_tv_refusals(tmp_path):
    task = make_task(tmp_path)
    os.remove(task / "hooks" / "fw_vllm_tv.py")
    r = _write_cases(task, "--print")
    assert r.returncode == 2 and "lacks ['fw_vllm_tv.py']" in r.stdout
    task = make_task(tmp_path / "b")
    (task / "layer_hooks.py").write_text("# a shim without the tv prelude\n")
    r = _write_cases(task, "--print")
    assert r.returncode == 2 and "does not install the vllm_tv generation" in r.stdout
    task = make_task(tmp_path / "c")
    meta = _j(task, "meta.json")
    meta["vllm_tv"]["generation"] = "tv9"
    (task / "meta.json").write_text(json.dumps(meta))
    r = _write_cases(task, "--print")
    assert r.returncode == 2 and "is not generation 'tv1'" in r.stdout
    for k in ("vllm_tv2", "consumer_topk"):       # still not ported
        task = make_task(tmp_path / k)
        meta = _j(task, "meta.json")
        meta[k] = {"generation": "x"}
        (task / "meta.json").write_text(json.dumps(meta))
        r = _write_cases(task, "--print")
        assert r.returncode == 2 and "not ported" in r.stdout, k


# ---------------------------------------------------------------------------------------------------------------
# deploy_meta
# ---------------------------------------------------------------------------------------------------------------

STUB_FW = '''
def is_multimodal(model_dir):
    return False


def serve_command(model_dir, tp, port, serve_args, max_model_len, text_only=False):
    return ["vllm", "serve", model_dir, "--tensor-parallel-size", str(tp), "--enforce-eager"] + list(serve_args)


def engine_kwargs(argv, model):
    out, i = {}, 0
    while i < len(argv):
        k = argv[i].lstrip("-").replace("-", "_")
        if i + 1 >= len(argv) or str(argv[i + 1]).startswith("--"):
            out[k] = True
            i += 1
            continue
        out[k] = argv[i + 1]
        i += 2
    return out


def deployed_regime(serve_flags, env, model, tp):
    return {"framework": "vllm", "cuda_graph": True, "enforce_eager": False, "env": dict(env),
            "serve_flags": list(serve_flags), "deployed_engine": engine_kwargs(serve_flags, model)}
'''


@pytest.fixture()
def DM(monkeypatch):
    m = _load("_t_vtv_deploy_meta", os.path.join(LAYER, "tools", "deploy_meta.py"))
    monkeypatch.setattr(m, "_dist_version", lambda d: {"vllm": "0.32.1rc1.dev602+g5d35ce393.rocm100"}.get(d))
    monkeypatch.setattr(m, "_git_head", lambda p: "")
    monkeypatch.setattr(m, "gfx_of", lambda: "gfx942")
    return m


def _dm_task(tmp_path, regime=None, model_cfg=None, mt=None):
    task = make_task(tmp_path, meta_keys=("context_buckets", "widths", "tp", "mt", "layer_harness", "framework"))
    (task / "hooks" / "fw_vllm.py").write_text(STUB_FW)
    model = tmp_path / "model"
    model.mkdir(exist_ok=True)
    if model_cfg is not None:
        (model / "config.json").write_text(json.dumps(model_cfg))
    meta = _j(task, "meta.json")
    old = _old_meta()["regime"]
    meta.update(model_path=str(model), regime=regime or {"framework": "vllm", "env": old["env"],
                                                         "serve_flags": old["serve_flags"]})
    if mt is not None:
        meta["mt"] = mt
    (task / "meta.json").write_text(json.dumps(meta))
    return task


def test_deploy_meta_declares_old_t26_vllm_tv(tmp_path, DM):
    task = _dm_task(tmp_path)
    meta, summary = DM.build(str(task))
    old = _old_meta()["vllm_tv"]
    assert meta["vllm_tv"] == {k: v for k, v in old.items() if k not in GENERATE_KEYS}
    assert summary["declared"]["vllm_tv"] == meta["vllm_tv"]
    assert meta["prefix_topk"] == _old_meta()["prefix_topk"] and meta["quant_scheme_guard"] == 2
    assert meta["forward_exc_guard"] == 1
    # the plan_controls keys of an earlier block survive a re-run; a shim without the prelude drops the block
    (task / "meta.json").write_text(json.dumps(dict(meta, vllm_tv=_old_meta()["vllm_tv"])))
    meta2, _ = DM.build(str(task))
    assert meta2["vllm_tv"] == _old_meta()["vllm_tv"]
    (task / "layer_hooks.py").write_text("x = 1\n")
    meta3, s3 = DM.build(str(task))
    assert "vllm_tv" not in meta3 and any("vllm_tv removed" in n for n in s3["notes"])


@pytest.mark.parametrize("case,match", [
    ("hybrid", "on a hybrid model"),
    ("no_spec", "needs the deployed --speculative-config"),
    ("sglang_flags", "not vLLM's deployed form"),
    ("method", "is not one of"),
    ("no_decode", "needs decode too"),
])
def test_deploy_meta_tv_init_refusals(tmp_path, DM, case, match):
    old = _old_meta()["regime"]
    serve = [f for f in old["serve_flags"]]
    i = serve.index("--speculative-config")
    kw = {}
    if case == "hybrid":
        kw["model_cfg"] = {"model_type": "qwen3_next"}
    elif case == "no_spec":
        serve = serve[:i] + serve[i + 2:]
    elif case == "sglang_flags":
        serve = serve[:i] + serve[i + 2:] + ["--speculative-algorithm", "EAGLE", "--speculative-num-steps", "3"]
    elif case == "method":
        serve[i + 1] = '{"method":"ngram","num_speculative_tokens":3}'
    elif case == "no_decode":
        mt = dict(_old_meta()["mt"], phases=["target_verify"])
        kw["mt"] = mt
    task = _dm_task(tmp_path, regime={"framework": "vllm", "env": old["env"], "serve_flags": serve}, **kw)
    with pytest.raises(SystemExit, match=match):
        DM.build(str(task))


# ---------------------------------------------------------------------------------------------------------------
# plan_controls
# ---------------------------------------------------------------------------------------------------------------

def test_plan_controls_equals_old_t26_controls(tmp_path):
    task = make_task(tmp_path, meta_keys=("tp", "mt", "layer_harness", "framework", "regime", "vllm_tv",
                                          "candidate_bind", "model_path"))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-B", os.path.join(LAYER, "tools", "plan_controls.py"), "--task", str(task),
                        "--loaded", os.path.join(FIX, "layer_weights_rank0.json"),
                        "--ref", os.path.join(FIX, "ref_summary_rank0.json"),
                        "--model-config", os.path.join(FIX, "model_config.json")],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    new, old = _j(task, "controls", "controls.json"), _j(FIX, "controls", "controls.json")
    assert list(new) == list(old)
    assert {n: {k: v for k, v in s.items() if k != "category"} for n, s in new.items()} == old
    assert new["tv_skip_last_kv_slot"]["category"] == new["tv_decode_metadata"]["category"] == "tv"
    for n in old:
        with open(task / "controls" / n / "mk_adapter.py") as a, \
                open(os.path.join(FIX, "controls", "adapters", f"{n}.py.txt")) as b:
            assert a.read() == b.read(), n
    tv_new, tv_old = _j(task, "meta.json")["vllm_tv"], _old_meta()["vllm_tv"]
    assert tv_new == tv_old
    for k in GENERATE_KEYS:
        assert k in tv_new


def test_plan_controls_tv_overwrites_hand_written(tmp_path):
    task = make_task(tmp_path, meta_keys=("tp", "mt", "layer_harness", "framework", "regime", "vllm_tv",
                                          "candidate_bind"))
    d = task / "controls" / "tv_decode_metadata"
    d.mkdir()
    (d / "mk_adapter.py").write_text("# hand-written\n")
    P = _load("_t_vtv_plan_controls", os.path.join(LAYER, "tools", "plan_controls.py"))
    meta = _j(task, "meta.json")
    written, kept, notes = P.generate(str(task), framework="vllm", target=meta["candidate_bind"]["target"], tp=2,
                                      graph=True, kv_cache_dtype="auto",
                                      loaded=_j(FIX, "layer_weights_rank0.json"),
                                      ref=_j(FIX, "ref_summary_rank0.json"),
                                      model_cfg=_j(FIX, "model_config.json"), meta=meta)
    assert "tv_decode_metadata" in written and "tv_decode_metadata" not in kept
    assert any("hand-written files overwritten" in n for n in notes)
    # no qualifying token-unit cache: tv_skip_last_kv_slot is not planned and the reason is recorded
    kv = _j(task, "facts", "kv.json")
    kv["caches"] = [dict(c, tokens_per_entry=4) for c in kv["caches"]]
    (task / "facts" / "kv.json").write_text(json.dumps(kv))
    meta = _j(task, "meta.json")
    shutil.rmtree(task / "controls" / "tv_skip_last_kv_slot")
    (task / "controls" / "controls.json").write_text("{}")
    written, _, notes = P.generate(str(task), framework="vllm", target=meta["candidate_bind"]["target"], tp=2,
                                   graph=True, kv_cache_dtype="auto", loaded=_j(FIX, "layer_weights_rank0.json"),
                                   ref=_j(FIX, "ref_summary_rank0.json"), model_cfg=_j(FIX, "model_config.json"),
                                   meta=meta)
    na = _j(task, "meta.json")["vllm_tv"]["controls_not_applicable"]
    assert "tv_skip_last_kv_slot" not in written and "tv_skip_last_kv_slot" in na
    assert any("not applicable" in n for n in notes)


# ---------------------------------------------------------------------------------------------------------------
# the ported hooks/ files and the shim
# ---------------------------------------------------------------------------------------------------------------

def test_known_sha_lists_shipped_hooks_bytes():
    """install() refuses harness modules whose sha256 is not in KNOWN_SHA: it must list the shipped hooks/ bytes (a
    merge that edits one of them must update KNOWN_SHA, examples/README step 4)."""
    R = _load("_t_vtv_registry", os.path.join(HOOKS, "cases_vllm_tv.py"))
    for name, shas in R.KNOWN_SHA.items():
        if name == "stage_cases_mt.py":     # not ported (install_stage only)
            continue
        assert _sha(os.path.join(HOOKS, name)) in shas, name


def test_constants_agree():
    R = _load("_t_vtv_registry2", os.path.join(HOOKS, "cases_vllm_tv.py"))
    WC = _load("_t_vtv_write_cases", os.path.join(LAYER, "tools", "write_cases.py"))
    PC = _load("_t_vtv_plan_controls2", os.path.join(LAYER, "tools", "plan_controls.py"))
    DM = _load("_t_vtv_deploy_meta2", os.path.join(LAYER, "tools", "deploy_meta.py"))
    assert (WC.VLLM_TV_META_KEY, WC.VLLM_TV_REGISTRY, WC.VLLM_TV_FILES) == (R.META_KEY, R.REGISTRY, R.FILES)
    assert (PC.VLLM_TV_META_KEY, PC.VLLM_TV_REGISTRY, PC.VLLM_TV_CONTROLS) == (R.META_KEY, R.REGISTRY, R.CONTROL_NAMES)
    assert DM.VLLM_TV_KEY == R.META_KEY and "vllm_tv" not in WC.NOT_PORTED
    assert R.control_template_sha(PC.render_control) == _old_meta()["vllm_tv"]["control_template_sha"]
    assert R.HARNESS == "cases_vllm_mt" and R.FILES == TV_FILES


def test_shim_installs_tv_on_cpu(tmp_path):
    task = make_task(tmp_path)
    before = set(sys.modules)
    try:
        m = _load("_t_vtv_lh", str(task / "layer_hooks.py"))
        assert type(m._C).__name__ == "GuardedTVDecoderCases"
        assert m.SPEC["prefix"] == "model.layers.1" and m.PREFIX_TOPK is True
        assert m.vt.problems(_j(task, "meta.json"), str(task)) == []
        assert m.vt.identity(str(task))["files"] == {f: _sha(task / "hooks" / f) for f in TV_FILES}
        assert m._ProbeCases._C is m._C        # probe_sequences goes through hooks/probe_seq.py (feat/mk_skills)
    finally:
        for k in set(sys.modules) - before:
            sys.modules.pop(k, None)


def test_shim_refuses_unknown_hooks_bytes(tmp_path):
    task = make_task(tmp_path)
    with open(task / "hooks" / "cases_vllm.py", "a") as fh:
        fh.write("\n# edited\n")
    before = set(sys.modules)
    try:
        with pytest.raises(RuntimeError, match="bytes unknown"):
            _load("_t_vtv_lh2", str(task / "layer_hooks.py"))
    finally:
        for k in set(sys.modules) - before:
            sys.modules.pop(k, None)


def test_shim_matches_old_t26_cases_py():
    """The shim's tv prelude + SPEC are OLD T26 cases.py's (= T11's cases.py + render_prelude, SPEC prefix layer 1)."""
    old = os.path.join(OLD_TASK, "cases.py")
    if not os.path.isfile(old):
        pytest.skip("OLD T26 task not present")
    with open(old) as fh:
        o = fh.read()
    with open(SHIM) as fh:
        s = fh.read()
    spec_line = next(ln for ln in o.splitlines() if ln.startswith("SPEC = "))
    assert spec_line in s.splitlines()
    for ln in ("_mk_quant_scheme_guard(cv)", "vt = importlib.util.module_from_spec(_VT)", "sys.modules[_VT.name] = vt",
               "_VT.loader.exec_module(vt)", "vt.install(_D, cv)"):
        assert ln in o and ln in s, ln
    assert s.index("\n_mk_quant_scheme_guard(cv)\n") < s.index("\nvt.install(_D, cv)\n") < s.index("\nSPEC = ")


def test_fixture_is_old_t26():
    """The fixture copies equal the OLD task's files (when the OLD tree is mounted)."""
    if not os.path.isdir(OLD_TASK):
        pytest.skip("OLD T26 task not present")
    assert _j(FIX, "cases.json") == _j(OLD_TASK, "ut_manifest.json")
    assert _j(FIX, "meta.json") == _j(OLD_TASK, "meta.json")
    assert _j(FIX, "controls", "controls.json") == _j(OLD_TASK, "controls", "controls.json")
    for n in _j(FIX, "controls", "controls.json"):
        assert _sha(os.path.join(FIX, "controls", "adapters", f"{n}.py.txt")) == \
               _sha(os.path.join(OLD_TASK, "controls", n, "mk_adapter.py")), n
    kv_old = _j(OLD_TASK, "facts", "kv.json")
    for a, b in zip(_j(FIX, "facts", "kv.json")["caches"], kv_old["caches"]):
        assert all(a[k] == b[k] for k in a if k not in ("value_profile",)), a.get("key")


def test_scaffold_t26_then_write_cases(tmp_path):
    """mkut.py scaffold accepts OLD T26's init (exps env la_vtv_G1_q4: --phases decode,target_verify --q-per-req 4
    --verify-num-reqs 1,4 --verify-ctx-mix ..): meta.mt / layer_harness and the freeze_spec MT keys equal OLD's; with
    hooks/, the tv shim and the deploy_meta declarations added, write_cases gives OLD's manifest (generator aside)."""
    old, spec_old = _old_meta(), _j(FIX, "freeze_spec.json")
    task = tmp_path / "sc"
    serve = spec_old["serve_flags"]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    argv = [sys.executable, "-B", os.path.join(LAYER, "mkut.py"), "scaffold", "--task", str(task),
            "--family", "decoder_attn_indexer_2pool", "--target", spec_old["target"], "--prefix", "model.layers.1",
            "--model", str(tmp_path / "model"), "--kind", "dense", "--index", "1", "--layer-indices", "1,2",
            "--tp", "2", "--tp-groups", "4+5", "--contexts", "1024,8192", "--widths", "1,4",
            "--phases", "decode,target_verify", "--framework", "vllm", "--steps", "8",
            "--ctx-mix", "1024,2048,4096,8192", "--q-per-req", "4", "--verify-num-reqs", "1,4",
            "--verify-ctx-mix", "1024,2048,4096,8192", "--no-preflight"]
    for k, v in spec_old["env"].items():
        argv += ["--env", f"{k}={v}"]
    r = subprocess.run(argv + ["--"] + serve, capture_output=True, text=True, env=env, cwd=str(tmp_path))
    assert r.returncode == 0, r.stdout + r.stderr
    meta, spec = _j(task, "meta.json"), _j(task, "freeze_spec.json")
    for k in ("mt", "layer_harness", "widths", "context_buckets", "tp", "layer_indices", "representative_index",
              "target_callable", "candidate_bind"):
        assert meta[k] == old[k], k
    for k in ("ctx_mix", "phases", "q_per_req", "verify_num_reqs", "verify_ctx_mix", "speculative", "steps"):
        assert spec[k] == spec_old[k], k
    shutil.copytree(HOOKS, task / "hooks")
    shutil.copyfile(SHIM, task / "layer_hooks.py")
    meta.update(prefix_topk=old["prefix_topk"], vllm_tv={k: v for k, v in old["vllm_tv"].items()
                                                         if k not in GENERATE_KEYS})
    (task / "meta.json").write_text(json.dumps(meta))
    r = _write_cases(task)
    assert r.returncode == 0, r.stdout + r.stderr
    new, oldm = _j(task, "cases.json"), _j(FIX, "cases.json")
    assert {k: v for k, v in new.items() if k != "generator"} == {k: v for k, v in oldm.items() if k != "generator"}
    assert sorted(new["generator"]) == sorted(oldm["generator"])


def test_deploy_meta_tv_probes_run_outside_the_task(tmp_path, DM, monkeypatch):
    """MKGEN T26: started from inside the task, the tv registry's ``python -c`` probes imported the task's
    unittest.py (cwd first on sys.path) and fell back silently; deploy_meta runs them from a neutral cwd."""
    task = _dm_task(tmp_path)
    seen = tmp_path / "probe_cwd.txt"
    with open(task / "hooks" / "cases_vllm_tv.py", "a") as fh:      # task-local copy only: record the probes' cwd
        fh.write("\n_orig_init_problems = init_problems\n\n\ndef init_problems(*a, **k):\n"
                 f"    open({str(seen)!r}, 'w').write(os.getcwd())\n    return _orig_init_problems(*a, **k)\n")
    monkeypatch.chdir(task)
    DM.build(str(task))
    assert seen.read_text() and os.path.realpath(seen.read_text()) != os.path.realpath(str(task))
    assert os.path.realpath(os.getcwd()) == os.path.realpath(str(task))     # restored
