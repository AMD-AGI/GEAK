"""SGLang DeepSeek-V4 generation (MKUT8 T05) through the new tools, CPU only, against OLD row T05's frozen task.

MKUT8 T05 could only be frozen by running OLD freeze_layer on a staging copy: write_cases refused ``sgl_dsv4``, no tool
wrote the DSv4 meta, controls or capture checks. These tests take OLD T05's own inputs (fixtures/old_tasks/T05: OLD
meta / ut_manifest / freeze_spec / layer_weights rank0 / the five facts the tools read / the model config.json / the six
OLD controls) and check, per tool, that the output equals what OLD wrote:

* write_cases.py: cases.json == OLD ut_manifest.json, every key; generator stamps: same keys, same non-file fields, the
  file shas are the task's own hooks/ bytes; with OLD T05's own four DSv4 files in hooks/ the sgl_dsv4 stamp is OLD's
  byte for byte (NFS only). Refusals: no MT, c0 / fused mHC opt-ins, gfx95x, ratio 0, a c128 grid that hides the
  compressed write, missing DSv4 files.
* deploy_meta.py (stub framework shim: regime / engine are the SGLang parser's, checked in the container): the DSv4
  keys sgl_dsv4 (incl. env_pin), pool_parallel, regime (env pin in regime.env), sgl_fix, layer_harness == OLD; the
  probe / pin / re-run / --no-env-pin cycle; refusals (gfx95x, a deploy env that contradicts the pin).
* plan_controls.py: the six OLD controls (names, checks, bug text, mk_adapter.py bytes) + meta.controls_not_generated
  (wrong_v_scale with its evidence) == OLD; a stale generated wrong_v_scale is removed; categories cover the family.
* facts_writer.capture_finalize: OLD T05's verify.json is a fixpoint of the verify finalizer; the env pin check accepts
  OLD's facts and refuses a mismatch / a missing pin.
"""
import ast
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
FIX = os.path.join(LAYER, "tests", "fixtures", "old_tasks", "T05")
EX = os.path.join(LAYER, "examples")
HOOKS = example_hooks.proven_dir("sglang")    # DSv4: retired from the tree (MKSLIM2 WP-D1)
SHIM = example_hooks.shim("dsv4_hc_unfused_sglang/sglang_mt")
OLD_T05 = ("/nfs/data/dev_ji/avo/monokernel_dev/_scratch/w300_eval/dev_t0fix/p3s/mk/la_ds_fl_s5d9_csa_hash/eval/layers/"
           "la_ds_fl_s5d9_csa_hash_csa_hash_tp2_task")
DSV4_FILES = ("sgl_dsv4.py", "layer_capture_sglang_dsv4.py", "prefix_live_sglang_dsv4.py", "cases_sglang_dsv4_mt.py")


def _j(*p):
    with open(os.path.join(*p)) as fh:
        return json.load(fh)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _sha(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


OLD_META = _j(FIX, "meta.json")
SCAFFOLD_KEYS = ("model_path", "tp", "tp_groups", "widths", "context_buckets", "layer_kind", "layer_indices",
                 "representative_index", "target_callable", "candidate_bind", "mt", "layer_harness", "tol",
                 "random_draws", "control_set", "ut_mode", "input_source")


def make_task(tmp_path, *, meta_extra=None, drop=(), spec_extra=None):
    """A new-layout T05 task as `mkut.py scaffold` + the adopted example leave it: hooks/ = layer/examples/sglang/hooks,
    layer_hooks.py = the dsv4_hc_unfused_sglang shim, meta = the scaffold keys of OLD T05 (+ framework / regime as
    scaffold writes them), model_path = a dir holding OLD's config.json."""
    task = tmp_path / "T05"
    (task / "mk_ut").mkdir(parents=True)
    (task / "facts").mkdir()
    shutil.copytree(HOOKS, task / "hooks")
    for f in ("synth_ref.py", "CONSTANTS.json"):
        shutil.copyfile(os.path.join(LAYER, "judge", f), task / "mk_ut" / f)
    shutil.copyfile(SHIM, task / "layer_hooks.py")
    model = tmp_path / "model"
    model.mkdir()
    shutil.copyfile(os.path.join(FIX, "config.json"), model / "config.json")
    spec = _j(FIX, "freeze_spec.json")
    meta = {k: OLD_META[k] for k in SCAFFOLD_KEYS}
    meta.update(model_path=str(model), framework={"name": "sglang"},
                regime={"framework": "sglang", "env": dict(spec["env"]), "serve_flags": list(spec["serve_flags"])})
    meta.update(meta_extra or {})
    for k in drop:
        meta.pop(k, None)
    (task / "meta.json").write_text(json.dumps(meta))
    spec = dict(spec, model=str(model), **(spec_extra or {}))
    (task / "freeze_spec.json").write_text(json.dumps(spec))
    return task


def run_wc(task, *extra):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, "-B", os.path.join(LAYER, "tools", "write_cases.py"), "--task", str(task)]
                          + list(extra), capture_output=True, text=True, env=env)


# ------------------------------------------------------------------------------------------------------------------
# write_cases.py
# ------------------------------------------------------------------------------------------------------------------

def test_write_cases_equals_old_t05(tmp_path):
    task = make_task(tmp_path)
    r = run_wc(task)
    assert r.returncode == 0, r.stdout + r.stderr
    new, old = _j(task, "cases.json"), _j(FIX, "cases.json")
    assert {k: v for k, v in new.items() if k != "generator"} == {k: v for k, v in old.items() if k != "generator"}
    assert [c["sig"] for c in new["layer_cases"]][-7:][0] == "tv_r1q4_ctx1010"      # decode then verify, OLD order
    gn, go = new["generator"], old["generator"]
    assert sorted(gn) == sorted(go) == ["mt", "script", "sgl_dsv4", "sglang", "synth_ref", "version"]
    for k in ("script", "version", "synth_ref"):
        assert gn[k] == go[k], k
    for stamp in ("sglang", "sgl_dsv4", "mt"):
        assert {k: v for k, v in gn[stamp].items() if k != "files"} == \
               {k: v for k, v in go[stamp].items() if k != "files"}, stamp
        for f, h in gn[stamp]["files"].items():         # the task's own hooks/ bytes
            assert h == _sha(task / "hooks" / f), (stamp, f)
    assert sorted(gn["sglang"]["files"]) == sorted(go["sglang"]["files"])
    assert sorted(gn["sgl_dsv4"]["files"]) == sorted(go["sgl_dsv4"]["files"]) == sorted(DSV4_FILES)
    # mt: OLD stamped the vLLM MT files its flat task also vendored; the SGLang hooks/ package holds only the SGLang ones
    assert set(gn["mt"]["files"]) < set(go["mt"]["files"])
    assert set(go["mt"]["files"]) - set(gn["mt"]["files"]) == {"prefix_live_mt.py", "cases_vllm_mt.py",
                                                                "fw_vllm_verify.py"}


@pytest.mark.skipif(not os.path.isdir(OLD_T05), reason="OLD T05 frozen task not on this host")
def test_write_cases_sgl_dsv4_stamp_is_old_with_old_bytes(tmp_path):
    """With OLD T05's own four DSv4 files in hooks/ the stamp is OLD's, byte for byte (the same identity function)."""
    task = make_task(tmp_path)
    for f in DSV4_FILES:
        os.chmod(task / "hooks" / f, 0o644)
        shutil.copyfile(os.path.join(OLD_T05, f), task / "hooks" / f)
    r = run_wc(task, "--print")
    assert r.returncode == 0, r.stdout + r.stderr
    assert json.loads(r.stdout)["generator"]["sgl_dsv4"] == _j(FIX, "cases.json")["generator"]["sgl_dsv4"]


def test_write_cases_non_dsv4_sglang_task_has_no_dsv4_stamp(tmp_path):
    """The SGLang hooks/ package now holds the DSv4 files: only the meta declaration makes a DSv4 task."""
    task = make_task(tmp_path, meta_extra={"layer_harness": "cases_sglang_mt"})
    r = run_wc(task, "--print")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "sgl_dsv4" not in json.loads(r.stdout)["generator"]


@pytest.mark.parametrize("meta_extra,drop,spec_extra,match", [
    ({}, ("mt",), None, "frozen with the MT harness"),
    ({"sgl_c0": {"generation": "c0"}}, (), None, "sgl_c0 declared.*not ported"),
    ({"sgl_mhc": {"generation": "mhc1"}}, (), None, "sgl_mhc declared.*not ported"),
    ({"sgl_dsv4": dict(OLD_META["sgl_dsv4"], gfx="gfx950")}, (), None, "gfx95x"),
    ({"representative_index": 0}, (), None, "compress_ratio 0 not in"),
    ({"representative_index": 43}, (), None, "compress_ratio 0 not in"),
    ({"representative_index": 3, "context_buckets": [1024, 8192]}, (), None, "c128|128"),
])
def test_write_cases_dsv4_refusals(tmp_path, meta_extra, drop, spec_extra, match):
    task = make_task(tmp_path, meta_extra=meta_extra, drop=drop, spec_extra=spec_extra)
    r = run_wc(task)
    assert r.returncode == 2 and "REFUSED" in r.stdout, r.stdout + r.stderr
    import re
    assert re.search(match, r.stdout), r.stdout
    assert not (task / "cases.json").exists()


def test_write_cases_c128_recommended_grid_passes(tmp_path):
    """A c128 layer (DeepSeek-V4-Flash layer 3) on the recommended grid (contexts 1022,8190; verify 1010,8180 at Q 4 /
    the OLD T05 grid) is accepted: its first sequence run writes a 128-group end."""
    task = make_task(tmp_path, meta_extra={"representative_index": 3})
    r = run_wc(task, "--print")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "sgl_dsv4" in json.loads(r.stdout)["generator"]


def test_write_cases_dsv4_missing_files(tmp_path):
    task = make_task(tmp_path)
    os.remove(task / "hooks" / "prefix_live_sglang_dsv4.py")
    r = run_wc(task)
    assert r.returncode == 2 and "prefix_live_sglang_dsv4.py" in r.stdout


# ------------------------------------------------------------------------------------------------------------------
# deploy_meta.py
# ------------------------------------------------------------------------------------------------------------------

FW_SGLANG_STUB = '''
import json as _json
_OLD = _json.loads(%r)


def sglang_serve_command(model_dir, tp, port, serve_args, max_len, python="python3", eager_flags=None, **kw):
    return [python, "-m", "sglang.launch_server", "--model-path", model_dir, "--context-length", str(max_len)] + \\
        list(serve_args)


def sglang_engine_kwargs(argv, model, parser=None):
    return dict(_OLD["engine"]), []


def sglang_deployed_regime(serve_flags, env, model, tp, engine_kwargs=None, decode_eager=None):
    out = {k: v for k, v in _OLD.items() if k != "engine"}
    out.update(env=dict(env), serve_flags=list(serve_flags))
    return out
'''


@pytest.fixture()
def DM(monkeypatch):
    m = _load("_t_dsv4_deploy_meta", os.path.join(LAYER, "tools", "deploy_meta.py"))
    monkeypatch.setattr(m, "_dist_version", lambda d: {"sglang": "0.0.0+g5d9c956f8e"}.get(d))
    monkeypatch.setattr(m, "_git_head", lambda p: "")
    monkeypatch.setattr(m, "gfx_of", lambda: "gfx942")
    yield m
    m.SGL_DSV4_APPLY_PIN[0] = True


def dm_task(tmp_path, **kw):
    task = make_task(tmp_path, **kw)
    old_regime = dict(OLD_META["regime"])
    (task / "hooks" / "fw_sglang.py").write_text(FW_SGLANG_STUB % json.dumps(old_regime))
    return task


def test_deploy_meta_dsv4_keys_equal_old(tmp_path, DM):
    task = dm_task(tmp_path)
    # 1. before the probe: the DSv4 block without a pin, pool_parallel, a note naming the probe
    meta, summary = DM.build(str(task))
    blk = {k: v for k, v in OLD_META["sgl_dsv4"].items() if k != "env_pin"}
    assert meta["sgl_dsv4"] == blk
    assert meta["pool_parallel"] == OLD_META["pool_parallel"] == 2
    assert meta["regime"]["env"] == _j(FIX, "freeze_spec.json")["env"]          # the deploy env, unpinned
    assert any("prefix_live_sglang_r1.py resolve-env" in n for n in summary["notes"])
    assert summary["prefix_maxlen"] == OLD_META["regime"]["engine"]["context_length"] == 8468     # MT prefix_maxlen
    (task / "meta.json").write_text(json.dumps(meta))
    # 2. the probe's fact (OLD T05's) -> pinned: every DSv4 key OLD _base_meta wrote
    shutil.copyfile(os.path.join(FIX, "facts", "sgl_dsv4_env_pin.json"), task / "facts" / "sgl_dsv4_env_pin.json")
    meta, summary = DM.build(str(task))
    for k in ("sgl_dsv4", "pool_parallel", "regime", "sgl_fix", "layer_harness", "gfx", "capabilities", "mt"):
        assert meta[k] == OLD_META[k], k
    assert list(meta["regime"]["env"])[-1] == "SGLANG_OPT_FP8_WO_A_GEMM"       # appended by the pin, as OLD
    assert summary["sgl_dsv4"]["env_pin"] == OLD_META["sgl_dsv4"]["env_pin"]
    # 3. idempotent re-run on the pinned meta
    (task / "meta.json").write_text(json.dumps(meta))
    again, _ = DM.build(str(task))
    assert again["regime"] == OLD_META["regime"] and again["sgl_dsv4"] == OLD_META["sgl_dsv4"]
    # 4. --no-env-pin: back to the unpinned meta (the probe refuses a pinned one)
    (task / "meta.json").write_text(json.dumps(again))
    DM.SGL_DSV4_APPLY_PIN[0] = False
    unpinned, summary = DM.build(str(task))
    assert "env_pin" not in unpinned["sgl_dsv4"] and "SGLANG_OPT_FP8_WO_A_GEMM" not in unpinned["regime"]["env"]
    assert any("--no-env-pin" in n for n in summary["notes"])


def test_deploy_meta_dsv4_refusals(tmp_path, DM):
    task = dm_task(tmp_path)
    shutil.copyfile(os.path.join(FIX, "facts", "sgl_dsv4_env_pin.json"), task / "facts" / "sgl_dsv4_env_pin.json")
    meta = _j(task, "meta.json")
    meta["regime"]["env"]["SGLANG_OPT_FP8_WO_A_GEMM"] = "1"     # the deploy env contradicts SGLang's resolution
    (task / "meta.json").write_text(json.dumps(meta))
    spec = _j(task, "freeze_spec.json")
    spec["env"]["SGLANG_OPT_FP8_WO_A_GEMM"] = "1"
    (task / "freeze_spec.json").write_text(json.dumps(spec))
    with pytest.raises(SystemExit, match="env pin"):
        DM.build(str(task))
    # "0" means False to SGLang's EnvBool: accepted, respelled as the resolution left it
    meta["regime"]["env"]["SGLANG_OPT_FP8_WO_A_GEMM"] = spec["env"]["SGLANG_OPT_FP8_WO_A_GEMM"] = "0"
    (task / "meta.json").write_text(json.dumps(meta))
    (task / "freeze_spec.json").write_text(json.dumps(spec))
    got, _ = DM.build(str(task))
    assert got["regime"]["env"]["SGLANG_OPT_FP8_WO_A_GEMM"] == "False"
    with pytest.raises(SystemExit, match="gfx95x"):
        DM.build(str(task), gfx="gfx950")


def test_deploy_meta_leaves_other_tasks_alone(tmp_path, DM):
    task = dm_task(tmp_path, meta_extra={"layer_harness": "cases_sglang_mt"})
    meta, _ = DM.build(str(task))
    assert "sgl_dsv4" not in meta and "pool_parallel" not in meta


# ------------------------------------------------------------------------------------------------------------------
# plan_controls.py
# ------------------------------------------------------------------------------------------------------------------

def _ref():
    """The live-reference summary the generic rules read (ref_summary.py): call names + framework record."""
    layer, fwk = _j(FIX, "facts", "layer.json"), _j(FIX, "facts", "framework.json")
    return {"call_names": layer["call_names"], "framework": {k: v for k, v in fwk.items() if k != "schema"},
            "steps": []}


def test_plan_controls_equals_old_t05(tmp_path):
    P = _load("_t_dsv4_plan_controls", os.path.join(LAYER, "tools", "plan_controls.py"))
    task = tmp_path / "task"
    (task / "controls" / "wrong_v_scale").mkdir(parents=True)
    # an earlier generation of the control the DSv4 audit drops (generated, so it is removed)
    (task / "controls" / "wrong_v_scale" / "mk_adapter.py").write_text(f'"""x ({P.MARK})"""\n')
    (task / "controls" / "controls.json").write_text(json.dumps({"wrong_v_scale": {"checks": ["eager"], "bug": "x"}}))
    meta = {k: v for k, v in OLD_META.items() if k != "controls_not_generated"}
    (task / "meta.json").write_text(json.dumps(meta))
    loaded = _j(FIX, "layer_weights_rank0.json")
    written, kept, notes = P.generate(str(task), framework="sglang", target=meta["candidate_bind"]["target"],
                                      tp=meta["tp"], graph=True, kv_cache_dtype=meta["regime"]["kv_cache_dtype"],
                                      loaded=loaded, ref=_ref(), meta=meta)
    old = _j(FIX, "controls", "controls.json")
    # MKDRAFT3-tv: T05 is an SGLang target_verify task: OLD's controls (byte-identical below) + the two tv_block ones
    TVB = ["tv_block_pos0", "tv_block_skip_last_slot"]
    assert sorted(written) == sorted(list(old) + TVB) and kept == []
    specs = _j(task, "controls", "controls.json")
    assert sorted(specs) == sorted(list(old) + TVB)                     # wrong_v_scale's stale entry removed
    assert not (task / "controls" / "wrong_v_scale").exists()
    for n in TVB:
        assert specs[n] == {"checks": P.framework_controls("sglang")["module"].TV_BLOCK_CHECKS[n],
                            "bug": P.framework_controls("sglang")["module"].TV_BLOCK_BUGS[n], "category": "tv_block"}
    for n in old:
        assert {k: v for k, v in specs[n].items() if k != "category"} == old[n], n
        with open(os.path.join(FIX, "controls", f"{n}.mk_adapter.py.txt")) as fh:
            assert (task / "controls" / n / "mk_adapter.py").read_text() == fh.read(), n
    cats = {n: s["category"] for n, s in specs.items()}
    assert cats == {"skip_all_reduce": "tp_allreduce", "scale_input_layernorm": "norm",
                    "scale_post_attention_layernorm": "norm", "wrong_experts": "router",
                    "drop_attention_sink": "attn_sink", "wrong_index_topk": "index_topk",
                    "tv_block_pos0": "tv_block", "tv_block_skip_last_slot": "tv_block"}
    fam = _j(LAYER, "families", "dsv4_hc_unfused_sglang.json")
    # MKDRAFT3-tv: every required category of the family, tv_block included, is covered by the generator
    assert {c["category"] for c in fam["negative_controls"]["required_categories"]} <= set(cats.values())
    assert meta["controls_not_generated"] == OLD_META["controls_not_generated"]
    assert _j(task, "meta.json")["controls_not_generated"] == OLD_META["controls_not_generated"]
    assert any("wrong_v_scale" in n and "removed" in n for n in notes)
    assert {d["id"] for d in fam["negative_controls"]["not_generated_allowed"]} >= set(meta["controls_not_generated"])


def test_plan_controls_cli_t05(tmp_path):
    task = tmp_path / "task"
    (task / "layer_weights").mkdir(parents=True)
    shutil.copyfile(os.path.join(FIX, "layer_weights_rank0.json"), task / "layer_weights" / "rank0.json")
    (task / "meta.json").write_text(json.dumps({k: v for k, v in OLD_META.items() if k != "controls_not_generated"}))
    (task / "ref.json").write_text(json.dumps(_ref()))
    (task / "config.json").write_text(open(os.path.join(FIX, "config.json")).read())
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-B", os.path.join(LAYER, "tools", "plan_controls.py"), "--task", str(task),
                        "--ref", str(task / "ref.json"), "--model-config", str(task / "config.json")],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert sorted(_j(task, "controls", "controls.json")) == sorted(list(_j(FIX, "controls", "controls.json"))
                                                                   + ["tv_block_pos0", "tv_block_skip_last_slot"])
    assert _j(task, "meta.json")["controls_not_generated"] == OLD_META["controls_not_generated"]
    assert "per-boundary controls NOT planned" not in r.stdout       # QW-I14 is skipped for DSv4, not missed


def test_plan_controls_c128_and_non_dsv4(tmp_path):
    """A c128 layer gets no wrong_index_topk (OLD dsv4_controls: c4 only); a non-DSv4 SGLang meta: no DSv4 control, no
    controls_not_generated key (the plan OLD made for every other task)."""
    P = _load("_t_dsv4_plan_controls2", os.path.join(LAYER, "tools", "plan_controls.py"))
    loaded = _j(FIX, "layer_weights_rank0.json")
    meta = dict(OLD_META, representative_index=3)
    assert P.dsv4_controls(meta, loaded) == {}
    assert "wrong_index_topk" in P.dsv4_controls(OLD_META, loaded)
    other = {k: v for k, v in OLD_META.items() if k not in ("sgl_dsv4", "controls_not_generated")}
    other["layer_harness"] = "cases_sglang_mt"
    task = tmp_path / "o"
    task.mkdir()
    (task / "meta.json").write_text(json.dumps(other))
    written, _, _ = P.generate(str(task), framework="sglang", target=other["candidate_bind"]["target"], tp=2,
                               graph=True, kv_cache_dtype="fp8_e4m3", loaded=loaded, ref=_ref(), meta=other)
    assert "wrong_index_topk" not in written and "controls_not_generated" not in other
    assert "wrong_v_scale" in written       # not audited away outside DSv4


# ------------------------------------------------------------------------------------------------------------------
# facts_writer.capture_finalize (the capture's verify.json + DSv4 env pin check)
# ------------------------------------------------------------------------------------------------------------------

def test_capture_finalize_t05(tmp_path):
    fwm = _load("_t_dsv4_facts_writer", os.path.join(HOOKS, "facts_writer.py"))
    task = tmp_path / "t"
    (task / "facts").mkdir(parents=True)
    for f in ("verify", "sgl_dsv4", "sgl_dsv4_env_pin"):
        shutil.copyfile(os.path.join(FIX, "facts", f + ".json"), task / "facts" / (f + ".json"))
    written, probs = fwm.capture_finalize(str(task), OLD_META)
    assert written == ["verify"] and probs == []
    assert _j(task, "facts", "verify.json") == _j(FIX, "facts", "verify.json")      # OLD's body is a fixpoint
    # the raw worker record (no grid / declaration keys) is completed to OLD's body
    raw = {k: v for k, v in _j(FIX, "facts", "verify.json").items() if k not in ("num_reqs", "widths")}
    raw["source"] = {k: v for k, v in raw["source"].items() if k != "meta_mt_verify"}
    (task / "facts" / "verify.json").write_text(json.dumps(raw))
    assert fwm.capture_finalize(str(task), OLD_META)[1] == []
    assert _j(task, "facts", "verify.json") == _j(FIX, "facts", "verify.json")
    # the env pin check: a probe fact that is not the meta's pin / no pin at all
    pin = _j(task, "facts", "sgl_dsv4_env_pin.json")
    pin["env"]["SGLANG_OPT_FP8_WO_A_GEMM"] = "True"
    (task / "facts" / "sgl_dsv4_env_pin.json").write_text(json.dumps(pin))
    assert fwm.capture_finalize(str(task), OLD_META)[1]
    nopin = json.loads(json.dumps(OLD_META))
    nopin["sgl_dsv4"].pop("env_pin")
    assert any("env_pin missing" in p for p in fwm.capture_finalize(str(task), nopin)[1])
    # no worker record of a verify task
    os.remove(task / "facts" / "verify.json")
    assert any("recorded no verify batch" in p for p in fwm.capture_finalize(str(task), nopin)[1])
    # every other task: nothing
    decode_only = {"framework": {"name": "sglang"}, "mt": {"schema": "mk.mt/1", "phases": ["decode"]},
                   "layer_harness": "cases_sglang_mt"}
    assert fwm.capture_finalize(str(task), decode_only) == ([], [])


# ------------------------------------------------------------------------------------------------------------------
# the names the tools keep without loading the registry == hooks/sgl_dsv4.py; the ported tool bodies == OLD's
# ------------------------------------------------------------------------------------------------------------------

def test_dsv4_names_pinned():
    D = _load("_t_dsv4_registry", os.path.join(HOOKS, "sgl_dsv4.py"))
    WC = _load("_t_dsv4_wc", os.path.join(LAYER, "tools", "write_cases.py"))
    PC = _load("_t_dsv4_pc", os.path.join(LAYER, "tools", "plan_controls.py"))
    DMm = _load("_t_dsv4_dm", os.path.join(LAYER, "tools", "deploy_meta.py"))
    FW = _load("_t_dsv4_fw", os.path.join(HOOKS, "facts_writer.py"))
    assert WC.SGL_DSV4_FILES == D.FILES == DSV4_FILES
    for m in (WC, PC, DMm, FW):
        assert (m.SGL_DSV4_HARNESS, m.SGL_DSV4_META_KEY) == (D.HARNESS, D.META_KEY), m.__name__
    assert "sgl_dsv4" not in WC.NOT_PORTED


def _tagged(path):
    import re
    tag = re.compile(r"#\s*from:\s*(?P<path>[\w./-]+):(?P<fn>[\w.]+):(?P<line>\d+)\s*@044c6464(?P<rest>.*)$")
    with open(path) as fh:
        src = fh.read()
    lines = src.splitlines()
    out = []
    for node in ast.parse(src).body:
        name = getattr(node, "name", None) or (node.targets[0].id if isinstance(node, ast.Assign)
                                                and isinstance(node.targets[0], ast.Name) else None)
        if not name or "dsv4" not in name.lower():
            continue
        i = node.lineno - 2
        while i >= 0 and lines[i].lstrip().startswith("#"):
            m = tag.search(lines[i])
            if m:
                out.append((name, node, m))
                break
            i -= 1
    return out


@pytest.mark.parametrize("tool", ["write_cases.py", "plan_controls.py", "deploy_meta.py"])
def test_dsv4_from_tags_equal_old(tool, old_tree):
    """Every DSv4 def / constant of the tool tagged ``# from:`` without ``cut:`` is AST-identical to the OLD one at the
    tagged line (the test_from_tags rule, for the tools' DSv4 port)."""
    seen = 0
    for name, node, m in _tagged(os.path.join(LAYER, "tools", tool)):
        if "cut:" in m.group("rest"):
            continue
        with open(os.path.join(old_tree, m.group("path"))) as fh:
            old = ast.parse(fh.read())
        hit = [n for n in old.body if getattr(n, "lineno", None) == int(m.group("line"))]
        assert hit, f"{tool}:{name}: no OLD top-level node at {m.group('path')}:{m.group('line')}"
        assert ast.unparse(hit[0]) == ast.unparse(node), f"{tool}:{name} differs from OLD {m.group('fn')}"
        seen += 1
    assert seen or tool == "deploy_meta.py"


def test_dsv4_shim_composes_dsv4_mixins_on_cpu(tmp_path):
    """The adopted DSv4 shim imports on CPU and its harness class carries the DSv4 mixins over the MT harness
    (cases_sglang_dsv4_mt.classes_for); moved out of test_examples.py for a conflict-free merge."""
    task = tmp_path / "task"
    shutil.copytree(HOOKS, task / "hooks")
    shutil.copy(SHIM, task / "layer_hooks.py")
    (task / "mk_ut").mkdir()
    meta = {"tp": 2, "layer_harness": "cases_sglang_dsv4_mt",
            "sgl_fix": {"schema": "mk.sgl_fix/1", "generation": "r1", "version": "3"},
            "sgl_dsv4": {"schema": "mk.sgl_dsv4/1", "model_type": "deepseek_v4", "compress_ratio_of_layer": {"2": 4},
                         "kv_format": "sglang_dsv4_unified_bf16", "gfx": "gfx942"},
            "mt": {"schema": "mk.mt/1", "phases": ["decode"], "ctx_mix": [[1020, 2048]]}}
    (task / "meta.json").write_text(json.dumps(meta))
    before = set(sys.modules)
    try:
        spec = importlib.util.spec_from_file_location("_mk_test_dsv4_lh", str(task / "layer_hooks.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        assert any("Dsv4" in c.__name__ for c in type(m._C).__mro__), type(m._C).__mro__
    finally:
        for k in set(sys.modules) - before:
            sys.modules.pop(k, None)
