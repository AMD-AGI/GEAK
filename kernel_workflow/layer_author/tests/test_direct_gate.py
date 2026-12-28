"""direct_gate (DG-1..DG-12) on CPU fakes; GPU legs mocked (judge_specs.md §6, test_plan.md §3)."""
import ast
import glob
import json
import os
import shutil

import pytest

import direct_fakes as F

FX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "direct")
PATCH = {"tol": 0.0123, "numerics.layer_tol": 0.0123, "numerics.layer_tol_derivation": {"derived": 0.2}}


@pytest.fixture
def mods():
    with F.judge_modules() as m:
        yield m


@pytest.fixture
def env(mods, tmp_path, monkeypatch):
    dg, pb = mods
    rt = F.make_runtime(str(tmp_path))
    monkeypatch.setattr(dg.SS, "RUNTIME_DIR", rt)
    task = F.make_task(str(tmp_path))
    contract = F.make_contract(str(tmp_path))
    ws = F.make_ws(dg, task, str(tmp_path), rt, PATCH)
    return dg, pb, task, ws, contract, rt


def _meta(p):
    with open(os.path.join(p, "meta.json")) as fh:
        return json.load(fh)


def _put_meta(p, m):
    with open(os.path.join(p, "meta.json"), "w") as fh:
        json.dump(m, fh)


# -- DG-1 ---------------------------------------------------------------------------------------------

def test_apply_meta_patch_dotted_paths(mods):
    dg, _ = mods
    got = dg.apply_meta_patch({"tol": 0.02, "numerics": {"baseline_noise": 1}}, PATCH)
    assert got == {"tol": 0.0123, "numerics": {"baseline_noise": 1, "layer_tol": 0.0123,
                                               "layer_tol_derivation": {"derived": 0.2}}}


def test_oracle_meta_patch_only(env):
    dg, _, task, ws, _, _ = env
    assert dg.oracle_problems(task, ws, PATCH) == ([], [])
    probs, _ = dg.oracle_problems(task, ws, {})                     # missing patch
    assert any("meta.json differs" in p for p in probs)
    m = _meta(ws)
    m["tol"] = 0.5                                                   # any other meta diff
    _put_meta(ws, m)
    probs, _ = dg.oracle_problems(task, ws, PATCH)
    assert any("meta.json differs" in p for p in probs)


def test_oracle_new_py_outside_kernel_src(env):
    dg, _, task, ws, _, _ = env
    F.write(os.path.join(ws, "evil.py"), "x = 1\n")
    F.write(os.path.join(ws, "notes.txt"), "x\n")
    probs, warns = dg.oracle_problems(task, ws, PATCH)
    assert any("evil.py is new outside kernel_src" in p for p in probs)
    assert any("notes.txt is new" in w for w in warns)


def test_oracle_pinned_file_changed(env):
    dg, _, task, ws, _, _ = env
    os.chmod(os.path.join(ws, "layer_hooks.py"), 0o644)
    F.write(os.path.join(ws, "layer_hooks.py"), "def call(a):\n    return 0\n")
    probs, _ = dg.oracle_problems(task, ws, PATCH)
    assert "oracle: layer_hooks.py differs from the layer task dir" in probs


def test_oracle_integrity_through_workspace_mk_ut(env):
    dg, _, task, ws, _, _ = env
    for p in (task, ws):
        m = _meta(p)
        m["integrity"] = {"cases.json": "0" * 64}
        _put_meta(p, m)
    probs, _ = dg.oracle_problems(task, ws, PATCH)
    assert any(p.startswith("oracle: integrity cases.json") for p in probs)


def test_candidate_ws_carries_patch(env, tmp_path):
    dg, _, task, ws, _, _ = env
    assert _meta(ws) == dg.apply_meta_patch(_meta(task), PATCH)
    assert os.path.islink(os.path.join(ws, "layer_weights"))


# -- DG-2 / S-16 ----------------------------------------------------------------------------------------

def test_blocked_without_probe_sequences(mods, tmp_path, monkeypatch):
    dg, _ = mods
    rt = F.make_runtime(str(tmp_path))
    monkeypatch.setattr(dg.SS, "RUNTIME_DIR", rt)
    task = F.make_task(str(tmp_path), entries=["setup", "call"])
    contract = F.make_contract(str(tmp_path))
    ws = F.make_ws(dg, task, str(tmp_path), rt, PATCH)
    r = dg.check(task, ws, phase="direct", contract=contract, meta_patch=PATCH, work=str(tmp_path / "w"))
    assert r["ok"] is False and r["blocked"] is True and r["category"] == "blocked"
    assert r["problems"][0].startswith("blocked: no probe sequences for decode")


def test_blocked_hook_stub_and_kinds(mods, tmp_path, monkeypatch):
    dg, pb = mods
    task = F.make_task(str(tmp_path), hooks=F.HOOKS_STUB)
    assert dg.probe_block_problems(task, _meta(task))[0].endswith("only raises NotImplementedError (not ported)")
    p = os.path.join(str(tmp_path), "h.py")
    F.write(p, F.HOOKS_OK)
    assert pb.hook_phase_refusals(p, ["decode"]) == []
    assert pb.hook_phase_refusals(p, ["decode", "target_verify"])[0][0] == "target_verify"


def test_phase_unsupported_and_verify_facts(mods, tmp_path):
    dg, _ = mods
    t = F.make_task(str(tmp_path), phases=("decode", "prefill"))
    assert dg.phase_supported(t, {}, "x")[0].startswith("phase_supported: x: phase(s) ['prefill']")
    t2 = F.make_task(str(tmp_path / "b"), phases=("decode", "target_verify"))
    assert "facts/verify.json" in dg.phase_supported(t2, {}, "x")[0]


# -- DG-3 / DG-4 ----------------------------------------------------------------------------------------

def test_shape_one_stage_fn_each(env):
    dg, _, task, ws, contract, _ = env
    meta, kind, bind = dg._layer(ws)
    assert dg.shape_problems(ws, meta, kind, bind, list(F.SID), "direct") == []
    F.write(os.path.join(ws, "kernel_src", "stage_dup.py"), "def stage_qkv(x):\n    return x\n")
    probs = dg.shape_problems(ws, meta, kind, bind, list(F.SID) + ["lost"], "direct")
    assert any("stage_qkv is defined 2 times" in p for p in probs)
    assert any("no stage_lost function" in p for p in probs)
    F.write(os.path.join(ws, "kernel_src", "stage_unused.py"), "def stage_unused(x):\n    return x\n")
    probs = dg.shape_problems(ws, meta, kind, bind, ["unused"], "direct")
    assert any("stage_unused (in kernel_src/stage_unused.py) is never called" in p for p in probs)


def test_shape_runtime_identical(env):
    dg, _, task, ws, _, _ = env
    meta, kind, bind = dg._layer(ws)
    os.remove(os.path.join(ws, "kernel_src", "mk_runtime", "step.py"))      # RUNTIME_OPTIONAL: absent is fine
    assert dg.shape_problems(ws, meta, kind, bind, list(F.SID), "direct") == []
    F.write(os.path.join(ws, "kernel_src", "mk_runtime", "guard.py"), "# edited\n")
    assert "shape: kernel_src/mk_runtime/guard.py is not the shared runtime's" in \
        dg.shape_problems(ws, meta, kind, bind, list(F.SID), "direct")


def test_shape_runtime_step_draft_optional(env):
    """MKDRAFT2: the drafter's mk_runtime/step_draft.py is RUNTIME_OPTIONAL: a kernel_src vendored before it existed
    (every existing task) stays valid; a present but different copy is refused as for any runtime file."""
    dg, _, task, ws, _, _ = env
    meta, kind, bind = dg._layer(ws)
    F.write(os.path.join(dg.SS.RUNTIME_DIR, "step_draft.py"), "# shared runtime step_draft.py\n")
    assert "step_draft.py" in dg.RUNTIME_OPTIONAL
    assert dg.shape_problems(ws, meta, kind, bind, list(F.SID), "direct") == []
    F.write(os.path.join(ws, "kernel_src", "mk_runtime", "step_draft.py"), "# edited\n")
    assert "shape: kernel_src/mk_runtime/step_draft.py is not the shared runtime's" in \
        dg.shape_problems(ws, meta, kind, bind, list(F.SID), "direct")


def test_shape_needs_flydsl_and_kernel(env):
    dg, _, task, ws, _, _ = env
    meta, kind, bind = dg._layer(ws)
    F.write(os.path.join(ws, "kernel_src", "mk_moe.py"), "def f():\n    pass\n")
    probs = dg.shape_problems(ws, meta, kind, bind, [], "direct")
    assert "shape: kernel_src/mk_moe.py has no @flyc.kernel function" in probs
    assert "shape: no kernel_src source imports flydsl" in probs


@pytest.mark.parametrize("src,needle", [
    ("import mk_ut.rank_exec\n", "import mk_ut.rank_exec"),
    ("from layer_hooks import call\n", "from layer_hooks import call"),
    ("import hooks.cases_vllm\n", "import hooks.cases_vllm"),
    ("import importlib\n", "import importlib"),
    ("x = __import__('os')\n", "__import__()"),
])
def test_static_forbids_harness_and_importlib(env, src, needle):
    dg, _, task, ws, _, _ = env
    F.write(os.path.join(ws, "kernel_src", "stage_qkv.py"), "def stage_qkv(x):\n    return x\n" + src)
    meta, kind, bind = dg._layer(ws)
    assert any(needle in p for p in dg.static_problems(ws, bind)), dg.static_problems(ws, bind)


def test_static_adapter_may_not_run_framework_code(env):
    dg, _, task, ws, _, _ = env
    F.write(os.path.join(ws, "kernel_src", "mk_adapter.py"),
            "import vllm\nclass MkLayer:\n    def forward(self, x):\n        return self.mlp(x)\n")
    meta, kind, bind = dg._layer(ws)
    probs = dg.static_problems(ws, bind)
    assert any("self.mlp(): runs the framework layer's own code" in p for p in probs)
    assert not any("import vllm" in p for p in probs)


# -- DG-6 resources -------------------------------------------------------------------------------------

def test_isa_limits(mods):
    dg, _ = mods
    assert dg.isa_problems({}, {"mk_moe"})[0][0].startswith("resources: the L1 run left no ISA")
    good = {"mk_moe_0": {"vgpr": 512, "lds_bytes": 65536, "scratch_bytes": 0}}
    assert dg.isa_problems(good, {"mk_moe"})[0] == []
    bad = {"mk_moe_0": {"vgpr": 513, "lds_bytes": 65537, "scratch_bytes": 4}}
    probs = dg.isa_problems(bad, {"mk_moe"})[0]
    assert len(probs) == 3 and any("513 VGPRs" in p for p in probs) and any("spills 4 bytes" in p for p in probs)
    assert "is named after a @flyc.kernel" in dg.isa_problems({"other": {}}, {"mk_moe"})[0][0]


def test_isa_parse_dump(mods, tmp_path):
    dg, _ = mods
    F.write(str(tmp_path / "d" / "k.final_isa.s"),
            ".amdhsa_kernel mk_moe_0\n .amdhsa_next_free_vgpr 128\n .amdhsa_group_segment_fixed_size 1024\n"
            " .amdhsa_private_segment_fixed_size 0\n.end_amdhsa_kernel\n")
    got = dg._here("isa_resources").read_dump(str(tmp_path / "d"))
    assert got["mk_moe_0"]["vgpr"] == 128 and got["mk_moe_0"]["lds_bytes"] == 1024


# -- DG-7 hollow ----------------------------------------------------------------------------------------

def test_hollow_empties_kernel_functions(env, tmp_path):
    dg, _, task, ws, _, _ = env
    d = dg.copy_ws(ws, str(tmp_path / "h"))
    assert dg.hollow(d, "moe") == ["mk_moe_kernel"]
    tree = ast.parse(open(os.path.join(d, "kernel_src", "mk_moe.py")).read())
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef)][0]
    assert isinstance(fn.body[-1], ast.Pass) and len(fn.body) == 1


def _legs(dg, monkeypatch, results, calls):
    """Mock the GPU legs: SS._run returns results[name]; census and probe recorded."""
    def run(d, lock, e, args, log):
        name = os.path.basename(d)
        calls.append(name)
        r = dict({"exit": 0, "correctness": "PASS", "speedup": 1.2, "incomplete": None, "log": log,
                  "no_verdict": False}, **results.get(name, {}))
        with open(log, "w") as fh:
            fh.write(r.pop("_text", ""))
        dump = e.get("FLYDSL_DUMP_DIR")
        if dump and r.pop("_isa", True):
            F.write(os.path.join(dump, "k.final_isa.s"), ".amdhsa_kernel mk_moe_kernel_0\n .amdhsa_next_free_vgpr 256\n"
                    " .amdhsa_group_segment_fixed_size 4096\n .amdhsa_private_segment_fixed_size 0\n.end_amdhsa_kernel\n")
        return r

    def census(fresh, done, work, ws, names, rows, problems, warnings, extra):
        calls.append("census")
        rows["census"] = {"exit": 0}
        extra.update(launches_per_layer=1, native_launches_per_layer=25)
        problems += results.get("census_problems", [])

    def probe(task, ws, out, contract, phases, gpu_ids):
        calls.append("probe")
        return dict({"ok": True, "problems": [], "findings": []}, **results.get("probe", {}))
    monkeypatch.setattr(dg.SS, "_run", run)
    monkeypatch.setattr(dg, "_census_leg", census)
    monkeypatch.setattr(dg, "run_probe", probe)
    monkeypatch.setattr(dg, "guard_engagement", lambda work: None)


def test_full_direct_gate_order_and_ok(env, monkeypatch, tmp_path):
    dg, _, task, ws, contract, _ = env
    calls = []
    _legs(dg, monkeypatch, {"hollow": {"correctness": "FAIL"}}, calls)
    r = dg.check(task, ws, phase="direct", contract=contract, meta_patch=PATCH, work=str(tmp_path / "w"))
    assert r["ok"], r["problems"]
    assert [c for c in calls if c in ("l1", "hollow", "census", "probe")] == ["l1", "hollow", "census", "probe"]
    assert r["speedup"] == 1.2 and r["launches_per_layer"] == 1 and len(r["kernel_src_sha"]) == 64
    assert r["checks"]["oracle"] and r["checks"]["shape"] and r["checks"]["static"]


def test_hollow_must_fail(env, monkeypatch, tmp_path):
    dg, _, task, ws, contract, _ = env
    calls = []
    _legs(dg, monkeypatch, {}, calls)                     # hollow PASS
    r = dg.check(task, ws, phase="direct", contract=contract, meta_patch=PATCH, work=str(tmp_path / "w"))
    assert any(p.startswith("hollow: still PASS") for p in r["problems"]) and r["category"] == "hollow"


def test_hollow_per_phase(mods):
    dg, _ = mods
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as fh:
        fh.write('CORRECTNESS_REPORT: [{"case": "w1_ctx1024", "correct": false}, '
                 '{"case": "tv_r1q4_ctx1024", "correct": true}]\n')
    r = {"correctness": "FAIL", "log": fh.name}
    probs = dg.SG.hollow_phase_problems(r, ["decode", "target_verify"], "x")
    os.remove(fh.name)
    assert len(probs) == 1 and "every target_verify case still PASS" in probs[0]


def test_order_l1_fail_runs_probe_then_stops(env, monkeypatch, tmp_path):
    dg, _, task, ws, contract, _ = env
    calls = []
    _legs(dg, monkeypatch, {"l1": {"correctness": "FAIL"},
                            "probe": {"ok": False, "category": "stage_numerics", "problems": ["stage_numerics: x"],
                                      "first_failure": {"stage": "attn"}}}, calls)
    r = dg.check(task, ws, phase="direct", contract=contract, meta_patch=PATCH, work=str(tmp_path / "w"))
    assert calls[-1] == "probe" and "hollow" not in calls and "census" not in calls
    assert r["category"] == "stage_numerics" and not r["ok"]
    assert not any(p.startswith("resources:") for p in r["problems"])


def test_optimize_phase_has_no_probe_by_default(mods, tmp_path, monkeypatch):
    dg, _ = mods
    rt = F.make_runtime(str(tmp_path))
    monkeypatch.setattr(dg.SS, "RUNTIME_DIR", rt)
    for full, want in ((False, False), (True, True)):
        root = tmp_path / f"r{int(full)}"
        root.mkdir()
        task = F.make_task(str(root), judge_options={"optimize_full_gate": True} if full else {})
        contract = F.make_contract(str(root))
        ws = F.make_ws(dg, task, str(root), rt, PATCH)
        calls = []
        _legs(dg, monkeypatch, {"hollow": {"correctness": "FAIL"}}, calls)
        r = dg.check(task, ws, phase="optimize", contract=contract, meta_patch=PATCH, work=str(root / "w"))
        assert r["ok"], r["problems"]
        assert ("probe" in calls) is want
        assert ("resources" in r["checks"]) is want


def test_no_verdict_leg_raises(env, monkeypatch, tmp_path):
    dg, _, task, ws, contract, _ = env
    calls = []
    _legs(dg, monkeypatch, {"l1": {"correctness": None, "no_verdict": True, "incomplete": "no verdict: lock"}}, calls)
    with pytest.raises(dg.NoVerdict):
        dg.check(task, ws, phase="direct", contract=contract, meta_patch=PATCH, work=str(tmp_path / "w"))


def test_only_static_runs_no_gpu_leg(env, monkeypatch, tmp_path):
    dg, _, task, ws, contract, _ = env
    calls = []
    _legs(dg, monkeypatch, {}, calls)
    r = dg.check(task, ws, phase="direct", contract=contract, meta_patch=PATCH, work=str(tmp_path / "w"),
                 only="static")
    assert r["ok"] and calls == []


# -- DG-8 census ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("path", sorted(glob.glob(os.path.join(FX, "census_*.json"))))
def test_census_one_kernel_per_replay(mods, path):
    dg, _ = mods
    with open(path) as fh:
        fx = json.load(fh)
    probs, warns, n, native = dg.judge_census(fx["census"], ["mk_full_moe"])
    assert probs == [] and fx["old_gate"]["ok"]
    assert (n, native) == (fx["old_gate"]["launches_per_layer"], fx["old_gate"]["native_launches_per_layer"])


def test_census_native_kernel_name_refused(mods):
    dg, _ = mods
    with open(sorted(glob.glob(os.path.join(FX, "census_*.json")))[0]) as fh:
        c = json.load(fh)["census"]
    native_name = c["legs"]["native"][0]["cases"][0]["kernels"][0]
    case = c["legs"]["candidate"][0]["cases"][0]
    case["kernels"] = [native_name] * case["replays"]
    probs = dg.judge_census(c, ["mk_full_moe"])[0]
    assert any("launches the native leg's kernels" in p for p in probs)
    case["kernels"] = case["kernels"] * 2
    assert any("2 kernels per replay, expected exactly 1" in p for p in dg.judge_census(c)[0])


def test_census_harness_subtraction(mods):
    dg, _ = mods
    h = {"sig": "w1", "captured": True, "replays": 5, "phase": "harness", "kernels": ["fill"] * 5}
    c = {"replays": 5, "legs": {
        "native": [{"rank": 0, "cases": [{"sig": "w1", "captured": True, "replays": 5,
                                          "kernels": ["fill", "a", "b"] * 5}]}],
        "candidate": [{"rank": 0, "cases": [{"sig": "w1", "captured": True, "replays": 5,
                                             "kernels": ["fill", "mk_moe_0"] * 5}]}]},
        "harness": {"schema": 1, "subtract": "native", "legs": {
            "native": [{"rank": 0, "cases": [h], "harness": {"ok": True}}],
            "candidate": [{"rank": 0, "cases": [dict(h)], "harness": {"ok": True}}]}}}
    probs, _, n, native = dg.judge_census(c, ["mk_moe"])
    assert probs == [] and n == 1 and native == 2


# -- DG-11 / DG-12 -----------------------------------------------------------------------------------------

def test_speed_line_both_forms(mods):
    dg, _ = mods
    for line, want in (("GEAK_GEOMEAN_SPEEDUP 1.25", 1.25), ("GEAK_GEOMEAN_SPEEDUP: 0.8", 0.8),
                       ("GEAK_GEOMEAN_SPEEDUP=2e-1", 0.2)):
        r = dg.parse_unittest(f"CORRECTNESS: PASS\n{line}\nGEAK_WEIGHTED_SPEEDUP 1.1\n", 0)
        assert r["speedup"] == want and r["correctness"] == "PASS" and r["weighted_speedup"] == 1.1


def test_slow_speedup_is_warning_only(env, monkeypatch, tmp_path):
    dg, _, task, ws, contract, _ = env
    calls = []
    _legs(dg, monkeypatch, {"l1": {"speedup": 0.01}, "hollow": {"correctness": "FAIL"}}, calls)
    r = dg.check(task, ws, phase="direct", contract=contract, meta_patch=PATCH, work=str(tmp_path / "w"))
    assert r["ok"] and any("far slower than native" in w for w in r["warnings"])


def _old_direct_verdict(old_tree):
    """OLD fuse_gate.direct_verdict, executed from its source with OLD's stage_probe FIRST_STEP table."""
    src = open(os.path.join(old_tree, "kernel_workflow/layer/scripts/fuse_gate.py")).read()
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "direct_verdict")
    first = next(n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") ==
                 "DIRECT_FIRST_STEP")
    sp = ast.parse(open(os.path.join(old_tree, "kernel_workflow/layer/scripts/stage_probe.py")).read())
    fs = next(n for n in sp.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "FIRST_STEP")
    ns = {}
    exec(compile(ast.Module(body=[fs], type_ignores=[]), "sp", "exec"), ns)
    import types as _t
    pb = _t.SimpleNamespace(FIRST_STEP=ns["FIRST_STEP"])
    g = {"_here": lambda name: pb}
    exec(compile(ast.Module(body=[first, fn], type_ignores=[]), "fg", "exec"), g)
    return g["direct_verdict"]


def test_direct_verdict_categories_match_old(mods, old_tree):
    dg, _ = mods
    old = _old_direct_verdict(old_tree)
    vectors = [
        ({}, ["oracle: x differs"]), ({}, ["shape: missing"]), ({}, ["static: bad"]),
        ({"probe": {"category": "handoff_race", "first_failure": {"stage": "attn", "blocks": "7"}}}, ["probe: x"]),
        ({"probe": {"findings": [{"category": "error_accumulation", "text": "acc"}]}}, ["l1: not correct"]),
        ({"probe": {"ok": True}}, ["l1: not correct"]), ({}, ["l1: not correct"]),
        ({}, ["resources: too many"]), ({}, ["census: 2 kernels"]), ({}, ["hollow: still PASS"]),
        ({}, ["guard: backend"]), ({}, []),
    ]
    for res, probs in vectors:
        assert dg.direct_verdict(res, probs) == old(res, probs), (res, probs)
    assert dg.direct_verdict({}, ["blocked: no probe sequences for decode: x"])[0] == "blocked"
