"""cold_verify.py + mkut.py on a CPU fake task (S1.4): exit codes 0/1/2/3/4/5, lock / snapshot rules, fresh
interpreter environment, write scope. The judge's ut_gates / family / controls are replaced by fakes in a COPY of the
layer dir (the real cold_verify.py, mkut.py, task_template and build_manifest tool are used)."""
import json
import os
import shutil
import subprocess
import sys

import pytest

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable

FAKE_UT_GATES = r'''
import json, os
class Report:
    def __init__(self): self.errors, self.warnings, self.info = [], [], {}
    def err(self, m): self.errors.append(m)
    def warn(self, m): self.warnings.append(m)
    @property
    def ok(self): return not self.errors
def graph_regime(task, meta): return False
def run_static(task, meta, rep, graph, need_kv=True):
    for e in (json.load(open(os.path.join(task, "FAKE.json"))).get("static") or []): rep.err(e)
def manifest_problems(task, meta): return []
def smoke_verdict(text, tol, regime=None): return ("CORRECTNESS: PASS" in text, "")
def baseline_noise(text): return {"max_rel_err": 0.0}
def verify(task, *, gpu_ids, static_only=False):
    fake = json.load(open(os.path.join(task, "FAKE.json")))
    if fake.get("raise"): raise RuntimeError("boom inside the judge")
    body = {"ok": not fake.get("problems"), "problems": fake.get("problems") or [], "warnings": [],
            "no_verdict": bool(fake.get("no_verdict")), "no_verdict_reason": fake.get("no_verdict"),
            "judge_error": False, "measures": {"env_keys": sorted(os.environ), "cwd": os.getcwd(),
            "dont_write_bytecode": os.environ.get("PYTHONDONTWRITEBYTECODE")}}
    open(os.path.join(task, "scratch_written_by_judge.txt"), "w").write("x")
    return body
'''
FAKE_FAMILY = r'''
import json
class FamilyError(Exception):
    def __init__(self, problems): super().__init__("; ".join(problems)); self.problems = problems
def load_family(path): return json.load(open(path))
def lint_hooks(task, meta, fam): return []
def resolve_instance(fam, iface): return []
def hook_task_imports(task): return ["hooks/helper.py"] if __import__("os").path.exists(task + "/IMPORTS_UNLOCKED") else []
'''
FAKE_INTEGRITY = r'''
import hashlib, os
def pin(task, rels): return {r: "x" for r in rels}
'''


@pytest.fixture()
def env(tmp_path):
    lay = tmp_path / "layer"
    os.makedirs(lay / "judge")
    shutil.copy(os.path.join(LAYER, "judge", "cold_verify.py"), lay / "judge")
    shutil.copy(os.path.join(LAYER, "judge", "CONSTANTS.json"), lay / "judge")
    shutil.copy(os.path.join(LAYER, "mkut.py"), lay)
    shutil.copytree(os.path.join(LAYER, "task_template"), lay / "task_template")
    shutil.copytree(os.path.join(LAYER, "tools"), lay / "tools", ignore=shutil.ignore_patterns("__pycache__"))
    (lay / "judge" / "ut_gates.py").write_text(FAKE_UT_GATES)
    (lay / "judge" / "family.py").write_text(FAKE_FAMILY)
    (lay / "judge" / "integrity.py").write_text(FAKE_INTEGRITY)
    for f in ("harness_lib.py", "leg_runner.py", "overlay_setup.py", "rank_exec.py", "compare.py", "synth_ref.py",
              "controls_rt.py", "controls.py"):
        (lay / "judge" / f).write_text(f"# fake {f}\n")
    os.makedirs(lay / "families")
    (lay / "families" / "fake_fam.json").write_text(json.dumps(
        {"family": "fake_fam", "applies_to": {"framework": ["vllm"]}, "phases_supported": ["decode"]}))
    r = subprocess.run([PY, "-B", str(lay / "tools" / "build_manifest.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    e = {k: v for k, v in os.environ.items() if k not in ("GEAK_GPU_LEASE_ACTIVE",)}
    e.update(GEAK_GPU_LEASE_ACTIVE="1", PYTHONDONTWRITEBYTECODE="1", MK_VERIFY_SCRATCH=str(tmp_path / "scr"),
             SECRET_TOKEN_SHOULD_NOT_PASS="1")
    e.pop("PYTHONPATH", None)
    return {"layer": lay, "env": e, "tmp": tmp_path}


def mk(env, *args):
    r = subprocess.run([PY, "-B", str(env["layer"] / "mkut.py")] + list(args), capture_output=True, text=True,
                       env=env["env"])
    return r.returncode, r.stdout + r.stderr


def make_task(env, fake=None, steps_ok=True):
    task = env["tmp"] / "t_task"
    rc, out = mk(env, "scaffold", "--task", str(task), "--family", "fake_fam", "--target", "json:JSONDecoder",
                 "--prefix", "model.layers.1", "--model", "/models/fake", "--kind", "dense", "--index", "1",
                 "--tp", "2", "--tp-groups", "0+1", "--contexts", "1024", "--widths", "1", "--", "--tp", "2")
    assert rc == 0, out
    (task / "FAKE.json").write_text(json.dumps(fake or {}))
    st = {s: {"ok": steps_ok} for s in ("capture", "generate", "smoke", "controls", "static")}
    (task / "run" / "freeze_status.json").write_text(json.dumps(st))
    return task


def tree(task):
    out = {}
    for d, _, names in os.walk(task):
        for n in names:
            p = os.path.join(d, n)
            rel = os.path.relpath(p, task)
            if not rel.startswith("verdict") and rel not in ("run/ut_result.json", "run/RETURN.json"):
                out[rel] = open(p, "rb").read()
    return out


def test_selfcheck_ok_and_tampered(env):
    assert mk(env, "selfcheck")[0] == 0
    with open(env["layer"] / "judge" / "compare.py", "a") as fh:
        fh.write("# edit\n")
    rc, out = mk(env, "selfcheck")
    assert rc == 4 and "JUDGE_TAMPERED: judge/compare.py" in out


def test_selfcheck_unlisted_py(env):
    (env["layer"] / "judge" / "extra.py").write_text("x = 1\n")
    rc, out = mk(env, "selfcheck")
    assert rc == 4 and "not in the manifest" in out


def test_scaffold_refuses_framework(env):
    rc, out = mk(env, "scaffold", "--task", str(env["tmp"] / "x"), "--family", "fake_fam", "--target", "a:B",
                 "--prefix", "p", "--model", "m", "--kind", "k", "--index", "1", "--tp", "2", "--tp-groups", "0+1",
                 "--contexts", "1024", "--widths", "1", "--framework", "sglang")
    assert rc == 1 and "does not apply" in out


def test_scaffold_layout(env):
    task = make_task(env)
    for rel in ("unittest.py", "layer_hooks.py", "cases.json", "mk_ut/rank_exec.py", "mk_ut/__init__.py",
                "run/family.json", "run/requested_kernel.json", "kernel_src/mk_adapter.py", "meta.json"):
        assert (task / rel).exists(), rel
    meta = json.loads((task / "meta.json").read_text())
    assert meta["tol"] == 0.02 and meta["random_draws"] == 8 and meta["ut_mode"] == "lite"
    assert json.loads((task / "run" / "requested_kernel.json").read_text())["required_gpu_count"] == 2


def test_lock_requires_run_ok(env):
    task = make_task(env, steps_ok=False)
    rc, out = mk(env, "lock", "ut", "--task", str(task), "--gpu-ids", "0,1")
    assert rc == 1 and "mkut run steps not ok" in out


def test_lock_refuses_static_fail(env):
    task = make_task(env, {"static": ["S11: meta.tol missing"]})
    rc, out = mk(env, "lock", "ut", "--task", str(task), "--gpu-ids", "0,1")
    assert rc == 1 and "static gates fail" in out and not (task / "verdict" / "ut.inputs.json").exists()


def test_lock_refuses_unlocked_hook_import(env):
    task = make_task(env)
    (task / "IMPORTS_UNLOCKED").write_text("1")
    rc, out = mk(env, "lock", "ut", "--task", str(task), "--gpu-ids", "0,1")
    assert rc == 1 and "U-L7" in out


def test_lock_then_already_locked(env):
    task = make_task(env)
    assert mk(env, "lock", "ut", "--task", str(task), "--gpu-ids", "0,1")[0] == 0
    inp = json.loads((task / "verdict" / "ut.inputs.json").read_text())
    assert "meta.json" in inp["files"] and "mk_ut" in inp["dirs"] and "kernel_src" in inp["dirs"]
    assert not any(k.startswith("verdict") for k in inp["files"])
    snap_kernel = task / "verdict" / "ut.snapshot" / "kernel_src" / "mk_adapter.py"
    assert os.access(snap_kernel, os.R_OK) and not os.access(task / "verdict" / "ut.snapshot" / "meta.json", os.W_OK)
    rc, out = mk(env, "lock", "ut", "--task", str(task), "--gpu-ids", "0,1")
    assert rc == 5 and "ALREADY_LOCKED" in out


def test_verify_pass_writes_only_verdict_and_run_files(env):
    task = make_task(env)
    assert mk(env, "lock", "ut", "--task", str(task), "--gpu-ids", "0,1")[0] == 0
    before = tree(task)
    rc, out = mk(env, "verify", "ut", "--task", str(task), "--gpu-ids", "0,1")
    assert rc == 0, out
    assert "FREEZE_VERIFY: PASS (0 errors)" in out and "MKUT_VERDICT:" in out.strip().splitlines()[-1]
    assert tree(task) == before            # the judge ran on a scratch copy
    v = json.loads((task / "verdict" / "ut.json").read_text())
    assert v["ok"] and v["schema"] == "mk.cold_verdict/1" and v["judge_signed"] is False
    keys = set(v["measures"]["env_keys"])
    assert "SECRET_TOKEN_SHOULD_NOT_PASS" not in keys and v["measures"]["dont_write_bytecode"] == "1"
    assert keys <= {"PATH", "HOME", "LANG", "LC_ALL", "USER", "TMPDIR", "MK_VERIFY_SCRATCH", "GEAK_GPU_LEASE_ACTIVE",
                    "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "GEAK_GPU_LEASE_IDS",
                    "GEAK_GPU_GROUP", "PYTHONDONTWRITEBYTECODE", "PYTHONSAFEPATH", "MK_COLD_VERIFY", "LC_CTYPE", "GEAK_GPU_RUN_TIMEOUT",
                    "PWD", "SHLVL", "_"} | set(json.loads((task / "meta.json").read_text())["regime"]["env"])
    assert v["measures"]["cwd"] != str(task)
    ret = json.loads((task / "run" / "RETURN.json").read_text())
    assert ret["status"] == "frozen" and ret["verdict_sha"]
    rc, out = mk(env, "verify", "ut", "--task", str(task), "--gpu-ids", "0,1")
    assert rc == 0 and "ALREADY_PASSED" in out


def test_verify_fail_then_already_judged(env):
    task = make_task(env, {"problems": [{"gate": "R8", "text": "native noise"}]})
    mk(env, "lock", "ut", "--task", str(task), "--gpu-ids", "0,1")
    rc, out = mk(env, "verify", "ut", "--task", str(task), "--gpu-ids", "0,1")
    assert rc == 1 and "FREEZE_VERIFY: FAIL (1 errors)" in out
    assert json.loads((task / "run" / "RETURN.json").read_text())["status"] == "freeze_failed"
    rc, out = mk(env, "verify", "ut", "--task", str(task), "--gpu-ids", "0,1")
    assert rc == 1 and "ALREADY_JUDGED" in out


def test_no_verdict_rerun_limit(env):
    task = make_task(env, {"no_verdict": "timing contended"})
    mk(env, "lock", "ut", "--task", str(task), "--gpu-ids", "0,1")
    for i in range(3):
        rc, out = mk(env, "verify", "ut", "--task", str(task), "--gpu-ids", "0,1")
        assert rc == 3, out
        assert (task / "verdict" / f"ut.no_verdict.{i + 1}.json").exists()
    assert not (task / "verdict" / "ut.json").exists()
    rc, out = mk(env, "verify", "ut", "--task", str(task), "--gpu-ids", "0,1")
    assert rc == 3 and "no_verdict limit" in out


def test_judge_exception_is_judge_error(env):
    task = make_task(env, {"raise": True})
    mk(env, "lock", "ut", "--task", str(task), "--gpu-ids", "0,1")
    rc, out = mk(env, "verify", "ut", "--task", str(task), "--gpu-ids", "0,1")
    v = json.loads((task / "verdict" / "ut.json").read_text())
    assert rc == 1 and v["judge_error"] and "boom inside the judge" in v["traceback"]


def test_inputs_changed_exit5(env):
    task = make_task(env)
    mk(env, "lock", "ut", "--task", str(task), "--gpu-ids", "0,1")
    p = task / "verdict" / "ut.snapshot" / "cases.json"
    os.chmod(p, 0o644)
    with open(p, "a") as fh:      # an in-place edit (same inode: the live task file changes too)
        fh.write(" ")
    rc, out = mk(env, "verify", "ut", "--task", str(task), "--gpu-ids", "0,1")
    assert rc == 5 and "INPUTS_CHANGED: file cases.json" in out


def test_env_changed_exit5(env):
    task = make_task(env)
    mk(env, "lock", "ut", "--task", str(task), "--gpu-ids", "0,1")
    rc, out = mk(env, "verify", "ut", "--task", str(task), "--gpu-ids", "2,3")
    assert rc == 5 and "ENV_CHANGED" in out
    env["env"]["PYTHONPATH"] = "/somewhere"
    rc, out = mk(env, "verify", "ut", "--task", str(task), "--gpu-ids", "0,1")
    assert rc == 5 and "PYTHONPATH" in out


def test_judge_edit_after_lock_exit4(env):
    task = make_task(env)
    mk(env, "lock", "ut", "--task", str(task), "--gpu-ids", "0,1")
    with open(env["layer"] / "judge" / "ut_gates.py", "a") as fh:
        fh.write("# tamper\n")
    rc, out = mk(env, "verify", "ut", "--task", str(task), "--gpu-ids", "0,1")
    assert rc == 4 and "JUDGE_TAMPERED" in out


def test_static_only_writes_static_verdict(env):
    task = make_task(env)
    mk(env, "lock", "ut", "--task", str(task), "--gpu-ids", "0,1")
    rc, out = mk(env, "verify", "ut", "--task", str(task), "--gpu-ids", "0,1", "--static-only")
    assert rc == 0 and (task / "verdict" / "ut.static.json").exists() and not (task / "verdict" / "ut.json").exists()


@pytest.mark.parametrize("flag", ["--no-timing", "--controls", "--controls-only", "--no-task-controls", "--record",
                                  "--no-kv", "--no-lite-repro", "--any-check", "--stub-ratio", "--noise-ratio"])
def test_cli_has_no_relaxing_flags(env, flag):
    rc, out = mk(env, "verify", "ut", "--task", "/x", "--gpu-ids", "0,1", flag)
    assert rc == 2


def test_verify_unlocked_exit1(env):
    task = make_task(env)
    rc, out = mk(env, "verify", "ut", "--task", str(task), "--gpu-ids", "0,1")
    assert rc == 1 and "not locked" in out


def test_explain(env):
    task = make_task(env, {"problems": [{"gate": "R12", "text": "control scale_out: a wrong candidate PASSED"}]})
    mk(env, "lock", "ut", "--task", str(task), "--gpu-ids", "0,1")
    mk(env, "verify", "ut", "--task", str(task), "--gpu-ids", "0,1")
    rc, out = mk(env, "explain", "--task", str(task))
    assert rc == 0 and "[R12]" in out and "verdict: FAIL" in out


def test_launch_env_is_the_child_base_and_pinned(env):
    """MKUT8 B-1: the cold child starts from the container's launch env (/proc/1/environ), not from nothing: the
    image's LD_LIBRARY_PATH / SGLANG_USE_AITER reach the judge; the agent's own shell keys still do not; a launch env
    that changed since the lock is ENV_CHANGED (exit 5)."""
    le = env["tmp"] / "environ"
    le.write_bytes(b"LD_LIBRARY_PATH=/opt/rocm/lib\0SGLANG_USE_AITER=1\0PATH=/img/bin\0")
    env["env"]["MK_LAUNCH_ENV_FILE"] = str(le)
    env["env"]["LD_LIBRARY_PATH"] = "/opt/rocm/lib"
    task = make_task(env)
    rc, out = mk(env, "lock", "ut", "--task", str(task), "--gpu-ids", "0,1")
    assert rc == 0, out
    inputs = json.load(open(task / "verdict" / "ut.inputs.json"))
    assert inputs["env"]["launch_env_sha"] and "SGLANG_USE_AITER" not in json.dumps(inputs)   # hash only
    rc, out = mk(env, "verify", "ut", "--task", str(task), "--gpu-ids", "0,1")
    assert rc == 0, out
    keys = json.load(open(task / "verdict" / "ut.json"))["measures"]["env_keys"]
    assert {"LD_LIBRARY_PATH", "SGLANG_USE_AITER"} <= set(keys) and "SECRET_TOKEN_SHOULD_NOT_PASS" not in keys
    task2 = env["tmp"] / "t_task"
    shutil.rmtree(task2)
    task2 = make_task(env)
    mk(env, "lock", "ut", "--task", str(task2), "--gpu-ids", "0,1")
    le.write_bytes(b"LD_LIBRARY_PATH=/opt/rocm/lib\0SGLANG_USE_AITER=0\0PATH=/img/bin\0")
    rc, out = mk(env, "verify", "ut", "--task", str(task2), "--gpu-ids", "0,1")
    assert rc == 5 and "launch env" in out
