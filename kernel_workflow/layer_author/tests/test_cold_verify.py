"""cold_verify protocol (judge_specs §10 tests): lock / verify / dry / accept / check-only on a fake frozen task, with
the judge child replaced by an injected runner (CPU only)."""
import hashlib
import importlib.util
import json
import os
import sys

import pytest

from conftest import JUDGE, KUT

import cold_verify as cv


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def _w(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        if isinstance(obj, str):
            fh.write(obj)
        else:
            json.dump(obj, fh)


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A fake UT manifest + LA manifest (real judge files) + a frozen task with an ok, signed UT verdict."""
    ut_man = tmp_path / "ut_manifest.json"
    _w(str(ut_man), {"schema": "mk.judge_manifest/1", "runtime": ["judge/rank_exec.py"],
                     "files": {"judge/rank_exec.py": hashlib.sha256(b"RX\n").hexdigest()}})
    files = {f"judge/{n}": _sha(os.path.join(JUDGE, n)) for n in sorted(os.listdir(JUDGE))
             if n.endswith(".py") or n in ("CONSTANTS.json",)}
    man = tmp_path / "la_manifest.json"
    _w(str(man), {"schema": "mk.judge_manifest/1", "files": files, "accepts_ut_manifest": [_sha(ut_man)],
                  "signed": {"by": "test", "status": "PINNED"}})
    monkeypatch.setattr(cv, "MANIFEST", str(man))
    monkeypatch.setattr(cv, "UT_MANIFEST", str(ut_man))
    monkeypatch.delenv("GEAK_GPU_LEASE_ACTIVE", raising=False)
    task = tmp_path / "eval" / "layers" / "m_full_tp2_task"
    _w(str(task / "meta.json"), {"tp": 2, "judge_options": {}})
    _w(str(task / "mk_ut" / "rank_exec.py"), "RX\n")
    _w(str(task / "kernel_src" / "mk_adapter.py"), "NATIVE = 1\n")
    _w(str(task / "facts" / "kv.json"), {"caches": []})
    _w(str(task / "layer_hooks.py"), "def setup(*a): pass\n")
    files, dirs = cv.ut_locked_set(str(task))
    snap = task / "verdict" / "ut.snapshot"
    cv.farm(str(task), list(files), str(snap), readonly=False)
    for d in dirs:
        sub = cv.stage_files(str(task / d), exclude=())
        cv.farm(str(task / d), list(sub), str(snap / d), readonly=False)
    _w(str(task / "verdict" / "ut.inputs.json"), {"schema": cv.SCHEMA_INPUTS, "files": files, "dirs": dirs,
                                                  "env": {"gpu_ids": "0,1", "regime_env": {}, "pythonpath": ""}})
    _w(str(task / "verdict" / "ut.json"), {"ok": True, "judge_signed": True, "judge_manifest_sha": _sha(ut_man),
                                           "inputs_sha": _sha(task / "verdict" / "ut.inputs.json")})
    work = tmp_path / "eval" / "mk" / "full"
    _w(str(work / "contract" / "stages.json"), {"stages": []})
    _w(str(work / "contract" / "ref_stages.py"), "def LAYER(S): pass\n")
    monkeypatch.setenv("MK_VERIFY_SCRATCH", str(tmp_path / "scratch"))
    return {"task": str(task), "work": str(work), "tmp": tmp_path}


class Runner:
    """Stands in for the fresh-interpreter child: writes a canned body to --out; records what it saw."""

    def __init__(self, body=None, rc=0, text="", see=None):
        self.body, self.rc, self.text, self.calls, self.see = body, rc, text, [], see

    def __call__(self, cmd, env, cwd):
        self.calls.append((cmd, env, cwd))
        a = cmd[cmd.index("_run"):] if "_run" in cmd else []
        if self.see:
            self.see(a, cwd)
        if self.body is not None and "--out" in a:
            _w(a[a.index("--out") + 1], self.body)
        return self.rc, self.text


def _contract_ok(env, body=None):
    cv.lock("contract", env["work"], env["task"], "0,1")
    r = Runner(body or {"ok": True, "problems": [], "warnings": [], "layer_tol": 0.01,
                        "meta_patch": {"tol": 0.01}})
    code, v = cv.verify("contract", env["work"], runner=r)
    return code, v, r


def test_selfcheck_detects_edit(env, tmp_path):
    code, probs, _ = cv.selfcheck()
    assert code == 0, probs
    man = json.load(open(cv.MANIFEST))
    k = sorted(man["files"])[0]
    man["files"][k] = "0" * 64
    _w(cv.MANIFEST, man)
    code, probs, _ = cv.selfcheck()
    assert code == cv.EXIT_TAMPERED and any(k in p for p in probs)


def test_selfcheck_needs_accepts_list(env):
    man = json.load(open(cv.MANIFEST))
    man["accepts_ut_manifest"] = []
    _w(cv.MANIFEST, man)
    assert cv.selfcheck()[0] == cv.EXIT_TAMPERED


def test_lock_requires_upstream_ok(env):
    v = json.load(open(os.path.join(env["task"], "verdict", "ut.json")))
    v["ok"] = False
    _w(os.path.join(env["task"], "verdict", "ut.json"), v)
    with pytest.raises(cv.ColdError) as e:
        cv.lock("contract", env["work"], env["task"], "0,1")
    assert e.value.code == cv.EXIT_CHANGED


def test_lock_refuses_unsigned_ut_verdict(env):
    p = os.path.join(env["task"], "verdict", "ut.json")
    v = json.load(open(p))
    v["judge_signed"] = False
    _w(p, v)
    with pytest.raises(cv.ColdError) as e:
        cv.lock("contract", env["work"], env["task"], "0,1")
    assert "unsigned" in str(e.value)


def test_accepts_ut_manifest_list(env):
    man = json.load(open(cv.MANIFEST))
    man["accepts_ut_manifest"] = ["f" * 64]
    _w(cv.MANIFEST, man)
    with pytest.raises(cv.ColdError) as e:
        cv.lock("contract", env["work"], env["task"], "0,1")
    assert e.value.code == cv.EXIT_CHANGED and "accepts_ut_manifest" in str(e.value)


def test_ut_verdict_under_older_ut_manifest_names_the_rejudge(env, tmp_path):
    """MKMTP M1-4 (INCIDENT-2): a task whose UT verdict was made under another UT manifest is refused with the exact
    re-judge sequence (when this LA judge accepts the branch's UT manifest), and with no command otherwise."""
    old = tmp_path / "old_ut_manifest.json"
    _w(str(old), {"schema": "mk.judge_manifest/1", "files": {}})
    p = os.path.join(env["task"], "verdict", "ut.json")
    v = json.load(open(p))
    v["judge_manifest_sha"] = _sha(old)
    _w(p, v)
    probs = cv.ut_upstream_problems(env["task"])
    hint = [x for x in probs if "the branch's is" in x]
    assert len(hint) == 1
    t = os.path.abspath(env["task"])
    for part in (f"mv {t}/verdict {t}/verdict.pre_<date>", "tools/revendor.py --task " + t + " --apply",
                 f"run --task {t} --gpu-ids <its TP group> --from generate", f"lock ut --task {t}",
                 f"verify ut --task {t}", "never for an unchanged FAILED task"):
        assert part in hint[0], (part, hint[0])
    man = json.load(open(cv.MANIFEST))
    man["accepts_ut_manifest"] = ["f" * 64]
    probs = cv.ut_upstream_problems(env["task"], man)
    assert not [x for x in probs if "revendor" in x], probs


def test_contract_lock_verify_ok(env):
    code, v, r = _contract_ok(env)
    assert code == 0 and v["ok"] and v["stage"] == "contract" and v["upstream"]["ut"]
    assert os.path.isfile(os.path.join(env["work"], "verdict", "contract.json"))
    assert r.calls[0][0][:2] == ["bash", cv.GPU_LOCK] and r.calls[0][0][2] == "group:0,1"


def test_verify_inputs_changed_exit5(env):
    cv.lock("contract", env["work"], env["task"], "0,1")
    snap = os.path.join(env["work"], "verdict", "contract.snapshot", "contract", "stages.json")
    os.chmod(snap, 0o644)
    _w(snap, {"stages": ["x"]})
    with pytest.raises(cv.ColdError) as e:
        cv.verify("contract", env["work"], runner=Runner({"ok": True}))
    assert e.value.code == cv.EXIT_CHANGED and "INPUTS_CHANGED" in str(e.value)


def test_live_edit_after_lock_does_not_touch_snapshot(env):
    cv.lock("contract", env["work"], env["task"], "0,1")
    _w(os.path.join(env["work"], "contract", "stages.json"), {"stages": ["edited"]})
    code, v = cv.verify("contract", env["work"], runner=Runner({"ok": True, "problems": [], "warnings": []}))
    assert code == 0


def test_task_rehash_exit5(env):
    cv.lock("contract", env["work"], env["task"], "0,1")
    _w(os.path.join(env["task"], "facts", "kv.json"), {"caches": ["changed"]})
    with pytest.raises(cv.ColdError) as e:
        cv.verify("contract", env["work"], runner=Runner({"ok": True}))
    assert e.value.code == cv.EXIT_CHANGED and "UT_CHANGED" in str(e.value)


def test_task_rehash_ignores_kernel_src(env):
    cv.lock("contract", env["work"], env["task"], "0,1")
    _w(os.path.join(env["task"], "kernel_src", "mk_adapter.py"), "CANDIDATE = 1\n")
    code, v = cv.verify("contract", env["work"], runner=Runner({"ok": True, "problems": [], "warnings": []}))
    assert code == 0


def test_native_seed_from_snapshot(env):
    _w(os.path.join(env["task"], "kernel_src", "mk_adapter.py"), "CANDIDATE = 1\n")
    seen = {}

    def see(a, cwd):
        seen["adapter"] = open(os.path.join(cwd, "task", "kernel_src", "mk_adapter.py")).read()
    cv.lock("contract", env["work"], env["task"], "0,1")
    cv.verify("contract", env["work"], runner=Runner({"ok": True, "problems": []}, see=see))
    assert seen["adapter"] == "NATIVE = 1\n"


def test_verdict_written_atomically(env):
    _contract_ok(env)
    vdir = os.path.join(env["work"], "verdict")
    assert not [n for n in os.listdir(vdir) if ".tmp-" in n]
    assert json.load(open(os.path.join(vdir, "contract.json")))["schema"] == cv.SCHEMA_VERDICT


def test_already_judged_refused(env):
    cv.lock("contract", env["work"], env["task"], "0,1")
    code, v = cv.verify("contract", env["work"], runner=Runner({"ok": False, "problems": ["bad"]}))
    assert code == cv.EXIT_FAIL
    with pytest.raises(cv.ColdError) as e:
        cv.verify("contract", env["work"], runner=Runner({"ok": True, "problems": []}))
    assert "ALREADY_JUDGED" in str(e.value)


def test_no_verdict_exit3_and_limit(env):
    cv.lock("contract", env["work"], env["task"], "0,1")
    for _ in range(cv.GATE_LOCK_RETRIES + 1):
        code, v = cv.verify("contract", env["work"], runner=Runner({"ok": False, "no_verdict": True}))
        assert code == cv.EXIT_NO_VERDICT and not os.path.exists(os.path.join(env["work"], "verdict", "contract.json"))
    with pytest.raises(cv.ColdError) as e:
        cv.verify("contract", env["work"], runner=Runner({"ok": True}))
    assert e.value.code == cv.EXIT_NO_VERDICT


def test_lock_timeout_without_line_is_no_verdict(env):
    cv.lock("contract", env["work"], env["task"], "0,1")
    code, v = cv.verify("contract", env["work"], runner=Runner(None, rc=1,
                                                              text="ERROR: Failed to acquire GPU 0 lock after 900s"))
    assert code == cv.EXIT_NO_VERDICT


def test_judge_exception_is_judge_bug(env, monkeypatch, tmp_path):
    def boom(*a, **k):
        raise ZeroDivisionError("x")
    monkeypatch.setattr(cv, "judge_stage", boom)
    out = str(tmp_path / "b.json")
    cv._child("contract", env["work"], str(tmp_path / "s"), "0,1", out)
    b = json.load(open(out))
    assert b["judge_error"] and b["problems"][0].startswith("JUDGE_BUG:") and not b["no_verdict"]


def test_no_verdict_exception_class(env, monkeypatch, tmp_path):
    class NoVerdict(Exception):
        pass

    def nv(*a, **k):
        raise NoVerdict("GPU lock")
    monkeypatch.setattr(cv, "judge_stage", nv)
    out = str(tmp_path / "b.json")
    cv._child("contract", env["work"], str(tmp_path / "s"), "0,1", out)
    b = json.load(open(out))
    assert b["no_verdict"] and not b["judge_error"]


def test_fresh_interpreter_env(env, monkeypatch):
    monkeypatch.setenv("AGENT_SECRET_KNOB", "1")
    monkeypatch.setenv("MK_POOL_PARALLEL", "4")
    e = cv.child_env({"env": {"gpu_ids": "0,1", "regime_env": {"SGLANG_USE_AITER": "1"}}}, "0,1")
    assert "AGENT_SECRET_KNOB" not in e and e["MK_POOL_PARALLEL"] == "4" and e["SGLANG_USE_AITER"] == "1"
    assert e["PYTHONSAFEPATH"] == "1" and e["PYTHONDONTWRITEBYTECODE"] == "1" and e["HIP_VISIBLE_DEVICES"] == "0,1"
    assert "PYTHONPATH" not in e


def test_dry_never_writes_verdict(env):
    r = Runner({"ok": True, "problems": []})
    code, body, dest = cv.dry("contract", env["work"], "0,1", task=env["task"], runner=r)
    assert code == 0 and body["dry"] and "verdict" not in os.path.relpath(dest, env["work"]).split(os.sep)
    assert not os.path.isdir(os.path.join(env["work"], "verdict")) or not [
        n for n in os.listdir(os.path.join(env["work"], "verdict")) if n.endswith(".json") and n != "task.json"]


def _direct_ws(env):
    ws = os.path.join(env["work"], "direct", "workspace")
    _w(os.path.join(ws, "kernel_src", "mk_full.py"), "K = 1\n")
    _w(os.path.join(ws, "meta.json"), {"tp": 2})
    return ws


def test_direct_gpu_group_g9(env):
    _contract_ok(env)
    _direct_ws(env)
    with pytest.raises(cv.ColdError) as e:
        cv.lock("direct", env["work"], env["task"], "2,3", tag="r0")
    assert "G-9" in str(e.value)


def test_accept_direct_copies_judged_bytes(env):
    _contract_ok(env)
    ws = _direct_ws(env)
    cv.lock("direct", env["work"], env["task"], "0,1", tag="r0")
    _w(os.path.join(ws, "kernel_src", "mk_full.py"), "K = 2  # edited after the lock\n")
    code, v = cv.verify("direct", env["work"], tag="r0", runner=Runner(
        {"ok": True, "problems": [], "kernel_src_sha": "abc", "speedup": 1.2}))
    assert code == 0
    v2, dst = cv.accept_direct(env["work"], "r0")
    assert open(os.path.join(dst, "mk_full.py")).read() == "K = 1\n"
    assert _sha(os.path.join(env["work"], "verdict", "direct.json")) == \
        _sha(os.path.join(env["work"], "verdict", "direct.r0.json"))
    assert cv.check_only("direct", env["work"])["ok"]


def test_accept_refuses_failed_tag(env):
    _contract_ok(env)
    _direct_ws(env)
    cv.lock("direct", env["work"], env["task"], "0,1", tag="r0")
    cv.verify("direct", env["work"], tag="r0", runner=Runner({"ok": False, "problems": ["L1 FAIL"]}))
    with pytest.raises(cv.ColdError):
        cv.accept_direct(env["work"], "r0")


def test_check_only_resume(env):
    _contract_ok(env)
    assert cv.check_only("contract", env["work"])["ok"]
    _w(os.path.join(env["task"], "facts", "kv.json"), {"caches": ["changed"]})
    with pytest.raises(cv.ColdError) as e:
        cv.check_only("contract", env["work"])
    assert e.value.code == cv.EXIT_CHANGED


def test_upstream_change_invalidates_downstream(env):
    _contract_ok(env)
    _direct_ws(env)
    cv.lock("direct", env["work"], env["task"], "0,1", tag="r0")
    cv.lock("contract", env["work"], env["task"], "0,1")     # contract re-locked: the old contract verdict moves away
    with pytest.raises(cv.ColdError) as e:
        cv.verify("direct", env["work"], tag="r0", runner=Runner({"ok": True}))
    assert e.value.code == cv.EXIT_CHANGED
    assert os.path.isdir(os.path.join(env["work"], "verdict", "superseded"))


def test_relock_supersedes_never_deletes(env):
    _contract_ok(env)
    cv.lock("contract", env["work"], env["task"], "0,1")
    sup = os.path.join(env["work"], "verdict", "superseded")
    names = [n for d in os.listdir(sup) for n in os.listdir(os.path.join(sup, d))]
    assert "contract.json" in names and "contract.inputs.json" in names


def test_cold_schema_shared():
    spec = importlib.util.spec_from_file_location("kut_cv", os.path.join(KUT, "layer", "judge", "cold_verify.py"))
    k = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(k)
    for name in ("SCHEMA_INPUTS", "SCHEMA_VERDICT", "EXIT_OK", "EXIT_FAIL", "EXIT_USAGE", "EXIT_NO_VERDICT",
                 "EXIT_TAMPERED", "EXIT_CHANGED", "GATE_LOCK_RETRIES", "UNSIGNED_DEV", "ENV_PASS", "KNOBS",
                 "LEASE_ENV", "RUN_TIMEOUT_DEFAULT", "LAUNCH_ENV_FILE"):
        assert getattr(cv, name) == getattr(k, name), name
    assert cv.UT_LOCK_EXCLUDE == k.LOCK_EXCLUDE and cv.UT_LOCK_DIRS == k.LOCK_DIRS


def test_ut_locked_set_matches_kut(env):
    spec = importlib.util.spec_from_file_location("kut_cv2", os.path.join(KUT, "layer", "judge", "cold_verify.py"))
    k = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(k)
    _w(os.path.join(env["task"], "run.log"), "x")
    _w(os.path.join(env["task"], "cache", "a.pt"), "x")
    assert cv.ut_locked_set(env["task"]) == k.locked_set(env["task"])


def test_cli_exit_codes_selfcheck_and_usage(env, capsys):
    assert cv.main(["selfcheck"]) == 0
    assert cv.main(["verify", "ut-upstream"]) == cv.EXIT_USAGE
    assert cv.main(["verify", "ut-upstream", "--task", env["task"]]) == 0


# MKE2E-2 (T13 direct r0): the cold run must see the workspace the dry run saw
def test_direct_lock_keeps_empty_pinned_dirs(env):
    """An empty ``baseline_overlay/`` (UT-lite task_scaffold vendor; synth_ref refuses a task without it) reaches the
    cold scratch workspace; the snapshot still verifies (no INPUTS_CHANGED) and an emptied / removed dir is noticed."""
    _contract_ok(env)
    ws = _direct_ws(env)
    os.makedirs(os.path.join(ws, "baseline_overlay"))
    os.makedirs(os.path.join(ws, "cache"))                       # excluded: never snapshotted
    _w(os.path.join(ws, "hooks", "__pycache__", "x.pyc"), "x")  # a dir holding only excluded files stays recorded
    inputs = cv.lock("direct", env["work"], env["task"], "0,1", tag="r0")
    assert inputs["files"].get("workspace/baseline_overlay") == "dir:"
    assert inputs["files"].get("workspace/hooks") == "dir:"
    assert "workspace/cache" not in inputs["files"]
    seen = {}

    def see(a, cwd):
        w = os.path.join(a[a.index("--scratch") + 1], "in", "workspace")
        seen.update(overlay=os.path.isdir(os.path.join(w, "baseline_overlay")),
                    cache=os.path.exists(os.path.join(w, "cache")))
    code, v = cv.verify("direct", env["work"], tag="r0", runner=Runner(
        {"ok": True, "problems": [], "kernel_src_sha": "abc", "speedup": 1.2}, see=see))
    assert code == 0, v
    assert seen == {"overlay": True, "cache": False}
    os.rmdir(os.path.join(env["work"], "verdict", "direct.r0.snapshot", "workspace", "baseline_overlay"))
    assert any("baseline_overlay" in p for p in cv.check_inputs(env["work"], "direct", "r0", inputs))


def test_stage_files_old_snapshots_unchanged(tmp_path):
    """A snapshot made by farm from a file list has no empty dirs: its record is the same as before (old locks
    still verify)."""
    _w(str(tmp_path / "a" / "b" / "f.py"), "x")
    os.symlink("f.py", str(tmp_path / "a" / "l"))
    assert set(cv.stage_files(str(tmp_path), exclude=())) == {"a/b/f.py", "a/l"}


def test_judge_stage_direct_gives_the_scratch_ws_one_shared_cache(env, monkeypatch, tmp_path):
    """The cold workspace has no cache/ (never locked): the judge gives its scratch copy one real, empty cache/ so
    the reference the L1 leg builds is the one the probe / census legs read (copy_ws links it)."""
    sys.path.insert(0, JUDGE)
    import direct_gate
    inp = tmp_path / "in"
    ws = inp / "workspace"
    _w(str(ws / "kernel_src" / "mk_full.py"), "K = 1\n")
    task = tmp_path / "task"
    _w(str(task / "meta.json"), {"tp": 2})
    seen = {}

    def check(task_, ws_, **kw):
        c = os.path.join(ws_, "cache")
        seen.update(real_dir=os.path.isdir(c) and not os.path.islink(c), empty=os.listdir(c) == [])
        leg = direct_gate.copy_ws(ws_, str(tmp_path / "leg"))
        seen.update(linked=os.path.realpath(os.path.join(leg, "cache")) == os.path.realpath(c))
        return {"ok": True}
    monkeypatch.setattr(direct_gate, "check", check)
    cv.judge_stage("direct", env["work"], str(task), str(inp), str(tmp_path / "up"), "0,1", str(tmp_path / "jw"))
    assert seen == {"real_dir": True, "empty": True, "linked": True}
