"""layer-optimize tools: optimize_task.py (OLD fuse_gate.optimize_task) and final_report.py (CPU)."""
import json
import os
import stat
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(os.path.dirname(HERE), "skills", "layer-optimize", "tools")
sys.path.insert(0, os.path.join(HERE, "fixtures", "handback"))
sys.path.insert(0, TOOLS)

import final_report as FR  # noqa: E402
import handback_lib  # noqa: E402
import hb_fixture as FX  # noqa: E402
import optimize_task as OT  # noqa: E402


def _apply(meta, patch):
    m = json.loads(json.dumps(meta))
    for k, v in patch.items():
        cur = m
        *head, last = k.split(".")
        for h in head:
            cur = cur.setdefault(h, {})
        cur[last] = v
    return m


@pytest.fixture
def env(tmp_path, monkeypatch):
    try:
        import contract_finish
        ok = hasattr(contract_finish, "apply_meta_patch")
    except ImportError:
        ok = False
    if not ok:
        monkeypatch.setattr(OT, "apply_meta_patch", _apply)
    task = FX.make_task(str(tmp_path))
    work, sha = FX.make_work(str(tmp_path), task, tree_sha=handback_lib.tree_sha)
    return {"task": task, "work": work, "sha": sha, "root": str(tmp_path)}


def test_optimize_task_layout(env):
    out = os.path.join(env["work"], "optimize", "task")
    seed = os.path.join(env["work"], "direct", "installed", "kernel_src")
    r = OT.optimize_task(env["task"], seed, FX.META_PATCH, out)
    assert r["ok"]
    m = FX.r(os.path.join(out, "meta.json"))
    assert m["tol"] == FX.META_PATCH["tol"] and m["numerics"]["layer_tol"] == FX.META_PATCH["numerics.layer_tol"]
    assert m["perf_baseline"] == {"kind": "kernel_src", "dir": "seed_src", "sha256": r["seed_sha256"]}
    assert r["kernel_src_sha"] == env["sha"]
    p = os.path.join(out, "seed_src", f"mk_{FX.KIND}.py")
    assert not os.stat(p).st_mode & stat.S_IWUSR                     # the seed is never edited
    assert os.stat(os.path.join(out, "kernel_src", f"mk_{FX.KIND}.py")).st_mode & stat.S_IWUSR
    assert os.path.islink(os.path.join(out, "facts"))
    assert FX.r(os.path.join(env["task"], "meta.json")).get("perf_baseline") is None    # frozen task unchanged
    # a second build replaces the earlier optimize-task dir
    assert OT.optimize_task(env["task"], seed, FX.META_PATCH, out)["ok"]


def test_optimize_task_refuses(env, tmp_path):
    seed = os.path.join(env["work"], "direct", "installed", "kernel_src")
    with pytest.raises(SystemExit):
        OT.optimize_task(env["task"], seed, FX.META_PATCH, os.path.join(env["task"], "x"))     # inside the task
    with pytest.raises(SystemExit):
        OT.optimize_task(env["task"], str(tmp_path / "nope"), FX.META_PATCH, str(tmp_path / "o1"))
    with open(os.path.join(env["task"], "cases.json"), "a") as fh:      # the frozen pins fail
        fh.write(" ")
    with pytest.raises(SystemExit):
        OT.optimize_task(env["task"], seed, FX.META_PATCH, str(tmp_path / "o2"))


def test_optimize_task_cli_needs_ok_contract(env, tmp_path):
    bad = tmp_path / "c.json"
    bad.write_text(json.dumps({"ok": False}))
    with pytest.raises(SystemExit):
        OT.meta_patch_of(str(bad))
    assert OT.meta_patch_of(os.path.join(env["work"], "verdict", "contract.json")) == FX.META_PATCH


def test_final_report_labels(env):
    out = os.path.join(env["work"], "final_report.md")
    rep = FR.report(env["work"], env["task"], out)
    assert rep["label"] == "ok" and rep["stage"] == "direct"          # stop_after=direct run
    assert os.path.isfile(out) and os.path.isfile(out[:-3] + ".json")
    FX.w(os.path.join(env["work"], "verdict", "optimize.json"),
         {"ok": False, "stage": "optimize", "status": "rejected", "problems": ["walkback: none passed"]})
    rep = FR.report(env["work"], env["task"], out)
    assert rep["label"] == "failed" and rep["stage"] == "optimize"
    FX.w(os.path.join(env["work"], "verdict", "final.json"), {"ok": True, "stage": "final", "problems": [],
                                                              "kernel_src_sha": env["sha"]})
    rep = FR.report(env["work"], env["task"], out)
    assert rep["label"] == "ok" and rep["stage"] == "final" and rep["kernel_src_sha"] == env["sha"]
    v = rep["verdicts"]["final"]
    assert v["sha256"] == FX_sha(os.path.join(env["work"], "verdict", "final.json"))
    FX.w(os.path.join(env["work"], "verdict", "direct.json"), {"ok": False, "blocked": True, "stage": "direct",
                                                               "problems": ["blocked: no probe sequences"]})
    assert FR.report(env["work"], env["task"], out)["label"] == "blocked"


def FX_sha(p):
    import hashlib
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def test_final_report_none_and_ut_fail(tmp_path):
    work, task = tmp_path / "w", tmp_path / "t"
    assert FR.label_of({})[0] == "none"
    FX.w(str(task / "verdict" / "ut.json"), {"ok": False, "problems": ["R1 FAIL"]})
    v, _ = FR.collect(str(work), str(task))
    assert FR.label_of(v)[:2] == ("failed", "ut")


def test_tools_cli_help_runs():
    for t in ("optimize_task.py", "pack_handback.py", "final_report.py"):
        p = subprocess.run([sys.executable, "-B", os.path.join(TOOLS, t), "--help"], capture_output=True, text=True,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        assert p.returncode == 0, p.stderr
