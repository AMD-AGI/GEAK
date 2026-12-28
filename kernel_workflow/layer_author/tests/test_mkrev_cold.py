"""MKREV (2026-12-22) process-control fixes of the cold chain, CPU only: transitive upstream chain (MKREV-1), no
verdict when the lock is replaced mid-verify (MKREV-2), the lock records the bytes it copied (MKREV-3), the walkback
--max cap (MKREV-4), and final_report.confirm (the driver's ok re-checked from the verdict files)."""
import json
import os
import sys

import pytest

from conftest import LA
import cold_verify as cv
from test_cold_verify import Runner, _contract_ok, _direct_ws, _w, env  # noqa: F401  (env is a fixture)

sys.path.insert(0, os.path.join(LA, "skills", "layer-optimize", "tools"))
import final_report as FR  # noqa: E402


def _direct_ok(env, tag="r0", body=None):
    cv.lock("direct", env["work"], env["task"], "0,1", tag=tag)
    code, v = cv.verify("direct", env["work"], tag=tag, runner=Runner(
        body or {"ok": True, "problems": [], "kernel_src_sha": f"sha_{tag}", "speedup": 1.2}))
    assert code == 0, v
    cv.accept_direct(env["work"], tag)


def _optimize(env, status="rejected"):
    lane = os.path.join(str(env["tmp"]), "lane_ws")
    _w(os.path.join(lane, "kernel_src", "mk_full.py"), "K = 9\n")
    cv.lock("optimize", env["work"], env["task"], "0,1", lane_ws=lane, max_n=2)
    code, v = cv.verify("optimize", env["work"], runner=Runner({"problems": [], "status": status, "winner": None}))
    return code, v


def test_stale_optimize_never_feeds_final(env):
    """MKREV-1: an optimize verdict judged on an earlier direct must not reach final (resume with budget 0 / a lane
    that failed left verdict/optimize.json of the old chain on disk)."""
    _contract_ok(env)
    _direct_ws(env)
    _direct_ok(env, "r0")
    _optimize(env)
    _direct_ok(env, "r1")                               # Direct re-run and re-accepted; optimize.json is stale
    _w(os.path.join(env["work"], "handback", "support.json"), {})
    with pytest.raises(cv.ColdError) as e:
        cv.lock("final", env["work"], env["task"], "0,1")
    assert e.value.code == cv.EXIT_CHANGED and "UPSTREAM_STALE: verdict/optimize.json" in str(e.value)


def test_fresh_optimize_feeds_final(env):
    _contract_ok(env)
    _direct_ws(env)
    _direct_ok(env, "r0")
    _optimize(env)
    _w(os.path.join(env["work"], "handback", "support.json"), {})
    assert cv.lock("final", env["work"], env["task"], "0,1")["upstream"]["optimize"]


def test_relock_during_verify_writes_no_verdict(env):
    """MKREV-2: a verify whose lock was replaced while it ran (orphan / concurrent writer) writes nothing."""
    cv.lock("contract", env["work"], env["task"], "0,1")

    def relock(a, cwd):
        _w(os.path.join(env["work"], "contract", "stages.json"), {"stages": [], "x": 1})
        cv.lock("contract", env["work"], env["task"], "0,1")
    with pytest.raises(cv.ColdError) as e:
        cv.verify("contract", env["work"], runner=Runner({"ok": True, "problems": []}, see=relock))
    assert e.value.code == cv.EXIT_CHANGED
    assert not os.path.exists(os.path.join(env["work"], "verdict", "contract.json"))


def test_lock_records_the_copied_bytes(env, monkeypatch):
    """MKREV-3: a live write between the listing and the copy no longer leaves a snapshot that differs from its
    record (verify would refuse it as INPUTS_CHANGED); the record is what was copied."""
    real = cv.farm
    live = os.path.join(env["work"], "contract", "ref_stages.py")

    def racing_farm(src_root, files, dest, **kw):
        _w(live, "def LAYER(S): return 2  # written by a concurrent agent after the listing\n")
        return real(src_root, files, dest, **kw)
    monkeypatch.setattr(cv, "farm", racing_farm)
    inputs = cv.lock("contract", env["work"], env["task"], "0,1")
    assert not cv.check_inputs(env["work"], "contract", None, inputs)
    snap = os.path.join(env["work"], "verdict", "contract.snapshot", "contract", "ref_stages.py")
    assert inputs["files"]["contract/ref_stages.py"] == cv.sha256_file(snap)


def test_walkback_max_is_capped(env):
    """MKREV-4: --max may lower the walkback depth, never raise it above OPTIMIZE_WALKBACK_MAX."""
    _contract_ok(env)
    _direct_ws(env)
    _direct_ok(env, "r0")
    lane = os.path.join(str(env["tmp"]), "lane_ws")
    _w(os.path.join(lane, "kernel_src", "mk_full.py"), "K = 9\n")
    inp = cv.lock("optimize", env["work"], env["task"], "0,1", lane_ws=lane, max_n=50)
    assert inp["params"]["max_n"] == int(cv.C["OPTIMIZE_WALKBACK_MAX"])
    inp = cv.lock("optimize", env["work"], env["task"], "0,1", lane_ws=lane, max_n=1)
    assert inp["params"]["max_n"] == 1


def test_final_report_confirm(env):
    """layer_author.js returns ok only when final_report.confirm (the judge's check-only) agrees."""
    _contract_ok(env)
    assert FR.confirm(env["work"], env["task"], "contract")["ok"]
    assert not FR.confirm(env["work"], env["task"], "direct")["ok"]         # no accepted direct verdict
    _direct_ws(env)
    _direct_ok(env, "r0")
    assert FR.confirm(env["work"], env["task"], "direct")["ok"]
    assert FR.confirm(env["work"], env["task"], "ut")["ok"]
    c = FR.confirm(env["work"], env["task"], "handback")
    assert not c["ok"] and "final" in c["detail"]
    assert FR.confirm(env["work"], env["task"], "optimize")["ok"]           # budget 0 / rejected: the direct seed
    p = os.path.join(env["work"], "verdict", "direct.json")                  # a forged / edited verdict
    v = json.load(open(p))
    os.chmod(p, 0o644)
    _w(p, dict(v, speedup=9.9))
    assert not FR.confirm(env["work"], env["task"], "direct")["ok"]


def test_final_report_cli_records_confirmation(env):
    _contract_ok(env)
    out = os.path.join(env["work"], "final_report.md")
    rc = FR.main(["--work", env["work"], "--task", env["task"], "--out", out, "--label", "ok", "--stage", "contract"])
    rep = json.load(open(out[:-3] + ".json"))
    assert rc == 0 and rep["confirmed"] == {"stage": "contract", "ok": True, "detail": ""}
    FR.main(["--work", env["work"], "--task", env["task"], "--out", out, "--label", "failed", "--stage", "direct"])
    assert json.load(open(out[:-3] + ".json"))["confirmed"] is None
