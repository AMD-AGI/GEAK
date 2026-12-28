"""MKREV-5 (N-5 made checkable): contract_finish validates CONTRACT/native_check.json (missing = warning; stale /
inconsistent / over-tol without residual = problem) and the layer-contract tool records it (CPU)."""
import json
import os
import subprocess
import sys

import contract_finish as CF
import contract_fake as CFK
import ref_lib as RL
import tol_rule as TR
from conftest import LA

TOOL = os.path.join(LA, "skills", "layer-contract", "tools", "native_check.py")
sys.path.insert(0, os.path.dirname(TOOL))
import native_check as NC  # noqa: E402


def _finish(tmp_path):
    task = CFK.make_task(str(tmp_path))
    c = CFK.make_contract(str(tmp_path))
    chk = RL.check_refs(task, c)
    cal = TR.calibrate(task, c, chk, gpu_ids="0", work=str(tmp_path / "w"), kut="/nonexistent")
    return c, (lambda: CF.finish(task, c, chk, cal))


def _sid(c):
    return RL.stage_list(json.load(open(os.path.join(c, "stages.json"))))[0]["id"]


def test_missing_is_a_warning_only(tmp_path):
    c, fin = _finish(tmp_path)
    body = fin()
    assert body["ok"], body["problems"]
    assert any(w.startswith("N-5: no native_check.json") for w in body["warnings"])
    assert body["records"]["native_check"] == {"present": False}


def test_recorded_ok_passes(tmp_path):
    c, fin = _finish(tmp_path)
    NC.record(c, _sid(c), 8, 1e-4, 1e-2)
    body = fin()
    assert body["ok"], body["problems"]
    assert not [w for w in body["warnings"] if w.startswith("N-5")]


def test_over_tol_needs_residual(tmp_path):
    c, fin = _finish(tmp_path)
    NC.record(c, _sid(c), 8, 5e-2, 1e-2)
    body = fin()
    assert not body["ok"] and any("no residual is recorded" in p for p in body["problems"])
    NC.record(c, _sid(c), 8, 5e-2, 1e-2, residual="captured provider rounds twice; bounded by the derived tol")
    body = fin()
    assert body["ok"], body["problems"]
    assert any("residual native/reference disagreement" in w for w in body["warnings"])


def test_stale_and_inconsistent_records_are_problems(tmp_path):
    c, fin = _finish(tmp_path)
    NC.record(c, _sid(c), 8, 1e-4, 1e-2)
    with open(os.path.join(c, "ref_stages.py"), "a") as fh:
        fh.write("\n# edited after the native check\n")
    assert any("another ref_stages.py" in p for p in fin()["problems"])
    doc = {"schema": NC.SCHEMA, "ref_stages_sha": NC._sha(os.path.join(c, "ref_stages.py")),
           "stages": {_sid(c): {"draws": 0, "max_err": 1.0, "tol": 0.5, "ok": True}, "nope": {}}}
    json.dump(doc, open(os.path.join(c, "native_check.json"), "w"))
    probs = fin()["problems"]
    assert any("draws must be" in p for p in probs) and any("contradicts" in p for p in probs)
    assert any("nope: not a stage" in p for p in probs)


def test_tool_cli(tmp_path):
    c, _ = _finish(tmp_path)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-B", TOOL, "record", "--contract", c, "--stage", _sid(c), "--draws", "4",
                        "--max-err", "0.001", "--tol", "0.01"], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    r = subprocess.run([sys.executable, "-B", TOOL, "check", "--contract", c], capture_output=True, text=True, env=env)
    assert r.returncode == 0 and "NATIVE_CHECK: OK" in r.stdout, r.stdout + r.stderr
