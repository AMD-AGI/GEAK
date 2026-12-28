"""Integration (CPU): the real cold chain for the Contract -- lock, verify in a FRESH interpreter running the real
stage judges (ref_lib.check_refs -> tol_rule.calibrate -> contract_finish.finish) on the CPU fake task of
contract_fake.py; then the verdict's meta_patch is what a task copy must carry (O-5)."""
import hashlib
import json
import os

import contract_fake as CFK
import cold_verify as cv
from conftest import JUDGE


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def _freeze(task, ut_man):
    files, dirs = cv.ut_locked_set(task)
    snap = os.path.join(task, "verdict", "ut.snapshot")
    cv.farm(task, list(files), snap, readonly=False)
    for d in dirs:
        os.makedirs(os.path.join(snap, d), exist_ok=True)
        sub = cv.stage_files(os.path.join(task, d), exclude=())
        cv.farm(os.path.join(task, d), list(sub), os.path.join(snap, d), readonly=False)
    ip = os.path.join(task, "verdict", "ut.inputs.json")
    json.dump({"schema": cv.SCHEMA_INPUTS, "files": files, "dirs": dirs,
               "env": {"gpu_ids": "0", "regime_env": {}, "pythonpath": ""}}, open(ip, "w"))
    json.dump({"ok": True, "judge_signed": True, "judge_manifest_sha": _sha(ut_man), "inputs_sha": _sha(ip)},
              open(os.path.join(task, "verdict", "ut.json"), "w"))


def test_contract_cold_chain_real_judges(tmp_path, monkeypatch):
    ut_man = tmp_path / "ut_manifest.json"
    ut_man.write_text(json.dumps({"schema": "mk.judge_manifest/1", "runtime": [], "files": {}}))
    files = {f"judge/{n}": _sha(os.path.join(JUDGE, n)) for n in sorted(os.listdir(JUDGE))
             if n.endswith(".py") or n == "CONSTANTS.json"}
    man = tmp_path / "la_manifest.json"
    man.write_text(json.dumps({"schema": "mk.judge_manifest/1", "files": files, "accepts_ut_manifest": [_sha(ut_man)],
                               "signed": {"by": "test", "status": "PINNED"}}))
    monkeypatch.setattr(cv, "MANIFEST", str(man))
    monkeypatch.setattr(cv, "UT_MANIFEST", str(ut_man))
    monkeypatch.setenv("MK_VERIFY_SCRATCH", str(tmp_path / "scratch"))
    task = CFK.make_task(str(tmp_path / "eval" / "layers"))
    _freeze(task, str(ut_man))
    work = str(tmp_path / "eval" / "mk" / "fake")
    CFK.make_contract(work)
    cv.lock("contract", work, task, "0")
    code, v = cv.verify("contract", work, lease=False)
    assert code == 0, (v.get("problems"), (v.get("traceback") or "")[-3000:])
    assert v["ok"] and v["judge_error"] is False and v["meta_patch"]["tol"] == v["layer_tol"] > 0
    meta = json.load(open(os.path.join(task, "meta.json")))
    patched = cv._json(os.path.join(task, "meta.json"))
    import contract_finish
    patched = contract_finish.apply_meta_patch(meta, v["meta_patch"])
    assert patched["tol"] == v["layer_tol"] and patched["numerics"]["layer_tol"] == v["layer_tol"]
    assert json.load(open(os.path.join(task, "meta.json"))) == meta          # O-5: the frozen task is never written
    assert cv.check_only("contract", work)["ok"]
