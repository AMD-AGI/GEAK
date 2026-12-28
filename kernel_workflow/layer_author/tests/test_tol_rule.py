"""tol_rule (calibrate) CPU tests: judge_specs §3 / test_plan §3 (+ G-1, G-6, G-8, S-24, S-25)."""
import json
import math
import os

import pytest

import contract_fake as CFK
import ref_lib as RL
import tol_rule as TR

FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "contract", "T11")


def _j(name):
    with open(os.path.join(FIX, name)) as fh:
        return json.load(fh)


def test_rule_min_derived():
    assert TR.calibration(0.01, 0.1, 0.0, None)["layer_tol"] == 0.01


def test_rule_measured():
    assert math.isclose(TR.calibration(1.0, 0.002, 0.001, None)["layer_tol"], 0.008)


def test_rule_noise_floor():
    assert math.isclose(TR.calibration(1.0, 0.0001, 0.001, None)["layer_tol"], 0.004)


def test_nonpositive_tol_is_problem():
    c = TR.calibration(1.0, 0.0, 0.0, None)
    assert not c["ok"] and "not positive" in c["problems"][0]


def test_margin_proven_when_3tol_le_recorded():
    assert TR.calibration(1.0, 0.001, 0.0, 0.02)["margin_proven"]
    assert not TR.calibration(1.0, 0.01, 0.0, 0.02)["margin_proven"]


def test_offline_margin_matches_old():
    """S2 regression on T11 (OLD t6b tier-0 calibrate, offline path): same layer_tol, same caught set."""
    cal, meta = _j("calibration.json"), _j("task_meta_pre_contract.json")
    d = cal["derivation"]
    c = TR.calibration(d["derived"], d["measured"], d["noise"], meta["tol"])
    assert round(c["layer_tol"], 6) == round(cal["layer_tol"], 6)
    nm = meta["numerics"]
    fresh = TR.fresh_tol_at(c["margin_tol"], dict(nm, layer_tol_derivation=c["derivation"]))
    caught, weak = TR.offline_margin(TR.offline_records(meta), c["margin_tol"], fresh=fresh)
    assert caught == cal["caught_at_margin"] and weak == {}


def test_fresh_tol_g1():
    """G-1: fresh steps judged at min(derived, FRESH_TOL_X x tol) (OLD cases_vllm.fresh_tol), not the layer tol."""
    assert TR.FRESH_TOL_X == 4.0
    assert math.isclose(TR.fresh_tol_at(0.01, {"layer_tol_derivation": {"derived": 1.0}}), 0.04)
    assert TR.fresh_tol_at(0.1, {"layer_tol_derivation": {"derived": 0.2}}) == 0.2
    rec = {"case_errors": {"sequence": {"seq[1]:fresh1": 0.03, "c0": 0.005}}}
    assert TR.control_at(rec, 0.01, fresh=0.04)[0] == []           # 0.03 < fresh 0.04; 0.005 < 0.01
    assert TR.control_at(rec, 0.01, fresh=None)[0] == ["sequence"]  # without G-1 the fresh step would fail


def test_weak_control_fails():
    rec = {"w": {"case_errors": {"eager": {"c0": 0.001}}}}
    caught, weak = TR.offline_margin(rec, 0.03)
    assert caught == {} and "w" in weak
    p = TR.weak_problems(weak, 0.03)
    assert p and p[0].startswith("control w: no check catches it")


def test_per_output_stricter_only():
    po = TR.per_output_tol(1.0, {"branch": 0.001, "residual": 0.0001}, 0.0, 0.004)
    assert po["proof"] and all(o["effective_tol"] <= 0.004 for o in po["outputs"].values())
    assert all(v >= 1.0 for v in po["out_scale"].values())


def test_margin_rerun_reads_task_controls_report():
    rep = {"ok": False, "errors": ["task control a: ...", "timing x"],
           "task_controls": {"a": {"checks": ["eager", "sequence"], "incomplete": None},
                             "b": {"checks": [], "incomplete": None, "why": "passed",
                                   "case_errors": {"eager": {"c1": 0.01}}}}}
    caught, weak, other = TR.margin_verdicts(rep)
    assert caught == {"a": ["eager", "sequence"]} and set(weak) == {"b"} and other == ["timing x"]


def test_g6_control_leg_without_correctness_line_is_not_caught():
    """G-6: a control whose leg ended without a verdict (incomplete) is never counted caught."""
    rep = {"task_controls": {"a": {"checks": ["eager"], "incomplete": "no CORRECTNESS line (leg ended)"}}}
    caught, weak, _ = TR.margin_verdicts(rep)
    assert caught == {} and "a" in weak


def test_judge_options_default_on_cannot_be_turned_off():
    o = TR.judge_options({"judge_options": {"tv_record": False, "derived_checked": False, "per_output_tol": True}})
    assert o["tv_record"] and o["derived_checked"] and o["per_output_tol"] and not o["optimize_full_gate"]


def test_margin_rerun_never_touches_task(tmp_path):
    task = CFK.make_task(str(tmp_path))
    before = CFK.tree_state(task)
    kut = CFK.make_fake_kut(str(tmp_path), {"ok": True, "errors": [], "task_controls": {
        "ctl_a": {"checks": ["eager"], "incomplete": None}}})
    ok, line, rep = TR.margin_rerun(task, 0.06, str(tmp_path / "rep.json"), gpu_ids="0", kut=kut,
                                    work=str(tmp_path / "work"))
    assert CFK.tree_state(task) == before
    assert rep["seen_meta"]["tol"] == 0.06 and "negative_controls" not in rep["seen_meta"]["numerics"]
    assert rep["seen_task"].startswith(str(tmp_path / "work")) and ok and line.startswith("MKUT_MARGIN")


def test_margin_rerun_no_verdict_raises(tmp_path):
    task = CFK.make_task(str(tmp_path))
    kut = CFK.make_fake_kut(str(tmp_path), {"ok": False, "no_verdict": True, "errors": []})
    with pytest.raises(Exception) as e:
        TR.margin_rerun(task, 0.06, str(tmp_path / "r.json"), gpu_ids="0", kut=kut, work=str(tmp_path / "w"))
    assert type(e.value).__name__ == "NoVerdict"


def test_calibrate_proven_path(tmp_path):
    task, c = CFK.make_task(str(tmp_path)), CFK.make_contract(str(tmp_path))
    chk = RL.check_refs(task, c)
    cal = TR.calibrate(task, c, chk, gpu_ids="0", work=str(tmp_path / "w"), kut="/nonexistent")
    assert cal["ok"], cal["problems"]
    assert cal["margin_path"] == "proven" and cal["binding_term"] == "measured"
    assert math.isclose(cal["layer_tol"], 4 * cal["derivation"]["measured"])


def test_calibrate_does_not_rerecord(tmp_path):
    """S-25: no write of numerics.negative_controls / controls.json anywhere in the task; the rerun path runs on a
    scratch copy (fake KUT)."""
    task = CFK.make_task(str(tmp_path))
    c = CFK.make_contract(str(tmp_path), eps=0.005, layer_derived=0.01, stage_tol=0.01)
    before = CFK.tree_state(task)
    kut = CFK.make_fake_kut(str(tmp_path), {"ok": False, "errors": ["task control ctl_a: caught"],
                                            "task_controls": {"ctl_a": {"checks": ["eager"], "incomplete": None}}})
    chk = RL.check_refs(task, c)
    cal = TR.calibrate(task, c, chk, gpu_ids="0", work=str(tmp_path / "w"), kut=kut)
    assert cal["margin_path"] == "rerun" and cal["ok"], cal["problems"]
    assert cal["caught_at_margin"] == {"ctl_a": ["eager"]}
    assert CFK.tree_state(task) == before


def test_calibrate_weak_control_g8_detail(tmp_path):
    task = CFK.make_task(str(tmp_path))
    c = CFK.make_contract(str(tmp_path), eps=0.005, layer_derived=0.01, stage_tol=0.01)
    kut = CFK.make_fake_kut(str(tmp_path), {"ok": True, "errors": [], "task_controls": {"ctl_a": {
        "checks": [], "incomplete": None, "ok": True, "why": "a wrong candidate PASSED",
        "case_errors": {"eager": {"c0": 0.001}}}}})
    chk = RL.check_refs(task, c)
    cal = TR.calibrate(task, c, chk, gpu_ids="0", work=str(tmp_path / "w"), kut=kut)
    assert not cal["ok"] and "ctl_a" in cal["weak_controls"]
    w = cal["weak_controls"]["ctl_a"]
    assert w["binding_term"] == "derived" and w["missed_at"] == ["margin_tol"]
    assert "binding term of layer_tol: derived" in cal["problems"][0]
