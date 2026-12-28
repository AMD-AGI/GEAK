"""M2-1 (Module B I-3): ``mkut.py margin`` -- the Contract's margin rerun on a scratch copy (CPU, fake verify)."""
import json
import os

import pytest

import ut_gates


def _meta(tol):
    return {"tol": tol, "random_draws": 64, "numerics": {"baseline_noise": {"max_rel_err": 0.0}}}


def _d10(rep):
    return [e for e in rep.errors if "D-10: the OLD freeze default" in e]


def test_freeze_tol_cap_applies_at_freeze(tmp_path):
    rep = ut_gates.Report()
    ut_gates.check_meta(str(tmp_path), _meta(0.05), rep)
    assert _d10(rep)


def test_margin_mode_drops_only_the_freeze_cap(tmp_path):
    rep = ut_gates.Report()
    ut_gates.MARGIN_MODE[0] = True
    try:
        ut_gates.check_meta(str(tmp_path), _meta(0.05), rep)
    finally:
        ut_gates.MARGIN_MODE[0] = False
    assert not _d10(rep)


def test_verify_margin_static_fail_returns_report(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps(_meta(0.05)))
    body = ut_gates.verify(str(tmp_path), gpu_ids="0", controls=[], margin=True, static_only=True)
    assert isinstance(body.get("report"), dict)
    assert set(("ok", "errors", "warnings")) <= set(body["report"])
    assert not [e for e in body["report"]["errors"] if "D-10: the OLD freeze default" in e]
    assert ut_gates.MARGIN_MODE[0] is False


def _mkut():
    import importlib.util
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location("mkut_under_test", os.path.join(here, "mkut.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_margin_cli_writes_old_report_keys(tmp_path, monkeypatch):
    m = _mkut()
    seen = {}

    def fake_verify(task, *, gpu_ids, controls, margin):
        seen.update(task=task, gpu_ids=gpu_ids, controls=controls, margin=margin)
        return {"ok": False, "no_verdict": False, "report": {
            "ok": False, "errors": ["task control x: ..."], "warnings": [],
            "task_controls": {"x": {"checks": ["eager"], "incomplete": None, "case_errors": {}, "verdict": "ok"}}}}
    monkeypatch.setattr(m.CV, "selfcheck", lambda: (0, [], {}))
    out = tmp_path / "rep.json"
    assert m.margin(str(tmp_path), "0,1", str(out), verify=fake_verify) == 0
    rep = json.loads(out.read_text())
    assert seen == {"task": str(tmp_path), "gpu_ids": "0,1", "controls": [], "margin": True}
    assert rep["task_controls"]["x"]["checks"] == ["eager"] and rep["no_verdict"] is False


def test_margin_cli_no_verdict_exit3(tmp_path, monkeypatch):
    m = _mkut()
    monkeypatch.setattr(m.CV, "selfcheck", lambda: (0, [], {}))
    out = tmp_path / "rep.json"
    rc = m.margin(str(tmp_path), "0", str(out), verify=lambda *a, **k: {
        "no_verdict": True, "no_verdict_reason": "timing contended", "report": {"ok": False, "errors": []}})
    assert rc == 3 and json.loads(out.read_text())["no_verdict_reason"] == "timing contended"


def test_margin_cli_tampered_exit4(tmp_path, monkeypatch):
    m = _mkut()
    monkeypatch.setattr(m.CV, "selfcheck", lambda: (4, ["JUDGE_TAMPERED: x"], None))
    assert m.margin(str(tmp_path), "0", str(tmp_path / "r.json"), verify=lambda *a, **k: {}) == 4
    assert not (tmp_path / "r.json").exists()
