"""MKDRAFT5-2 (runbook section 8 gap 1, MKDRAFT4-3): a task whose meta already holds a control record
(``meta.numerics.negative_controls``) must be able to RE-RECORD when its control SET changed (new controls rendered,
e.g. plan_controls adding tv_block_*), through ``mkut run --from controls`` (tools/run_ut.controls_record), without
weakening anything:

* an unchanged control set is held to ``same_caught_set`` exactly as before;
* a control in the old record (caught or below_tol) must still be there with the same checks and clear tol (a
  previously caught control never drops out silently, also when it is no longer rendered);
* every NEW control must be caught (not below_tol) and clear tol (J-F5 categories still run before, unchanged);
* only the freeze path (controls_record) re-records; the cold verify (``ut_gates.verify``) keeps same_caught_set.
Fails on 80489511 (record_controls refuses every new control before controls_record can re-record)."""
import importlib.util
import json
import os
import sys
import types

import pytest

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JUDGE = os.path.join(LAYER, "judge")
sys.path.insert(0, JUDGE)
import ut_gates as U  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


CT = _load("_t_rerec_controls", os.path.join(JUDGE, "controls.py"))
TOL = 0.02


def ctl(err, checks=("eager",), **kw):
    return dict({"min_failing_err": err, "checks": list(checks), "bug": "b", "case_errors": {},
                 "nonfinite_cases": {}}, **kw)


OLD = {"negative_controls": {"a": ctl(0.5), "b": ctl(0.3, ("eager", "sequence"))},
       "below_tol_controls": {"small": {"max_rel_err": 0.001, "bug": "b", "why": "w"}}}


def verdict(nc, bt=None):
    return {"negative_controls": nc, "below_tol_controls": bt if bt is not None else dict(OLD["below_tol_controls"])}


def test_unchanged_set_is_same_caught_set():
    ran = {"a", "b", "small"}
    v = verdict({"a": ctl(0.4), "b": ctl(0.31, ("eager", "sequence"))})
    assert CT.rerecord_problems(OLD, v, ran, TOL) == CT.same_caught_set(OLD, v, TOL) == []
    v2 = verdict({"a": ctl(0.4, ("random",)), "b": ctl(0.01, ("eager", "sequence"))})
    assert CT.rerecord_problems(OLD, v2, ran, TOL) == CT.same_caught_set(OLD, v2, TOL) != []


def test_new_caught_controls_re_record():
    ran = {"a", "b", "small", "tv_block_pos0", "tv_block_skip_last_slot"}
    v = verdict({"a": ctl(0.4), "b": ctl(0.31, ("eager", "sequence")), "tv_block_pos0": ctl(0.05),
                 "tv_block_skip_last_slot": ctl(0.32, ("sequence",))})
    assert CT.same_caught_set(OLD, v, TOL) != []                  # today: refused (the runbook 8 blocker)
    assert CT.rerecord_problems(OLD, v, ran, TOL) == []


@pytest.mark.parametrize("edit,needle", [
    (lambda nc, bt: nc.pop("a"), "control a: caught in the meta record, not caught"),
    (lambda nc, bt: nc["b"].update(checks=["eager"]), "control b: failing checks differ"),
    (lambda nc, bt: nc["a"].update(min_failing_err=0.01), "control a: min_failing_err=0.01 does not clear tol"),
    (lambda nc, bt: bt.pop("small"), "below_tol controls differ"),
    (lambda nc, bt: nc.pop("tv_block_pos0"), "new control tv_block_pos0"),
    (lambda nc, bt: nc["tv_block_pos0"].update(min_failing_err=0.019), "control tv_block_pos0: min_failing_err=0.019"),
    (lambda nc, bt: (nc.pop("tv_block_pos0"), bt.update(tv_block_pos0={"max_rel_err": 0.01, "why": "w"})),
     "new control tv_block_pos0"),
])
def test_never_weaker(edit, needle):
    ran = {"a", "b", "small", "tv_block_pos0"}
    nc = {"a": ctl(0.4), "b": ctl(0.31, ("eager", "sequence")), "tv_block_pos0": ctl(0.05)}
    bt = dict(OLD["below_tol_controls"])
    edit(nc, bt)
    probs = CT.rerecord_problems(OLD, verdict(nc, bt), ran, TOL)
    assert any(needle in p for p in probs), probs


def test_old_control_no_longer_rendered_never_drops_out():
    ran = {"b", "small", "tv_block_pos0"}                          # "a" removed from controls/ while adding one
    v = verdict({"b": ctl(0.31, ("eager", "sequence")), "tv_block_pos0": ctl(0.05)})
    assert any("control a: caught in the meta record" in p for p in CT.rerecord_problems(OLD, v, ran, TOL))


class Rep:
    def __init__(self, tc):
        self.info, self.errors, self.gate = {"task_controls": tc}, [], None

    def err(self, m):
        self.errors.append(m)

    def warn(self, m):
        pass


def _tc():
    return {"a": {"verdict": "ok", "min_failing_err": 0.4, "checks": ["eager"], "bug": "b"},
            "b": {"verdict": "ok", "min_failing_err": 0.31, "checks": ["eager", "sequence"], "bug": "b"},
            "small": {"verdict": "ok", "below_tol": "w", "max_rel_err": 0.001, "bug": "b"},
            "tv_block_pos0": {"verdict": "ok", "min_failing_err": 0.05, "checks": ["eager"], "bug": "b"}}


def test_record_controls_rerecord_only_on_request(tmp_path):
    meta = {"tol": TOL, "numerics": json.loads(json.dumps(OLD))}
    rep = Rep(_tc())
    U.record_controls(str(tmp_path), meta, rep, CT)                 # the cold verify: unchanged rule
    assert any("tv_block_pos0: caught by verify, not in the meta record" in e for e in rep.errors)
    rep = Rep(_tc())
    U.record_controls(str(tmp_path), meta, rep, CT, rerecord=True)  # the freeze path
    assert rep.errors == [] and rep.info["rerecord_new_controls"] == ["tv_block_pos0"]
    tc = _tc()
    tc["a"]["checks"] = ["random"]
    rep = Rep(tc)
    U.record_controls(str(tmp_path), meta, rep, CT, rerecord=True)
    assert any("control a: failing checks differ" in e for e in rep.errors)


def test_run_gpu_forwards_rerecord_and_controls_record_asks_for_it(monkeypatch, tmp_path):
    import inspect
    assert inspect.signature(U.run_gpu).parameters["rerecord"].default is False
    RU = _load("_t_rerec_run_ut", os.path.join(LAYER, "tools", "run_ut.py"))
    seen = {}

    def fake_run_gpu(task, meta, rep, **kw):
        seen.update(kw)
    monkeypatch.setattr(RU, "_meta", lambda task: {"tol": TOL})
    import ut_gates
    monkeypatch.setattr(ut_gates, "run_gpu", fake_run_gpu)
    monkeypatch.setattr(ut_gates, "graph_regime", lambda task, meta: "eager")
    import controls
    monkeypatch.setattr(controls, "default_controls", lambda task, meta: [])
    monkeypatch.setattr(controls, "record_task_controls", lambda task, rep, into: {})
    assert RU.controls_record(str(tmp_path), "0,1") == 0
    assert seen.get("rerecord") is True
