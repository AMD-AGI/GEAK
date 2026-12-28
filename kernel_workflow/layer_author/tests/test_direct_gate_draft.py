"""MKDRAFT-4 (DRAFTER_DESIGN 4 / 7): the direct gate's phase support for a DRAFTER task (draft_extend /
draft_decode, with its facts/draft.json, never mixed with decode / target_verify) and the draft case sigs
(de_r{R}q{Q}_ctx.. / dd_r{R}_ctx..) in the per-phase hollow / census accounting. Target tasks unchanged."""
import os

import pytest

import direct_fakes as F


@pytest.fixture
def dg():
    with F.judge_modules() as m:
        yield m[0]


def _task(root, phases, facts=()):
    t = F.make_task(str(root), phases=phases)
    for f in facts:
        F.write(os.path.join(t, "facts", f), "{}\n")
    return t


def test_drafter_task_needs_facts_draft(dg, tmp_path):
    t = _task(tmp_path / "a", ("draft_extend", "draft_decode"))
    assert dg.phase_supported(t, {}, "x") == [
        "phase_supported: x: the task declares ['draft_extend', 'draft_decode'] without facts/draft.json"]
    t2 = _task(tmp_path / "b", ("draft_extend", "draft_decode"), facts=("draft.json",))
    res = {}
    assert dg.phase_supported(t2, res, "x") == [] and res["phases"] == ["draft_extend", "draft_decode"]
    t3 = _task(tmp_path / "c", ("draft_decode",), facts=("draft.json",))
    assert dg.phase_supported(t3, {}, "x") == []


def test_drafter_task_never_mixes_target_phases(dg, tmp_path):
    for i, ph in enumerate((("draft_extend", "decode"), ("draft_decode", "target_verify"))):
        t = _task(tmp_path / str(i), ph, facts=("draft.json", "verify.json"))
        p = dg.phase_supported(t, {}, "x")
        assert len(p) == 1 and "the drafter is a separate task" in p[0], p
    t = _task(tmp_path / "p", ("draft_extend", "prefill"), facts=("draft.json",))
    assert dg.phase_supported(t, {}, "x") == [
        "phase_supported: x: phase(s) ['prefill'] are not supported (only ['draft_extend', 'draft_decode'] in a "
        "drafter task)"]


def test_target_tasks_unchanged(dg, tmp_path):
    t = _task(tmp_path / "a", ("decode", "prefill"))
    assert dg.phase_supported(t, {}, "x") == [
        "phase_supported: x: phase(s) ['prefill'] are not supported (only ['decode', 'target_verify'])"]
    t = _task(tmp_path / "b", ("decode", "target_verify"))
    assert dg.phase_supported(t, {}, "x") == [
        "phase_supported: x: the task declares target_verify without facts/verify.json"]
    t = _task(tmp_path / "c", ("decode", "target_verify"), facts=("verify.json",))
    res = {}
    assert dg.phase_supported(t, res, "x") == [] and res["phases"] == ["decode", "target_verify"]
    t = _task(tmp_path / "d", ("decode",))
    res = {}
    assert dg.phase_supported(t, res, "x") == [] and res == {}
    # a target-phase task naming a draft phase is a drafter-mix: refused, never admitted as a target task
    t = _task(tmp_path / "e", ("decode", "draft_decode"), facts=("draft.json",))
    assert "the drafter is a separate task" in dg.phase_supported(t, {}, "x")[0]


def test_draft_sigs_have_their_phase(dg):
    for name, ph in (("de_r2q6_ctx1024", "draft_extend"), ("seq[0]:de_r1q6_ctx8192_mix", "draft_extend"),
                     ("dd_r4_ctx1024", "draft_decode"), ("random[1]:dd_r1_ctx8192", "draft_decode"),
                     ("w4_ctx1024", "decode"), ("tv_r1q3_ctx1024", "target_verify"), ("fresh3", "decode"),
                     ("output_independence", None), ("ddx_r4_ctx1", None)):
        assert dg.case_phase(name) == ph, name
    assert dg.case_regime({"sig": "dd_r4_ctx1024"}) == "draft_decode"
    assert dg.case_regime({"sig": "de_r1q6_ctx1024"}) == "draft_extend"
    assert dg.case_regime({"sig": "w4_ctx1024"}) == "decode"
    assert dg.case_regime({"sig": "tv_r1q3_ctx1"}) == "target_verify"
    assert dg.case_regime({"sig": "dd_r4_ctx1024", "regime": "x"}) == "x"


def test_hollow_accounting_sees_draft_cases(dg, tmp_path):
    """A drafter's hollow leg: every draft phase needs a failing case (a draft_decode left native still PASSes)."""
    log = tmp_path / "hollow.log"
    log.write_text('CORRECTNESS_REPORT: [{"case": "de_r1q6_ctx1024", "correct": false}, '
                   '{"case": "seq[0]:dd_r1_ctx1024", "correct": true}]\n')
    p = dg.hollow_phase_problems({"correctness": "FAIL", "log": str(log)}, ["draft_extend", "draft_decode"],
                                 "the kernel")
    assert len(p) == 1 and "every draft_decode case still PASS" in p[0], p
    log.write_text('CORRECTNESS_REPORT: [{"case": "de_r1q6_ctx1024", "correct": false}, '
                   '{"case": "dd_r1_ctx1024", "correct": false}]\n')
    assert dg.hollow_phase_problems({"correctness": "FAIL", "log": str(log)}, ["draft_extend", "draft_decode"],
                                    "the kernel") == []
