"""MKDRAFT5 review MINOR-1: a chain_base declaration is only as strong as the recorded chain_step. The chain steps of a
draft_decode case must follow the plan's cycle layout -- the case starts at chain step 1, each next step is the next
chain step with the SAME seq_lens (chain_base: P_r + a_r is constant along a cycle), and a new cycle (chain step 1)
starts only after the previous one ran its whole chain. Without this, decode steps recorded as all chain step 1 with
seq_lens == positions (a prefix_excl_q-like capture) passed as chain_base."""
import importlib.util
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "judge"))
import draft_fixture as DF  # noqa: E402
import ut_gates as U  # noqa: E402

_spec = importlib.util.spec_from_file_location("_t_dslpp", os.path.join(HERE, "test_draft_seq_lens_per_phase.py"))
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)


@pytest.fixture()
def world():
    M = U._mt()
    meta = DF.meta(M)
    return meta, M, T.ca4_steps(meta, M), T.body_with(meta, M, T.CA4)


def _dec(st, case):
    return [s for s in st["steps"] if s["phase"] == "draft_decode" and s["case"] == case]


def test_plan_layout_accepted(world):
    meta, M, st, body = world
    assert U.draft_steps_problems(st, meta, M, body) == []


def test_all_chain_step_one_refused(world):
    meta, M, st, body = world
    for s in st["steps"]:
        if s["phase"] == "draft_decode":
            s["chain_step"] = 1
            s["seq_lens"] = list(s["positions"])          # pos - 1 + 1: each step alone passes chain_base
    probs = U.draft_steps_problems(st, meta, M, body)
    assert any("chain step" in p and "cycle" in p for p in probs), probs


def test_chain_step_jump_refused(world):
    meta, M, st, body = world
    s = _dec(st, "dd_r1_ctx8192")[2]
    s["chain_step"] = 4
    s["seq_lens"] = [p - 4 + 1 for p in s["positions"]]
    probs = U.draft_steps_problems(st, meta, M, body)
    assert any("chain step" in p for p in probs), probs


def test_seq_lens_must_stay_along_a_cycle(world):
    meta, M, st, body = world
    s = _dec(st, "dd_r4_ctx1024")[1]
    s["positions"] = [p + 1 for p in s["positions"]]
    s["seq_lens"] = [x + 1 for x in s["seq_lens"]]      # chain_base of the shifted positions: consistent alone
    probs = U.draft_steps_problems(st, meta, M, body)
    assert any("along its cycle" in p for p in probs), probs
