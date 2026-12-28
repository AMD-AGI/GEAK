"""MKDRAFT5: the returned-top-k reference check (R5, ut_gates.topk_reference_problems) on a DRAFTER task.

The drafter's returned top-k is its seed (draft_replay_sglang: extra.topk_out, canonical sequence positions). A
draft_extend step holds R x Q token rows: row r*Q + j sits at position P_r + j and may select positions below
P_r + j + 1 (its own causal limit; the same rule as a target_verify step), recorded in extra.draft
{phase: draft_extend, q_per_req, prefix_lens}. A draft_decode step keeps the per-sequence rule (R rows, limit = the
step's seq_len). Before MKDRAFT5 the judge read an extend's R x Q rows by the per-sequence rule and refused every
drafter reference (rows != R); the new branch is exactly as strict as the target_verify one.
"""
import os
import sys

import pytest

torch = pytest.importorskip("torch")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "judge"))
import ut_gates as U  # noqa: E402


def _de_step(pre, q, width=16, rows=None, kv=None, phase="draft_extend"):
    n = rows if rows is not None else [p + j + 1 for p in pre for j in range(q)]
    pos = torch.full((len(n), width), -1, dtype=torch.int32)
    for r, k0 in enumerate(n):
        k = min(k0, width)
        pos[r, :k] = torch.arange(k0 - k, k0, dtype=torch.int32)
    return {"extra": {"topk_out": {"kind": "own", "positions": pos, "n_valid": (pos >= 0).sum(-1).tolist()},
                      "kv_window": [{"seq_len": s} for s in (kv or [p + q for p in pre])],
                      "draft": {"phase": phase, "q_per_req": q, "prefix_lens": list(pre)}}}


def _dd_step(seq, width=16):
    pos = torch.full((len(seq), width), -1, dtype=torch.int32)
    for r, n in enumerate(seq):
        k = min(n, width)
        pos[r, :k] = torch.arange(n - k, n, dtype=torch.int32)
    return {"extra": {"topk_out": {"kind": "own", "positions": pos}, "kv_window": [{"seq_len": s} for s in seq],
                      "draft": {"phase": "draft_decode"}}}


def test_draft_extend_rows_r_times_q_accepted():
    decl = {"width": 16}
    ref = {"steps": [_de_step([10], 6), _de_step([3, 40, 7, 100], 6), _dd_step([16]), _dd_step([5, 46, 9, 106])]}
    assert U.topk_reference_problems(ref, decl) == []


def test_draft_extend_rows_checked_as_strictly_as_verify():
    decl = {"width": 16}
    s = _de_step([10], 6)
    s["extra"]["topk_out"]["positions"] = s["extra"]["topk_out"]["positions"][:1]
    s["extra"]["topk_out"].pop("n_valid")
    assert U.topk_reference_problems({"steps": [s]}, decl) == ["step 0: topk_out has 1 rows, the step 6 token rows (R x Q)"]
    s = _de_step([10], 6, rows=[11, 13, 13, 14, 15, 16])      # row 1 sees a later draft row of its request
    assert U.topk_reference_problems({"steps": [s]}, decl) == [
        "step 0: topk_out holds a position outside [0, seq_len) other than -1 (row 1: limit 12)"]
    s = _de_step([10], 6, kv=[15])
    assert U.topk_reference_problems({"steps": [s]}, decl) == ["step 0: kv_window seq_lens [15] != prefix_lens + Q [16]"]
    s = _de_step([10], 6)
    s["extra"]["topk_out"]["n_valid"][2] += 1
    assert U.topk_reference_problems({"steps": [s]}, decl) == ["step 0: topk_out.n_valid disagrees with its positions"]


def test_only_a_draft_extend_record_selects_the_row_rule():
    decl = {"width": 16}
    # a draft record of another phase keeps the per-sequence rule (6 rows != 1 sequence)
    s = _de_step([10], 6, phase="draft_decode")
    assert U.topk_reference_problems({"steps": [s]}, decl) == ["step 0: topk_out has 6 rows, the step 1 sequences"]
    s = _de_step([10], 6)
    s["extra"]["draft"]["q_per_req"] = 0
    assert U.topk_reference_problems({"steps": [s]}, decl) == [
        "step 0: extra.draft without an integer q_per_req >= 1 and integer prefix_lens >= 0"]
    # a draft_decode step past its seq_len is refused by the per-sequence rule
    s = _dd_step([5])
    s["extra"]["topk_out"]["positions"][0, :5] = torch.arange(1, 6, dtype=torch.int32)
    assert U.topk_reference_problems({"steps": [s]}, decl) == [
        "step 0: topk_out holds a position outside [0, seq_len) other than -1"]


def test_revendor_needed_on_a_malformed_family_id(tmp_path):
    """review MINOR-3: a list meta.family.id is a refusal (re-vendor needed), never a TypeError."""
    assert U.revendor_needed(str(tmp_path), {"family": {"id": ["a", "b"]}}) is True
