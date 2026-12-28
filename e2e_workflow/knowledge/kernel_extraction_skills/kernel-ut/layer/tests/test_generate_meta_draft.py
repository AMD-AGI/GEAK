"""MKDRAFT5: generate_meta's drafter branch pieces (CPU): the facts' top-k check reads a draft_extend step's R x Q
rows by their own causal limits (the proven topk_out.py bytes unchanged), every other step unchanged."""
import importlib.util
import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")
LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


G = _load("_t_gm_draft", os.path.join(LAYER, "examples", "tools", "generate_meta.py"))
T = _load("_t_gm_topk", os.path.join(LAYER, "examples", "sglang", "hooks", "topk_out.py"))


def _de(pre, q, width=16, rows=None):
    n = rows or [p + j + 1 for p in pre for j in range(q)]
    pos = torch.full((len(n), width), -1, dtype=torch.int32)
    for r, k0 in enumerate(n):
        k = min(k0, width)
        pos[r, :k] = torch.arange(k0 - k, k0, dtype=torch.int32)
    return {"extra": {"topk_out": {"kind": "own", "positions": pos}, "kv_window": [{"seq_len": p + q} for p in pre],
                      "draft": {"phase": "draft_extend", "q_per_req": q, "prefix_lens": list(pre)}}}


def test_drafter_rows_view_and_patched_check():
    decl = {"width": 16}
    s = _de([10, 3], 6)
    assert T.reference_problems({"steps": [s]}, decl)                  # the proven rule alone: 12 rows != 2 sequences
    orig = T.reference_problems
    G.drafter_topk_rows(types.SimpleNamespace(_topk_out=lambda: T))
    try:
        assert T.reference_problems({"steps": [s]}, decl) == []
        bad = _de([10], 6, rows=[11, 13, 13, 14, 15, 16])               # row 1 sees a later draft row
        assert T.reference_problems({"steps": [bad]}, decl)
        dec = {"extra": {"topk_out": s["extra"]["topk_out"], "kv_window": [{"seq_len": 4}],
                         "draft": {"phase": "draft_decode"}}}
        assert G.drafter_rows_view(dec) is dec
    finally:
        T.reference_problems = orig
