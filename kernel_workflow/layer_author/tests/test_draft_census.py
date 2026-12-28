"""MKDRAFT2: tools/draft_accept/draft_census.py -> the census block judge/draft_accept.py reads (CPU, synthetic
census records in the census_hook format and [mk_guard] lines)."""
import importlib.util
import json
import os

import pytest

from conftest import LA

TOOL = os.path.join(LA, "tools", "draft_accept", "draft_census.py")
SUPPORT = {"phases": ["draft_extend", "draft_decode"],
           "cases": [{"phase": "draft_extend", "width": 6, "q_per_req": 6},
                     {"phase": "draft_extend", "width": 24, "q_per_req": 6},
                     {"phase": "draft_decode", "width": 1, "q_per_req": 1},
                     {"phase": "draft_decode", "width": 4, "q_per_req": 1}]}


def _load():
    s = importlib.util.spec_from_file_location("_t_draft_census", TOOL)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def _rec(rank, R, T, kc, graph="replay", resolved=True, count=10, kind="draft"):
    return {"schema": "mk.spd_census/1", "fw": "sglang", "pid": 100 + rank, "rank": rank, "kind": kind, "R": R, "T": T,
            "Q": T // R, "graph": graph, "kernel_calls": kc, "resolved": resolved, "why": None, "count": count}


def _write(tmp_path, recs, lines):
    d = tmp_path / "census"
    d.mkdir()
    for rank in (0, 1):
        (d / f"census.{100 + rank}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs if r["rank"] == rank))
    return str(d), "\n".join(lines)


ENG = [f'[mk_guard] {{"event": "engaged", "rank": {r}, "ks": "draft"}}' for r in (0, 1)]


def test_counts_frozen_shapes_kernel_and_unresolved(tmp_path):
    DC = _load()
    recs = []
    for r in (0, 1):
        recs += [_rec(r, 1, 6, 1), _rec(r, 4, 24, 1), _rec(r, 1, 1, 1), _rec(r, 4, 4, 0),      # 40 frozen, 30 kernel
                 _rec(r, 4, 4, 1, resolved=False, count=5),                                     # unresolved: not kernel
                 _rec(r, 8, 8, 1, count=3),                                                     # R 8 not frozen
                 _rec(r, 1, 6, 1, graph="capture", count=99),                                   # capture: not serving
                 _rec(r, 1, 1, 1, kind="decode", count=50)]                                     # a target forward
    d, log = _write(tmp_path, recs, ENG)
    out = DC.build(d, log, SUPPORT, 2)
    for r in ("0", "1"):
        assert out["ranks"][r] == {"engaged": True, "draft_steps": 45, "kernel_steps": 30, "unresolved": 5,
                                   "other_draft": 3, "run_draft_forwards": 48}
    assert out["bound"] is False                       # a whole census pass: not bound to a run


def test_refused_or_missing_rank_is_not_engaged(tmp_path):
    DC = _load()
    recs = [_rec(0, 1, 6, 1)]
    d, log = _write(tmp_path, recs, ENG[:1])
    out = DC.build(d, log, SUPPORT, 2)
    assert not out["ranks"]["0"]["engaged"] and not out["ranks"]["1"]["engaged"]       # partial -> nobody engaged
    assert out["ranks"]["1"]["draft_steps"] == 0
    d2, log2 = _write(tmp_path / "x", recs, ENG + ['[mk_guard] {"event": "refused", "rank": 1, "reason": "r"}']) \
        if (tmp_path / "x").mkdir() is None else (None, None)
    assert not any(v["engaged"] for v in DC.build(d2, log2, SUPPORT, 2)["ranks"].values())


def test_a_target_support_is_refused(tmp_path):
    DC = _load()
    d, log = _write(tmp_path, [], ENG)
    with pytest.raises(ValueError, match="no draft_extend / draft_decode"):
        DC.build(d, log, {"phases": ["decode"], "widths": [1, 4]}, 2)


def test_output_feeds_the_judge(tmp_path):
    """The judge's census reading of this output: share = kernel / draft steps per rank."""
    import draft_accept as DA
    DC = _load()
    recs = [_rec(r, 1, 6, 1, count=100) for r in (0, 1)] + [_rec(r, 1, 1, 0, count=3) for r in (0, 1)]
    d, log = _write(tmp_path, recs, ENG)
    assert "not bound" in DA._census_problem("DRF", DC.build(d, log, SUPPORT, 2), 2, True)
    cen = DC.build(None, log, SUPPORT, 2, recs)                                         # an arm's census delta
    assert cen["bound"] is True and DA._census_problem("DRF", cen, 2, True) is None      # 100 / 103 >= 0.95
    assert "does not cover" in DA._census_problem("DRF", cen, 2, True, verify_steps=500, c=4)
    recs2 = [_rec(r, 1, 6, 1, count=90) for r in (0, 1)] + [_rec(r, 1, 1, 0, count=10) for r in (0, 1)]
    d2, log2 = _write(tmp_path / "y", recs2, ENG) if (tmp_path / "y").mkdir() is None else (None, None)
    assert "frozen-shape" in DA._census_problem("DRF", DC.build(None, log2, SUPPORT, 2, recs2), 2, True)


def test_ranks_beyond_tp_are_written(tmp_path):
    """Review M1: a rank outside --tp (rank 1 of a TP2 run converted with --tp 1) is written, so the judge sees it."""
    DC = _load()
    import draft_accept as DA
    recs = [_rec(r, 1, 6, 1, count=100) for r in (0, 1)]
    cen = DC.build(None, "\n".join(ENG), SUPPORT, 1, recs)
    assert sorted(cen["ranks"]) == ["0", "1"] and "not the TP group" in DA._census_problem("DRF", cen, 1, True)


# MKDRAFT2 review B1: SGLang draft graph replays take the decision of THEIR captured size (census_hook), so a drafter
# that engages at R 1 and stays native at R 4 is not read as kernel at R 4 (it was: one total per runner class)
HOOK = os.path.join(LA, "tools", "spd_census", "census_hook.py")


def _hook_census(tmp_path, monkeypatch, engage, variants=1, with_capture=True, replay_bs=4, n=50):
    s = importlib.util.spec_from_file_location("_t_census_hook_b1", HOOK)
    ch = importlib.util.module_from_spec(s)
    s.loader.exec_module(ch)
    out = tmp_path / "census"
    out.mkdir()
    monkeypatch.setenv("MK_CENSUS_OUT", str(out))
    monkeypatch.setenv("RANK", "0")
    guard_call = ch.wrap_guard_call(lambda owner, ks, run, native: run() if owner["engage"] else native())

    class Runner:
        def __init__(self):
            for bs in (1, 4):
                for v in range(variants):
                    if with_capture:
                        self.capture_one_shape(bs, None, variant_label=v)
                    else:
                        guard_call({"engage": engage[bs]}, None, lambda: "k", lambda: "n")

        def capture_one_shape(self, size, forward, stream_idx=None, variant_label=None, attention_variant=None):
            e = engage[size] if not isinstance(engage[size], list) else engage[size][variant_label]
            guard_call({"engage": e}, None, lambda: "k", lambda: "n")

        def execute(self, forward_batch):
            return None                        # a graph replay: no Python inside the model

    if not with_capture:
        del Runner.capture_one_shape
    ch._patch_sglang_draft("Runner")(type("M", (), {"Runner": Runner}))
    r = Runner()

    class Ids:
        def __init__(self, k):
            self.shape = (k,)

    class FB:
        def __init__(self, k):
            self.batch_size, self.input_ids = k, Ids(k)
    for _ in range(n):
        r.execute(FB(replay_bs))
    ch.flush()
    sup = {"cases": [{"phase": "draft_decode", "width": 1, "q_per_req": 1},
                     {"phase": "draft_decode", "width": 4, "q_per_req": 1}]}
    return _load().build(str(out), ENG[0], sup, 1)["ranks"]["0"]


def test_replay_takes_its_own_sizes_decision(tmp_path, monkeypatch):
    import draft_accept as DA
    row = _hook_census(tmp_path, monkeypatch, {1: True, 4: False})
    assert row["draft_steps"] == 50 and row["kernel_steps"] == 0          # native at R 4: never kernel
    assert DA._census_problem("DRF", {"ranks": {"0": row}}, 1, True) is not None
    row = _hook_census(tmp_path / "b", monkeypatch, {1: True, 4: True}) if (tmp_path / "b").mkdir() is None else None
    assert row["kernel_steps"] == 50
    row = _hook_census(tmp_path / "c", monkeypatch, {1: True, 4: True}, replay_bs=3) \
        if (tmp_path / "c").mkdir() is None else None                     # R 3 replays the padded size 4: not frozen
    assert row["draft_steps"] == 0 and row["other_draft"] == 50


def test_mixed_variant_decisions_or_no_per_size_capture_are_unresolved(tmp_path, monkeypatch):
    row = _hook_census(tmp_path, monkeypatch, {1: True, 4: [True, False]}, variants=2)
    assert row["kernel_steps"] == 0 and row["unresolved"] == 50
    row = _hook_census(tmp_path / "b", monkeypatch, {1: True, 4: True}, with_capture=False) \
        if (tmp_path / "b").mkdir() is None else None
    assert row["kernel_steps"] == 0 and row["unresolved"] == 50
