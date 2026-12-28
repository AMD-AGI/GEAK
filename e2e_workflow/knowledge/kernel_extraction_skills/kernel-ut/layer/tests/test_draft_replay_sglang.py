"""MKDRAFT5: the drafter reference record + replay (examples/sglang/hooks/draft_replay_sglang.py), CPU parts.

The GPU proof (every reference step of the T07D plan replayed natively, eager and CUDA graph, against the record) is in
$T/scratch/mkmtp/draft5 (DRAFT5_REPORT.md); here: the pieces that decide WHICH data a replayed call reads and writes.
* StepMarker marks reference steps exactly as DraftRecorder.recording(phases, limit) does (run_plan drives both);
* structure_problems refuses a re-run step whose phase / positions / seq_lens / KV slots differ from the record;
* DraftEnv.prepare reseeds the recorded window whenever another step ran last, inside a sequence run only at its
  first step, and a KV-write case also zeroes the rows it writes (else a skipped write would look correct);
* kv_rows names the rows one call writes per kv.json cache.
"""
import importlib.util
import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")

HERE = os.path.dirname(os.path.abspath(__file__))
HOOKS = os.path.join(os.path.dirname(HERE), "examples", "sglang", "hooks")


def _load():
    spec = importlib.util.spec_from_file_location("_t_dr_replay", os.path.join(HOOKS, "draft_replay_sglang.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules["_t_dr_replay"] = m
    spec.loader.exec_module(m)
    return m


R = _load()


def test_step_marker_matches_the_recorder_rule():
    mk = R.StepMarker()
    assert not mk.take("draft_extend", torch.tensor([5, 6]), 1)          # outside recording(): not a reference step
    with mk.recording(phases={"draft_decode"}, limit=2):
        assert not mk.take("draft_extend", torch.tensor([5]), 1)        # another phase
        assert mk.take("draft_decode", torch.tensor([7]), 1)
        assert mk.take("draft_decode", torch.tensor([8]), 1)
        assert not mk.take("draft_decode", torch.tensor([9]), 1)        # past the limit
    assert mk.rows == [{"phase": "draft_decode", "positions": [7], "num_reqs": 1},
                       {"phase": "draft_decode", "positions": [8], "num_reqs": 1}]
    with mk.recording():
        assert mk.take("draft_extend", torch.tensor([1, 2, 3]), 1)
    assert len(mk.rows) == 3


def _step(kind="draft_extend", pos=(10, 11), sl=(12,), ids=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)):
    return {"extra": {"draft": {"phase": kind}, "positions": torch.tensor(pos), "seq_lens": torch.tensor(sl),
                      "kv_window": [{"extent": len(ids), "block_ids": torch.tensor(ids)}]}}


def _snap(kind="draft_extend", pos=(10, 11), sl=(12,), row=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 99)):
    fb = types.SimpleNamespace(positions=torch.tensor(pos), seq_lens=torch.tensor(sl), req_pool_indices=torch.tensor([3]))
    return R.Snap(kind, 1, 2, fb, None, None, {3: torch.tensor(row)})


def test_structure_problems():
    assert R.structure_problems(_snap(), _step()) == []
    assert any("phase" in p for p in R.structure_problems(_snap(kind="draft_decode"), _step()))
    assert any("positions" in p for p in R.structure_problems(_snap(pos=(10, 12)), _step()))
    assert any("seq_lens" in p for p in R.structure_problems(_snap(sl=(13,)), _step()))
    bad = list(range(12))
    bad[4] = 40
    assert any("KV slots" in p for p in R.structure_problems(_snap(row=tuple(bad) + (99,)), _step()))


def test_page_ids_and_request_rows():
    ids = torch.tensor([64, 65, 130, 3, 66, 129])
    assert R._page_ids(ids, 64).tolist() == [1, 2, 0]
    assert R._request_rows("draft_extend", 2, 3) == [[0, 1, 2], [3, 4, 5]]
    assert R._request_rows("draft_decode", 2, 6) == [[0], [1]]


class _Env:
    """A DraftEnv over tiny CPU buffers (16 slots x 4 bytes K, V aliased; index pages of 4 slots x 2 bytes)."""

    def __init__(self):
        self.device = torch.device("cpu")
        self.k_bytes = torch.zeros(16, 1, 4, dtype=torch.uint8)
        self.v_bytes = self.k_bytes[..., :2]
        self.qk_bytes = 4
        self.v_aliases_k = True
        self.index_k = (torch.zeros(4, 8, dtype=torch.uint8), 4, 0)
        self.r2t = torch.zeros(2, 16, dtype=torch.int64)
        self.attn_name = "decoder.self_attn.attn_mqa"
        self._current = self._calling = None
        self.reseeds = 0

    reseed_impl = R.DraftEnv.reseed
    poison = R.DraftEnv.poison
    prepare = R.DraftEnv.prepare

    def reseed(self, kv):
        self.reseeds += 1
        self.reseed_impl(kv)


def _kv(env, slots, pos, value, group=None, poison=False):
    n = len(slots)
    pages = torch.full((n, 1, 1, 6), value, dtype=torch.uint8)
    pages[..., 4:] = value                       # the V part = the first bytes of K (aliased)
    ids = torch.tensor(slots)
    ipids = R._page_ids(ids, 4)
    step = {"extra": {"kv_window": [{"block_ids": ids, "pages": pages, "index_k_page_ids": ipids,
                                     "index_k_pages": torch.full((len(ipids), 8), value, dtype=torch.uint8)}]}}
    fb = types.SimpleNamespace(positions=torch.tensor(pos))
    snap = types.SimpleNamespace(kind="draft_decode", R=1, Q=1, fb=fb, r2t_rows={1: torch.tensor(slots + [0] * (16 - n))},
                                 ctx=types.SimpleNamespace(attn_backend=None))
    kv = types.SimpleNamespace(idx=0, snap=snap, step=step, group=group, poison=poison, kind="draft_decode", R=1, Q=1,
                               fb=fb, T=len(pos))
    return kv


def test_prepare_reseeds_on_switch_only_and_restores_req_to_token():
    env = _Env()
    a = _kv(env, [0, 1, 2, 3, 4], [4], 7)
    b = _kv(env, [8, 9, 10], [2], 9)
    env.prepare(a)
    assert env.reseeds == 1 and env.k_bytes[:5].eq(7).all() and env.r2t[1, :5].tolist() == [0, 1, 2, 3, 4]
    env.k_bytes[4] = 1                           # the call rewrote its own row
    env.prepare(a)                               # same step again: no reseed (back-to-back calls, timing loops)
    assert env.reseeds == 1 and int(env.k_bytes[4, 0, 0]) == 1
    env.prepare(b)
    env.prepare(a)                               # another step ran in between: the recorded window again
    assert env.reseeds == 3 and int(env.k_bytes[4, 0, 0]) == 7 and env.r2t[1, :5].tolist() == [0, 1, 2, 3, 4]


def test_sequence_group_reseeds_at_its_first_step_only():
    env = _Env()
    s1 = _kv(env, [0, 1, 2, 3], [3], 5, group=7)
    s2 = _kv(env, [0, 1, 2, 3, 4], [4], 6, group=7)
    env.prepare(s1)
    env.k_bytes[3] = 2                           # step 1 wrote its row
    env.prepare(s2)                              # the run's next step reads what step 1 wrote
    assert env.reseeds == 1 and int(env.k_bytes[3, 0, 0]) == 2
    env._current = None
    env.prepare(s2)                              # entered from outside the run: reseeded
    assert env.reseeds == 2


def test_kv_write_case_zeroes_the_rows_it_writes():
    env = _Env()
    kv = _kv(env, [0, 1, 2, 3, 4, 5], [5], 7, group=("kv_write", 0), poison=True)
    env.prepare(kv)
    rows = R.kv_rows(env, kv)
    assert set(rows) == {"decoder.self_attn.attn_mqa", "decoder.self_attn.attn_mqa.index_k"}
    assert rows["decoder.self_attn.attn_mqa"][2].tolist() == [5]
    assert rows["decoder.self_attn.attn_mqa.index_k"][2].tolist() == [1]
    assert env.k_bytes[5].eq(0).all() and env.k_bytes[:5].eq(7).all()        # the written row zeroed, context kept
    assert env.index_k[0][1].eq(0).all() and env.index_k[0][0].eq(7).all()


def test_rerun_equal_and_reference():
    snap = types.SimpleNamespace(native_out=[torch.ones(2), torch.zeros(2), torch.tensor([1, 2])])
    step = {"out": [torch.ones(2), torch.ones(2), torch.tensor([1, 2])]}
    assert R.rerun_equal(snap, step) == [True, False, True]
    assert R.rerun_equal(types.SimpleNamespace(), step) is None
    plan = [{"sig": "de_r1q6_ctx8", "phase": "draft_extend", "R": 1, "Q": 6, "ctx_list": [8], "seed": 0, "steps": 2,
             "cycles": []}]
    owner = types.SimpleNamespace()
    ref = R.reference([{"x": 1}, {"x": 2}], plan, owner, {"candidate_bind": {"target": "m:C"}, "representative_index": 7})
    assert ref["layer"] == "m:C" and ref["layer_index"] == 7 and ref["call_names"] == list(R.H().ARGS_LAYOUT)
    assert ref["mk_cases"] == [{"sig": "de_r1q6_ctx8", "phase": "draft_extend", "R": 1, "Q": 6, "T": 6,
                                "ctx_list": [8], "seed": 0, "first_step": 0, "steps": 2}]
    assert ref["draft_replay"] == {"script": R.SCRIPT, "version": R.VERSION}


def test_active_tap_and_seed_rotation():
    with pytest.raises(RuntimeError, match="no replayed draft step"):
        R.active_tap()
    tap = R.TailTap()
    tap.branch, tap.residual = torch.ones(2), torch.zeros(2)
    R._ACTIVE["tap"] = tap
    try:
        assert R.active_tap() is tap
    finally:
        R._ACTIVE.pop("tap")
    s = torch.tensor([[1, 2], [3, 4], [5, 6]])
    assert R.torch_roll(s, 1).tolist() == [[5, 6], [1, 2], [3, 4]]


def test_seed_positions_canonical_and_foreign():
    win = [{"block_ids": torch.tensor([10, 11, 12, 13]), "seq_len": 4}, {"block_ids": torch.tensor([20, 21, 22]), "seq_len": 3}]
    lut = R.seed_lut(win, "draft_decode", 2, 1, torch.tensor([4, 3]))
    leaf = torch.tensor([[12, 10, -1], [22, 11, -1]])       # row 1 selects a slot of request 0: FOREIGN
    got = R.seed_positions(leaf, lut).tolist()
    assert got[0] == [0, 2, -1] and got[1] == [2, -1, -2]
