"""MKDRAFT-4 (DRAFTER_DESIGN 5): mk_runtime.step for a DRAFTER task -- the draft modes (draft_extend R x Q,
draft_decode R x 1), the routing rules (``draft_route``), the per-owner gate (``DraftGate``: backend once per mode,
first call of a (phase, T, Q) eager, the guard's collective admission) -- and the proof that every EXISTING view /
case list behaves byte for byte as step.py at 68fb3fd5 (``fixtures/step_68fb3fd5.py``)."""

import importlib.metadata
import io
import itertools
import json
import os
import sys
import threading
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mk_runtime import step_draft as S  # noqa: E402
import test_step as TS  # noqa: E402
import test_step_view as TV  # noqa: E402

OLD = TS._load(Path(__file__).resolve().parent / "fixtures" / "step_68fb3fd5.py", "_t_step_68fb3fd5")

EXT = ("draft_extend", 12, 6)
DEC = ("draft_decode", 2, 1)
DCASES = (("draft_extend", 6, 6), EXT, ("draft_decode", 1, 1), DEC)
FROZEN = {"q_per_req": 6, "num_reqs": [1, 2], "seed": {"reuse": True, "width": 2048}, "attention_backend": "be_a"}


@pytest.fixture(autouse=True)
def _fresh_skip_log():
    """skip_once logs once per (id(owner), step) for the process: a freed owner's id may come back in a later test."""
    S._SKIPPED.clear()
    yield
    S._SKIPPED.clear()


def dview(mode, T, R, Q, drafter="drafter reader: chain draft step", **kw):
    v = {"mode": mode, "T": T, "R": R, "Q": Q, "problem": None, "draft": None, "topk": 1, "ragged": False,
         "source": "test", "drafter": drafter}
    v.update(kw)
    return v


def seed(rows, width=2048, dtype="torch.int32", dim=2):
    return {"dtype": dtype, "dim": dim, "rows": rows, "width": width}


def dcall(T=2, **kw):
    c = {"reuse": True, "seed": seed(T), "seed_out": None, "rejection_sampling": False, "all_greedy": True,
         "attention_backend": "be_a"}
    c.update(kw)
    return c


def ecall(R=2, **kw):
    c = {"reuse": False, "seed": None, "seed_out": seed(R), "rejection_sampling": False, "all_greedy": True,
         "attention_backend": "be_a"}
    c.update(kw)
    return c


# ---------------------------------------------------------------------------------------------------------------
# 1. existing views / case lists: byte-identical to 68fb3fd5
# ---------------------------------------------------------------------------------------------------------------

TARGET_LISTS = [[("decode", 2, 1)], [("target_verify", 6, 3)], [("decode", 3, 1), ("target_verify", 6, 3)],
                [("decode", 4, 1), ("target_verify", 8, 4)], [("decode", 1, 1), ("decode", 4, 1)], (1, 4), (2,),
                [{"phase": "decode", "width": 2, "q_per_req": 1}, {"phase": "target_verify", "width": 6, "q_per_req": 3}],
                [("decode", 12, 1), ("target_verify", 12, 3), ("target_verify", 21, 7)], [], None,
                [("decode", 2, 2)], [("target_verify", 7, 3)], [("draft", 2, 1)], [True], ["x"], [("prefill", 4, 1)]]


def _hand_views():
    out = []
    for mode, (T, R, Q) in itertools.product(
            ["decode", "target_verify", "draft_extend", "draft_decode", "draft_extend_v2", "extend", "idle", "mixed",
             "prefill", "unknown", ""],
            [(2, 2, 1), (6, 2, 3), (12, 2, 6), (4, 4, None), (None, 2, 1), (7, 2, 3), (2, 2, 2), (3, 1, 3)]):
        for extra in ({}, {"problem": "reader problem"}, {"topk": 2}, {"ragged": True}, {"draft": "d", "problem": "d"},
                      {"extra_key": 1}):
            v = {"mode": mode, "T": T, "R": R, "Q": Q}
            v.update(extra)
            out.append(v)
    out += [None, {}, {"T": 4}, "decode", ("decode", 2, 2, 1), {"mode": "decode", "T": "4", "R": 4},
            {"mode": 3, "T": 4, "R": 4}]
    return out


def _views():
    for fb in TV._sglang_grid():
        yield TS.SG.view_of(fb)
    for md in TV._vllm_grid():
        yield TS.VL.view_of(md)
    yield from _hand_views()


def _attrs(st):
    return (tuple(st), st.problem, st.topk, bool(st.ragged), st.source)


def _try(fn, *a):
    try:
        return ("ok", fn(*a))
    except Exception as exc:  # noqa: BLE001 -- the exception is part of the compared behaviour
        return ("raise", type(exc).__name__, str(exc))


def test_existing_views_byte_identical_to_68fb3fd5(capsys):
    """Every view of the test_step / test_step_view grids (SGLang + vLLM example readers) and hand-made views
    (incl. modes named draft_extend / draft_decode WITHOUT drafter evidence, as a target reader can emit), against
    every target case list: step_of / check_view / draft_step / is_view / admit / key / tag / skip_once identical."""
    n = diffs = 0
    bad = []
    for v in _views():
        new_st, old_st = S.step_of(v), OLD.step_of(v)
        rows = [("step_of", _attrs(new_st), _attrs(old_st)),
                ("check_view", _try(S.check_view, v), _try(OLD.check_view, v)),
                ("draft_step", S.draft_step(v), OLD.draft_step(v)),
                ("is_view", S.is_view(v), OLD.is_view(v)),
                ("key", S.key(new_st), OLD.key(old_st)),
                ("tag", S.tag(new_st), OLD.tag(old_st))]
        for cases in TARGET_LISTS:
            rows.append((f"admit {cases}", S.admit(cases, new_st), OLD.admit(cases, old_st)))
            rows.append((f"admit-tuple {cases}", S.admit(cases, tuple(new_st)), OLD.admit(cases, tuple(old_st))))
        bn, bo = io.StringIO(), io.StringIO()
        S._SKIPPED.clear()
        OLD._SKIPPED.clear()
        owner = object()
        rows.append(("skip_once", (S.skip_once(owner, new_st, "why", bn), bn.getvalue()),
                     (OLD.skip_once(owner, old_st, "why", bo), bo.getvalue())))
        for what, a, b in rows:
            n += 1
            if a != b:
                diffs += 1
                bad.append((what, v, a, b))
    for cases in TARGET_LISTS:
        n += 1
        if _try(S.cases_of, cases) != _try(OLD.cases_of, cases):
            diffs += 1
            bad.append(("cases_of", cases))
    with capsys.disabled():
        print(f"\n[step equivalence vs 68fb3fd5] {n} compared outputs, {diffs} diffs")
    assert not bad, bad[:5]
    assert n > 300000


# ---------------------------------------------------------------------------------------------------------------
# 2. draft admission (step_of / admit / cases_of / key / tag)
# ---------------------------------------------------------------------------------------------------------------

def test_drafter_list_admits_draft_steps():
    st = S.step_of(dview("draft_extend", 12, 2, 6))
    assert tuple(st) == ("draft_extend", 12, 2, 6) and st.drafter
    assert S.admit(DCASES, st) == (True, "")
    assert S.admit([{"phase": "draft_decode", "width": 2, "q_per_req": 1}], S.step_of(dview("draft_decode", 2, 2, 1))) \
        == (True, "")
    assert S.key(st) == EXT and S.tag(st) == "_de_q6"
    dd = S.step_of(dview("draft_decode", 4, 4, 1))
    assert S.tag(dd) == "_dd"
    assert S.key(dd) != S.key(S.step_of({"mode": "decode", "T": 4, "R": 4, "Q": 1}))


def test_target_list_refuses_draft_views_as_before():
    for v in (dview("draft_extend", 12, 2, 6), dview("draft_decode", 2, 2, 1)):
        st = S.step_of(v)
        ok, why = S.admit([("decode", 2, 1), ("target_verify", 12, 6)], st)
        assert not ok and why == f"phase {v['mode']} (only decode / target_verify steps were frozen and checked)"


def test_drafter_list_refuses_target_and_other_steps():
    for v in ({"mode": "decode", "T": 2, "R": 2, "Q": 1}, {"mode": "target_verify", "T": 12, "R": 2, "Q": 6}):
        ok, why = S.admit(DCASES, S.step_of(v))
        assert not ok and "a drafter task (draft_extend / draft_decode cases) refuses decode / target_verify" in why
    for mode in ("extend", "draft_extend_v2", "idle", "mixed", "prefill"):
        ok, why = S.admit(DCASES, S.step_of(dview(mode, 12, 2, 6, drafter=None)))
        assert not ok and why == f"phase {mode} (only draft_extend / draft_decode steps were frozen and checked)"


@pytest.mark.parametrize("view,needle", [
    (dview("draft_extend", 12, 2, 6, drafter=None), "not identified as a chain draft step by a drafter"),
    (dview("draft_extend", 12, 2, 6, drafter=""), "not identified as a chain draft step by a drafter"),
    (dview("draft_extend", 12, 2, 6, topk=2), "tree draft (topk 2"),
    (dview("draft_extend", 12, 2, 6, topk=None), "tree draft (topk None"),
    (dview("draft_extend", 12, 2, 6, ragged=True), "ragged draft"),
    (dview("draft_extend", 11, 2, 6), "draft_extend T 11 != R 2 x Q 6"),
    (dview("draft_extend", 2, 2, 1), "draft_extend step with 1 tokens per request"),
    (dview("draft_extend", None, 2, 6), "without token rows"),
    (dview("draft_decode", 2, 2, None), "without token rows"),
    (dview("draft_decode", 4, 2, 2), "draft_decode step with 2 tokens per request"),
    (dview("draft_decode", 3, 2, 1), "draft_decode batch with 3 token rows for 2 requests"),
    (dview("draft_decode", 4, 4, 1), "draft_decode T 4 (R 4 x Q 1) is not a supported case"),
    (dview("draft_extend", 18, 3, 6), "draft_extend T 18 (R 3 x Q 6) is not a supported case"),
    (dview("draft_extend", 12, 2, 6, problem="reader: x"), "reader: x"),
])
def test_draft_shape_refusals(view, needle):
    ok, why = S.admit(DCASES, S.step_of(view))
    assert not ok and needle in why, why


def test_draft_case_lists():
    for bad in ([("draft_extend", 6, 1)], [("draft_decode", 4, 2)], [("draft_extend", 7, 6)],
                [("draft_extend", 12, 6), ("decode", 2, 1)], [("draft_decode", 2, 1), ("target_verify", 6, 3)]):
        ok, why = S.admit(bad, S.step_of(dview("draft_decode", 2, 2, 1)))
        assert not ok and why.startswith("bad case list"), (bad, why)
    with pytest.raises(ValueError, match="the drafter is a separate task"):
        S.cases_of([("draft_extend", 12, 6), ("decode", 2, 1)])
    assert S.cases_of(DCASES) == set(DCASES)


def test_check_view_drafter_key():
    assert S.check_view(dview("draft_extend", 12, 2, 6)) == []
    assert "drafter must be a string" in S.check_view(dview("draft_extend", 12, 2, 6, drafter=3))[0]
    assert "drafter evidence on mode 'decode'" in S.check_view(dview("decode", 2, 2, 1))[0]
    ok, why = S.admit([("decode", 2, 1)], S.step_of(dview("decode", 2, 2, 1)))
    assert not ok and "drafter evidence" in why


def test_tag_without_evidence_keeps_the_old_suffix():
    assert S.tag(("draft_extend", 12, 2, 6)) == OLD.tag(("draft_extend", 12, 2, 6)) == "_tv_q6"


# ---------------------------------------------------------------------------------------------------------------
# 3. routing (draft_route, design 5)
# ---------------------------------------------------------------------------------------------------------------

EXT_ST = S.step_of(dview("draft_extend", 12, 2, 6))
DEC_ST = S.step_of(dview("draft_decode", 2, 2, 1))


def test_route_ok():
    assert S.draft_route(EXT_ST, FROZEN, ecall()) == (True, "")
    assert S.draft_route(DEC_ST, FROZEN, dcall()) == (True, "")
    assert S.draft_route(DEC_ST, FROZEN, dcall(seed=seed(8))) == (True, "")          # rows >= T
    assert S.draft_route(DEC_ST, FROZEN, dcall(rejection_sampling=True, all_greedy=True)) == (True, "")
    nf = dict(FROZEN, seed={"reuse": False, "width": None})
    assert S.draft_route(DEC_ST, nf, dcall(reuse=False, seed=None)) == (True, "")
    assert S.draft_route(EXT_ST, nf, ecall(seed_out=None)) == (True, "")


@pytest.mark.parametrize("st,frozen,call,needle", [
    (S.step_of(dview("draft_decode", 4, 4, 1)), FROZEN, dcall(T=4), "R 4 is not one of the frozen request counts"),
    (S.step_of(dview("draft_extend", 8, 2, 4)), FROZEN, ecall(), "!= R x the frozen q_per_req 6"),
    (DEC_ST, FROZEN, dcall(reuse=False), "draft_decode without seed reuse"),
    (DEC_ST, FROZEN, dcall(seed=None), "reused seed top-k: none"),
    (DEC_ST, FROZEN, dcall(seed=seed(2, dtype="torch.int64")), "dtype int64 (not int32)"),
    (DEC_ST, FROZEN, dcall(seed=seed(2, dim=1)), "1-D (not 2-D)"),
    (DEC_ST, FROZEN, dcall(seed=seed(1)), "1 rows < T 2"),
    (DEC_ST, FROZEN, dcall(seed=seed(2, width=1024)), "width 1024 != the frozen seed width 2048"),
    (DEC_ST, FROZEN, dcall(reuse=None), "seed reuse flag is unknown"),
    (EXT_ST, FROZEN, ecall(reuse=True), "draft_extend with seed reuse on"),
    (EXT_ST, FROZEN, ecall(seed_out=None), "seed capture buffer: none"),
    (EXT_ST, FROZEN, ecall(seed_out=seed(2, width=4096)), "seed capture buffer: width 4096"),
    (DEC_ST, dict(FROZEN, seed={"reuse": False, "width": None}), dcall(), "frozen without seed reuse"),
    (DEC_ST, FROZEN, dcall(rejection_sampling=True, all_greedy=False), "rejection-sampled batch that is not all greedy"),
    (DEC_ST, FROZEN, dcall(rejection_sampling=True, all_greedy=None), "rejection-sampled batch that is not all greedy"),
    (DEC_ST, FROZEN, dcall(rejection_sampling=None), "rejection sampling setting is unknown"),
    (DEC_ST, dict(FROZEN, seed={"reuse": True, "width": None}), dcall(), "frozen drafter declaration: seed width"),
    (DEC_ST, dict(FROZEN, q_per_req=1), dcall(), "frozen drafter declaration: q_per_req"),
    (DEC_ST, dict(FROZEN, attention_backend=None), dcall(), "frozen drafter declaration: attention_backend"),
    (S.step_of({"mode": "decode", "T": 2, "R": 2, "Q": 1}), FROZEN, dcall(), "not a draft step"),
])
def test_route_refusals(st, frozen, call, needle):
    ok, why = S.draft_route(st, frozen, call)
    assert not ok and needle in why, why


# ---------------------------------------------------------------------------------------------------------------
# 4. DraftGate: backend once per mode, eager first call, guard admission, own state per owner / (phase, T, Q)
# ---------------------------------------------------------------------------------------------------------------

class NextN:
    """The draft model instance (the guard owner)."""


def _lines(buf):
    return [json.loads(x[len("[mk_step] "):]) for x in buf.getvalue().splitlines() if x.startswith("[mk_step] ")]


def test_first_call_under_capture_refused_for_good_and_logged():
    g, owner, buf, calls = S.DraftGate(DCASES, FROZEN), NextN(), io.StringIO(), []
    ok, st = g.decide(owner, dview("draft_decode", 2, 2, 1), dcall(), True, lambda: calls.append(1) or True, buf)
    assert not ok and calls == []
    rec = _lines(buf)
    assert len(rec) == 1 and rec[0]["event"] == "skipped" and rec[0]["reason"] == S.CAPTURE_FIRST == \
        "first draft call under graph capture" and rec[0]["fallback"] == "native"
    assert '"event": "skipped"' in buf.getvalue() and "[mk_guard]" not in buf.getvalue()
    # later eager calls of that (phase, T, Q) stay native (the captured graph runs native): never engaged later
    assert g.decide(owner, dview("draft_decode", 2, 2, 1), dcall(), False, lambda: calls.append(1) or True, buf)[0] \
        is False and calls == []
    # another (phase, T, Q) whose first call is eager is admitted through the guard
    ok, st = g.decide(owner, dview("draft_extend", 12, 2, 6), ecall(), False, lambda: calls.append(1) or True, buf)
    assert ok and calls == [1]


def test_eager_first_then_capture_runs_the_kernel():
    g, owner, calls = S.DraftGate(DCASES, FROZEN), NextN(), []
    adm = lambda: calls.append(1) or True  # noqa: E731
    assert g.decide(owner, dview("draft_decode", 2, 2, 1), dcall(), False, adm)[0]
    assert g.decide(owner, dview("draft_decode", 2, 2, 1), dcall(), True, adm)[0]
    assert calls == [1, 1]


def test_guard_refusal_makes_every_call_native():
    g, owner, calls, buf = S.DraftGate(DCASES, FROZEN), NextN(), [], io.StringIO()
    adm = lambda: calls.append(1) or False  # noqa: E731
    for cap in (False, False, True):
        assert not g.decide(owner, dview("draft_decode", 2, 2, 1), dcall(), cap, adm, buf)[0]
    assert calls == [1, 1, 1]          # the guard (its own per-owner cache) is asked on every call
    assert _lines(buf)[0]["reason"] == "refused by mk_runtime.guard"


def test_a_later_guard_refusal_is_seen():
    """guard.call's first kernel call failing caches a refusal in the guard after admit said yes: native from then."""
    g, owner, verdict = S.DraftGate(DCASES, FROZEN), NextN(), [True]
    assert g.decide(owner, dview("draft_decode", 2, 2, 1), dcall(), False, lambda: verdict[0])[0]
    verdict[0] = False
    assert not g.decide(owner, dview("draft_decode", 2, 2, 1), dcall(), True, lambda: verdict[0], io.StringIO())[0]


def test_backend_checked_once_per_mode():
    g, owner, buf = S.DraftGate(DCASES, FROZEN), NextN(), io.StringIO()
    ok, _ = g.decide(owner, dview("draft_decode", 2, 2, 1), dcall(attention_backend="be_b"), False, lambda: True, buf)
    assert not ok and "draft attention backend 'be_b' != the frozen 'be_a'" in _lines(buf)[0]["reason"]
    # refused for that mode for good (read once), the other mode is checked on its own
    assert not g.decide(owner, dview("draft_decode", 1, 1, 1), dcall(T=1), False, lambda: True, buf)[0]
    assert g.decide(owner, dview("draft_extend", 12, 2, 6), ecall(), False, lambda: True, buf)[0]
    assert g.decide(owner, dview("draft_extend", 6, 1, 6), ecall(R=1, attention_backend="other"), False,
                    lambda: True, buf)[0]   # once per mode: not re-read
    g2, o2 = S.DraftGate(DCASES, FROZEN), NextN()
    assert not g2.decide(o2, dview("draft_decode", 2, 2, 1), dcall(attention_backend=None), False, lambda: True)[0]


def test_route_and_admit_refusals_reach_neither_guard_nor_state():
    g, owner, calls, buf = S.DraftGate(DCASES, FROZEN), NextN(), [], io.StringIO()
    adm = lambda: calls.append(1) or True  # noqa: E731
    assert not g.decide(owner, dview("draft_decode", 2, 2, 1), dcall(reuse=False), False, adm, buf)[0]
    assert not g.decide(owner, {"mode": "decode", "T": 2, "R": 2, "Q": 1}, dcall(), False, adm, buf)[0]
    assert not g.decide(owner, dview("draft_decode", 2, 2, 1, drafter=None), dcall(), False, adm, buf)[0]
    assert calls == [] and owner.__dict__.get(S.DraftGate.STATE, {}).get("keys", {}) == {}


def test_gate_refuses_a_target_case_list_or_bad_frozen():
    keep = []       # skip_once logs once per (id(owner), step): keep the owners alive
    for cases, frozen, needle in (([("decode", 2, 1)], FROZEN, "MK_CASES has no draft phase"),
                                  (DCASES + (("decode", 2, 1),), FROZEN, "the drafter is a separate task"),
                                  (DCASES, dict(FROZEN, num_reqs=[]), "frozen drafter declaration: num_reqs")):
        buf = io.StringIO()
        keep.append(NextN())
        ok, _ = S.DraftGate(cases, frozen).decide(keep[-1], dview("draft_decode", 2, 2, 1), dcall(), False,
                                                  lambda: True, buf)
        assert not ok and needle in _lines(buf)[0]["reason"]


def test_state_per_owner_and_slot_per_key():
    g, a, b = S.DraftGate(DCASES, FROZEN), NextN(), NextN()
    assert g.decide(a, dview("draft_decode", 2, 2, 1), dcall(), False, lambda: True)[0]
    # owner b (e.g. another model instance) has its own state: its first call under capture is refused
    assert not g.decide(b, dview("draft_decode", 2, 2, 1), dcall(), True, lambda: True, io.StringIO())[0]
    built = []
    dd, de = S.step_of(dview("draft_decode", 2, 2, 1)), S.step_of(dview("draft_extend", 12, 2, 6))
    s1 = g.slot(a, dd, lambda: built.append("dd") or {"scratch": "dd"})
    assert g.slot(a, dd, lambda: built.append("again")) is s1 and built == ["dd"]
    assert g.slot(a, de, lambda: {"scratch": "de"}) == {"scratch": "de"}
    assert [g.next_epoch(a, dd), g.next_epoch(a, dd), g.next_epoch(a, de)] == [1, 2, 1]
    with pytest.raises(KeyError):
        g.next_epoch(b, dd)
    assert "_mk_draft" in a.__dict__ and a.__dict__["_mk_draft"] is not b.__dict__["_mk_draft"]


# -- the guard's collective admission, for the drafter owner ------------------------------------------------------

class _Shared:
    def __init__(self, n):
        self.bar, self.vals = threading.Barrier(n, timeout=30), {}


class FakeGroup:
    """A TP CPU group of ``n`` threads: ``mk_all_min`` (the guard's test hook for the all-reduce MIN)."""

    def __init__(self, r, n, sh):
        self.r, self.n, self.sh = r, n, sh

    def rank(self):
        return self.r

    def size(self):
        return self.n

    def mk_all_min(self, v):
        self.sh.vals[self.r] = v
        self.sh.bar.wait()
        m = min(self.sh.vals.values())
        self.sh.bar.wait()
        return m


class FakeTensor:
    dtype, shape = "torch.int32", (4,)

    def stride(self):
        return (1,)

    def element_size(self):
        return 4

    def data_ptr(self):
        return 1


@pytest.fixture
def guard(tmp_path):
    from mk_runtime import guard as G
    G.reset()

    def ks(name):
        d = tmp_path / name
        d.mkdir()
        (d / "mk_guard.json").write_text(json.dumps({
            "schema": "mk.guard/1", "framework": {"name": "pytest", "version": importlib.metadata.version("pytest")},
            "tensors": {"state": {"role": "cache", "dim": 1}}}))
        (d / "mk_kv_layout.json").write_text(json.dumps({"cache": "draft pool", "why": "test"}))
        return str(d)
    yield types.SimpleNamespace(G=G, ks=ks)
    G.reset()


def _ranks(guard, fail_rank, ks):
    sh, out = _Shared(2), {}
    gates = S.DraftGate(DCASES, FROZEN)

    def rank(r):
        owner = NextN()

        def init():
            if r == fail_rank:
                raise RuntimeError(f"rank {r} draft init failed")
            owner.runner = "built"

        adm = lambda: guard.G.admit(owner, ks, {"state": FakeTensor()}, init=init, group=FakeGroup(r, 2, sh))  # noqa
        out[r] = (gates.decide(owner, dview("draft_extend", 12, 2, 6), ecall(), False, adm, io.StringIO())[0], owner)

    ts = [threading.Thread(target=rank, args=(r,)) for r in (0, 1)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(60)
    return out


def test_one_rank_refusing_makes_every_rank_native_for_the_drafter(guard, capsys):
    ks = guard.ks("draft_ks")
    out = _ranks(guard, None, ks)
    assert out[0][0] is True and out[1][0] is True                 # control: both admitted when no rank fails
    guard.G.reset()
    out = _ranks(guard, 1, ks)
    assert out[0][0] is False and out[1][0] is False               # rank 1's init fails: rank 0 is native too
    assert not hasattr(out[0][1], "runner")                         # rank 0's init state discarded
    err = capsys.readouterr().err
    assert "another TP rank refused at init; every rank runs native" in err


def test_drafter_owner_and_kernel_src_are_its_own(guard):
    """The target layer's admission (its owner, its kernel_src) is untouched by the drafter's refusal."""
    tks, dks = guard.ks("target_ks"), guard.ks("draft_ks")
    target, owner = types.SimpleNamespace(), NextN()
    assert guard.G.admit(target, tks, {"state": FakeTensor()}) is True
    ok, _ = S.DraftGate(DCASES, FROZEN).decide(
        owner, dview("draft_decode", 2, 2, 1), dcall(), False,
        lambda: guard.G.admit(owner, dks, {"state": FakeTensor()}, init=lambda: 1 / 0), io.StringIO())
    assert ok is False
    assert target.__dict__["_mk_guard"] == (os.path.abspath(tks), True)
    assert owner.__dict__["_mk_guard"] == (os.path.abspath(dks), False)


def test_shared_step_py_is_unchanged():
    """MKDRAFT2: the drafter lives in mk_runtime/step_draft.py; step.py stays the 68fb3fd5 bytes, which every vendored
    kernel_src of an existing task carries (direct_gate compares the runtime files; step_draft.py is RUNTIME_OPTIONAL)."""
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "fixtures", "step_68fb3fd5.py"), "rb") as a, \
            open(os.path.join(os.path.dirname(here), "mk_runtime", "step.py"), "rb") as b:
        assert a.read() == b.read()
