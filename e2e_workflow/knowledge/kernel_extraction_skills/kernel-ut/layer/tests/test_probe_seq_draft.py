"""MKDRAFT-3 (5): examples/probe_sequences/probe_seq_draft.py -- the drafter probe sequences (DRAFTER_DESIGN 1.5:
de_single, dd_after_de, cycle_cached, cycle_fresh) on mt_cases.draft_step_layout, with a fake drafter env. Checks the
plan (positions, prefix advance by the accept count, seed refreshed every cycle, one KV buffer, both accept patterns)
and that every violation -- in the plan or in what the env built -- is refused. probe_seq.py keeps its bytes.
Fails on 68fb3fd5 (no probe_seq_draft.py)."""
import copy
import importlib.util
import os
import subprocess

import pytest

import draft_fixture as DF

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PSD = os.path.join(LAYER, "examples", "probe_sequences", "probe_seq_draft.py")
PS = os.path.join(LAYER, "examples", "probe_sequences", "probe_seq.py")


@pytest.fixture(scope="module")
def S():
    spec = importlib.util.spec_from_file_location("_t_probe_seq_draft", PSD)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def MT(S):
    return S._mt()


@pytest.fixture()
def meta(MT):
    return DF.meta(MT)


class Env:
    """A drafter harness stand-in: args = [positions, kv], kwargs = {seq_lens}; optional faults."""

    def __init__(self, meta, sem="prefix_plus_q", fault=None):
        self.meta, self.seq_lens_semantics, self.fault, self.kvs, self.steps = meta, sem, fault, [], 0

    def draft_kv(self, prefix, spare):
        kv = object()
        self.kvs.append((kv, list(prefix), spare))
        return kv

    def draft_args(self, sub, kv):
        pos = list(sub["positions"])
        sl = list(sub["seq_lens"]) if self.seq_lens_semantics == "prefix_plus_q" else list(sub["prefix"])
        if self.fault == "positions" and sub["phase"] == "draft_decode" and sub["draft"]["sub"] == 2:
            pos = [p + 1 for p in pos]                         # the off-by-one draft position bug
        if self.fault == "seq_lens":
            sl = [x + 1 for x in sl]
        if self.fault == "kv" and sub["draft"]["cycle"] == 1:
            kv = object()                                      # a new buffer mid-sequence
        return [pos, kv], {"seq_lens": sl}

    def positions_of(self, a, kw):
        return a[0]

    def seq_lens_of(self, a, kw):
        return kw["seq_lens"]

    def kv_of(self, a, kw):
        return a[1]


def _runs(seq):
    return [(s["draft"]["phase"], s["draft"]["runs"]) for s in seq]


def test_de_single(S, meta):
    seq = S.probe_sequences_for(None, Env(meta), "single", "draft_extend", 4)
    assert len(seq) == 1 and _runs(seq) == [("draft_extend", "candidate")]
    s = seq[0]
    assert s["T"] == 4 * 6 and s["positions"][:7] == [1024 + j for j in range(6)] + [8192]
    assert s["draft"]["seed_from"] is None


def test_dd_after_de(S, meta):
    seq = S.probe_sequences_for(None, Env(meta), "single", "draft_decode", 4)
    assert _runs(seq) == [("draft_extend", "native")] + [("draft_decode", "candidate")] * 4
    pre, a = seq[0]["prefix"], seq[0]["draft"]["accept_counts"]
    for j, s in enumerate(seq[1:], 1):
        assert s["positions"] == [p + x - 1 + j for p, x in zip(pre, a)] and s["draft"]["seed_from"] == 0


@pytest.mark.parametrize("phase", ["draft_extend", "draft_decode"])
@pytest.mark.parametrize("kind", ["cached", "fresh"])
def test_cycles(S, meta, kind, phase):
    env = Env(meta)
    seq = S.probe_sequences_for(None, env, kind, phase, 4)
    assert len(env.kvs) == 1 and all(s["args"][2] is env.kvs[0][0] for s in seq)          # one buffer
    cyc = sorted({s["draft"]["cycle"] for s in seq})
    assert cyc == [0, 1] and len(seq) == 2 * (1 + 4)
    assert [s["draft"]["accept"] for s in seq if s["phase"] == "draft_extend"] == ["all", "one"]
    e0, e1 = [s for s in seq if s["phase"] == "draft_extend"]
    assert e1["prefix"] == [p + 6 for p in e0["prefix"]]                                   # all: + Q
    i0, i1 = seq.index(e0), seq.index(e1)
    assert {s["draft"]["seed_from"] for s in seq if s["draft"]["cycle"] == 0 and s["phase"] == "draft_decode"} == {i0}
    assert {s["draft"]["seed_from"] for s in seq if s["draft"]["cycle"] == 1 and s["phase"] == "draft_decode"} == {i1}
    if kind == "fresh":
        assert e0["prefix"] == [17, 34, 51, 68]
    else:
        assert e0["prefix"] == [1024, 8192, 2048, 4096]                                     # the captured mix case
    assert all(r == "candidate" for _, r in _runs(seq))                                     # both phases frozen


def test_more_steps_more_cycles_and_one_pattern_advance(S, meta):
    seq = S.probe_sequences_for(None, Env(meta), "cached", "draft_decode", 12)
    ext = [s for s in seq if s["phase"] == "draft_extend"]
    assert [s["draft"]["accept"] for s in ext] == ["all", "one", "all"]
    assert ext[2]["prefix"] == [p + 1 for p in ext[1]["prefix"]]                           # one: + 1


def test_single_phase_task_runs_the_other_phase_native(S, MT):
    m = DF.meta(MT, phases=["draft_decode"])
    seq = S.probe_sequences_for(None, Env(m), "cached", "draft_decode", 4)
    assert {r for p, r in _runs(seq) if p == "draft_extend"} == {"native"}
    assert {r for p, r in _runs(seq) if p == "draft_decode"} == {"candidate"}
    with pytest.raises(NotImplementedError):
        S.probe_sequences_for(None, Env(m), "single", "draft_extend", 4)                    # phase not frozen


def test_prefix_excl_q_env(S, meta):
    seq = S.probe_sequences_for(None, Env(meta, sem="prefix_excl_q"), "cached", "draft_extend", 4)
    assert seq[0]["args"][1]["seq_lens"] == seq[0]["prefix"]


@pytest.mark.parametrize("fault,msg", [("positions", "built positions"), ("seq_lens", "built seq_lens"),
                                       ("kv", "another KV object")])
def test_built_faults_are_refused(S, meta, fault, msg):
    with pytest.raises(S.ProbeSeqError, match=msg):
        S.probe_sequences_for(None, Env(meta, fault=fault), "cached", "draft_decode", 4)


def test_env_window_of_gives_each_step_its_kv_window(S, meta):
    # MKDRAFT3-G2: the LA probe requires a candidate step's KV window when the contract declares kv_write
    seq = S.probe_sequences_for(None, Env(meta), "cached", "draft_decode", 4)
    assert all(s["window"] is None and "mwin" not in s for s in seq)                         # unchanged without it
    env = Env(meta)
    env.window_of = lambda a, kw: [{"seq_len": n, "first_block": 0, "base": 0, "n": n} for n in kw["seq_lens"]]
    env.mwin_of = lambda a, kw: {"index_k": [{"seq_len": n, "first_block": 0} for n in kw["seq_lens"]]}
    seq = S.probe_sequences_for(None, env, "cached", "draft_decode", 4)
    assert all([w["seq_len"] for w in s["window"]] == s["seq_lens"] for s in seq)
    assert all([w["seq_len"] for w in s["mwin"]["index_k"]] == s["seq_lens"] for s in seq)


def test_env_without_drafter_calls_is_refused(S, meta):
    env = Env(meta)
    env.draft_kv = None
    with pytest.raises(NotImplementedError, match="draft_kv"):
        S.probe_sequences_for(None, env, "cached", "draft_extend", 4)


def test_target_task_refused(S):
    meta = {"mt": {"schema": "mk.mt/1", "phases": ["decode"]}, "widths": [1], "context_buckets": [1024]}
    with pytest.raises(S.ProbeSeqError, match="not a drafter task"):
        S.plan(meta, "cycle_cached", "draft_decode", 4)
    with pytest.raises(NotImplementedError):
        S.seq_name("tv_cached", "target_verify")


def _mut(seq, i, path, value):
    out = copy.deepcopy(seq)
    o = out[i]
    for k in path[:-1]:
        o = o[k]
    o[path[-1]] = value
    return out


def test_plan_violations_are_refused(S, meta, MT):
    seq = S.plan(meta, "cycle_cached", "draft_decode", 4)
    assert S.check_plan(seq, meta, "cycle_cached", "draft_decode") is True
    i1 = next(i for i, s in enumerate(seq) if s["draft"]["cycle"] == 1 and s["phase"] == "draft_extend")
    cases = [
        (_mut(seq, i1 + 1, ("draft", "seed_from"), 0), "seed from step 0"),               # stale seed (cycle 0's)
        (_mut(seq, i1, ("prefix",), seq[0]["prefix"]), "previous prefix"),                 # prefix not advanced
        (_mut(seq, 3, ("positions",), [p + 1 for p in seq[3]["positions"]]), "a_r - 1"),
        (_mut(seq, 0, ("positions",), list(range(seq[0]["T"]))), "extend rows"),
        (_mut(seq, 2, ("draft", "kv"), "other"), "KV buffers"),
        (_mut(seq, 1, ("draft", "runs"), "native"), "runs native != candidate"),
        ([s for s in seq if s["draft"]["cycle"] == 0], "cycle.s. < 2"),
        ([s for s in seq if not (s["draft"]["cycle"] == 1 and s["draft"]["sub"] == 4)], "sub-steps != 5"),
    ]
    for bad, msg in cases:
        with pytest.raises(S.ProbeSeqError, match=msg):
            S.check_plan(bad, meta, "cycle_cached", "draft_decode")
    one = copy.deepcopy(seq)
    for s in one:                                         # both cycles 'all': the 'one' pattern never used
        s["draft"]["accept"] = "all"
    with pytest.raises(S.ProbeSeqError, match="never used"):
        S.check_plan(one, meta, "cycle_cached", "draft_decode")


def test_probe_seq_bytes_unchanged():
    r = subprocess.run(["git", "-C", LAYER, "show", "68fb3fd5:./examples/probe_sequences/probe_seq.py"],
                       capture_output=True, timeout=60)
    if r.returncode != 0:
        pytest.skip("no git object 68fb3fd5 (tarball / shallow clone)")
    with open(PS, "rb") as fh:
        assert fh.read() == r.stdout
