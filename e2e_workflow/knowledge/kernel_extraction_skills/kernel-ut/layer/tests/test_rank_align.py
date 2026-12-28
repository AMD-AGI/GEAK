"""judge/rank_exec.py MKMTP-T07 / MKMTP2: the timed samples of a multi-rank leg open at one agreed instant (the ranks
agree on a start deadline on the shared CLOCK_MONOTONIC, arm a GPU start gate with the start event behind it, busy-spin
to the deadline and open the gate before launching the call), so a host launch skew between the ranks does not enter
the per-sample max (T07: stub/native 0.62-1.50 with a host barrier only; MKMTP's device rendezvous still left 84-160 us,
and a host deadline alone 10-28 us on a slow host thread: GPU acceptance runs in scratch/mkmtp/t07/FINDINGS.md).

CPU only. A discrete-event model of two ranks (one thread each, a fake torch per rank): every rank has a host clock and
a GPU stream clock; the timed layer is local work A, an all-reduce (completes when the last rank arrives), local work
B. EVERY host-side synchronisation releases the ranks with an injected per-rank delay, as the T07 host does: the gloo
barrier and gloo all-reduces (a C6 wake-up) and -- MKMTP2 -- also the host poll that sees a device collective complete
(probe d1: the ranks see the completion 65-90 us apart; the earlier model released every host together there, which
is why 387e1ae7 passed it). Only a busy-spin on the shared clock releases a rank on time. A rank may also have a COLD
core (MKMTP2 probe d6 + host ramp test: after sleeping in a host wait, a core runs ~3x slower for its first ~4 ms of
work, so its start.record() and launch are slower than its peer's): modelled as 3x host costs for COLD_US after every
host-side wake on the ranks ``cold`` names (``cold(rank)`` = how long, us; float("inf"): a persistently slow core,
as one rank had for whole legs in acceptance a1-a6). The judge's GPU start gate is modelled by ``_FakeGate``: an event
recorded while the gate is armed is stamped when the gate opens.
``rx.time_case`` / ``rx.merge_time`` / ``rx._measure`` run unchanged on top of it.

Adversarial both ways: a stub consistently slower / faster still leaves the band; a stub 14% slow on alternate ranks
(also when the slow rank is the one launching early, the case a host-stamp correction would hide) still FAILs; host
work inside the call stays timed; a missed deadline is retaken by every rank, decided on host stamps, never on the
sample's duration."""
import importlib.util
import os
import sys
import threading
import time as _real_time

import pytest

TESTS = os.path.dirname(os.path.abspath(__file__))
JUDGE = os.path.join(os.path.dirname(TESTS), "judge")
GHZ = 2.1               # fake shader clock for torch.cuda._sleep (cycles -> us)


def _load(path, alias):
    saved = list(sys.path)
    try:
        spec = importlib.util.spec_from_file_location(alias, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[alias] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path[:] = saved


@pytest.fixture()
def rx(monkeypatch):
    mod = _load(os.path.join(JUDGE, "rank_exec.py"), f"_t_ra_{os.urandom(4).hex()}")
    monkeypatch.setattr(mod, "time", _FakeTime())
    monkeypatch.setattr(mod, "_start_gate", lambda torch: _FakeGate(), raising=False)
    return mod


class _FakeGate:
    """The judge's GPU start gate on the calling rank's simulated stream."""

    def arm(self, stream):
        s = _TLS.rank
        s.gate_armed, s.gated = True, []
        return 1

    def open(self, token):
        s = _TLS.rank
        t = max(s.gpu, s.host)
        for ev in s.gated:
            ev.ts = t
        s.gpu, s.gate_armed, s.gated = t, False, []
        s.host += 0.1


_TLS = threading.local()


class _FakeTime:
    """rank_exec's ``time``: host stamps come from the calling rank's simulated host clock (us); reading the
    monotonic clock costs 0.5 us (so a busy-spin advances); ``jump`` models the thread losing its core."""

    def time_ns(self):
        return int(_TLS.rank.host * 1000)

    def perf_counter(self):
        return _TLS.rank.host / 1e6

    def monotonic_ns(self):
        s = _TLS.rank
        if s.spin_to is not None and s.mono_calls >= 1 and s.host < s.spin_to - 5.0:
            s.host = s.spin_to - 5.0           # the busy-spin to the deadline (the reads after the in-time check),
                                               # fast-forwarded: nothing else runs on this rank meanwhile
        s.host += 0.5
        s.mono_calls += 1
        hit = s.jumps.pop((s.agrees_max, s.mono_calls), None)
        if hit:
            s.host += hit
        return int(s.host * 1000)

    def __getattr__(self, name):
        return getattr(_real_time, name)


class _World:
    def __init__(self, n):
        self.n, self.bar, self.slots = n, threading.Barrier(n), [None] * n

    def exchange(self, rank, value):
        self.slots[rank] = value
        self.bar.wait()
        vals = list(self.slots)
        self.bar.wait()
        return vals


class _SimRank:
    LAUNCH_US = 20.0          # host cost of launching the layer
    RENDEZVOUS_HOST_US = 30.0  # host cost of a device all_reduce call

    COLD_US, COLD_FACTOR, RECORD_US = 4000.0, 3.0, 5.0

    def __init__(self, world, rank, work, skew, release=None, jumps=None, cold=None):
        self.world, self.rank, self.work, self.skew = world, rank, work, skew
        self.release = release or (lambda r, i: 0.0)
        self.cold = cold or (lambda r: 0.0)
        self.woke, self.spin_to = -1e18, None
        self.gate_armed, self.gated = False, []
        self.host, self.gpu, self.calls, self.barriers, self.syncs = 0.0, 0.0, 0, 0, 0
        self.agrees_max, self.mono_calls = 0, 0
        self.jumps = dict(jumps or {})     # {(agree_max count, monotonic call after it): us}

    def released(self, t):
        """A host-side synchronisation that completed at ``t`` returns on this rank after its release delay."""
        self.host = max(self.host, t) + self.release(self.rank, self.syncs)
        self.syncs += 1
        self.woke = self.host

    def factor(self):
        """Host cost multiplier: a cold rank's core is slow for cold(rank) us after it woke from a host wait."""
        return self.COLD_FACTOR if self.host - self.woke < self.cold(self.rank) else 1.0


class _Event:
    def __init__(self, sim):
        self.sim, self.ts = sim, None

    def record(self, stream=None):
        s = self.sim
        s.host += (s.factor() - 1.0) * s.RECORD_US          # the extra cost of the call on a cold core
        if s.gate_armed:                                    # stamped when the gate opens
            s.gated.append(self)
            s.host += 1.0
            return
        self.ts = max(s.gpu, s.host)
        s.gpu = self.ts
        s.host += 1.0

    def synchronize(self):
        self.sim.host = max(self.sim.host, self.ts)

    def query(self):
        """A host poll ends after the GPU passed the event + this rank's release delay (MKMTP2 probe d1: the ranks see
        a device collective complete at different times)."""
        self.sim.released(self.ts)
        return True

    def elapsed_time(self, other):
        return (other.ts - self.ts) / 1000.0


def _fake_torch(sim):
    class Cuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def synchronize():
            sim.host = max(sim.host, sim.gpu)

        @staticmethod
        def Event(enable_timing=False):
            return _Event(sim)

        @staticmethod
        def current_stream():
            return "stream"

        @staticmethod
        def _sleep(cycles):
            sim.gpu = max(sim.gpu, sim.host) + cycles / (GHZ * 1000.0)
            sim.host += 1.0

    class Dist:
        @staticmethod
        def all_reduce(t, group=None):
            """A device all-reduce (5d284286's gpu_rendezvous): completes on every GPU when the last rank arrived."""
            assert group == "dev", group
            sim.host += sim.RENDEZVOUS_HOST_US
            arrival = max(sim.gpu, sim.host)
            sim.gpu = max(sim.world.exchange(sim.rank, arrival))

    class Torch:
        cuda = Cuda
        distributed = Dist

        @staticmethod
        def zeros(*a, **k):
            return [0.0]

    return Torch


class _H:
    @staticmethod
    def cache_policy():
        return {"mode": "read-evict", "bytes": 1 << 20}

    @staticmethod
    def _flush_buffer(torch, size):
        return None

    @staticmethod
    def flush_cache(torch, mb=None):
        s = _TLS.rank
        s.gpu = max(s.gpu, s.host) + 100.0
        s.host += 1.0

    @staticmethod
    def _host_dispatch_ms(torch, fn):
        return 0.01

    @staticmethod
    def _timing_result(d, w, timer, detail, host, primed, policy):
        return {"ms": d, "wall_ms": w, "timer": timer, "host_ms": host, "primed": bool(primed),
                "cache_condition": policy}


ONE_HOST = ["node", "boot-1", 4026531834]


class _CtlSim:
    """The judge's _Ctl over the simulated world: barrier / agree / agree_max are host collectives (gloo) and release
    every rank with its injected delay; ``dev_group`` is there for 5d284286's gpu_rendezvous."""

    def __init__(self, sim, aligned, hosts=None):
        self.sim, self.dev_token = sim, None
        self.group = "gloo" if aligned else None
        self.dev_group = "dev" if aligned else None
        self.hosts = hosts or [ONE_HOST] * sim.world.n

    def _coll(self, value):
        s = self.sim
        vals = s.world.exchange(s.rank, (s.host, value))
        s.released(max(v[0] for v in vals))
        return [v[1] for v in vals]

    def agree(self, ok):
        return all(self._coll(bool(ok)))

    def agree_max(self, value):
        out = max(self._coll(int(value)))
        self.sim.agrees_max += 1
        self.sim.mono_calls = 0
        self.sim.spin_to = out / 1000.0
        return out

    def barrier(self):
        s = self.sim
        t = max(s.world.exchange(s.rank, s.host))
        s.host = t + s.skew(s.rank, s.barriers)
        s.barriers += 1
        s.woke = s.host


def _layer(sim):
    """The timed callable: A (local), all-reduce, B (local); ``work(rank, k) -> (A_us, B_us[, host_us])`` for call k
    (``host_us``: host-side work of the call before it launches, e.g. Python in an eager forward)."""
    def call():
        s = sim
        w = s.work(s.rank, s.calls)
        a, b, hw = (w + (0.0,))[:3]
        s.calls += 1
        launch = s.LAUNCH_US * s.factor()
        begin = max(s.gpu, s.host + hw + launch)
        s.host += hw + launch
        coll = max(s.world.exchange(s.rank, begin + a))
        s.gpu = coll + b
    return call


def _leg(rx, work, skew, *, aligned=True, repeats=15, n=2, release=None, jumps=None, hosts=None, cold=None):
    """One leg: ``n`` simulated ranks run rx.time_case; returns the per-rank rows (as _Rank.do 'time' builds them).
    ``jumps``: {rank: {(agree_max count, monotonic call): us}}."""
    world, rows, errs = _World(n), [None] * n, []

    def run(r):
        sim = _SimRank(world, r, work, skew, release, (jumps or {}).get(r), cold)
        _TLS.rank = sim
        try:
            out = rx.time_case(_H, _fake_torch(sim), _CtlSim(sim, aligned, hosts), _layer(sim), graph=False,
                               cases=None, settle_s=0.0, warmup=2, repeats=repeats)
            rows[r] = {"rank": r, "cases": [{"sig": "w4", "regime": "decode", "m": 4, "ms": out["ms"],
                                             "wall_ms": out["wall_ms"], "timer": out["timer"],
                                             "cache_condition": out["cache_condition"], "samples": out["samples"],
                                             "start_ns": out.get("start_ns"), "rank_align": out.get("rank_align"),
                                             "align_retakes": out.get("align_retakes"),
                                             "primed": out["primed"], "host_ms": out["host_ms"]}]}
        except BaseException as exc:  # noqa: BLE001
            errs.append(exc)
            world.bar.abort()

    ts = [threading.Thread(target=run, args=(r,)) for r in range(n)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(60)
    if errs:
        raise errs[0]
    return rows


class _Pool:
    def __init__(self, rx, work, skew, aligned, release=None, cold=None):
        self.rx, self.work, self.skew, self.aligned, self.release, self.cold = rx, work, skew, aligned, release, cold

    def run(self, mode, **kw):
        if mode == "list":
            return [{"sigs": ["w4"]}, {"sigs": ["w4"]}]
        return _leg(self.rx, self.work, self.skew, aligned=self.aligned, release=self.release, cold=self.cold)


def _stub(rx, base_work, stub_work, base_skew, stub_skew, aligned=True, base_release=None, stub_release=None,
          base_cold=None, stub_cold=None):
    per_case, _ = rx._measure(_Pool(rx, base_work, base_skew, aligned, base_release, base_cold),
                              _Pool(rx, stub_work, stub_skew, aligned, stub_release, stub_cold),
                              (0.95, 1.10), None, mode="stub", sleep=lambda s: None)
    return per_case[0]


def _in_band(rx, sp):
    lo, hi = rx.C["SPEEDUP_BAND"]
    return lo <= sp <= hi


NATIVE = lambda r, k: (600.0, 600.0)          # noqa: E731          # 1.2 ms layer, the same on both ranks
NO_SKEW = lambda r, i: 0.0          # noqa: E731
# a C6 wake-up: on every barrier exit one rank (alternating) is released 180 us after the other
ALT_SKEW = lambda r, i: 180.0 if r == i % 2 else 0.0          # noqa: E731
EARLY0 = lambda r, i: 0.0 if r == 0 else 180.0          # noqa: E731 rank 0 always launches 180 us early
# MKMTP2: what is left after any host-side synchronisation (gloo collective, device-collective poll): rank 1 returns
# 150 us after rank 0 (probe d1: 65-90 us on a slow host; i2: 84-160 us)
RESID = lambda r, i: 150.0 if r == 1 else 0.0          # noqa: E731
RESID_ALT = lambda r, i: 150.0 if r == i % 2 else 0.0          # noqa: E731
RELEASES = [None, RESID, RESID_ALT]
QUIET_MS = 1.221        # an unskewed run: the layer + its 20 us launch + the start record


def test_skew_is_what_the_host_barrier_measured(rx):
    """The T07 mechanism, reproduced: without alignment the per-sample max is layer + launch skew (1.40 ms for a
    1.2 ms layer + its 20 us launch), and the early rank's elapsed carries the skew; aligned, what an unskewed run
    measures (the layer + its own host launch: the window opens on an idle stream as before)."""
    rows = _leg(rx, NATIVE, ALT_SKEW, aligned=False)
    s0, s1 = (r["cases"][0]["samples"] for r in rows)
    assert all(abs(a - b) == pytest.approx(0.18, abs=0.005) for a, b in zip(s0, s1))     # rank gap == launch skew
    old = rx.merge_time(rows)[0]
    assert old["rank_align"] == "none" and old["ms"] == pytest.approx(1.40, abs=0.005)
    assert old["start_skew_us"] == pytest.approx(180.0, abs=5)
    quiet = rx.merge_time(_leg(rx, NATIVE, NO_SKEW, aligned=False))[0]
    assert quiet["ms"] == pytest.approx(QUIET_MS, abs=0.003)
    for release in RELEASES:
        new = rx.merge_time(_leg(rx, NATIVE, ALT_SKEW, release=release))[0]
        assert new["rank_align"] == "deadline_gate" and new["ms"] == pytest.approx(quiet["ms"], abs=0.002), release
        assert abs(new["rank_ms"][0] - new["rank_ms"][1]) <= 0.002 and new["start_skew_us"] <= 2.0, new
        assert "start_ns" not in new and "samples" not in new


@pytest.mark.parametrize("release", [RESID, RESID_ALT])
def test_residual_release_skew_does_not_enter_the_samples(rx, release):
    """MKMTP2 (fails on 5d284286): a rank that sees a host-side synchronisation complete 150 us after its peer. The
    device-collective rendezvous left that in every sample (merged = layer + 150 us; i2 rounds 1-2); opened at an
    agreed deadline, the leg equals an unskewed one."""
    rows = _leg(rx, NATIVE, NO_SKEW, release=release)
    m = rx.merge_time(rows)[0]
    assert m["ms"] == pytest.approx(QUIET_MS, abs=0.002), m
    assert abs(m["rank_ms"][0] - m["rank_ms"][1]) <= 0.002 and m["start_skew_us"] <= 2.0, m
    assert m["rank_gap_us"] <= 2.0, m
    old = rx.merge_time(_leg(rx, NATIVE, NO_SKEW, aligned=False, release=release))[0]
    assert old["rank_gap_us"] == pytest.approx(0.0, abs=2.0)      # rank_gap_us: a plain per-sample statistic


def test_native_vs_native_in_band_whatever_the_skew(rx):
    """Fails without alignment (a skewed native leg against a quiet stub leg gave 1.15) and on 5d284286 (a residual
    release skew on one leg only: 1.12, out of band)."""
    for bs, ss, br, sr in ((ALT_SKEW, NO_SKEW, None, None), (NO_SKEW, ALT_SKEW, None, None),
                           (EARLY0, ALT_SKEW, None, None), (NO_SKEW, NO_SKEW, RESID, None),
                           (NO_SKEW, NO_SKEW, None, RESID_ALT), (ALT_SKEW, EARLY0, RESID_ALT, RESID)):
        c = _stub(rx, NATIVE, NATIVE, bs, ss, base_release=br, stub_release=sr)
        assert c["speedup"] == pytest.approx(1.0, abs=0.01) and c["timing_status"] == "ok", c
        assert c["rank_align"] == "deadline_gate"
        for leg in ("baseline", "current"):
            assert c["start_skew_us"][leg] <= 2.0 and abs(c["rank_ms"][leg][0] - c["rank_ms"][leg][1]) <= 0.002, c


@pytest.mark.parametrize("skew", [NO_SKEW, ALT_SKEW, EARLY0])
def test_consistently_slow_or_fast_stub_still_fails(rx, skew, release=None):
    slow = lambda r, k: (690.0, 690.0)          # noqa: E731  15% slower on every rank
    fast = lambda r, k: (510.0, 510.0)          # noqa: E731  15% faster on every rank
    c = _stub(rx, NATIVE, slow, skew, skew, base_release=release, stub_release=release)
    assert c["speedup"] == pytest.approx(1 / 1.15, abs=0.01) and not _in_band(rx, c["speedup"]), c
    c = _stub(rx, NATIVE, fast, skew, skew, base_release=release, stub_release=release)
    assert c["speedup"] == pytest.approx(1 / 0.85, abs=0.01) and not _in_band(rx, c["speedup"]), c


@pytest.mark.parametrize("skew", [NO_SKEW, ALT_SKEW, EARLY0])
def test_rank_alternating_slow_stub_fails_and_is_not_interference(rx, skew, release=None):
    """14% slow on one rank per call, alternating ranks: every sample's max carries it (0.877, out of band), the pair
    is not classified as interference (status ok: it is the code, not the box) and no sample was retaken (a retake
    is decided on host stamps, never on what the sample measured)."""
    alt = lambda r, k: (600.0 + 168.0, 600.0) if r == k % 2 else (600.0, 600.0)     # noqa: E731
    c = _stub(rx, NATIVE, alt, skew, skew, base_release=release, stub_release=release)
    assert c["speedup"] == pytest.approx(1 / 1.14, abs=0.01) and not _in_band(rx, c["speedup"]), c
    assert c["timing_status"] == "ok" and c["contended_pairs"] == [], c
    assert c["align_retakes"] == {"baseline": 0, "current": 0}, c


def test_slow_early_launching_rank_is_not_hidden(rx, release=None):
    """Rank 0 launches 180 us early and its pre-collective work is 168 us (14%) slower: subtracting the host lead
    would hide it inside the head start; aligned windows open together, so it is measured."""
    slow0 = lambda r, k: (768.0, 600.0) if r == 0 else (600.0, 600.0)               # noqa: E731
    c = _stub(rx, NATIVE, slow0, EARLY0, EARLY0, base_release=release, stub_release=release)
    assert c["speedup"] == pytest.approx(1 / 1.14, abs=0.01) and not _in_band(rx, c["speedup"]), c


def test_merge_time_refuses_mixed_alignment(rx):
    rows = _leg(rx, NATIVE, NO_SKEW)
    rows[1]["cases"][0]["rank_align"] = "none"
    with pytest.raises(RuntimeError, match="different alignments"):
        rx.merge_time(rows)


@pytest.mark.parametrize("skew", [NO_SKEW, ALT_SKEW, EARLY0])
@pytest.mark.parametrize("ranks", [(0, 1), (1,), (0,)])
def test_host_work_inside_the_call_is_still_timed(rx, skew, ranks, release=None):
    """MKMTP review finding 1: a stub with 300 us more HOST work before it launches (eager forward) is 300 us slower
    end to end; a GPU delay ahead of the start event let the host do it early and the stub passed (1.00). The start
    event is recorded on an idle stream before the call, so the host work is in the window: FAIL."""
    hostly = lambda r, k: (600.0, 600.0, 300.0 if r in ranks else 0.0)          # noqa: E731
    c = _stub(rx, NATIVE, hostly, skew, skew, base_release=release, stub_release=release)
    assert c["speedup"] == pytest.approx(QUIET_MS / (QUIET_MS + 0.3), abs=0.01) and not _in_band(rx, c["speedup"]), c


@pytest.mark.parametrize("release", RELEASES)
def test_extra_gpu_work_is_measured_in_full(rx, release):
    """150 us more GPU work on every rank: speedup = layer / (layer + 150 us), as on a single rank."""
    gpu = lambda r, k: (675.0, 675.0)          # noqa: E731
    c = _stub(rx, NATIVE, gpu, ALT_SKEW, ALT_SKEW, base_release=release, stub_release=release)
    assert c["speedup"] == pytest.approx(QUIET_MS / (QUIET_MS + 0.15), abs=0.005), c


def test_late_agreement_is_retaken_by_every_rank(rx):
    """The deadline becomes known on rank 1 after it passed (a gloo exit 9 ms late, beyond the lead): every rank
    drops the sample and retakes it; the leg stays aligned and keeps its sample count."""
    late = lambda r, i: 9000.0 if (r == 1 and i in (3, 4)) else 0.0          # noqa: E731
    rows = _leg(rx, NATIVE, NO_SKEW, release=late)
    c0, c1 = (r["cases"][0] for r in rows)
    assert c0["align_retakes"] == c1["align_retakes"] >= 1
    assert len(c0["samples"]) == len(c1["samples"]) == 15 == len(c0["start_ns"])
    m = rx.merge_time(rows)[0]
    assert m["ms"] == pytest.approx(QUIET_MS, abs=0.002) and m["align_retakes"] >= 1, m
    assert all(abs(a - b) <= 0.002 for a, b in zip(c0["samples"], c1["samples"]))


def test_start_recorded_late_is_retaken(rx):
    """Rank 0 loses its core for 2.4 ms while spinning to the 5th deadline (it was 5 us ahead): its start event is
    ~2.4 ms late, so the sample would carry the skew; it is retaken by both ranks."""
    rows = _leg(rx, NATIVE, NO_SKEW, jumps={0: {(5, 3): 2400.0}})
    c0, c1 = (r["cases"][0] for r in rows)
    assert c0["align_retakes"] == c1["align_retakes"] == 1
    assert len(c0["samples"]) == len(c1["samples"]) == 15
    assert all(abs(a - b) <= 0.002 for a, b in zip(c0["samples"], c1["samples"]))
    assert rx.merge_time(rows)[0]["ms"] == pytest.approx(QUIET_MS, abs=0.002)


def test_too_many_missed_deadlines_refuse_the_leg(rx, monkeypatch):
    monkeypatch.setattr(rx, "RANK_ALIGN_MAX_RETAKES", 5)
    late = lambda r, i: 9000.0 if r == 1 else 0.0          # noqa: E731
    with pytest.raises(RuntimeError, match="missed their start deadline"):
        _leg(rx, NATIVE, NO_SKEW, release=late)


@pytest.mark.parametrize("hosts", [[ONE_HOST, ["node2", "boot-2", 4026531834]],
                                   [ONE_HOST, ["node", "boot-1", 4026532999]],      # another time namespace
                                   [ONE_HOST, ["node", None, 4026531834]]])
def test_ranks_without_one_host_clock_are_refused(rx, hosts):
    with pytest.raises(RuntimeError, match="do not share one host clock"):
        _leg(rx, NATIVE, NO_SKEW, hosts=hosts)


def test_kernel_without_time_namespaces_is_one_clock(rx):
    """No /proc/self/ns/time (kernels before 5.6): there is no time namespace, every process reads one clock."""
    rows = _leg(rx, NATIVE, NO_SKEW, hosts=[["node", "boot-1", None]] * 2)
    assert rows[0]["cases"][0]["rank_align"] == "deadline_gate"
    with pytest.raises(RuntimeError, match="do not share one host clock"):
        _leg(rx, NATIVE, NO_SKEW, hosts=[["node", "boot-1", None], ONE_HOST])


def test_single_rank_is_not_aligned(rx):
    rows = _leg(rx, NATIVE, NO_SKEW, aligned=False, n=1)
    c = rows[0]["cases"][0]
    assert c["rank_align"] == "none" and c["align_retakes"] == 0


def test_start_deadline_spins_to_the_agreed_instant(rx):
    """start_deadline: the max over the ranks of now + lead; spin_until: a busy-spin (no sleep) to it."""
    seen = []

    class Ctl:
        @staticmethod
        def agree_max(v):
            seen.append(v)
            return v + 7000

    world = _World(1)
    _TLS.rank = _SimRank(world, 0, NATIVE, NO_SKEW)
    _TLS.rank.host = 100.0
    dl, ok = rx.start_deadline(Ctl, 2000)
    assert ok and dl == seen[0] + 7000 and seen[0] == pytest.approx((100.5 + 2000) * 1000, abs=1)
    assert rx.RANK_ALIGN_LEAD_US >= 8000          # covers the ~6 ms core speed ramp after a host wait (MKMTP2)
    _TLS.rank.spin_to = dl / 1000.0
    rx.spin_until(dl)
    assert dl <= _TLS.rank.host * 1000 <= dl + 500          # released within one clock read of the deadline
    late, ok = rx.start_deadline(type("C", (), {"agree_max": staticmethod(lambda v: v - 3_000_000)}), 2000)
    assert not ok


def test_no_device_rendezvous_left(rx):
    assert not hasattr(rx, "gpu_rendezvous") and not hasattr(rx, "RANK_ALIGN_DELAY_CYCLES")


def test_ctl_gathers_host_clock_identity(rx):
    made, gathered = [], []

    def make(n):
        class Dist:
            @staticmethod
            def is_available():
                return True

            @staticmethod
            def is_initialized():
                return True

            @staticmethod
            def get_world_size():
                return n

            @staticmethod
            def new_group(backend):
                made.append(backend)
                return backend

            @staticmethod
            def all_gather_object(out, obj, group=None):
                gathered.append(group)
                out[:] = [obj] * len(out)

        class T:
            distributed = Dist
        return T

    c = rx._Ctl(make(2))
    assert (c.group, made, gathered) == ("gloo", ["gloo"], ["gloo"])
    assert c.hosts[0] == c.hosts[1] == rx._clock_identity() and all(x is not None for x in c.hosts[0])
    assert rx._rank_aligned(c) is True
    made.clear()
    solo = rx._Ctl(make(1))
    assert solo.group is None and made == [] and rx._rank_aligned(solo) is False


RAMP1 = lambda r: 4000.0 if r == 1 else 0.0          # noqa: E731  rank 1's core ramps up for 4 ms after a wait
RAMP0 = lambda r: 4000.0 if r == 0 else 0.0          # noqa: E731
SLOW1 = lambda r: float("inf") if r == 1 else 0.0          # noqa: E731  rank 1's core is slow for the whole leg


@pytest.mark.parametrize("cold", [RAMP1, RAMP0])
def test_cold_core_is_warmed_by_the_spin(rx, cold, monkeypatch):
    """MKMTP2: one rank's core is cold after the host wait (3x host costs for 4 ms). The 8 ms spin to the deadline
    warms it: the leg equals an unskewed one. With a 2 ms lead the gate still opens both windows together (rank gap
    unchanged), and the cold launch is timed, on the leg's max (host work inside the call is in the window)."""
    m = rx.merge_time(_leg(rx, NATIVE, NO_SKEW, cold=cold))[0]
    assert m["ms"] == pytest.approx(QUIET_MS, abs=0.002) and m["rank_gap_us"] <= 2.0 and m["start_skew_us"] <= 2.0, m
    c = _stub(rx, NATIVE, NATIVE, NO_SKEW, NO_SKEW, base_cold=cold)
    assert c["speedup"] == pytest.approx(1.0, abs=0.003), c
    monkeypatch.setattr(rx, "RANK_ALIGN_LEAD_US", 2000)
    short = rx.merge_time(_leg(rx, NATIVE, NO_SKEW, cold=cold))[0]
    assert short["rank_gap_us"] <= 2.0 and short["start_skew_us"] <= 2.0, short
    assert short["ms"] == pytest.approx(QUIET_MS + 0.040, abs=0.002), short      # the cold launch (3 x 20 us)


def test_slow_core_does_not_skew_the_start_but_its_launch_is_timed(rx):
    """MKMTP2 (acceptance a1-a6 on 827ec6a7 / e6dc7ebb, fails there): rank 1's core is slow for the whole leg, so its
    start.record() costs 3x. Recorded after the spin, its window opened ~10 us late (rank gap 10 us). Behind the gate
    both windows open when the gate opens; the slow launch (60 us instead of 20) stays in the window and on the
    leg's max: a native leg with the slow core against a quiet one is (layer + 60 us) / (layer + 20 us)."""
    m = rx.merge_time(_leg(rx, NATIVE, NO_SKEW, cold=SLOW1))[0]
    assert m["rank_gap_us"] <= 2.0 and m["start_skew_us"] <= 2.0, m
    assert m["ms"] == pytest.approx(QUIET_MS + 0.040, abs=0.002), m
    c = _stub(rx, NATIVE, NATIVE, NO_SKEW, NO_SKEW, base_cold=SLOW1)
    assert c["speedup"] == pytest.approx((QUIET_MS + 0.040) / QUIET_MS, abs=0.003), c


def test_start_gate_refused_without_hip(rx):
    """No HIP (hipStreamWaitValue32): multi-rank timing is refused, never run unaligned."""
    class V:
        hip = None

    class T:
        version = V
    with pytest.raises(RuntimeError, match="needs ROCm/HIP"):
        rx._StartGate(T)


def test_deadline_learnt_late_is_retaken_even_within_the_slack(rx):
    """Rank 1 learns the deadline 20 us after it passed (a gloo exit 8.02 ms late): its gate opens 20 us late, inside
    the 50 us slack, but the deadline was already gone, so every rank retakes the sample."""
    late = lambda r, i: 8020.0 if (r == 1 and i == 6) else 0.0          # noqa: E731  sync 6 = the 4th agreement
    rows = _leg(rx, NATIVE, NO_SKEW, release=late)
    c0, c1 = (r["cases"][0] for r in rows)
    assert c0["align_retakes"] == c1["align_retakes"] == 1
    assert all(abs(a - b) <= 0.002 for a, b in zip(c0["samples"], c1["samples"]))


class _FakeHip:
    """libamdhip64 as _StartGate calls it (ctypes), recording the calls; ``apply``: whether the wait holds."""

    def __init__(self, apply=True, wait_rc=0):
        import ctypes
        self.ctypes, self.calls, self.apply, self.wait_rc = ctypes, [], apply, wait_rc
        self.buf = ctypes.create_string_buffer(64)
        hip = self

        class Fn:                                    # a ctypes function: settable argtypes, callable
            argtypes = None

            def __call__(self, *a):
                return hip._wait(*a)
        self.hipStreamWaitValue32 = Fn()

    def hipHostMalloc(self, pptr, size, flags):
        self.calls.append(("malloc", size.value, flags.value))
        pptr._obj.value = self.ctypes.addressof(self.buf)
        return 0

    def hipHostGetDevicePointer(self, pdev, host, flags):
        pdev._obj.value = host.value
        return 0

    def _wait(self, stream, dev, value, flags, mask):
        self.calls.append(("wait", stream.value, value, flags, mask))
        self.waiting = value if self.apply else None
        return self.wait_rc


def _real_gate(rx, monkeypatch, hip):
    import ctypes
    monkeypatch.setattr(ctypes, "CDLL", lambda name: hip)

    class V:
        hip = "6.4"

    class T:
        version = V
    return rx._StartGate(T)


def test_start_gate_tokens_wait_and_open(rx, monkeypatch):
    hip = _FakeHip()
    g = _real_gate(rx, monkeypatch, hip)
    assert hip.calls[0] == ("malloc", 64, 0x40000000 | 0x2) and g.flag.value == 0

    class S:
        cuda_stream = 0x7F00AA
    toks = [g.arm(S) for _ in range(3)]
    assert toks == [1, 2, 3]
    assert [c for c in hip.calls if c[0] == "wait"] == [("wait", 0x7F00AA, t, 0, 0xFFFFFFFF) for t in toks]
    assert g.flag.value == 0                     # armed, not open: the GPU waits (GTE token)
    g.open(3)
    assert g.flag.value == 3
    g.token = 0xFFFFFFF0                         # wrap: the flag is reset before the next token
    assert g.arm(S) == 1 and g.flag.value == 0


def test_start_gate_arm_failure_leaves_it_open(rx, monkeypatch):
    hip = _FakeHip(wait_rc=1)
    g = _real_gate(rx, monkeypatch, hip)

    class S:
        cuda_stream = 1
    with pytest.raises(RuntimeError, match="hipStreamWaitValue32 failed"):
        g.arm(S)
    assert g.flag.value == g.token == 1           # never a closed gate behind an error


@pytest.mark.parametrize("apply", [True, False])
def test_start_gate_self_test(rx, monkeypatch, apply):
    """The gate must hold an event recorded behind it; a wait that is not applied refuses the timing."""
    hip = _FakeHip(apply=apply)
    g = _real_gate(rx, monkeypatch, hip)
    monkeypatch.setattr(rx, "time", _real_time)

    class Ev:
        def record(self, stream):
            self.after = hip.waiting

        def query(self):
            return self.after is None or g.flag.value >= self.after

        def synchronize(self):
            assert self.query()

    class Cuda:
        @staticmethod
        def current_stream():
            class S:
                cuda_stream = 5
            return S

        @staticmethod
        def synchronize():
            return None

        @staticmethod
        def Event():
            return Ev()

    class T:
        cuda = Cuda
    if apply:
        g.self_test(T, hold_s=0.0005)
        assert g.flag.value == g.token == 1
    else:
        with pytest.raises(RuntimeError, match="did not hold the stream"):
            g.self_test(T, hold_s=0.0005)
        assert g.flag.value == g.token          # opened anyway


def test_loaded_hip_paths_reads_the_maps(rx, monkeypatch, tmp_path):
    maps = tmp_path / "maps"
    maps.write_text("7f00-7f01 r-xp 0 08:01 1 /opt/torch/lib/libamdhip64.so\n"
                    "7f02-7f03 r--p 0 08:01 1 /opt/torch/lib/libamdhip64.so\n7f04-7f05 r-xp 0 0:0 0 [vdso]\n")
    real_open = open
    monkeypatch.setattr("builtins.open", lambda p, *a, **k: real_open(maps if p == "/proc/self/maps" else p, *a, **k))
    assert rx._loaded_hip_paths() == ["/opt/torch/lib/libamdhip64.so"]


# MKMTP2: the same adversarial cases with a residual release skew after every host-side synchronisation
@pytest.mark.parametrize("release", [RESID, RESID_ALT], ids=["resid1", "resid_alt"])
@pytest.mark.parametrize("skew", [NO_SKEW, ALT_SKEW, EARLY0], ids=["no_skew", "alt_skew", "early0"])
def test_adversarial_stubs_with_residual_release_skew(rx, skew, release):
    test_consistently_slow_or_fast_stub_still_fails(rx, skew, release)
    test_rank_alternating_slow_stub_fails_and_is_not_interference(rx, skew, release)
    for ranks in [(0, 1), (1,), (0,)]:
        test_host_work_inside_the_call_is_still_timed(rx, skew, ranks, release)


def test_slow_early_launching_rank_is_not_hidden_with_residual_release_skew(rx):
    test_slow_early_launching_rank_is_not_hidden(rx, release=lambda r, i: 0.0 if r == 0 else 150.0)


def test_rendezvous_order_and_single_rank(rx, monkeypatch):
    """The rank alignment of every sample (MKMTP2; was the device rendezvous): agree the deadline, arm the GPU gate,
    record the start event behind it, spin to the deadline, open the gate, then call the layer; one rank: none of it."""
    logs = {}

    class Gate(_FakeGate):
        def arm(self, stream):
            logs.setdefault(_TLS.rank.rank, []).append("arm")
            return super().arm(stream)

        def open(self, token):
            logs[_TLS.rank.rank].append("open")
            super().open(token)

    spin, agree = rx.spin_until, rx.start_deadline

    def spin_until(dl):
        logs[_TLS.rank.rank].append("spin")
        spin(dl)

    def start_deadline(ctl, lead):
        logs.setdefault(_TLS.rank.rank, []).append("agree")
        return agree(ctl, lead)
    monkeypatch.setattr(rx, "_start_gate", lambda torch: Gate())
    monkeypatch.setattr(rx, "spin_until", spin_until)
    monkeypatch.setattr(rx, "start_deadline", start_deadline)

    def work(r, k):
        logs.setdefault(r, []).append("call")
        return (600.0, 600.0)
    _leg(rx, work, NO_SKEW, repeats=3)
    for r in (0, 1):
        timed = logs[r][logs[r].index("agree"):]
        assert timed == ["agree", "arm", "spin", "open", "call"] * 3, logs[r]
    logs.clear()
    rows = _leg(rx, work, NO_SKEW, aligned=False, n=1, repeats=3)
    assert set(logs[0]) == {"call"} and rows[0]["cases"][0]["rank_align"] == "none"


def test_ctl_device_group_only_multi_rank_cuda(rx):
    """MKMTP2: the control plane is gloo only (no device group any more); one rank: no group at all."""
    made = []

    def make(n):
        class Dist:
            @staticmethod
            def is_available():
                return True

            @staticmethod
            def is_initialized():
                return True

            @staticmethod
            def get_world_size():
                return n

            @staticmethod
            def new_group(backend):
                made.append(backend)
                return backend

            @staticmethod
            def all_gather_object(out, obj, group=None):
                out[:] = [obj] * len(out)

        class T:
            distributed = Dist
        return T

    c = rx._Ctl(make(2))
    assert made == ["gloo"] and not hasattr(c, "dev_group")
    made.clear()
    assert rx._Ctl(make(1)).group is None and made == []
