"""W5 (guard gaps), CPU: each item with its control.

1. weight paths read only in code: fuse_gate.adapter_weight_reads / weights_scan (static) and the guard's gate-time
   record (MK_GUARD_RECORD_READS=1): a missing registered path is reported, a fully declared adapter reports none;
   guard_retrofit adds the scanned paths and refreshes the vendored runtime;
2. IPC handles: a PeerGroup whose constructor fails, an init that fails / is refused after building one, and a refused
   first call leave no handle open (a fake HIP library counts open / close / malloc / free); a normal init keeps them;
3. collective safety: one rank failing before the adapter's own collective makes every rank refuse consistently with
   no hang (thread ranks whose every collective checks that all ranks are in the same kind of collective; a Barrier
   timeout turns a hang into a failure), all ranks succeeding still engages; the split ``connect=``; a GuardRefusal
   from tensors(); and a REAL 4-process gloo run (torch only, skipped without it).

Pure CPU: torch / HIP are fakes in sys.modules except in ``GlooFourRankTest``.
"""

import contextlib
import ctypes
import importlib
import io
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import test_mk_guard as T  # noqa: E402  (adds scripts/ and runtime/ to sys.path)

FG, G = T.FG, T.G
NS, FakeT = T.NS, T.FakeT


# ---------------------------------------------------------------------------
# fakes: thread TP ranks whose collectives must pair by kind, a torch.distributed / torch, a HIP library
# ---------------------------------------------------------------------------

class Slots:
    """The shared state of ``world`` thread ranks: every collective (``mk_all_min`` = ``min``, a fake
    ``all_gather_object`` = ``gather``) meets on one Barrier and checks that every rank is in the same kind of
    collective (gloo would pair a mismatch silently or hang)."""

    def __init__(self, world, timeout=10):
        self.world, self.b = world, threading.Barrier(world, timeout=timeout)
        self.kind, self.val = [None] * world, [None] * world
        self.log = [[] for _ in range(world)]
        self.mismatch, self.gathers = [], [0] * world

    def meet(self, r, kind, val=None):
        self.kind[r], self.val[r] = kind, val
        self.log[r].append(kind)
        self.b.wait()
        kinds, vals = sorted(set(self.kind)), list(self.val)
        self.b.wait()
        if len(kinds) != 1:
            self.mismatch.append((r, kinds))
            raise RuntimeError(f"collective mismatch {kinds}")
        return vals


class SlotGroup:
    """A TP cpu group of one thread rank (rank / size / mk_all_min)."""

    def __init__(self, r, slots):
        self.r, self.slots = r, slots

    def rank(self):
        return self.r

    def size(self):
        return self.slots.world

    def mk_all_min(self, v):
        return min(self.slots.meet(self.r, "min", int(v)))


def fake_dist(world_group=None):
    """A torch.distributed with the collectives an init uses (group = a SlotGroup; None = WORLD)."""
    d = NS()

    def all_gather_object(object_list, obj, group=None):
        g = group if group is not None else d.group.WORLD
        vals = g.slots.meet(g.r, "gather", obj)
        g.slots.gathers[g.r] += 1
        object_list[:] = vals

    def barrier(group=None, async_op=False, device_ids=None):
        g = group if group is not None else d.group.WORLD
        g.slots.meet(g.r, "barrier")

    d.all_gather_object, d.barrier = all_gather_object, barrier
    d.group = NS(WORLD=world_group)
    return d


def fake_torch(dist):
    return NS(distributed=dist, cuda=NS(is_current_stream_capturing=lambda: False, is_available=lambda: False,
                                         synchronize=lambda *a: None))


@contextlib.contextmanager
def fake_modules(dist=None, extra=None):
    dist = dist or fake_dist()
    mods = {"torch": fake_torch(dist), "torch.distributed": dist}
    mods.update(extra or {})
    with mock.patch.dict(sys.modules, mods):
        yield dist


class GuardW5Base(T.GuardBase):
    def setUp(self):
        super().setUp()
        self.installed(T.VLLM_FW["version"])
        self.ks = self.dsv4_ks()
        self.edit(os.path.join(self.ks, "mk_guard.json"), lambda d: d.update(weights=T.DSV4_WEIGHTS))
        self.x = [0.1, -2.0, 3.25, 7.0]
        self.native = T.FakeNativeLayer().forward(self.x)

    def ranks(self, world, make, calls=3, expect_errors=False, timeout=10):
        """``calls`` forwards on ``world`` thread ranks (a fresh Slots); returns (outputs, layers, stderr, slots,
        seconds). A rank raising aborts the barrier (a would-be hang fails fast)."""
        slots = Slots(world, timeout)
        groups = [SlotGroup(r, slots) for r in range(world)]
        layers = [make(g) for g in groups]
        outs, errs = [None] * world, []

        def go(r):
            try:
                outs[r] = [layers[r].forward(self.x) for _ in range(calls)]
            except BaseException as e:  # noqa: BLE001
                errs.append((r, e))
                slots.b.abort()
        err = io.StringIO()
        t0 = time.monotonic()
        with contextlib.redirect_stderr(err):
            ts = [threading.Thread(target=go, args=(r,)) for r in range(world)]
            for t in ts:
                t.start()
            for t in ts:
                t.join(30)
        self.assertFalse(any(t.is_alive() for t in ts), "a rank hung")
        if not expect_errors:
            self.assertEqual(errs, [])
        self.errs = errs
        return outs, layers, err.getvalue(), slots, time.monotonic() - t0

    def decisions(self):
        return {d["rank"]: d for d in G.status()["decisions"] if d.get("phase") == "admit"}


# ---------------------------------------------------------------------------
# 3. collective safety
# ---------------------------------------------------------------------------

class GatherLayer(T.FakeNativeLayer):
    """An adapter whose init runs its own collective on the TP group (the PeerGroup handle exchange) -- and may fail
    before it on some ranks."""
    KS = None
    FAIL = {}          # rank -> exception raised before the collective
    FAIL_AFTER = {}    # rank -> exception raised after it
    SWALLOW = False    # the adapter catches the guard's abort and carries on (it is still a refusal)

    def __init__(self, group, dist):
        super().__init__()
        self.group, self.dist = group, dist

    def _mk_init(self):
        r = self.group.rank()
        self._mk_state = {"half": True}
        if r in GatherLayer.FAIL:
            raise GatherLayer.FAIL[r]
        out = [None] * self.group.size()
        try:
            self.dist.all_gather_object(out, {"rank": r}, group=self.group)
        except Exception:  # noqa: BLE001
            if not GatherLayer.SWALLOW:
                raise
        if r in GatherLayer.FAIL_AFTER:
            raise GatherLayer.FAIL_AFTER[r]
        self._mk_state = {"peers": out}

    def forward(self, x):
        if not G.admit(self, self.KS, T.dsv4_tensors, init=self._mk_init, group=lambda: self.group):
            return T.FakeNativeLayer.forward(self, x)
        return G.call(self, self.KS, lambda: ["kernel", self.group.rank(), len(self._mk_state["peers"])],
                      lambda: T.FakeNativeLayer.forward(self, x))


class CollectiveSafetyTest(GuardW5Base):
    def setUp(self):
        super().setUp()
        GatherLayer.KS = self.ks
        GatherLayer.FAIL, GatherLayer.FAIL_AFTER, GatherLayer.SWALLOW = {}, {}, False
        self.addCleanup(setattr, GatherLayer, "FAIL", {})
        self.addCleanup(setattr, GatherLayer, "FAIL_AFTER", {})
        self.addCleanup(setattr, GatherLayer, "SWALLOW", False)

    def run4(self, **kw):
        with fake_modules() as dist:
            orig = dist.all_gather_object
            out = self.ranks(4, lambda g: GatherLayer(g, dist), **kw)
            self.assertIs(dist.all_gather_object, orig)              # restored after every init
        return out

    def test_control_all_ranks_succeed_engaged(self):
        outs, layers, err, slots, _ = self.run4()
        self.assertEqual(outs, [[["kernel", r, 4]] * 3 for r in range(4)])
        self.assertEqual(slots.mismatch, [])
        # agreement 1, the interposed pre-check, the real gather, agreement 2, the first call: on every rank
        self.assertEqual(slots.log, [["min", "min", "gather", "min", "min"]] * 4)
        self.assertEqual(slots.gathers, [1] * 4)
        ds = self.decisions()
        self.assertEqual({r: (d["admitted"], d["prechecked"]) for r, d in ds.items()}, {r: (True, 1) for r in range(4)})
        self.assertEqual(G.parse_engagement(err)["verdict"], "engaged")     # one process: one line per event

    def test_one_rank_failing_before_the_collective_every_rank_refuses_no_hang(self):
        GatherLayer.FAIL = {2: MemoryError("HIP out of memory (scratch) before the PeerGroup")}
        outs, layers, err, slots, secs = self.run4()
        self.assertLess(secs, 10)
        self.assertEqual(outs, [[self.native] * 3] * 4)
        self.assertEqual(slots.mismatch, [])                    # every collective paired with its own kind
        self.assertEqual(slots.gathers, [0] * 4)                # nobody entered the real collective
        self.assertEqual(slots.log, [["min", "min"]] * 4)       # agreement 1 + (pre-check | agreement 2)
        for lay in layers:
            self.assertFalse(hasattr(lay, "_mk_state"))
        ds = self.decisions()
        self.assertEqual(ds[2]["engagement"]["category"], "init")
        for r in (0, 1, 3):
            e = ds[r]["engagement"]
            self.assertEqual((e["category"], e["init"], ds[r]["aborted_by_peer"]), ("peer", "refused", True))
            self.assertIn("before this rank's all_gather_object", e["reason"])
        self.assertEqual(G.parse_engagement(err)["verdict"], "refused")

    def test_without_interposition_the_slots_mismatch(self):
        """The hazard W5 closes: with nothing interposed the failing rank's agreement meets the others' gather."""
        GatherLayer.FAIL = {2: MemoryError("boom")}
        with mock.patch.object(G, "COLLECTIVES", ()):
            outs, layers, err, slots, _ = self.run4(expect_errors=True, timeout=2)
        self.assertTrue(slots.mismatch)

    def test_failure_after_the_collective_pairs_with_agreement_two(self):
        GatherLayer.FAIL_AFTER = {1: RuntimeError("launcher build failed")}
        outs, layers, err, slots, _ = self.run4()
        self.assertEqual(outs, [[self.native] * 3] * 4)
        self.assertEqual((slots.mismatch, slots.gathers), ([], [1] * 4))
        ds = self.decisions()
        self.assertEqual([ds[r]["engagement"]["category"] for r in range(4)], ["peer", "init", "peer", "peer"])
        self.assertIn("another TP rank refused at init", ds[0]["peer_error"])

    def test_an_adapter_swallowing_the_abort_is_still_refused(self):
        GatherLayer.FAIL, GatherLayer.SWALLOW = {0: ValueError("no thing")}, True
        outs, layers, err, slots, _ = self.run4()
        self.assertEqual(outs, [[self.native] * 3] * 4)
        self.assertEqual((slots.mismatch, slots.gathers), ([], [0] * 4))
        for lay in layers:
            self.assertFalse(hasattr(lay, "_mk_state"))
        self.assertEqual(self.decisions()[3]["engagement"]["category"], "peer")

    def test_only_the_guards_group_is_interposed(self):
        """Another group, or the default (WORLD) when WORLD is not the TP group, passes straight through; WORLD is
        interposed when it IS the TP group; a positional group counts."""
        seen = []

        class One:
            """A world-2 group that agrees with itself (single thread)."""

            def rank(self):
                return 0

            def size(self):
                return 2

            def mk_all_min(self, v):
                seen.append(("min", v))
                return v
        g, other = One(), One()
        d = NS(group=NS(WORLD=None))

        def all_gather_object(object_list, obj, group=None):
            seen.append(("gather", group is g))
        d.all_gather_object = all_gather_object
        for label, call, world, n in (("other", lambda: d.all_gather_object([], 1, group=other), None, 0),
                                      ("default, WORLD is not g", lambda: d.all_gather_object([], 1), other, 0),
                                      ("default, WORLD is g", lambda: d.all_gather_object([], 1), g, 1),
                                      ("positional", lambda: d.all_gather_object([], 1, g), None, 1)):
            with self.subTest(label):
                G.reset()
                seen.clear()
                d.group.WORLD = world
                layer = T.FakeNativeLayer()
                with fake_modules(d), contextlib.redirect_stderr(io.StringIO()):
                    ok = G.admit(layer, self.ks, T.dsv4_tensors, init=call, group=g)
                    self.assertIs(d.all_gather_object, all_gather_object)
                self.assertTrue(ok)
                self.assertEqual([s for s in seen if s[0] == "min"], [("min", 1)] * (2 + n))
                self.assertEqual(G.status()["decisions"][-1]["prechecked"], n)

    def test_no_torch_distributed_no_interposition_counts_unchanged(self):
        """Without torch.distributed loaded the U5 sequence is untouched (no ``prechecked`` key)."""
        sh = {"vals": [None] * 2, "calls": [0] * 2, "barrier": threading.Barrier(2, timeout=20)}
        T.MkTPLayer.KS, T.MkTPLayer.INIT_FAIL, T.MkTPLayer.RUN_FAIL = self.ks, {}, {}
        with mock.patch.dict(sys.modules, {"torch.distributed": None}):
            outs, layers, err, slots, _ = self.ranks(2, lambda g: T.MkTPLayer(T.FakeTPGroup(g.r, sh)))
        self.assertEqual(sh["calls"], [3, 3])
        self.assertNotIn("prechecked", self.decisions()[0])


class NewGroupLayer(T.FakeNativeLayer):
    """A stage launcher's init: ``dist.new_group(ranks, backend="gloo")`` (a WORLD collective) before its PeerGroup;
    rank ``FAIL`` raises before it."""
    KS = None
    FAIL = {}
    LOCAL = False      # use_local_synchronization=True: only the members call it (never interposed)

    def __init__(self, group, dist):
        super().__init__()
        self.group, self.dist = group, dist

    def _mk_init(self):
        r = self.group.rank()
        if r in NewGroupLayer.FAIL:
            raise NewGroupLayer.FAIL[r]
        kw = {"use_local_synchronization": True} if NewGroupLayer.LOCAL else {}
        self._mk_state = {"sub": self.dist.new_group(list(range(self.group.size())), backend="gloo", **kw)}

    def forward(self, x):
        if not G.admit(self, self.KS, T.dsv4_tensors, init=self._mk_init, group=lambda: self.group):
            return T.FakeNativeLayer.forward(self, x)
        return G.call(self, self.KS, lambda: ["kernel", self.group.rank()], lambda: T.FakeNativeLayer.forward(self, x))


class NewGroupTest(GuardW5Base):
    """W5 review: ``new_group`` (every process calls it) is interposed when the guard's group spans WORLD."""

    def setUp(self):
        super().setUp()
        NewGroupLayer.KS, NewGroupLayer.FAIL, NewGroupLayer.LOCAL = self.ks, {}, False
        self.addCleanup(setattr, NewGroupLayer, "FAIL", {})
        self.addCleanup(setattr, NewGroupLayer, "LOCAL", False)

    def run4(self, world_size=4, **kw):
        groups = {}
        with fake_modules() as dist:
            def new_group(ranks=None, timeout=None, backend=None, pg_options=None, use_local_synchronization=False,
                          group_desc=None, device_id=None):
                g = groups[threading.get_ident()]
                g.slots.meet(g.r, "new_group")
                return ("sub", g.r)
            dist.new_group, dist.get_world_size = new_group, lambda group=None: world_size
            orig = dist.new_group

            def make(g):
                lay = NewGroupLayer(g, dist)
                fwd = lay.forward

                def forward(x):
                    groups[threading.get_ident()] = g
                    return fwd(x)
                lay.forward = forward
                return lay
            out = self.ranks(4, make, **kw)
            self.assertIs(dist.new_group, orig)
        return out

    def test_control_all_ranks_engaged_with_a_precheck(self):
        outs, layers, err, slots, _ = self.run4()
        self.assertEqual(outs, [[["kernel", r]] * 3 for r in range(4)])
        self.assertEqual(slots.log, [["min", "min", "new_group", "min", "min"]] * 4)
        self.assertEqual({r: d["prechecked"] for r, d in self.decisions().items()}, {r: 1 for r in range(4)})

    def test_one_rank_failing_before_new_group_every_rank_refuses_no_hang(self):
        NewGroupLayer.FAIL = {2: MemoryError("HIP out of memory before the launcher's new_group")}
        outs, layers, err, slots, secs = self.run4()
        self.assertLess(secs, 10)
        self.assertEqual(outs, [[self.native] * 3] * 4)
        self.assertEqual((slots.mismatch, slots.log), ([], [["min", "min"]] * 4))     # nobody entered new_group
        ds = self.decisions()
        self.assertEqual([ds[r]["engagement"]["category"] for r in range(4)], ["peer", "peer", "init", "peer"])
        self.assertIn("before this rank's new_group", ds[0]["engagement"]["reason"])

    def test_without_interposition_the_slots_mismatch(self):
        NewGroupLayer.FAIL = {2: MemoryError("boom")}
        with mock.patch.object(G, "WORLD_COLLECTIVES", ()):
            outs, layers, err, slots, _ = self.run4(expect_errors=True, timeout=2)
        self.assertTrue(slots.mismatch)       # the failing rank's agreement met the others' new_group

    def test_not_interposed_when_the_group_is_smaller_than_world_or_local_sync(self):
        for label, world, local in (("TP < WORLD", 8, False), ("use_local_synchronization", 4, True)):
            with self.subTest(label):
                G.reset()
                NewGroupLayer.LOCAL = local
                outs, layers, err, slots, _ = self.run4(world_size=world)
                self.assertEqual(slots.log, [["min", "new_group", "min", "min"]] * 4)
                self.assertEqual({r: d.get("prechecked", 0) for r, d in self.decisions().items()}, {r: 0 for r in range(4)})


class SplitLayer(T.FakeNativeLayer):
    """The split form: init (local) and connect (the collective)."""
    KS = None
    INIT_FAIL, CONNECT_FAIL = {}, {}

    def __init__(self, group, dist):
        super().__init__()
        self.group, self.dist, self.connected = group, dist, 0

    def _mk_init(self):
        self._mk_state = {"local": True}
        if self.group.rank() in SplitLayer.INIT_FAIL:
            raise SplitLayer.INIT_FAIL[self.group.rank()]

    def _mk_connect(self):
        if self.group.rank() in SplitLayer.CONNECT_FAIL:
            raise SplitLayer.CONNECT_FAIL[self.group.rank()]
        out = [None] * self.group.size()
        self.dist.all_gather_object(out, self.group.rank(), group=self.group)
        self._mk_peers = out

    def forward(self, x):
        if not G.admit(self, self.KS, T.dsv4_tensors, init=self._mk_init, connect=self._mk_connect,
                       group=lambda: self.group):
            return T.FakeNativeLayer.forward(self, x)
        return ["kernel", self._mk_peers]


class ConnectSplitTest(GuardW5Base):
    def setUp(self):
        super().setUp()
        SplitLayer.KS, SplitLayer.INIT_FAIL, SplitLayer.CONNECT_FAIL = self.ks, {}, {}

    def run2(self):
        with fake_modules() as dist:
            return self.ranks(2, lambda g: SplitLayer(g, dist))

    def test_control_split_engaged(self):
        outs, layers, err, slots, _ = self.run2()
        self.assertEqual(outs, [[["kernel", [0, 1]]] * 3] * 2)
        # checks, init, pre-check, gather, connect
        self.assertEqual(slots.log, [["min", "min", "min", "gather", "min"]] * 2)
        self.assertEqual([self.decisions()[r]["connect"] for r in (0, 1)], ["ok", "ok"])

    def test_init_failure_no_connect_anywhere(self):
        SplitLayer.INIT_FAIL = {1: RuntimeError("weights")}
        outs, layers, err, slots, _ = self.run2()
        self.assertEqual(outs, [[self.native] * 3] * 2)
        self.assertEqual((slots.log, slots.gathers), ([["min", "min"]] * 2, [0, 0]))
        ds = self.decisions()
        self.assertEqual([ds[r]["connect"] for r in (0, 1)], ["not_run", "not_run"])
        self.assertEqual([ds[r]["engagement"]["category"] for r in (0, 1)], ["peer", "init"])

    def test_connect_failure_on_one_rank(self):
        SplitLayer.CONNECT_FAIL = {0: OSError("hipIpcOpenMemHandle failed")}
        outs, layers, err, slots, _ = self.run2()
        self.assertEqual(outs, [[self.native] * 3] * 2)
        self.assertEqual((slots.mismatch, slots.gathers), ([], [0, 0]))
        ds = self.decisions()
        self.assertTrue(ds[0]["engagement"]["init"].startswith("connect: OSError"))
        self.assertEqual(ds[1]["engagement"]["category"], "peer")
        for lay in layers:
            self.assertFalse(hasattr(lay, "_mk_state") or hasattr(lay, "_mk_peers"))


class TensorsRefusalTest(GuardW5Base):
    def test_guard_refusal_from_tensors_takes_part_in_the_agreement(self):
        ks = self.ks

        class L(T.FakeNativeLayer):
            def __init__(self, g):
                super().__init__()
                self.g, self.raised = g, 0

            def tensors(self):
                if self.g.rank() == 1:
                    raise G.GuardRefusal("the adapter's own strict check")
                return T.dsv4_tensors()

            def forward(self, x):
                try:
                    if not G.admit(self, ks, self.tensors, group=lambda: self.g):
                        return T.FakeNativeLayer.forward(self, x)
                except G.GuardRefusal:
                    self.raised += 1
                    return "raised"
                return "kernel"
        outs, layers, err, slots, _ = self.ranks(2, L)
        self.assertEqual(outs, [[self.native] * 3, ["raised"] + [self.native] * 2])   # raised once, then cached
        self.assertEqual(slots.log, [["min"]] * 2)
        ds = self.decisions()
        self.assertEqual((ds[1]["engagement"]["category"], ds[0]["engagement"]["category"]), ("layout", "peer"))
        self.assertIn("the adapter's tensors refused", ds[1]["layout_problems"][0])


# ---------------------------------------------------------------------------
# 2. IPC handles (mk_runtime.host with a fake HIP library and a fake torch)
# ---------------------------------------------------------------------------

class FakeHip:
    """libamdhip64 as host.py calls it: pointer outputs through ``byref(x)._obj``; counts every resource."""

    def __init__(self, fail_open_at=None):
        self.lock = threading.Lock()
        self.n = {"malloc": 0, "free": 0, "open": 0, "close": 0}
        self.fail_open_at, self.next = fail_open_at, 0x10000

    def _ptr(self):
        with self.lock:
            self.next += 0x10000
            return self.next

    def hipExtMallocWithFlags(self, ref, nbytes, flags):
        ref._obj.value = self._ptr()
        with self.lock:
            self.n["malloc"] += 1
        return 0

    def hipMemset(self, ptr, v, n):
        return 0

    def hipIpcGetMemHandle(self, ref, ptr):
        ctypes.memset(ctypes.addressof(ref._obj), 7, 64)
        return 0

    def hipIpcOpenMemHandle(self, ref, handle, flags):
        with self.lock:
            k = self.n["open"] + 1
            if self.fail_open_at is not None and k == self.fail_open_at:
                return 1
            self.n["open"] = k
        ref._obj.value = self._ptr()
        return 0

    def hipIpcCloseMemHandle(self, ptr):
        with self.lock:
            self.n["close"] += 1
        return 0

    def hipFree(self, ptr):
        with self.lock:
            self.n["free"] += 1
        return 0

    def hipMemGetAddressRange(self, base, size, ptr):
        base._obj.value = ptr.value
        size._obj.value = 1 << 20
        return 0

    def hipGetErrorString(self, err):
        return b"fake hip error"


class FakeBuf:
    _next = [0x7e0000000000]

    def __init__(self, n=0):
        FakeBuf._next[0] += 1 << 20
        self.ptr, self.n = FakeBuf._next[0], n

    def data_ptr(self):
        return self.ptr


class HostBase(GuardW5Base):
    """mk_runtime.host imported fresh against a fake torch (sys.modules restored afterwards) with FakeHip."""

    def load_host(self, dist, tensor_fail=None):
        torch = fake_torch(dist)
        torch.uint8, torch.int64 = "uint8", "int64"
        torch.zeros = lambda n, dtype=None, device=None: FakeBuf(n)

        def tensor(ptrs, dtype=None, device=None):
            if tensor_fail is not None:
                raise tensor_fail
            return FakeBuf(len(ptrs))
        torch.tensor = tensor
        p = mock.patch.dict(sys.modules, {"torch": torch, "torch.distributed": dist})
        p.start()
        self.addCleanup(p.stop)
        sys.modules.pop("mk_runtime.host", None)
        host = importlib.import_module("mk_runtime.host")
        self.assertIs(host.torch, torch)
        self.hip = host._hip = FakeHip()
        return host

    def balanced(self, host):
        self.assertEqual(self.hip.n["open"], self.hip.n["close"], self.hip.n)
        self.assertEqual(self.hip.n["malloc"], self.hip.n["free"], self.hip.n)
        self.assertEqual(host.live_groups(), [])


class PeerGroupCleanupTest(HostBase):
    def setUp(self):
        super().setUp()
        self.slots = Slots(1)
        self.g = SlotGroup(0, self.slots)
        self.dist = fake_dist()
        self.addCleanup(lambda: [x.close() for x in getattr(self, "host", NS(live_groups=list)).live_groups()])

    def four(self):
        """A world-4 exchange seen from rank 0 (the peers' handles are this rank's own: one process)."""
        def all_gather_object(out, obj, group=None):
            out[:] = [obj] * len(out)
        self.dist.all_gather_object = all_gather_object

    def test_control_a_normal_group_keeps_its_handles(self):
        host = self.host = self.load_host(self.dist)
        self.four()
        pg = host.PeerGroup(rank=0, world_size=4, device="cpu", buffers={"a": 64, "b": 64})
        self.assertEqual(self.hip.n, {"malloc": 1, "free": 0, "open": 9, "close": 0})   # 3 peers x (region + 2)
        self.assertEqual(host.live_groups(), [pg])
        m = host.mark()
        self.assertEqual(host.groups_since(m), [])
        self.assertEqual(host.groups_since(m - 1), [pg])
        self.assertEqual(host.groups_since(m - 1, thread=-1), [])          # another thread's groups are not ours
        pg.close()
        pg.close()                                                          # idempotent
        self.balanced(host)

    def test_constructor_failures_close_what_they_opened(self):
        for label, fail_at, tensor_fail in (("open #5", 5, None), ("device array", None, MemoryError("oom"))):
            with self.subTest(label):
                host = self.host = self.load_host(self.dist, tensor_fail=tensor_fail)
                self.hip.fail_open_at = fail_at
                self.four()
                with self.assertRaises((RuntimeError, MemoryError)):
                    host.PeerGroup(rank=0, world_size=4, device="cpu", buffers={"a": 64, "b": 64})
                self.assertGreater(self.hip.n["open"], 0)
                self.balanced(host)


    def test_a_closed_group_is_poisoned(self):
        """W5 review: a closed group's pointers raise in Python (a stale reference fails before a launch)."""
        host = self.host = self.load_host(self.dist)
        self.four()
        pg = host.PeerGroup(rank=0, world_size=4, device="cpu", buffers={"a": 64})
        self.assertTrue(pg.region and pg.region_ptrs_dev.data_ptr() and pg.buffer_ptrs_dev["a"].data_ptr())
        self.assertFalse(pg.closed)
        pg.close()
        self.assertTrue(pg.closed)
        with self.assertRaises(RuntimeError):
            pg.region
        with self.assertRaises(AttributeError):
            pg.region_ptrs_dev.data_ptr()
        with self.assertRaises(RuntimeError):
            pg.buffer_ptrs_dev["a"]
        with self.assertRaises(RuntimeError):
            int(pg.region_ptrs[1])
        self.assertFalse(hasattr(pg.region_ptrs_dev, "data_ptr"))
        pg.close()
        self.balanced(host)


class PgLayer(T.FakeNativeLayer):
    """An adapter whose init builds a PeerGroup into a LOCAL (a failure after it leaks it without the guard)."""
    KS = None
    HOST = None
    FAIL_AFTER = {}
    RUN_FAIL = {}

    def __init__(self, group):
        super().__init__()
        self.group = group

    def _mk_init(self):
        pg = PgLayer.HOST.PeerGroup(rank=self.group.rank(), world_size=self.group.size(), device="cpu",
                                    buffers={"part": 64}, group=self.group)
        if self.group.rank() in PgLayer.FAIL_AFTER:
            raise PgLayer.FAIL_AFTER[self.group.rank()]
        self._mk_state = {"pg": pg}

    def _mk_run(self):
        if self.group.rank() in PgLayer.RUN_FAIL:
            raise PgLayer.RUN_FAIL[self.group.rank()]
        return ["kernel", self.group.rank()]

    def forward(self, x):
        if not G.admit(self, self.KS, T.dsv4_tensors, init=self._mk_init, group=lambda: self.group):
            return T.FakeNativeLayer.forward(self, x)
        return G.call(self, self.KS, self._mk_run, lambda: T.FakeNativeLayer.forward(self, x))


class GuardClosesGroupsTest(HostBase):
    def setUp(self):
        super().setUp()
        PgLayer.KS, PgLayer.FAIL_AFTER, PgLayer.RUN_FAIL = self.ks, {}, {}
        self.host = PgLayer.HOST = self.load_host(fake_dist())
        self.addCleanup(lambda: [x.close() for x in self.host.live_groups()])

    def test_control_admitted_init_keeps_its_handles(self):
        outs, layers, err, slots, _ = self.ranks(2, PgLayer)
        self.assertEqual(outs, [[["kernel", 0]] * 3, [["kernel", 1]] * 3])
        self.assertEqual(self.hip.n, {"malloc": 2, "free": 0, "open": 4, "close": 0})
        self.assertEqual(len(self.host.live_groups()), 2)
        self.assertNotIn("groups_closed", self.decisions()[0])

    def test_init_failure_and_agreement_refusal_close_every_new_group(self):
        """Rank 1 fails after its PeerGroup (a local nobody stores); rank 0's init succeeded but the agreement
        refuses: both groups are closed, nothing leaks on either rank."""
        PgLayer.FAIL_AFTER = {1: RuntimeError("K.build failed")}
        outs, layers, err, slots, _ = self.ranks(2, PgLayer)
        self.assertEqual(outs, [[self.native] * 3] * 2)
        self.assertEqual(self.hip.n["open"], 4)
        self.balanced(self.host)
        ds = self.decisions()
        self.assertEqual([ds[r]["groups_closed"] for r in (0, 1)], [1, 1])
        self.assertEqual([ds[r]["engagement"]["category"] for r in (0, 1)], ["peer", "init"])

    def test_first_call_refusal_closes_after_a_barrier(self):
        PgLayer.RUN_FAIL = {0: RuntimeError("DSLCompileError")}
        outs, layers, err, slots, _ = self.ranks(2, PgLayer)
        self.assertEqual(outs, [[self.native] * 3] * 2)
        self.balanced(self.host)
        # checks, pre-check, gather, init, first call, the release barrier
        self.assertEqual(slots.log, [["min", "min", "gather", "min", "min", "min"]] * 2)
        last = self.decisions()
        self.assertEqual([last[r]["groups_closed"] for r in (0, 1)], [1, 1])
        self.assertTrue(last[0]["first_call"])

    def test_single_process_without_group(self):
        """No group (world 1, no agreement): an init failure still closes the group it built."""
        PgLayer.FAIL_AFTER = {0: ValueError("late")}
        g = SlotGroup(0, Slots(1))

        class Solo(PgLayer):
            def forward(self, x):
                if not G.admit(self, self.KS, T.dsv4_tensors, init=self._mk_init):
                    return T.FakeNativeLayer.forward(self, x)
                return ["kernel"]
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(Solo(g).forward(self.x), self.native)
        self.assertEqual(self.hip.n["malloc"], 1)
        self.balanced(self.host)


class CachedStage:
    """A stage module's ``_PEER[rank]``: the group built once per process (here: per thread rank) and shared by every
    layer -- mk_stage_experts / mk_stage_o_proj_ar ``_PEER``, mk_stage_mlp ``_STATE[(width,)]``."""

    def __init__(self, name):
        import types
        self.mod = types.ModuleType(name)
        self.mod._PEER = {}

    def peer(self, group):
        r = group.rank()
        if r not in self.mod._PEER:
            self.mod._PEER[r] = PgLayer.HOST.PeerGroup(rank=r, world_size=group.size(), device="cpu",
                                                       buffers={"part": 64}, group=group)
        return self.mod._PEER[r]


class CachedLayer(T.FakeNativeLayer):
    """``layer_id`` 0 / 1 sharing the stage's cached group; ``MODE`` = where the group is built ("init" or "first":
    lazily in the first kernel call); ``FAIL`` = {(layer_id, rank): where it fails}."""
    STAGE = None
    MODE = "init"
    FAIL = {}

    def __init__(self, group, layer_id):
        super().__init__()
        self.group, self.layer_id = group, layer_id

    def _fail(self, where):
        if CachedLayer.FAIL.get((self.layer_id, self.group.rank())) == where:
            raise RuntimeError(f"layer {self.layer_id} {where} failed")

    def _mk_init(self):
        if CachedLayer.MODE == "init":
            self._mk_state = {"pg": CachedLayer.STAGE.peer(self.group)}
        self._fail("init")

    def _mk_run(self):
        pg = self._mk_state["pg"] if CachedLayer.MODE == "init" else CachedLayer.STAGE.peer(self.group)
        self._fail("run")
        # what a launch reads: raises in Python on a closed (poisoned) group
        return ["kernel", self.layer_id, pg.region > 0, pg.region_ptrs_dev.data_ptr() > 0,
                pg.buffer_ptrs_dev["part"].data_ptr() > 0]

    def forward(self, x):
        if not G.admit(self, PgLayer.KS, T.dsv4_tensors, init=self._mk_init, group=lambda: self.group):
            return T.FakeNativeLayer.forward(self, x)
        return G.call(self, PgLayer.KS, self._mk_run, lambda: T.FakeNativeLayer.forward(self, x))


class SharedGroupTest(HostBase):
    """W5 review: a refused layer must not close a group a module-level cache still holds -- the next layer reuses it
    (before the fix: closed, region 0, unmapped peer pointers handed to the kernel)."""

    def setUp(self):
        super().setUp()
        PgLayer.KS = self.ks
        self.host = PgLayer.HOST = self.load_host(fake_dist())
        self.addCleanup(lambda: [x.close() for x in self.host.live_groups()])
        CachedLayer.STAGE, CachedLayer.FAIL, CachedLayer.MODE = CachedStage("mk_stage_cached_fake"), {}, "init"
        p = mock.patch.dict(sys.modules, {"mk_stage_cached_fake": CachedLayer.STAGE.mod})
        p.start()
        self.addCleanup(p.stop)

    def two_layers(self, calls=2):
        class Pair:
            def __init__(s, g):
                s.l0, s.l1 = CachedLayer(g, 0), CachedLayer(g, 1)

            def forward(s, x):
                return [s.l0.forward(x), s.l1.forward(x)]
        outs, layers, err, slots, _ = self.ranks(2, Pair, calls=calls)
        by = {(d["owner"], d["rank"]): d for d in G.status()["decisions"] if d.get("phase") == "admit"}
        return outs, layers, by

    def test_cached_group_survives_a_refused_layer_and_serves_the_next(self):
        for mode, where in (("init", "init"), ("first", "run")):
            with self.subTest(mode=mode):
                G._STATE["decisions"].clear()
                self.hip.n.update(malloc=0, free=0, open=0, close=0)
                CachedLayer.MODE, CachedLayer.FAIL = mode, {(0, 1): where}
                CachedLayer.STAGE.mod._PEER.clear()
                outs, layers, by = self.two_layers()
                ok = ["kernel", 1, True, True, True]          # layer 1 launches on a mapped group
                self.assertEqual(outs, [[[self.native, ok]] * 2] * 2)
                self.assertEqual(self.hip.n["close"], 0, self.hip.n)
                self.assertEqual(self.hip.n["free"], 0, self.hip.n)
                for r in (0, 1):
                    d0, d1 = by[("CachedLayer#0", r)], by[("CachedLayer#1", r)]
                    self.assertFalse(d0["admitted"])
                    self.assertEqual(d0.get("groups_kept"), 1)
                    self.assertFalse(d0.get("groups_closed"))
                    self.assertEqual((d1["admitted"], d1["engagement"]["event"]), (True, "engaged"))
                self.assertEqual(sorted(self.host.live_groups(), key=id),
                                 sorted(CachedLayer.STAGE.mod._PEER.values(), key=id))
                for pg in self.host.live_groups():
                    pg.close()

    def test_control_an_unshared_group_is_still_closed(self):
        """The same failure with the group held only by the layer's (discarded) state: closed on both ranks."""
        CachedLayer.FAIL = {(0, 1): "init"}
        orig = CachedStage.peer

        def unshared(stage, group):
            pg = orig(stage, group)
            stage.mod._PEER.pop(group.rank())
            return pg
        with mock.patch.object(CachedStage, "peer", unshared):
            outs, layers, by = self.two_layers(calls=1)
        for r in (0, 1):
            self.assertEqual(by[("CachedLayer#0", r)]["groups_closed"], 1)
            self.assertNotIn("groups_kept", by[("CachedLayer#0", r)])
        self.assertEqual(self.hip.n["close"], 4)   # layer 0: 2 ranks x 1 peer x (region + part); layer 1 kept
        self.assertEqual(len(self.host.live_groups()), 2)

    def test_reusing_a_closed_group_is_a_refusal_not_a_launch(self):
        """A group someone closed anyway (poisoned): the first call raises in Python -> refused, native."""
        CachedLayer.MODE = "first"
        g = SlotGroup(0, Slots(1))
        CachedLayer.STAGE.peer(g).close()

        class Solo(CachedLayer):
            def forward(s, x):
                if not G.admit(s, PgLayer.KS, T.dsv4_tensors, init=s._mk_init):
                    return T.FakeNativeLayer.forward(s, x)
                return G.call(s, PgLayer.KS, s._mk_run, lambda: T.FakeNativeLayer.forward(s, x))
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(Solo(g, 1).forward(self.x), self.native)
        d = [d for d in G.status()["decisions"] if d.get("phase") == "admit"][-1]
        self.assertFalse(d["admitted"])
        self.assertIn("closed PeerGroup", d["init_error"])


# ---------------------------------------------------------------------------
# 1. weight paths read only in code
# ---------------------------------------------------------------------------

STAGE = '''import torch

WEIGHT_PATH = 'mlp.experts.w13_weight'
SCALE_PATH = ''
TABLE_PATH = 'mlp.gate.table'
ATTN_PATHS = ("self_attn.attn", "attn")


def _attr(layer, path):
    t = layer
    for part in path.split("."):
        t = getattr(t, part, None)
    return t


def _get(layer, path, what):
    return _attr(layer, path)


def slot_args(layer, width):
    return {"w": _attr(layer, WEIGHT_PATH), "s": _attr(layer, SCALE_PATH), "b": _get(layer, "mlp.gate.bias", "b")}


def _table(layer):
    t = layer
    for part in TABLE_PATH.split("."):
        t = getattr(t, part, None)
    return t


def _scale(layer, attrs):
    for p in ATTN_PATHS:
        mod = _attr(layer, p)
        for n in attrs:
            t = getattr(mod, n, None)
    return None
'''

ADAPTER = '''import mk_stage_x as SX
from m import Base as _Base
from mk_runtime import guard

CFG_NAME = "hidden_size"


class _State:
    def __init__(st, layer, width):
        st.args = SX.slot_args(layer, width)
        attn = getattr(getattr(layer, "self_attn", None), "attn", None)
        ks = getattr(attn, "k_scale", None)
        st.ks = ks.detach() if ks is not None else 1.0
        st.cfg = layer.config.hidden_size


class MkLayer(_Base):
    def _mk_weights(self):
        a = self.self_attn
        return [a.qkv_proj.weight, getattr(self.mlp, "gate").weight, a.qkv_proj.weight.dtype, self.layer_id]

    def _mk_init(self):
        self._mk_state = _State(self, 1)
        self._mk_w = self._mk_weights()
        self._mk_x = getattr(self, CFG_NAME + "_x")

    def forward(self, x):
        if not guard.admit(self, "ks", lambda: {}, init=self._mk_init):
            return super().forward(x)
        return x
'''

INDEX = {"params": {"self_attn.qkv_proj.weight": [[64, 32], "bfloat16", [32, 1]],
                    "mlp.gate.weight": [[8, 32], "bfloat16", [32, 1]],
                    "mlp.gate.bias": [[8], "float32", [1]],
                    "mlp.experts.w13_weight": [[8, 64, 32], "bfloat16", [2048, 32, 1]]},
         "buffers": {"mlp.gate.table": [[100, 2], "int32", [2, 1]]},
         "attrs": {"self_attn.attn.k_scale": [[], "float32", []],
                   "self_attn.attn.kv_cache": [[0], "bfloat16", [1]]},
         "deep": {}, "aliases": {}}
DECLARED = ["self_attn.qkv_proj.weight", "mlp.gate.weight", "mlp.gate.bias", "mlp.experts.w13_weight", "mlp.gate.table"]


class WeightScanTest(unittest.TestCase):
    def setUp(self):
        self.d = T.tempfile.mkdtemp(prefix="mk_w5_scan_")
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)
        self.task = os.path.join(self.d, "task")
        T._w(os.path.join(self.task, "layer_weights", "rank0.json"), INDEX)
        self.ks = os.path.join(self.d, "ws", "kernel_src")
        os.makedirs(self.ks)
        for name, src in (("mk_stage_x.py", STAGE), ("mk_adapter.py", ADAPTER)):
            with open(os.path.join(self.ks, name), "w") as fh:
                fh.write(src)

    def test_reads_fallback_and_dynamic(self):
        r = FG.adapter_weight_reads(self.ks, os.path.join(self.ks, "mk_adapter.py"), "MkLayer")
        reads = {e["path"]: e for e in r["reads"]}
        for p in ("self_attn.qkv_proj.weight", "mlp.gate.weight", "mlp.experts.w13_weight", "mlp.gate.table",
                  "mlp.gate.bias", "self_attn.attn.k_scale", "layer_id", "config.hidden_size"):
            self.assertIn(p, reads)
        self.assertTrue(reads["self_attn.attn.k_scale"]["fallback"])            # getattr(..., None): silent fallback
        self.assertFalse(reads["self_attn.qkv_proj.weight"]["fallback"])
        self.assertIn("mk_adapter.py:12", reads["self_attn.attn.k_scale"]["sites"])
        self.assertNotIn("", reads)                                            # SCALE_PATH '' reads nothing
        dyn = {(x["site"], x["expr"]) for x in r["dynamic"]}
        self.assertIn(("mk_adapter.py:25", "getattr(self, CFG_NAME + '_x')"), dyn)
        self.assertIn(("mk_stage_x.py:33", "_attr(layer, p)"), dyn)            # for p in ATTN_PATHS
        # the walkers' own walk (_attr's getattr, _get's _attr call) is not a dynamic read: their callers resolve
        self.assertEqual(sorted(s for s, _ in dyn), ["mk_adapter.py:25", "mk_stage_x.py:33"])

    def test_missing_registered_path_is_reported(self):
        rec = FG.weights_scan(self.task, self.ks, os.path.join(self.ks, "mk_adapter.py"), "MkLayer", DECLARED)
        self.assertEqual([(m["path"], m["by"], m["fallback"]) for m in rec["missing"]],
                         [("self_attn.attn.k_scale", ["scan"], True)])
        self.assertEqual(rec["skipped_empty"], [])
        self.assertGreater(rec["unclassified"], 0)                             # layer_id / config: not weights
        self.assertEqual(rec["declared"], len(DECLARED))
        # the runtime record joins: a path only the run saw
        rec = FG.weights_scan(self.task, self.ks, None, "MkLayer", DECLARED + ["self_attn.attn.k_scale"],
                              runtime=["self_attn.attn.k_scale", "mlp.gate.weight", "self_attn.attn.v_scale"])
        self.assertEqual(rec["missing"], [])

    def test_control_fully_declared_reports_none(self):
        rec = FG.weights_scan(self.task, self.ks, os.path.join(self.ks, "mk_adapter.py"), "MkLayer",
                              DECLARED + ["self_attn.attn.k_scale"])
        self.assertEqual(rec["missing"], [])
        self.assertEqual(len(rec["scan"]), 6)

    def test_runtime_only_read_is_missing(self):
        idx = json.loads(json.dumps(INDEX))
        idx["params"]["mlp.down.weight"] = [[32, 64], "bfloat16", [64, 1]]
        T._w(os.path.join(self.task, "layer_weights", "rank0.json"), idx)
        rec = FG.weights_scan(self.task, self.ks, None, "MkLayer", DECLARED + ["self_attn.attn.k_scale"],
                              runtime=["mlp.down.weight", "self_attn.attn.kv_cache"])
        self.assertEqual([(m["path"], m["by"]) for m in rec["missing"]], [("mlp.down.weight", ["runtime"])])

    def test_empty_capture_entries_and_no_index(self):
        with open(os.path.join(self.ks, "mk_adapter.py"), "a") as fh:
            fh.write("\n\ndef kv(layer):\n    return layer.self_attn.attn.kv_cache\n")
        rec = FG.weights_scan(self.task, self.ks, None, None, DECLARED + ["self_attn.attn.k_scale"])
        self.assertEqual((rec["missing"], rec["skipped_empty"]), ([], ["self_attn.attn.kv_cache"]))
        shutil.rmtree(os.path.join(self.task, "layer_weights"))
        rec = FG.weights_scan(self.task, self.ks, None, None, DECLARED)
        self.assertEqual((rec["index"], rec["missing"], rec["scan"]), (False, [], []))

    def test_gate_record_warns_never_a_problem(self):
        ws = os.path.dirname(self.ks)
        T._w(os.path.join(self.ks, "mk_guard.json"), {"weights": [{"path": p} for p in DECLARED]})
        rec, w = FG._weights_scan_record(ws, self.task, {"file": "kernel_src/mk_adapter.py", "impl_attr": "MkLayer"})
        self.assertEqual([m["path"] for m in rec["missing"]], ["self_attn.attn.k_scale"])
        self.assertEqual(len(w), 1)
        self.assertIn("self_attn.attn.k_scale (scan)", w[0])
        T._w(os.path.join(self.ks, "mk_guard.json"), {"weights": [{"path": p} for p in DECLARED + ["self_attn.attn.k_scale"]]})
        self.assertEqual(FG._weights_scan_record(ws, self.task, {"file": "kernel_src/mk_adapter.py"})[1], [])
        self.assertEqual(FG._runtime_reads([{"weights_read": ["b", "a"]}, {"weights_read": ["a"]}, {}]), ["a", "b"])
        self.assertIsNone(FG._runtime_reads([{"admitted": True}]))

    def test_the_real_adapter_shapes(self):
        """The SGLang MiMo pattern (alias of a nested getattr, then getattr with a default) and the DSv4 one (local
        aliases of self.attn / self.ffn) as in the shipped adapters."""
        src = ("class MkL(B):\n    def _w(self):\n        a = self.attn\n        f = self.ffn\n"
               "        return {'q': a.fused_wqa_wkv.weight, 'g': f.gate.e_score_correction_bias, 'n': self.attn.indexer.max_model_len}\n")
        with open(os.path.join(self.ks, "mk_adapter.py"), "w") as fh:
            fh.write(src)
        r = {e["path"] for e in FG.adapter_weight_reads(self.ks, None, "MkL")["reads"]}
        self.assertLessEqual({"attn.fused_wqa_wkv.weight", "ffn.gate.e_score_correction_bias",
                              "attn.indexer.max_model_len"}, r)

    def test_same_named_defs_with_other_signatures(self):
        """W5 review: a module walker ``_attr(obj, path)`` and a method ``_attr(self)`` (IndexError before): the
        method is not the walker, the walker's callers still resolve."""
        src = ("def _attr(obj, path):\n    for p in path.split('.'):\n        obj = getattr(obj, p)\n    return obj\n\n"
               "class Impl(Base):\n    def _attr(self):\n        return self.weight\n\n"
               "    def forward(self, layer):\n        return _attr(layer, 'proj.weight')\n")
        with open(os.path.join(self.ks, "mk_adapter.py"), "w") as fh:
            fh.write(src)
        r = FG.adapter_weight_reads(self.ks, None, "Impl")
        self.assertNotIn("errors", r)
        self.assertLessEqual({"proj.weight", "weight"}, {e["path"] for e in r["reads"]})
        self.assertEqual([x for x in r["dynamic"] if x["site"].startswith("mk_adapter.py")], [])

    def test_a_scanner_error_is_recorded_per_file_never_fatal(self):
        orig = FG._ReadScan.run

        def run(sc):
            if sc.rel == "mk_stage_x.py":
                raise IndexError("list index out of range")
            return orig(sc)
        with mock.patch.object(FG._ReadScan, "run", run):
            r = FG.adapter_weight_reads(self.ks, None, "MkLayer")
            rec = FG.weights_scan(self.task, self.ks, None, "MkLayer", DECLARED)
        self.assertEqual(r["errors"], [{"file": "mk_stage_x.py", "error": "IndexError: list index out of range"}])
        self.assertEqual(r["files"], ["mk_adapter.py"])                       # the adapter still scanned
        self.assertIn("self_attn.attn.k_scale", {e["path"] for e in r["reads"]})
        self.assertEqual(rec["scan_errors"], r["errors"])
        # control: no error, no key (the old output)
        self.assertNotIn("errors", FG.adapter_weight_reads(self.ks, None, "MkLayer"))
        self.assertNotIn("scan_errors", FG.weights_scan(self.task, self.ks, None, "MkLayer", DECLARED))

    def test_undeclared_weights_record_without_a_warning(self):
        """W5 review: no mk_guard.json weights (an old kernel): recorded, but no per-weight "missing" warning on top of
        guard_record's "declares no weights"."""
        ws = os.path.dirname(self.ks)
        bind = {"file": "kernel_src/mk_adapter.py", "impl_attr": "MkLayer"}
        for label, doc in (("no mk_guard.json", None), ("no weights key", {"kv_layout": {}})):
            with self.subTest(label):
                gf = os.path.join(self.ks, "mk_guard.json")
                if doc is None:
                    if os.path.exists(gf):
                        os.remove(gf)
                else:
                    T._w(gf, doc)
                rec, w = FG._weights_scan_record(ws, self.task, bind)
                self.assertIsNone(rec["declared"])
                self.assertTrue(rec["missing"])                     # still recorded
                self.assertEqual(w, [])


class RetrofitW5Test(unittest.TestCase):
    def setUp(self):
        import guard_retrofit as GR
        self.GR = GR
        self.d = T.tempfile.mkdtemp(prefix="mk_w5_rf_")
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)
        self.task = os.path.join(self.d, "task")
        T._w(os.path.join(self.task, "meta.json"), {"framework": T.SGL_FW, "candidate_bind": {
            "file": "kernel_src/mk_adapter.py", "impl_attr": "MkLayer"}})
        T._w(os.path.join(self.task, "facts", "kv.json"), {"caches": []})
        T._w(os.path.join(self.task, "layer_weights", "rank0.json"), INDEX)
        self.src = os.path.join(self.task, "kernel_src")
        shutil.copytree(os.path.join(T._RUNTIME, "mk_runtime"), os.path.join(self.src, "mk_runtime"),
                        ignore=shutil.ignore_patterns("__pycache__"))
        for f in ("guard.py", "host.py"):        # an old vendored copy (before W5)
            with open(os.path.join(self.src, "mk_runtime", f), "a") as fh:
                fh.write("\n# an older vendored copy\n")
        for name, src in (("mk_stage_x.py", STAGE), ("mk_adapter.py", ADAPTER)):
            with open(os.path.join(self.src, name), "w") as fh:
                fh.write(src)

    def test_scan_adds_paths_and_runtime_is_refreshed(self):
        before = FG.tree_sha(self.src)
        out = os.path.join(self.d, "c3", "kernel_src")
        r = self.GR.retrofit(self.src, self.task, out)
        self.assertTrue(r["ok"], r)
        self.assertEqual(FG.tree_sha(self.src), before)                    # the source is never written
        self.assertEqual(r["runtime_refreshed"], ["mk_runtime/guard.py", "mk_runtime/host.py"])
        for f in os.listdir(os.path.join(T._RUNTIME, "mk_runtime")):
            if f.endswith(".py"):
                with open(os.path.join(out, "mk_runtime", f), "rb") as a, \
                        open(os.path.join(T._RUNTIME, "mk_runtime", f), "rb") as b:
                    self.assertEqual(a.read(), b.read(), f)
        self.assertEqual(r["weights_scan"]["added"], ["mlp.gate.bias", "mlp.gate.weight", "self_attn.attn.k_scale",
                                                      "self_attn.qkv_proj.weight"])
        w = {x["path"]: x for x in T._r(os.path.join(out, "mk_guard.json"))["weights"]}
        self.assertTrue(w["self_attn.attn.k_scale"]["source"].startswith("scan mk_adapter.py:12"))
        self.assertEqual((w["self_attn.attn.k_scale"]["dtype"], w["self_attn.attn.k_scale"]["shape"]),
                         ("torch.float32", []))
        # the *_PATH constants as before (kernel_weight_paths); a computed read stays a dynamic entry
        self.assertIn("mlp.experts.w13_weight", w)
        self.assertTrue(r["weights_scan"]["dynamic"])
        # control: an explicit --weight-path is not added twice, and an up-to-date copy is not rewritten
        r2 = self.GR.retrofit(out, self.task, os.path.join(self.d, "c4", "kernel_src"),
                              weight_paths=["self_attn.attn.k_scale"])
        self.assertTrue(r2["ok"], r2)
        self.assertEqual((r2["runtime_refreshed"], r2["weights_scan"]["added"]),
                         ([], ["mlp.gate.bias", "mlp.gate.weight", "self_attn.qkv_proj.weight"]))
        w2 = {x["path"]: x for x in T._r(os.path.join(self.d, "c4", "kernel_src", "mk_guard.json"))["weights"]}
        self.assertEqual(sorted(w2), sorted(w))
        self.assertEqual(w2["self_attn.attn.k_scale"]["source"], "declared (--weight-path)")
        self.assertNotIn("runtime_refreshed_device", r)                    # guard.py / host.py only: host side

    def test_device_runtime_refresh_is_flagged_and_refresh_only_limits_it(self):
        """W5 review: refreshing a device-side runtime file (abi.py) changes what the kernel compiles: listed in
        ``runtime_refreshed_device`` (re-gate); ``refresh_only`` keeps SRC's copy of everything else."""
        with open(os.path.join(self.src, "mk_runtime", "abi.py"), "a") as fh:
            fh.write("\n# an older vendored copy\n")
        r = self.GR.retrofit(self.src, self.task, os.path.join(self.d, "c5", "kernel_src"))
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["runtime_refreshed_device"], ["mk_runtime/abi.py"])
        self.assertIn("mk_runtime/abi.py", r["runtime_refreshed"])
        out = os.path.join(self.d, "c6", "kernel_src")
        r = self.GR.retrofit(self.src, self.task, out, refresh_only=["guard.py", "host.py"])
        self.assertEqual(r["runtime_refreshed"], ["mk_runtime/guard.py", "mk_runtime/host.py"])
        self.assertNotIn("runtime_refreshed_device", r)
        with open(os.path.join(out, "mk_runtime", "abi.py")) as fh:
            self.assertIn("an older vendored copy", fh.read())                # SRC's copy kept

    def test_a_scan_failure_is_reported_not_fatal(self):
        """W5 review: weights_scan raising never aborts the retrofit (reported; mk_guard.json still written)."""
        out = os.path.join(self.d, "c7", "kernel_src")
        with mock.patch.object(FG, "weights_scan", side_effect=IndexError("list index out of range")):
            r = self.GR.retrofit(self.src, self.task, out)
        self.assertEqual(r["weights_scan_error"], "IndexError: list index out of range")
        self.assertNotIn("weights_scan", r)
        self.assertTrue(os.path.isfile(os.path.join(out, "mk_guard.json")))
        self.assertTrue(r["ok"], r)


# ---------------------------------------------------------------------------
# 1b. the gate-time runtime record (MK_GUARD_RECORD_READS=1)
# ---------------------------------------------------------------------------

class RecordLayer(T.FakeNativeLayer):
    KS = None

    def __init__(self):
        super().__init__()
        self.attn_norm = NS(weight=FakeT("torch.bfloat16", (4096,), (1,), 2, 0x7d0000000000))
        self.self_attn = NS(attn=NS(k_scale=FakeT("torch.float32", (), (), 4, 0x7a0000000000)))
        self.mlp = NS(down=FakeT("torch.bfloat16", (32, 64), (64, 1), 2, 0x7b0000000000))

    def _mk_init(self):
        w13 = self.ffn.experts.routed_experts.w13_weight.storage.data
        view = FakeT(w13.dtype, (16,), (1,), 1, w13.data_ptr() + 4096)         # a view into the declared weight
        self._mk_state = {"tables": [view, (self.self_attn.attn.k_scale,)],
                          "scratch": FakeT("torch.uint8", (64,), (1,), 1, 0x7c0000000000),
                          "obj": NS(norm=self.attn_norm.weight)}

    def mk_guard_pointers(self):
        return [0x7b0000000000 + 128]                  # a device pointer table entry into mlp.down

    def forward(self, x):
        if not G.admit(self, self.KS, T.dsv4_tensors, init=self._mk_init):
            return T.FakeNativeLayer.forward(self, x)
        return "kernel"


class RecordReadsTest(GuardW5Base):
    def setUp(self):
        super().setUp()
        RecordLayer.KS = self.ks

    def run_layer(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(RecordLayer().forward(self.x), "kernel")
        return G.status()["decisions"][-1]

    def test_reads_mapped_back_to_layer_tensors(self):
        with mock.patch.dict(os.environ, {G.RECORD_ENV: "1"}):
            d = self.run_layer()
        self.assertEqual(d["weights_read"], sorted(["attn_norm.weight", T.W13, "self_attn.attn.k_scale",
                                                    "mlp.down"]))
        self.assertEqual(d["weights_read_undeclared"], ["mlp.down", "self_attn.attn.k_scale"])
        # gate.json guard.runtime carries them
        work = os.path.join(self.d, "gate_work")
        T._w(os.path.join(work, "guard", "l1", "guard.rank0.pid1.json"), {"rank": 0, "decisions": [d]})
        row = FG.guard_runtime(work)[0]
        self.assertEqual(row["weights_read_undeclared"], ["mlp.down", "self_attn.attn.k_scale"])

    def test_control_without_the_env_nothing_recorded(self):
        d = self.run_layer()
        self.assertNotIn("weights_read", d)
        self.assertNotIn("weights_read_undeclared", d)


# ---------------------------------------------------------------------------
# 3b. a REAL 4-process gloo run (torch.distributed, CPU)
# ---------------------------------------------------------------------------

try:
    import torch as _torch
    import torch.distributed as _dist  # noqa: F401
except Exception:  # noqa: BLE001 -- venv_ci has no torch
    _torch = None

_GLOO_WORKER = r'''
import json, os, sys, time
from datetime import timedelta
from importlib import metadata
sys.path[:0] = [os.environ["MK_T_TESTS"]]
import torch
import torch.distributed as dist
import test_mk_guard as T
G = T.G
metadata.version = lambda name: T.VLLM_FW["version"]
rank, world = int(os.environ["MK_T_RANK"]), int(os.environ["MK_T_WORLD"])
dist.init_process_group("gloo", init_method="file://" + os.environ["MK_T_STORE"], rank=rank, world_size=world,
                        timeout=timedelta(seconds=int(os.environ["MK_T_TIMEOUT"])))
tp = dist.new_group(list(range(world)), backend="gloo")
FAIL = int(os.environ["MK_T_FAIL"])
MODE = os.environ.get("MK_T_MODE", "gather")


class Layer(T.FakeNativeLayer):
    def _mk_init(self):
        self._mk_state = {"half": True}
        if rank == FAIL:
            raise MemoryError("HIP out of memory before the PeerGroup exchange")
        if MODE == "new_group":                 # a stage launcher's sub-group before its PeerGroup (WORLD collective)
            sub = dist.new_group(list(range(world)), backend="gloo")
            self._mk_state = {"peers": list(range(dist.get_world_size(sub)))}
            return
        out = [None] * world
        dist.all_gather_object(out, {"rank": rank}, group=tp)     # the PeerGroup handle exchange
        self._mk_state = {"peers": [o["rank"] for o in out]}

    def forward(self, x):
        if not G.admit(self, os.environ["MK_T_KS"], T.dsv4_tensors, init=self._mk_init, group=tp):
            return T.FakeNativeLayer.forward(self, x)
        return G.call(self, os.environ["MK_T_KS"], lambda: ["kernel", self._mk_state["peers"]],
                      lambda: T.FakeNativeLayer.forward(self, x))


x = [0.1, -2.0, 3.25, 7.0]
t0 = time.monotonic()
layer = Layer()
outs = [layer.forward(x) for _ in range(3)]
secs = time.monotonic() - t0
d = [d for d in G.status()["decisions"] if d.get("phase") == "admit"][-1]
print("RESULT " + json.dumps({"outs": outs, "native": T.FakeNativeLayer().forward(x), "rank": d["rank"],
                              "category": d["engagement"]["category"], "peer": d["peer"], "secs": secs,
                              "restored": not (hasattr(dist.all_gather_object, "_mk_guard_interposer")
                                               or hasattr(dist.new_group, "_mk_guard_interposer")),
                              "state": hasattr(layer, "_mk_state")}), flush=True)
dist.barrier(group=tp)
dist.destroy_process_group()
'''


@unittest.skipIf(_torch is None, "torch not installed (container suites run this)")
class GlooFourRankTest(GuardW5Base):
    """Four real gloo ranks; rank 2's init raises before the all_gather_object the others are about to enter."""

    TIMEOUT = 30          # the process group timeout: a hang would take this long; the guard needs seconds

    def run_ranks(self, fail, mode="gather"):
        script = os.path.join(self.d, "gloo_worker.py")
        with open(script, "w") as fh:
            fh.write(_GLOO_WORKER)
        store = os.path.join(self.d, f"store_{fail}_{mode}")
        env = dict(os.environ, MK_T_TESTS=_HERE, MK_T_KS=self.ks, MK_T_STORE=store, MK_T_FAIL=str(fail),
                   MK_T_MODE=mode,
                   MK_T_WORLD="4", MK_T_TIMEOUT=str(self.TIMEOUT), PYTHONDONTWRITEBYTECODE="1",
                   HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
        for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
            env.pop(k, None)
        ps = [subprocess.Popen([sys.executable, script], env=dict(env, MK_T_RANK=str(r)), text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE) for r in range(4)]
        res = []
        try:
            for p in ps:
                out, err = p.communicate(timeout=180)
                self.assertEqual(p.returncode, 0, err[-3000:])
                res.append(json.loads(out.split("RESULT ", 1)[1]))
        finally:
            for p in ps:
                if p.poll() is None:
                    p.kill()
        return res

    def test_rank2_fails_before_all_gather_object_every_rank_native_fast(self):
        res = self.run_ranks(fail=2)
        self.assertEqual([r["rank"] for r in res], [0, 1, 2, 3])
        self.assertEqual([r["outs"] for r in res], [[r["native"]] * 3 for r in res])
        self.assertEqual([r["category"] for r in res], ["peer", "peer", "init", "peer"])
        self.assertEqual([r["state"] for r in res], [False] * 4)
        self.assertTrue(all(r["restored"] for r in res))
        self.assertLess(max(r["secs"] for r in res), self.TIMEOUT / 2)

    def test_rank2_fails_before_new_group_every_rank_native_fast(self):
        """W5 review: the stage launchers' WORLD ``new_group`` before the PeerGroup (the TP group spans WORLD)."""
        res = self.run_ranks(fail=2, mode="new_group")
        self.assertEqual([r["outs"] for r in res], [[r["native"]] * 3 for r in res])
        self.assertEqual([r["category"] for r in res], ["peer", "peer", "init", "peer"])
        self.assertTrue(all(r["restored"] for r in res))
        self.assertLess(max(r["secs"] for r in res), self.TIMEOUT / 2)

    def test_control_all_ranks_ok_engaged(self):
        res = self.run_ranks(fail=-1)
        self.assertEqual([r["outs"] for r in res], [[["kernel", [0, 1, 2, 3]]] * 3] * 4)
        self.assertEqual([r["peer"] for r in res], ["ok"] * 4)


if __name__ == "__main__":
    unittest.main()
