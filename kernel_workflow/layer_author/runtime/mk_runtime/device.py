"""FlyDSL device primitives shared by every monokernel.

All addresses are raw i64 device addresses (local or IPC-mapped peer memory);
offsets come from ``abi.py``. Ordering is expressed with LLVM atomics at an
explicit sync scope, so the AMDGPU backend emits the cache write-back /
invalidate sequence the memory model requires for that scope. Cross-GPU
handoffs use ``SYSTEM``; handoffs between workgroups of one GPU use ``AGENT``.

Every wait is bounded: it gives up at a deadline measured on the constant
``s_memrealtime`` clock, records the cause in the sticky error word of the
local region and of every peer, and returns ``ok = 0``. A wait also gives up
as soon as the local error word turns non-zero, so one rank's failure stops
all ranks instead of leaving them spinning. Callers must exit (or skip the
dependent work) when ``ok`` is 0; ``abort_launch`` traps for callers that
prefer a hard launch failure.

These helpers emit IR at the current insertion point and must be called from
inside a ``@flyc.kernel`` body.
"""

from __future__ import annotations

from contextlib import contextmanager

from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm, scf

from . import abi

SYSTEM = None  # LLVM's default (empty) sync scope is the system scope.
AGENT = "agent"
WORKGROUP = "workgroup"

# s_memrealtime ticks at a constant 100 MHz on CDNA3 / CDNA4.
REALTIME_HZ = 100_000_000


def _raw(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


def _i32_t():
    return ir.IntegerType.get_signless(32)


def _i64_t():
    return ir.IntegerType.get_signless(64)


def _gptr_t():
    return ir.Type.parse("!llvm.ptr<1>")


def c_i64(value: int):
    return arith.ConstantOp(_i64_t(), ir.IntegerAttr.get(_i64_t(), int(value))).result


def c_i32(value: int):
    return arith.ConstantOp(_i32_t(), ir.IntegerAttr.get(_i32_t(), int(value))).result


def as_i64(v):
    if isinstance(v, int):
        return c_i64(v)
    v = _raw(v)
    if isinstance(v.type, ir.IndexType):
        return arith.IndexCastOp(_i64_t(), v).result
    if ir.IntegerType(v.type).width == 64:
        return v
    return arith.ExtUIOp(_i64_t(), v).result


def as_i32(v):
    if isinstance(v, int):
        return c_i32(v)
    v = _raw(v)
    if isinstance(v.type, ir.IndexType):
        return arith.IndexCastOp(_i32_t(), v).result
    w = ir.IntegerType(v.type).width
    if w == 32:
        return v
    if w > 32:
        return arith.TruncIOp(_i32_t(), v).result
    return arith.ExtUIOp(_i32_t(), v).result


def addr(base, byte_offset=0):
    base = as_i64(base)
    if isinstance(byte_offset, int) and byte_offset == 0:
        return base
    return arith.AddIOp(base, as_i64(byte_offset)).result


def _ptr(address):
    return llvm.IntToPtrOp(_gptr_t(), as_i64(address)).result


# ---------------------------------------------------------------------------
# Ordered loads / stores / RMW
# ---------------------------------------------------------------------------

def store_release_u64(address, value, scope=SYSTEM):
    llvm.StoreOp(as_i64(value), _ptr(address), alignment=8,
                 ordering=llvm.AtomicOrdering.release, syncscope=scope)


def store_relaxed_u64(address, value, scope=SYSTEM):
    llvm.StoreOp(as_i64(value), _ptr(address), alignment=8,
                 ordering=llvm.AtomicOrdering.monotonic, syncscope=scope)


def load_acquire_u64(address, scope=SYSTEM):
    return llvm.LoadOp(_i64_t(), _ptr(address), alignment=8,
                       ordering=llvm.AtomicOrdering.acquire, syncscope=scope).result


def load_relaxed_u64(address, scope=SYSTEM):
    return llvm.LoadOp(_i64_t(), _ptr(address), alignment=8,
                       ordering=llvm.AtomicOrdering.monotonic, syncscope=scope).result


def atomic_add_u64(address, value, scope=SYSTEM, ordering=None):
    if ordering is None:
        ordering = llvm.AtomicOrdering.acq_rel
    return llvm.AtomicRMWOp(llvm.AtomicBinOp.add, _ptr(address), as_i64(value), ordering,
                            syncscope=scope, alignment=8).result


def atomic_or_u64(address, value, scope=SYSTEM):
    return llvm.AtomicRMWOp(llvm.AtomicBinOp._or, _ptr(address), as_i64(value),
                            llvm.AtomicOrdering.monotonic, syncscope=scope, alignment=8).result


def fence_release(scope=SYSTEM):
    llvm.FenceOp(llvm.AtomicOrdering.release, syncscope=scope)


def fence_acquire(scope=SYSTEM):
    llvm.FenceOp(llvm.AtomicOrdering.acquire, syncscope=scope)


# ---------------------------------------------------------------------------
# Direct (per-access coherent) data path
#
# A release / acquire at agent or system scope on gfx942 writes back
# (``buffer_wbl2``) or invalidates (``buffer_inv``) this XCD's whole L2. The
# direct path avoids both: data shared between workgroups is stored and loaded
# with relaxed atomics at the sharing scope, which the backend emits as single
# ``sc1`` (agent) / ``sc0 sc1`` (system) accesses that write through, and read
# past stale lines of, the per-XCD L2. ``drain`` waits until this thread's
# stores are acknowledged at that scope, so a flag stored after
# ``drain`` + CTA barrier cannot overtake the data.
# ---------------------------------------------------------------------------

def _int_t(nbytes):
    return ir.IntegerType.get_signless(8 * int(nbytes))


def load_coherent(address, nbytes: int = 8, scope=AGENT):
    """``nbytes``-wide integer at ``address`` as stored by ``store_coherent`` at ``scope``."""
    return llvm.LoadOp(_int_t(nbytes), _ptr(address), alignment=int(nbytes),
                       ordering=llvm.AtomicOrdering.monotonic, syncscope=scope).result


def store_coherent(address, value, scope=AGENT):
    """Store an integer (1, 2, 4 or 8 bytes) so that ``load_coherent`` at ``scope`` sees it after ``drain``."""
    value = _raw(value)
    llvm.StoreOp(value, _ptr(address), alignment=ir.IntegerType(value.type).width // 8,
                 ordering=llvm.AtomicOrdering.monotonic, syncscope=scope)


# gfx942 buffer cache policy (the ``aux`` operand): sc1 for agent scope, sc0 sc1 for system scope.
CPOL = {AGENT: 16, SYSTEM: 17}
_RSRC_FLAGS = (7 << 12) | (4 << 15)   # FlyDSL's raw buffer descriptor word 3


def buffer_rsrc(base):
    """A raw buffer descriptor over ``base`` (wave-uniform), offsets up to 4 GiB."""
    i16 = ir.IntegerType.get_signless(16)
    return _rocdl().make_buffer_rsrc(llvm.PointerType.get(address_space=8), _ptr(base),
                                        llvm.ConstantOp(i16, ir.IntegerAttr.get(i16, 0)).result,
                                        c_i64(0xFFFFFFFF), c_i32(_RSRC_FLAGS))


def _rocdl():
    from flydsl._mlir.dialects import rocdl

    return rocdl


def _off32(offset):
    return arith.TruncIOp(_i32_t(), as_i64(offset)).result


def load_handoff(base, offset, nbytes: int, scope=AGENT):
    """``nbytes`` (1, 2, 4, 8 or 16) of hand-off data at ``base + offset`` bytes, coherent at ``scope``.
    1 to 8 bytes: an integer (relaxed atomic load, any ``base``); 16 bytes: a vector of 4 i32 (sc1 buffer
    load, ``base`` wave-uniform, ``offset`` < 4 GiB)."""
    if nbytes != 16:
        return load_coherent(addr(base, offset), nbytes, scope)
    aux = ir.IntegerAttr.get(_i32_t(), CPOL[scope])
    return _rocdl().raw_ptr_buffer_load(ir.VectorType.get([4], _i32_t()), buffer_rsrc(base), _off32(offset),
                                           c_i32(0), aux=aux)


def store_handoff(base, offset, bits, scope=AGENT):
    """Store hand-off data at ``base + offset`` bytes so that ``load_handoff`` at ``scope`` sees it after
    ``drain``: an integer of 1 to 8 bytes, or a vector of 4 i32 (``base`` wave-uniform)."""
    v = _raw(bits)
    if not isinstance(v.type, ir.VectorType):
        store_coherent(addr(base, offset), v, scope)
        return
    aux = ir.IntegerAttr.get(_i32_t(), CPOL[scope])
    _rocdl().raw_ptr_buffer_store(v, buffer_rsrc(base), _off32(offset), c_i32(0), aux=aux)


def drain():
    """``s_waitcnt vmcnt(0)``: this thread's loads have returned and its stores are acknowledged."""
    from flydsl.expr import rocdl

    fence_release(WORKGROUP)
    rocdl.s_waitcnt(vmcnt=0)


# ---------------------------------------------------------------------------
# Clock / sleep / trap
# ---------------------------------------------------------------------------

def realtime():
    """Constant-rate wall clock (``s_memrealtime``), 100 MHz ticks."""
    return llvm.call_intrinsic(_i64_t(), "llvm.amdgcn.s.memrealtime", [], [], [])


def deadline_after(ticks):
    return arith.AddIOp(realtime(), as_i64(ticks)).result


def ticks_for_us(us: float) -> int:
    return max(1, int(us * REALTIME_HZ / 1_000_000))


def sleep(units: int = 1):
    """``s_sleep``: ~64 clocks per unit; keeps pollers off the memory pipe."""
    llvm.call_intrinsic(None, "llvm.amdgcn.s.sleep", [c_i32(int(units))], [], [])


def abort_launch():
    llvm.call_intrinsic(None, "llvm.trap", [], [], [])


# ---------------------------------------------------------------------------
# Error word
# ---------------------------------------------------------------------------

def error_code(cause: int, rank, site: int):
    """``abi.error_word`` with a runtime rank."""
    rank64 = arith.AndIOp(as_i64(rank), c_i64(0xFF)).result
    hi = c_i64(((int(site) & abi.PAYLOAD_MASK) << 32) | (int(cause) & 0xFF))
    return arith.OrIOp(hi, arith.ShLIOp(rank64, c_i64(8)).result).result


def raise_error(region, peer_regions, code):
    """Record ``code`` in the local region and in every peer region (sticky OR)."""
    atomic_or_u64(addr(region, abi.OFF_ERROR), code)
    for peer in peer_regions:
        atomic_or_u64(addr(peer, abi.OFF_ERROR), code)


def error_word(region):
    return load_relaxed_u64(addr(region, abi.OFF_ERROR))


# ---------------------------------------------------------------------------
# Bounded wait (the only sanctioned spin loop)
# ---------------------------------------------------------------------------

def _cmp(pred, a, b):
    return arith.CmpIOp(pred, a, b).result


def _true():
    i1 = ir.IntegerType.get_signless(1)
    return arith.ConstantOp(i1, ir.IntegerAttr.get(i1, 1)).result


def not_(cond):
    return arith.XOrIOp(_raw(cond), _true()).result


def bool_to_i64(cond):
    return arith.ExtUIOp(_i64_t(), _raw(cond)).result


@contextmanager
def when(cond):
    """Emit the body under ``scf.if cond`` (for i1 values returned by this module)."""
    op = scf.IfOp(_raw(cond))
    with ir.InsertionPoint(op.then_block):
        yield
        scf.YieldOp([])


def wait_until(address, accept, *, deadline, region, scope=SYSTEM, sleep_units=1, direct=False):
    """Spin on the u64 at ``address`` until ``accept(word) -> i1`` holds.

    Exits early on deadline or when the local error word is non-zero. Returns
    ``(word, ok)`` with ``ok`` an i1 that is true only when ``accept`` held. Polls
    with relaxed loads and ends with one acquire fence (on gfx942 an agent-scope
    acquire invalidates the L2, so not on every poll), so data published before the
    matching release is visible to this thread once ``ok`` is true.

    ``direct``: no acquire at ``scope``; only data the producer stored with
    ``store_coherent`` (drained before its flag) and read here with ``load_coherent``
    is guaranteed fresh.
    """
    i64 = _i64_t()
    err_addr = addr(region, abi.OFF_ERROR)
    deadline = as_i64(deadline)
    init = load_relaxed_u64(address, scope)
    loop = scf.WhileOp([i64], [init])
    before = ir.Block.create_at_start(loop.before, [i64])
    after = ir.Block.create_at_start(loop.after, [i64])
    with ir.InsertionPoint(before):
        word = before.arguments[0]
        done = accept(word)
        late = _cmp(arith.CmpIPredicate.uge, realtime(), deadline)
        broken = _cmp(arith.CmpIPredicate.ne, load_relaxed_u64(err_addr), c_i64(0))
        stop = arith.OrIOp(done, arith.OrIOp(late, broken).result).result
        scf.ConditionOp(not_(stop), [word])
    with ir.InsertionPoint(after):
        if sleep_units:
            sleep(sleep_units)
        scf.YieldOp([load_relaxed_u64(address, scope)])
    word = loop.results[0]
    fence_acquire(WORKGROUP if direct else scope)
    return word, accept(word)


def report_unless(ok, *, region, peer_regions, rank, site: int, cause=abi.ERR_TIMEOUT):
    """If ``ok`` is false and no error is recorded yet, record ``cause`` everywhere."""
    with when(not_(ok)):
        with when(_cmp(arith.CmpIPredicate.eq, error_word(region), c_i64(0))):
            raise_error(region, peer_regions, error_code(cause, rank, site))


# ---------------------------------------------------------------------------
# Tagged mailbox
# ---------------------------------------------------------------------------

def mailbox_word(seq, payload):
    hi = arith.ShLIOp(arith.AndIOp(as_i64(seq), c_i64(abi.PAYLOAD_MASK)).result, c_i64(abi.SEQ_BITS)).result
    lo = arith.AndIOp(as_i64(payload), c_i64(abi.PAYLOAD_MASK)).result
    return arith.OrIOp(hi, lo).result


def _mailbox_off(index):
    if isinstance(index, int):
        return abi.mailbox(index)
    return arith.AddIOp(c_i64(abi.OFF_MAILBOXES), arith.MulIOp(as_i64(index), c_i64(8)).result).result


def mailbox_put(region_or_peer, index, seq, payload, scope=SYSTEM, direct=False):
    """Publish ``payload`` with tag ``seq`` in one 64-bit release store.

    ``direct``: a relaxed store; the caller has ``drain``-ed its ``store_coherent`` data
    (and CTA-barriered, when other threads stored it)."""
    store = store_relaxed_u64 if direct else store_release_u64
    store(addr(region_or_peer, _mailbox_off(index)), mailbox_word(seq, payload), scope)


def mailbox_get(region, index, seq, *, deadline, scope=SYSTEM, direct=False):
    """Wait for mailbox ``index`` of the local region to carry tag ``seq``.

    Returns ``(payload_i32, ok)``. ``direct``: see ``wait_until``.
    """
    want = arith.AndIOp(as_i64(seq), c_i64(abi.PAYLOAD_MASK)).result

    def tagged(word):
        tag = arith.ShRUIOp(word, c_i64(abi.SEQ_BITS)).result
        return _cmp(arith.CmpIPredicate.eq, tag, want)

    word, ok = wait_until(addr(region, _mailbox_off(index)), tagged,
                          deadline=deadline, region=region, scope=scope, direct=direct)
    return as_i32(arith.AndIOp(word, c_i64(abi.PAYLOAD_MASK)).result), ok


# ---------------------------------------------------------------------------
# Release words and barriers
# ---------------------------------------------------------------------------

def release_seq(address, seq, scope=SYSTEM):
    store_release_u64(address, seq, scope)


def wait_seq(address, seq, *, deadline, region, scope=SYSTEM, direct=False):
    """Wait until the u64 at ``address`` is >= ``seq`` (monotonic sequence)."""
    want = as_i64(seq)
    return wait_until(address, lambda w: _cmp(arith.CmpIPredicate.uge, w, want),
                      deadline=deadline, region=region, scope=scope, direct=direct)


def rank_barrier(*, region, peer_regions_by_rank, rank, n_ranks: int, seq, deadline):
    """Cross-GPU barrier executed by ONE thread per participating workgroup.

    Writes ``seq`` into this rank's slot of every peer region, then waits for all
    ``n_ranks`` slots of the local region to reach ``seq``. Returns ``ok``.
    ``peer_regions_by_rank`` lists every rank's region address (own included).
    """
    slot_off = arith.AddIOp(c_i64(abi.OFF_RANK_SLOTS),
                            arith.MulIOp(as_i64(rank), c_i64(abi.LINE)).result).result
    for peer in peer_regions_by_rank:
        release_seq(addr(peer, slot_off), seq)
    ok = None
    for r in range(n_ranks):
        _, ok_r = wait_seq(addr(region, abi.rank_slot(r)), seq, deadline=deadline, region=region)
        ok = ok_r if ok is None else arith.AndIOp(ok, ok_r).result
    return ok


def launch_count(region):
    """Increment the launch counter (call from exactly one thread per launch).

    Only for kernels that do not use ``launch_begin`` / ``launch_end``, which own
    the counter as the launch epoch.
    """
    atomic_add_u64(addr(region, abi.OFF_LAUNCHES), 1, ordering=llvm.AtomicOrdering.monotonic)


# ---------------------------------------------------------------------------
# Whole-workgroup helpers (every thread of the workgroup must call these)
# ---------------------------------------------------------------------------

def _is_zero(v):
    return _cmp(arith.CmpIPredicate.eq, as_i32(v), c_i32(0))


def healthy(region):
    """i1: the local error word is clear. Uniform across threads after a barrier."""
    return _cmp(arith.CmpIPredicate.eq, error_word(region), c_i64(0))


def launch_begin(region):
    """Launch epoch: ``seq = launches + 1`` (i64), identical in every workgroup."""
    return arith.AddIOp(load_relaxed_u64(addr(region, abi.OFF_LAUNCHES), AGENT), c_i64(1)).result


def launch_end(region, seq, n_blocks: int, tid):
    """Retire this workgroup; the last one to retire publishes ``launches = seq``.

    Relaxed: the counters order nothing inside the launch (the next launch starts after
    the kernel-end release), so no L2 write-back / invalidate per workgroup."""
    from flydsl.expr import gpu

    gpu.barrier()
    with when(_is_zero(tid)):
        old = atomic_add_u64(addr(region, abi.OFF_GRID_DONE), 1, scope=AGENT,
                             ordering=llvm.AtomicOrdering.monotonic)
        last = arith.SubIOp(arith.MulIOp(as_i64(seq), c_i64(n_blocks)).result, c_i64(1)).result
        with when(_cmp(arith.CmpIPredicate.eq, old, last)):
            store_relaxed_u64(addr(region, abi.OFF_LAUNCHES), seq, AGENT)


def grid_barrier(region, seq, *, phase: int, per_launch: int, n_blocks: int, tid, deadline,
                 rank, peer_regions=(), site: int, scope=AGENT, direct=False, bid=None):
    """Barrier over all ``n_blocks`` workgroups of this launch (they must be co-resident).

    ``phase`` numbers the barriers of one launch, ``0 <= phase < per_launch``. Use
    ``scope=SYSTEM`` when the next step publishes this rank's writes to peers.
    ``direct``: no release / acquire at ``scope``: only ``store_coherent`` data (at
    ``scope``) written before the barrier is guaranteed to ``load_coherent`` readers after it.
    It also needs ``bid``: workgroup b arrives on counter ``xcd_release(b % 8)`` (one
    atomic line per group instead of one for the whole grid), and threads 0..7 poll the
    eight counters in parallel. A region must not mix direct and fenced grid barriers.
    Returns i1 ``healthy`` (same value in every thread).
    """
    from flydsl.expr import gpu

    k = arith.AddIOp(arith.MulIOp(arith.SubIOp(as_i64(seq), c_i64(1)).result, c_i64(per_launch)).result,
                     c_i64(phase + 1)).result
    if direct:
        if bid is None:
            raise ValueError("grid_barrier(direct=True) needs bid")
        groups = min(abi.MAX_XCDS, int(n_blocks))

        def counter(g):
            return addr(region, arith.AddIOp(c_i64(abi.OFF_XCD_RELEASE),
                                             arith.MulIOp(as_i64(g), c_i64(abi.LINE)).result).result)

        def members(g):
            return arith.DivUIOp(arith.SubIOp(c_i64(n_blocks + groups - 1), as_i64(g)).result,
                                 c_i64(groups)).result

        drain()
        gpu.barrier()
        with when(_is_zero(tid)):
            atomic_add_u64(counter(arith.RemUIOp(as_i32(bid), c_i32(groups)).result), 1, scope=AGENT,
                           ordering=llvm.AtomicOrdering.monotonic)
        with when(_cmp(arith.CmpIPredicate.ult, as_i32(tid), c_i32(groups))):
            _, ok = wait_seq(counter(tid), arith.MulIOp(k, members(tid)).result, deadline=deadline,
                             region=region, scope=AGENT, direct=True)
            report_unless(ok, region=region, peer_regions=list(peer_regions), rank=rank, site=site)
        gpu.barrier()
        fence_acquire(WORKGROUP)
        return healthy(region)

    fence_release(scope)
    gpu.barrier()
    with when(_is_zero(tid)):
        target = arith.MulIOp(k, c_i64(n_blocks)).result
        atomic_add_u64(addr(region, abi.OFF_GRID), 1, scope=AGENT)
        _, ok = wait_seq(addr(region, abi.OFF_GRID), target, deadline=deadline, region=region, scope=AGENT)
        report_unless(ok, region=region, peer_regions=list(peer_regions), rank=rank, site=site)
    gpu.barrier()
    fence_acquire(scope)
    return healthy(region)


def xrank_barrier(region, regions_dev, seq, *, index: int, per_launch: int, n_ranks: int,
                  rank, tid, bid, deadline, site: int, direct=False):
    """Cross-GPU barrier for the whole launch, run after a ``grid_barrier(scope=SYSTEM)``.

    Workgroup 0 meets the peers (``rank_barrier``); every other workgroup waits for
    workgroup 0 to announce it. Afterwards every thread may read peer memory written
    before the peers' matching barrier. Returns i1 ``healthy``.

    ``direct`` (after a direct ``grid_barrier``; data stored and loaded coherently at
    system scope): threads r < n_ranks of workgroup 0 store this rank's slot in rank r's
    region, and threads r < n_ranks of every workgroup poll local slot r, in parallel and
    without the workgroup-0 relay.
    """
    from flydsl.expr import gpu

    xseq = arith.AddIOp(arith.AddIOp(
        arith.MulIOp(arith.SubIOp(as_i64(seq), c_i64(1)).result, c_i64(per_launch)).result,
        c_i64(index)).result, c_i64(1)).result
    peers = [load_relaxed_u64(addr(regions_dev, 8 * r)) for r in range(n_ranks)]
    if direct:
        mine = arith.AddIOp(c_i64(abi.OFF_RANK_SLOTS), arith.MulIOp(as_i64(rank), c_i64(abi.LINE)).result).result
        poller = _cmp(arith.CmpIPredicate.ult, as_i32(tid), c_i32(n_ranks))
        with when(arith.AndIOp(poller, _is_zero(bid)).result):
            peer = load_relaxed_u64(addr(regions_dev, arith.MulIOp(as_i64(tid), c_i64(8)).result))
            store_relaxed_u64(addr(peer, mine), xseq)
        with when(poller):
            slot = arith.AddIOp(c_i64(abi.OFF_RANK_SLOTS), arith.MulIOp(as_i64(tid), c_i64(abi.LINE)).result).result
            _, ok = wait_seq(addr(region, slot), xseq, deadline=deadline, region=region, direct=True)
            report_unless(ok, region=region, peer_regions=peers, rank=rank, site=site)
        gpu.barrier()
        fence_acquire(WORKGROUP)
        return healthy(region)
    with when(_is_zero(tid)):
        lead = scf.IfOp(_is_zero(bid), has_else=True)
        with ir.InsertionPoint(lead.then_block):
            ok = rank_barrier(region=region, peer_regions_by_rank=peers, rank=rank,
                              n_ranks=n_ranks, seq=xseq, deadline=deadline)
            report_unless(ok, region=region, peer_regions=peers, rank=rank, site=site)
            store_release_u64(addr(region, abi.OFF_XRANK_DONE), xseq, AGENT)
            scf.YieldOp([])
        with ir.InsertionPoint(lead.else_block):
            _, ok = wait_seq(addr(region, abi.OFF_XRANK_DONE), xseq, deadline=deadline,
                             region=region, scope=AGENT)
            report_unless(ok, region=region, peer_regions=peers, rank=rank, site=site)
            scf.YieldOp([])
    gpu.barrier()
    fence_acquire(SYSTEM)
    return healthy(region)


# ---------------------------------------------------------------------------
# Plain data access and the in-kernel TP all-reduce
# ---------------------------------------------------------------------------

_ELEM = {
    "bf16": (lambda: ir.BF16Type.get(), 2),
    "f16": (lambda: ir.F16Type.get(), 2),
    "f32": (lambda: ir.F32Type.get(), 4),
}


def elem_bytes(dtype: str) -> int:
    return _ELEM[dtype][1]


def load_elem(address, dtype: str):
    t, nbytes = _ELEM[dtype]
    return llvm.LoadOp(t(), _ptr(address), alignment=nbytes).result


def store_elem(address, value, dtype: str):
    _, nbytes = _ELEM[dtype]
    llvm.StoreOp(_raw(value), _ptr(address), alignment=nbytes)


def to_f32(value, dtype: str):
    return value if dtype == "f32" else arith.ExtFOp(ir.F32Type.get(), _raw(value)).result


ROUNDINGS = ("rne", "trunc")


def from_f32(value, dtype: str, rounding: str = "rne"):
    """``value`` (f32) as ``dtype``: round to nearest even, or ``rounding="trunc"`` (bf16 only)
    dropping the low 16 bits, toward zero, as aiter's custom all-reduce stores its sum."""
    if rounding not in ROUNDINGS:
        raise ValueError(f"rounding {rounding!r}: one of {ROUNDINGS}")
    if dtype == "f32":
        return value
    if rounding == "rne":
        return arith.TruncFOp(_ELEM[dtype][0](), _raw(value)).result
    if dtype != "bf16":
        raise ValueError(f"rounding='trunc' is bf16 only, not {dtype}")
    bits = arith.BitcastOp(ir.IntegerType.get_signless(32), _raw(value)).result
    hi = arith.ShRUIOp(bits, c_i32(16)).result
    return arith.BitcastOp(ir.BF16Type.get(),
                           arith.TruncIOp(ir.IntegerType.get_signless(16), hi).result).result


def partial_slot(base, seq, n_elems: int, dtype: str):
    """Half of a double-buffered partial buffer used by launch ``seq``.

    Two halves suffice: a rank can reuse a half only after the cross-rank barrier
    of the following launch, by which time every peer has finished reading it.
    ``n_elems`` is the half's capacity: kernels of different sizes that share one
    buffer must all pass the same capacity, or their halves overlap.
    """
    half = arith.AndIOp(as_i64(seq), c_i64(1)).result
    return addr(base, arith.MulIOp(half, c_i64(n_elems * elem_bytes(dtype))).result)


def grid_stride(start, stop: int, step, body):
    """``for i in range(start, stop, step): body(i_i64)`` with runtime start/step."""
    idx = ir.IndexType.get()
    lb = arith.IndexCastOp(idx, as_i64(start)).result
    ub = arith.ConstantOp(idx, ir.IntegerAttr.get(idx, int(stop))).result
    st = arith.IndexCastOp(idx, as_i64(step)).result
    loop = scf.ForOp(lb, ub, st)
    with ir.InsertionPoint(loop.body):
        body(as_i64(loop.induction_variable))
        scf.YieldOp([])


# The f32 summation orders of ``allreduce_sum`` (stages.json allreduce.order, W8). "rank_asc" (the default, the
# only order before W8): p0 + p1 + ... on every rank. "self_first": rank r adds p_r, p_(r+1), ... (mod n), as
# older aiter's LL / LL128 kernels do (rank dependent). "owner_first": element e starts at its reduce-scatter
# owner o = min((e // pack) // part, n - 1) (pack = 16 bytes of dtype, part = (n_elems // pack) // n; part 0: the
# last rank owns all), then o + 1, ... (mod n), as older aiter's 2stage kernel does (the same on every rank).
ORDERS = ("rank_asc", "self_first", "owner_first")
_PACK_BYTES = 16


def _select_ptr(idx, ptrs):
    """``ptrs[idx]`` for a runtime i64 ``idx`` in [0, len(ptrs)) (a select chain; len(ptrs) is the TP size)."""
    out = ptrs[-1]
    for r in range(len(ptrs) - 2, -1, -1):
        out = arith.SelectOp(arith.CmpIOp(arith.CmpIPredicate.eq, idx, c_i64(r)).result, ptrs[r], out).result
    return out


def allreduce_sum(*, region, regions_dev, partials_dev, out, n_elems: int, dtype: str, seq,
                  n_ranks: int, rank, tid, bid, threads: int, n_blocks: int,
                  grid_phase: int, grid_per_launch: int, xrank_index: int, xrank_per_launch: int,
                  deadline, site: int, slot_elems: int = 0, rounding: str = "rne", order: str = "rank_asc"):
    """Sum this launch's partials of all ranks into ``out`` (local, ``n_elems`` of ``dtype``).

    Before calling, every workgroup has written its share of this rank's partial into
    ``partial_slot(partials[rank], seq, slot_elems or n_elems, ...)``. ``partials_dev`` is a device array of
    every rank's partial-buffer base. Accumulates in f32 in rank order 0..n-1 (``order="rank_asc"``, the
    default), so every rank produces bit-identical output, stored with ``rounding`` (``from_f32``: the backend
    table's ``ar_round``). ``order`` (W8, :data:`ORDERS`): the deployed all-reduce's f32 summation order --
    ``self_first`` (rank dependent) / ``owner_first``; the default emits exactly the code it emitted before.
    Returns i1 ``healthy``; ``out`` is untouched when unhealthy.
    """
    if rounding not in ROUNDINGS:
        raise ValueError(f"rounding {rounding!r}: one of {ROUNDINGS}")
    if order not in ORDERS:
        raise ValueError(f"order {order!r}: one of {ORDERS}")
    pack = _PACK_BYTES // elem_bytes(dtype)
    if order == "owner_first" and n_elems % pack:
        raise ValueError(f"order 'owner_first' moves whole {_PACK_BYTES}-byte packs: n_elems {n_elems} is not a "
                         f"multiple of {pack}")
    grid_barrier(region, seq, phase=grid_phase, per_launch=grid_per_launch, n_blocks=n_blocks,
                 tid=tid, deadline=deadline, rank=rank, site=site, scope=SYSTEM)
    ok = xrank_barrier(region, regions_dev, seq, index=xrank_index, per_launch=xrank_per_launch,
                       n_ranks=n_ranks, rank=rank, tid=tid, bid=bid, deadline=deadline,
                       site=site + 1)
    srcs = [partial_slot(load_relaxed_u64(addr(partials_dev, 8 * r)), seq, slot_elems or n_elems, dtype)
            for r in range(n_ranks)]
    if order == "self_first":                    # this rank's partial first: srcs rotated by the runtime rank
        rank64 = as_i64(rank)
        srcs = [srcs[0] if n_ranks == 1 else _select_ptr(
                    arith.RemUIOp(arith.AddIOp(rank64, c_i64(i)).result, c_i64(n_ranks)).result, srcs)
                for i in range(n_ranks)]
    esize = c_i64(elem_bytes(dtype))
    start = arith.AddIOp(arith.MulIOp(as_i64(bid), c_i64(threads)).result, as_i64(tid)).result
    part = (n_elems // pack) // n_ranks

    def body(i):
        off = arith.MulIOp(i, esize).result
        acc = None
        if order == "owner_first":
            if part == 0:
                owner = c_i64(n_ranks - 1)
            else:
                owner = arith.MinUIOp(arith.DivUIOp(i, c_i64(pack * part)).result, c_i64(n_ranks - 1)).result
            seq_srcs = [_select_ptr(arith.RemUIOp(arith.AddIOp(owner, c_i64(k)).result, c_i64(n_ranks)).result, srcs)
                        for k in range(n_ranks)]
        else:
            seq_srcs = srcs
        for src in seq_srcs:
            v = to_f32(load_elem(addr(src, off), dtype), dtype)
            acc = v if acc is None else arith.AddFOp(acc, v).result
        store_elem(addr(out, off), from_f32(acc, dtype, rounding), dtype)

    with when(ok):
        grid_stride(start, n_elems, c_i64(threads * n_blocks), body)
    return ok
