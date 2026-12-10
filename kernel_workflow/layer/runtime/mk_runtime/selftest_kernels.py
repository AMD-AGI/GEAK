"""Small FlyDSL kernels that exercise the runtime primitives on real hardware.

Used by the runtime unit tests and by ``stress_engineer`` for fault injection.
Each builder returns a ``@flyc.jit`` launcher; arguments are raw device
addresses (``tensor.data_ptr()``) plus scalars.
"""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import arith
from flydsl.expr.typing import Int32, Int64, Stream

from . import abi
from . import device as d

THREADS = 64


def build_chain(n_blocks: int):
    """Workgroup b waits for mailbox b-1 (tag seq), then publishes payload+1 in mailbox b.

    Block 0 seeds mailbox 0 with ``base`` and bumps the launch counter. ``out[b]`` gets
    ``(ok << 32) | payload`` as observed by block b. All blocks must be co-resident.
    """

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def mk_chain(region: Int64, out: Int64, seq: Int32, base: Int32, timeout_ticks: Int64):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        if tid == 0:
            if bid == 0:
                d.launch_count(region)
                d.mailbox_put(region, 0, seq, base, scope=d.AGENT)
                d.store_relaxed_u64(out, d.mailbox_word(1, base))
            else:
                prev = arith.SubIOp(d.as_i32(bid), d.c_i32(1)).result
                payload, ok = d.mailbox_get(region, prev, seq,
                                            deadline=d.deadline_after(timeout_ticks), scope=d.AGENT)
                nxt = arith.AddIOp(payload, d.c_i32(1)).result
                with d.when(ok):
                    d.mailbox_put(region, bid, seq, nxt, scope=d.AGENT)
                d.report_unless(ok, region=region, peer_regions=[], rank=0, site=1)
                slot = d.addr(out, arith.MulIOp(d.as_i64(bid), d.c_i64(8)).result)
                d.store_relaxed_u64(slot, d.mailbox_word(d.as_i32(d.bool_to_i64(ok)), nxt))

    @flyc.jit
    def run_chain(region: Int64, out: Int64, seq: Int32, base: Int32, timeout_ticks: Int64,
                  stream: Stream = Stream(None)):
        mk_chain(region, out, seq, base, timeout_ticks).launch(
            grid=(n_blocks, 1, 1), block=(THREADS, 1, 1), stream=stream)

    run_chain.func.__name__ = f"mk_run_chain_b{n_blocks}"
    return run_chain


def build_orphan_wait():
    """One workgroup waits on mailbox ``index`` for tag ``seq`` that nobody publishes.

    Exercises the deadline path: ``out[0]`` = ``(ok << 32) | payload`` and the error word
    of ``region`` (and of ``peer``, when non-zero) must carry ERR_TIMEOUT at site 7.
    """

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def mk_orphan(region: Int64, peer: Int64, out: Int64, index: Int32, seq: Int32,
                  timeout_ticks: Int64, rank: Int32):
        if fx.thread_idx.x == 0:
            payload, ok = d.mailbox_get(region, index, seq, deadline=d.deadline_after(timeout_ticks))
            peers = []
            has_peer = arith.CmpIOp(arith.CmpIPredicate.ne, d.as_i64(peer), d.c_i64(0)).result
            d.report_unless(ok, region=region, peer_regions=peers, rank=rank, site=7)
            with d.when(d.not_(ok)):
                with d.when(has_peer):
                    d.atomic_or_u64(d.addr(peer, abi.OFF_ERROR),
                                    d.error_code(abi.ERR_TIMEOUT, rank, 7))
            d.store_relaxed_u64(out, d.mailbox_word(d.as_i32(d.bool_to_i64(ok)), payload))

    @flyc.jit
    def run_orphan(region: Int64, peer: Int64, out: Int64, index: Int32, seq: Int32,
                   timeout_ticks: Int64, rank: Int32, stream: Stream = Stream(None)):
        mk_orphan(region, peer, out, index, seq, timeout_ticks, rank).launch(
            grid=(1, 1, 1), block=(THREADS, 1, 1), stream=stream)

    return run_orphan


def build_rank_barrier(n_ranks: int):
    """Every rank runs one workgroup: write a per-rank value into ``data`` (local), cross-rank
    barrier, then read every peer's value through ``data_ptrs`` and sum them into ``out``.

    ``regions`` / ``data_ptrs`` are device arrays of ``n_ranks`` i64 addresses (rank order).
    ``out[0]`` = sum, ``out[1]`` = ok.
    """

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def mk_rank_barrier(rank: Int32, region: Int64, regions: Int64, data: Int64, data_ptrs: Int64,
                        out: Int64, seq: Int32, value: Int64, timeout_ticks: Int64):
        if fx.thread_idx.x == 0:
            d.store_relaxed_u64(data, value)
            peer_regions = [d.load_relaxed_u64(d.addr(regions, 8 * r)) for r in range(n_ranks)]
            ok = d.rank_barrier(region=region, peer_regions_by_rank=peer_regions, rank=rank,
                                n_ranks=n_ranks, seq=d.as_i64(seq),
                                deadline=d.deadline_after(timeout_ticks))
            d.report_unless(ok, region=region, peer_regions=peer_regions, rank=rank, site=11)
            total = d.c_i64(0)
            for r in range(n_ranks):
                peer_data = d.load_relaxed_u64(d.addr(data_ptrs, 8 * r))
                total = arith.AddIOp(d.as_i64(total), d.load_relaxed_u64(peer_data)).result
            d.store_relaxed_u64(out, total)
            d.store_relaxed_u64(d.addr(out, 8), d.bool_to_i64(ok))
            d.launch_count(region)

    @flyc.jit
    def run_rank_barrier(rank: Int32, region: Int64, regions: Int64, data: Int64, data_ptrs: Int64,
                         out: Int64, seq: Int32, value: Int64, timeout_ticks: Int64,
                         stream: Stream = Stream(None)):
        mk_rank_barrier(rank, region, regions, data, data_ptrs, out, seq, value, timeout_ticks).launch(
            grid=(1, 1, 1), block=(THREADS, 1, 1), stream=stream)

    run_rank_barrier.func.__name__ = f"mk_run_rank_barrier_r{n_ranks}"
    return run_rank_barrier


def build_allreduce(*, n_ranks: int, n_elems: int, dtype: str = "bf16", n_blocks: int = 4,
                    threads: int = 256, slot_elems: int = 0, rounding: str = "rne", order: str = "rank_asc"):
    """Persistent-style launch: copy ``inp`` into this launch's partial half, all-reduce
    across ranks into ``out``, retire. The launch epoch comes from the device, so the
    launcher is safe to capture in a graph and replay. ``slot_elems`` (>= ``n_elems``) is
    the partial-half capacity when several sizes share one partial buffer. ``order`` (W8): the f32
    summation order (``device.ORDERS``); the default builds exactly the launcher built before (same name).
    """
    if order not in d.ORDERS:
        raise ValueError(f"order {order!r}: one of {d.ORDERS}")
    esize = d.elem_bytes(dtype)
    slot_elems = int(slot_elems or n_elems)
    if slot_elems < n_elems:
        raise ValueError(f"slot_elems {slot_elems} < n_elems {n_elems}")

    @flyc.kernel(known_block_size=[threads, 1, 1])
    def mk_allreduce(rank: Int32, region: Int64, regions: Int64, partials: Int64, partial: Int64,
                     inp: Int64, out: Int64, timeout_ticks: Int64):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        seq = d.launch_begin(region)
        deadline = d.deadline_after(timeout_ticks)
        slot = d.partial_slot(partial, seq, slot_elems, dtype)
        start = arith.AddIOp(arith.MulIOp(d.as_i64(bid), d.c_i64(threads)).result, d.as_i64(tid)).result

        def copy(i):
            off = arith.MulIOp(i, d.c_i64(esize)).result
            d.store_elem(d.addr(slot, off), d.load_elem(d.addr(inp, off), dtype), dtype)

        d.grid_stride(start, n_elems, d.c_i64(threads * n_blocks), copy)
        d.allreduce_sum(region=region, regions_dev=regions, partials_dev=partials, out=out,
                        n_elems=n_elems, dtype=dtype, seq=seq, n_ranks=n_ranks, rank=rank,
                        tid=tid, bid=bid, threads=threads, n_blocks=n_blocks,
                        grid_phase=0, grid_per_launch=1, xrank_index=0, xrank_per_launch=1,
                        deadline=deadline, site=20, slot_elems=slot_elems, rounding=rounding,
                        **({"order": order} if order != "rank_asc" else {}))
        d.launch_end(region, seq, n_blocks, tid)

    @flyc.jit
    def run_allreduce(rank: Int32, region: Int64, regions: Int64, partials: Int64, partial: Int64,
                      inp: Int64, out: Int64, timeout_ticks: Int64, stream: Stream = Stream(None)):
        mk_allreduce(rank, region, regions, partials, partial, inp, out, timeout_ticks).launch(
            grid=(n_blocks, 1, 1), block=(threads, 1, 1), stream=stream)

    run_allreduce.func.__name__ = (f"mk_run_allreduce_r{n_ranks}_n{n_elems}_s{slot_elems}_{dtype}_b{n_blocks}"
                                   f"_t{threads}_{rounding}" + ("" if order == "rank_asc" else f"_{order}"))
    return run_allreduce
