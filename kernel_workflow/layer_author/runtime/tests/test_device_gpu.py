"""Runtime primitives on real hardware.

Single-GPU cases run on device 0 of the visible set. Multi-GPU cases need
``MK_TEST_WORLD`` (default 2) GPUs, chosen per test by ``layer/tests/gpu_test_lease.py``
(``MK_TEST_GPUS`` if non-empty, else the ids of an outer ``gpu_lock.sh group:`` / ``gpu_lock_set.py``
lease, else a self-lease of idle GPUs through the team lock dir, skipped when none free up within
``MK_TEST_GPU_WAIT`` seconds, default 600 per lease); the spawned ranks see exactly those physical GPUs.
Each lease prints a ``[gpu_test_lease]`` line to stderr (GPUs, source, wait; ``pytest -s`` shows it).
Run under the GPU lock, e.g.

    bash kernel_workflow/scripts/gpu_lock.sh 2 python3 -m unittest ...                # single
    bash kernel_workflow/scripts/gpu_lock.sh group:2,3 -- python3 -m unittest ...     # multi
    MK_TEST_GPUS=2,3 python3 -m unittest ...    # multi, GPUs 2,3 already held by the caller

A plain single-GPU ``gpu_lock.sh <id>`` lease exports no lease marker, so the multi-GPU cases cannot
use it as an outer lease; set ``MK_TEST_GPUS`` there.
"""

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _gpu_test_lease():
    """layer/tests/gpu_test_lease.py, loaded by path and shared with the layer tests' import of it."""
    mod = sys.modules.get("gpu_test_lease")
    if mod is None:
        spec = importlib.util.spec_from_file_location(
            "gpu_test_lease", Path(__file__).resolve().parents[2] / "tests" / "gpu_test_lease.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["gpu_test_lease"] = mod
        try:
            spec.loader.exec_module(mod)
        except BaseException:
            sys.modules.pop("gpu_test_lease", None)
            raise
    return mod

try:
    import torch
    import flydsl  # noqa: F401
    HAVE_GPU = torch.cuda.is_available()
except Exception:  # pragma: no cover - CPU-only boxes
    HAVE_GPU = False

if HAVE_GPU:
    from flydsl.expr.typing import Int32, Int64
    from mk_runtime import abi, device as d, selftest_kernels as sk

WORLD = int(os.environ.get("MK_TEST_WORLD", "2"))


def _u64(t, offset):
    return int(t[offset // 8].item()) & ((1 << 64) - 1)


STALE_BLOCKS, STALE_THREADS = 304, 256


def _build_direct(kind):
    """``stale``: block b first reads block b + 1's old tile (plain loads: the line lands in b's L1 / L2,
    another XCD's than the producer's), posts mailbox b; block b + 1 then stores the new tile with
    ``store_coherent``, drains and posts mailbox N + b + 1; block b waits for it and re-reads with
    ``load_coherent``. ``grid``: the same through direct grid barriers. Mismatching words are counted in
    ``bad``."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import arith, llvm
    from flydsl.expr import gpu
    from flydsl.expr.typing import Stream

    n, nt = STALE_BLOCKS, STALE_THREADS

    def stale(region, data, bad, seq, ticks, zero, tid, bid):
        i32 = ir.IntegerType.get_signless(32)
        bid, tid = d.as_i32(bid), d.as_i32(tid)
        prod = arith.RemUIOp(arith.AddIOp(bid, d.c_i32(1)).result, d.c_i32(n)).result
        cons = arith.RemUIOp(arith.AddIOp(bid, d.c_i32(n - 1)).result, d.c_i32(n)).result
        deadline = d.deadline_after(ticks)

        def word(b):
            e = arith.AddIOp(arith.MulIOp(d.as_i64(b), d.c_i64(nt)).result, d.as_i64(tid)).result
            return d.addr(data, arith.MulIOp(e, d.c_i64(4)).result)

        def lead():
            return d._cmp(arith.CmpIPredicate.eq, tid, d.c_i32(0))

        want = arith.AddIOp(arith.MulIOp(d.as_i32(seq), d.c_i32(1000)).result, tid).result
        old = llvm.LoadOp(i32, d._ptr(word(prod)), alignment=4).result
        mine = arith.AddIOp(want, arith.AndIOp(old, d.as_i32(zero)).result).result
        d.drain()
        gpu.barrier()
        with d.when(lead()):
            d.mailbox_put(region, bid, seq, 0, scope=d.AGENT, direct=True)
        d.mailbox_get(region, cons, seq, deadline=deadline, scope=d.AGENT, direct=True)
        d.store_coherent(word(bid), mine)
        d.drain()
        gpu.barrier()
        with d.when(lead()):
            d.mailbox_put(region, arith.AddIOp(d.c_i32(n), bid).result, seq, 0, scope=d.AGENT, direct=True)
        d.mailbox_get(region, arith.AddIOp(d.c_i32(n), prod).result, seq, deadline=deadline, scope=d.AGENT,
                      direct=True)
        with d.when(d._cmp(arith.CmpIPredicate.ne, d.load_coherent(word(prod), 4), want)):
            d.atomic_add_u64(bad, 1, scope=d.AGENT, ordering=llvm.AtomicOrdering.monotonic)

    def grid(region, data, bad, seq, ticks, zero, tid, bid):
        """Three direct grid barriers; before phase p block b stores 1000 seq + 10 p + thread id in its
        tile p (cached first by the reader), after it block b reads block b + p + 1's tile p."""
        i32 = ir.IntegerType.get_signless(32)
        tid32 = d.as_i32(tid)
        deadline = d.deadline_after(ticks)

        def word(b, p):
            e = arith.AddIOp(arith.MulIOp(d.as_i64(b), d.c_i64(nt)).result, d.as_i64(tid)).result
            return d.addr(data, arith.MulIOp(arith.AddIOp(e, d.c_i64(p * n * nt)).result, d.c_i64(4)).result)

        others = [arith.RemUIOp(arith.AddIOp(d.as_i32(bid), d.c_i32(p + 1)).result, d.c_i32(n)).result
                  for p in range(3)]
        pad = d.c_i32(0)
        for p in range(3):
            old = llvm.LoadOp(i32, d._ptr(word(others[p], p)), alignment=4).result
            pad = arith.AddIOp(pad, arith.AndIOp(old, d.as_i32(zero)).result).result
        for p in range(3):
            val = arith.AddIOp(arith.MulIOp(d.as_i32(seq), d.c_i32(1000)).result,
                               arith.AddIOp(d.c_i32(10 * p), tid32).result).result
            d.store_coherent(word(bid, p), arith.AddIOp(val, pad).result)
            d.grid_barrier(region, seq, phase=p, per_launch=3, n_blocks=n, tid=tid, deadline=deadline, rank=0,
                           site=12, direct=True, bid=bid)
            with d.when(d._cmp(arith.CmpIPredicate.ne, d.load_coherent(word(others[p], p), 4), val)):
                d.atomic_add_u64(bad, 1, scope=d.AGENT, ordering=llvm.AtomicOrdering.monotonic)

    body = {"stale": stale, "grid": grid}[kind]

    @flyc.kernel(name=f"mk_test_direct_{kind}", known_block_size=[nt, 1, 1])
    def k(region: Int64, data: Int64, bad: Int64, seq: Int32, ticks: Int64, zero: Int32):
        body(region, data, bad, seq, ticks, zero, fx.thread_idx.x, fx.block_idx.x)

    @flyc.jit
    def run(region: Int64, data: Int64, bad: Int64, seq: Int32, ticks: Int64, zero: Int32,
            stream: Stream = Stream(None)):
        k(region, data, bad, seq, ticks, zero).launch(grid=(n, 1, 1), block=(nt, 1, 1), stream=stream)

    return run


@unittest.skipUnless(HAVE_GPU, "needs torch + FlyDSL + a GPU")
class SingleGpuTest(unittest.TestCase):
    def setUp(self):
        self.dev = torch.device("cuda", 0)
        self.region = torch.zeros(abi.region_bytes(64) // 8, dtype=torch.int64, device=self.dev)
        self.stream = torch.cuda.current_stream()

    def test_mailbox_chain_across_workgroups(self):
        n = 16
        out = torch.zeros(n, dtype=torch.int64, device=self.dev)
        run = sk.build_chain(n)
        for seq in (1, 2, 3):
            run(Int64(self.region.data_ptr()), Int64(out.data_ptr()), Int32(seq), Int32(100 * seq),
                Int64(d.ticks_for_us(200_000)), stream=self.stream)
            torch.cuda.synchronize()
            got = [abi.unpack(int(x)) for x in out.cpu()]
            self.assertEqual(got, [(1, 100 * seq + b) for b in range(n)], f"seq={seq}")
        self.assertIsNone(abi.decode_error(_u64(self.region, abi.OFF_ERROR)))
        self.assertEqual(_u64(self.region, abi.OFF_LAUNCHES), 3)

    def _direct(self, kind):
        if torch.cuda.get_device_properties(self.dev).multi_processor_count < STALE_BLOCKS:
            self.skipTest("needs one block per CU")
        region = torch.zeros(abi.region_bytes(2 * STALE_BLOCKS) // 8, dtype=torch.int64, device=self.dev)
        data = torch.zeros(3 * STALE_BLOCKS * STALE_THREADS, dtype=torch.int32, device=self.dev)
        bad = torch.zeros(1, dtype=torch.int64, device=self.dev)
        run = _build_direct(kind)
        for seq in range(1, 21):
            run(Int64(region.data_ptr()), Int64(data.data_ptr()), Int64(bad.data_ptr()), Int32(seq),
                Int64(d.ticks_for_us(200_000)), Int32(0), stream=self.stream)
        torch.cuda.synchronize()
        self.assertIsNone(abi.decode_error(_u64(region, abi.OFF_ERROR)))
        self.assertEqual(int(bad.item()), 0)

    def test_direct_hand_off_misses_stale_lines_of_other_xcds(self):
        self._direct("stale")

    def test_direct_grid_barrier_hands_off_every_block(self):
        self._direct("grid")

    def test_stale_tag_is_not_accepted(self):
        # Mailbox 0 still carries seq 1 from a previous launch; a consumer of seq 2 must time out.
        self.region[abi.mailbox(0) // 8] = abi.pack(1, 77)
        out = torch.zeros(1, dtype=torch.int64, device=self.dev)
        sk.build_orphan_wait()(Int64(self.region.data_ptr()), Int64(0), Int64(out.data_ptr()),
                               Int32(0), Int32(2), Int64(d.ticks_for_us(2000)), Int32(0),
                               stream=self.stream)
        torch.cuda.synchronize()
        ok, _ = abi.unpack(int(out[0]))
        self.assertEqual(ok, 0)
        info = abi.decode_error(_u64(self.region, abi.OFF_ERROR))
        self.assertEqual((info.cause, info.site), ("timeout", 7))

    def test_timeout_is_bounded_and_reaches_peer(self):
        peer = torch.zeros_like(self.region)
        out = torch.zeros(1, dtype=torch.int64, device=self.dev)
        run = sk.build_orphan_wait()
        run(Int64(self.region.data_ptr()), Int64(peer.data_ptr()), Int64(out.data_ptr()),
            Int32(5), Int32(9), Int64(d.ticks_for_us(1000)), Int32(4), stream=self.stream)
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        self.region.zero_()
        start.record()
        run(Int64(self.region.data_ptr()), Int64(peer.data_ptr()), Int64(out.data_ptr()),
            Int32(5), Int32(9), Int64(d.ticks_for_us(5000)), Int32(4), stream=self.stream)
        end.record()
        torch.cuda.synchronize()
        self.assertLess(start.elapsed_time(end), 100.0, "a 5 ms deadline must not hang")
        for t in (self.region, peer):
            info = abi.decode_error(_u64(t, abi.OFF_ERROR))
            self.assertEqual((info.cause, info.rank, info.site), ("timeout", 4, 7))

    def test_existing_error_stops_waiters_immediately(self):
        self.region[abi.OFF_ERROR // 8] = abi.error_word(abi.ERR_USER, 1, 99)
        out = torch.zeros(1, dtype=torch.int64, device=self.dev)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        run = sk.build_orphan_wait()
        run(Int64(self.region.data_ptr()), Int64(0), Int64(out.data_ptr()), Int32(3), Int32(1),
            Int64(d.ticks_for_us(1000)), Int32(0), stream=self.stream)
        torch.cuda.synchronize()
        start.record()
        run(Int64(self.region.data_ptr()), Int64(0), Int64(out.data_ptr()), Int32(3), Int32(1),
            Int64(d.ticks_for_us(10_000_000)), Int32(0), stream=self.stream)
        end.record()
        torch.cuda.synchronize()
        self.assertLess(start.elapsed_time(end), 50.0, "a raised error word must end a 10 s wait at once")
        info = abi.decode_error(_u64(self.region, abi.OFF_ERROR))
        self.assertEqual((info.cause, info.site), ("user", 99), "first error is preserved")


def _rank_main(rank, world, init_file, result_file, drop_rank):
    import torch.distributed as dist
    from mk_runtime import host

    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    dev = torch.device("cuda", rank)
    group = host.PeerGroup(rank=rank, world_size=world, device=dev, n_mailboxes=16,
                           buffers={"data": 64})
    run = sk.build_rank_barrier(world)
    out = torch.zeros(2, dtype=torch.int64, device=dev)
    lines = []
    for seq in (1, 2, 3):
        dist.barrier()
        if rank == drop_rank and seq == 3:
            lines.append(f"{rank} {seq} skipped")
            continue
        run(Int32(rank), Int64(group.region), Int64(group.region_ptrs_dev.data_ptr()),
            Int64(group.buffers["data"].data_ptr()), Int64(group.buffer_ptrs_dev["data"].data_ptr()),
            Int64(out.data_ptr()), Int32(seq), Int64(10 * seq + rank),
            Int64(d.ticks_for_us(200_000 if seq < 3 else 20_000)), stream=torch.cuda.current_stream())
        torch.cuda.synchronize()
        total, ok = (int(x) for x in out.cpu())
        err = group.error()
        lines.append(f"{rank} {seq} {total} {ok} {err.cause if err else 'none'} {group.launches()}")
    dist.barrier()
    with open(result_file, "a") as f:
        f.write("\n".join(lines) + "\n")
    group.close()
    dist.destroy_process_group()


AR_N = 5003  # deliberately not a multiple of the thread count


def _ar_input(rank, step):
    g = torch.Generator().manual_seed(1000 * step + rank)
    return (torch.randn(AR_N, generator=g) * (rank + 1)).to(torch.bfloat16)


def _ar_expected(world, step, rounding="rne"):
    acc = _ar_input(0, step).float()
    for r in range(1, world):
        acc = acc + _ar_input(r, step).float()
    if rounding == "trunc":
        acc = (acc.view(torch.int32) & -65536).view(torch.float32)
    return acc.to(torch.bfloat16)


def _allreduce_main(rank, world, init_file, result_file, use_graph, rounding="rne"):
    import torch.distributed as dist
    from mk_runtime import host

    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    dev = torch.device("cuda", rank)
    esize = 2
    # Rank-dependent filler so the peer buffer sits at a different offset inside its
    # caching-allocator segment on every rank.
    filler = torch.empty(4096 * (rank + 1), dtype=torch.uint8, device=dev)  # noqa: F841
    group = host.PeerGroup(rank=rank, world_size=world, device=dev, buffers={"partial": 2 * AR_N * esize})
    if group.buffers["partial"].data_ptr() == host._storage_base(group.buffers["partial"]):
        raise AssertionError("peer buffer starts its segment; the offset path is not exercised")
    run = sk.build_allreduce(n_ranks=world, n_elems=AR_N, dtype="bf16", rounding=rounding)
    inp = torch.zeros(AR_N, dtype=torch.bfloat16, device=dev)
    out = torch.zeros(AR_N, dtype=torch.bfloat16, device=dev)
    stream = torch.cuda.Stream(device=dev)

    def launch():
        run(Int32(rank), Int64(group.region), Int64(group.region_ptrs_dev.data_ptr()),
            Int64(group.buffer_ptrs_dev["partial"].data_ptr()), Int64(group.buffers["partial"].data_ptr()),
            Int64(inp.data_ptr()), Int64(out.data_ptr()), Int64(d.ticks_for_us(2_000_000)),
            stream=stream)

    lines = []
    steps = [1, 2, 3, 4]
    graph = None
    for i, step in enumerate(steps):
        inp.copy_(_ar_input(rank, step).to(dev))
        torch.cuda.synchronize()
        dist.barrier()
        if use_graph and i == 0:
            with torch.cuda.stream(stream):
                launch()  # compile + first epoch outside capture
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                launch()
        elif graph is not None:
            with torch.cuda.stream(stream):
                graph.replay()
        else:
            with torch.cuda.stream(stream):
                launch()
        torch.cuda.synchronize()
        exact = bool(torch.equal(out.cpu(), _ar_expected(world, step, rounding)))
        err = group.error()
        lines.append(f"{rank} {step} {int(exact)} {err.cause if err else 'none'} {group.launches()}")
    dist.barrier()
    with open(result_file, "a") as f:
        f.write("\n".join(lines) + "\n")
    group.close()
    dist.destroy_process_group()


# W8: the f32 summation orders of allreduce_sum, judged bit for bit against a CPU emulation (the same rules as
# kernel_workflow/layer/scripts/ref_stage_lib.allreduce_seq) on partials crafted so that the orders differ
# (2^24 + 1 rounds back to 2^24 in f32) mixed with random ones. With 2 ranks every order gives the same bits (two
# operands commute); the orders are told apart from WORLD >= 3 (MK_TEST_WORLD=4).
AR_ON = 4992            # whole 16-byte packs (owner_first); 624 packs


def _ar_order_input(rank, step):
    g = torch.Generator().manual_seed(7000 * step + rank)
    x = torch.randn(AR_ON, generator=g)
    pat = torch.tensor([2.0 ** 24, 1.0, -(2.0 ** 24), 1.0])
    e = torch.arange(AR_ON)
    crafted = (e % 3) == 0
    x = torch.where(crafted, pat[(rank + e) % 4], x)
    return x.to(torch.bfloat16)


def _ar_order_expected(world, step, rank, order, rounding="rne"):
    flat = torch.stack([_ar_order_input(r, step).float() for r in range(world)])
    n = flat.shape[1]
    cols = torch.arange(n)
    if order == "rank_asc":
        start = torch.zeros(n, dtype=torch.long)
    elif order == "self_first":
        start = torch.full((n,), rank, dtype=torch.long)
    else:
        part = (n // 8) // world
        start = (torch.full((n,), world - 1, dtype=torch.long) if part == 0
                 else torch.clamp((cols // 8) // part, max=world - 1))
    acc = flat[start, cols].clone()
    for i in range(1, world):
        acc = acc + flat[(start + i) % world, cols]
    if rounding == "trunc":
        acc = (acc.view(torch.int32) & -65536).view(torch.float32)
    return acc.to(torch.bfloat16)


def _allreduce_order_main(rank, world, init_file, result_file, order, rounding="rne"):
    import torch.distributed as dist
    from mk_runtime import host

    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    dev = torch.device("cuda", rank)
    group = host.PeerGroup(rank=rank, world_size=world, device=dev, buffers={"partial": 2 * AR_ON * 2})
    run = sk.build_allreduce(n_ranks=world, n_elems=AR_ON, dtype="bf16", rounding=rounding, order=order)
    inp = torch.zeros(AR_ON, dtype=torch.bfloat16, device=dev)
    out = torch.zeros(AR_ON, dtype=torch.bfloat16, device=dev)
    lines = []
    for step in (1, 2):
        inp.copy_(_ar_order_input(rank, step).to(dev))
        torch.cuda.synchronize()
        dist.barrier()
        run(Int32(rank), Int64(group.region), Int64(group.region_ptrs_dev.data_ptr()),
            Int64(group.buffer_ptrs_dev["partial"].data_ptr()), Int64(group.buffers["partial"].data_ptr()),
            Int64(inp.data_ptr()), Int64(out.data_ptr()), Int64(d.ticks_for_us(2_000_000)),
            stream=torch.cuda.current_stream())
        torch.cuda.synchronize()
        exact = bool(torch.equal(out.cpu(), _ar_order_expected(world, step, rank, order, rounding)))
        err = group.error()
        lines.append(f"{rank} {step} {int(exact)} {err.cause if err else 'none'}")
    dist.barrier()
    with open(result_file, "a") as f:
        f.write("\n".join(lines) + "\n")
    group.close()
    dist.destroy_process_group()


@unittest.skipUnless(HAVE_GPU and torch.cuda.device_count() >= WORLD, f"needs {WORLD} visible GPUs")
class MultiGpuTest(unittest.TestCase):
    def _run(self, fn, *extra):
        import torch.multiprocessing as mp
        # The ranks see exactly the leased physical GPUs (rank r -> device r of them). The lease is held
        # while they run; the parent's env is restored afterwards.
        lease = _gpu_test_lease()
        with lease.GpuTestLease(WORLD) as gpus, tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ):
            lease.visible_env(os.environ, gpus)
            init, res = os.path.join(tmp, "init"), os.path.join(tmp, "res")
            mp.spawn(fn, args=(WORLD, init, res) + extra, nprocs=WORLD, join=True)
            rows = [line.split() for line in Path(res).read_text().split("\n") if line]
        return {(int(r[0]), int(r[1])): r[2:] for r in rows}

    def test_allreduce_is_bit_exact_and_epoch_advances(self):
        rows = self._run(_allreduce_main, False)
        for step in (1, 2, 3, 4):
            for r in range(WORLD):
                self.assertEqual(rows[(r, step)], ["1", "none", str(step)], (r, step))

    def test_allreduce_under_graph_replay(self):
        # Launch 1 is eager (compile), launch 2 is the capture itself, 3-4 are replays.
        rows = self._run(_allreduce_main, True)
        for r in range(WORLD):
            self.assertEqual(rows[(r, 1)], ["1", "none", "1"], r)
            self.assertEqual(rows[(r, 3)], ["1", "none", "3"], r)
            self.assertEqual(rows[(r, 4)], ["1", "none", "4"], r)

    def test_allreduce_truncating_store(self):
        # aiter's custom all-reduce stores the fp32 sum truncated to bf16 on gfx942.
        self.assertFalse(torch.equal(_ar_expected(WORLD, 1, "trunc"), _ar_expected(WORLD, 1)))
        rows = self._run(_allreduce_main, False, "trunc")
        for step in (1, 2, 3, 4):
            for r in range(WORLD):
                self.assertEqual(rows[(r, step)], ["1", "none", str(step)], (r, step))

    def test_allreduce_orders_match_the_cpu_emulation(self):
        if WORLD >= 3:      # the crafted partials tell the orders apart (else the test would prove nothing)
            a, b, c = (_ar_order_expected(WORLD, 1, 1, o) for o in ("rank_asc", "self_first", "owner_first"))
            self.assertFalse(torch.equal(a, b))
            self.assertFalse(torch.equal(a, c))
        for order in ("rank_asc", "self_first", "owner_first"):
            for rounding in ("rne", "trunc"):
                rows = self._run(_allreduce_order_main, order, rounding)
                for step in (1, 2):
                    for r in range(WORLD):
                        self.assertEqual(rows[(r, step)], ["1", "none"], (order, rounding, r, step))

    def test_rank_barrier_publishes_peer_data(self):
        rows = self._run(_rank_main, -1)
        for seq in (1, 2, 3):
            want = sum(10 * seq + r for r in range(WORLD))
            for r in range(WORLD):
                self.assertEqual(rows[(r, seq)], [str(want), "1", "none", str(seq)], (r, seq))

    def test_missing_rank_times_out_everywhere(self):
        rows = self._run(_rank_main, WORLD - 1)
        for r in range(WORLD - 1):
            total, ok, cause, _ = rows[(r, 3)]
            self.assertEqual((ok, cause), ("0", "timeout"), (r, rows[(r, 3)]))
        self.assertEqual(rows[(WORLD - 1, 3)], ["skipped"])


if __name__ == "__main__":
    unittest.main()
