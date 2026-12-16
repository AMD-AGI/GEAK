"""stage_io on real hardware: one toy layer of two stages, built standalone and in a skeleton.

  stage A:  y = x + 1     (tile t on block t % n_blocks)
  stage B:  z = 2 * y     (tile t on block (t + 1) % n_blocks: every hand-off crosses CTAs)

Single GPU, device 0 of the visible set:

    bash kernel_workflow/scripts/gpu_lock.sh 4 python3 -m unittest test_stage_io_gpu
"""

import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import torch
    import flydsl  # noqa: F401
    HAVE_GPU = torch.cuda.is_available()
except Exception:  # pragma: no cover - CPU-only boxes
    HAVE_GPU = False

if HAVE_GPU:
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import arith
    from flydsl.expr.typing import Int32, Int64, Stream
    from mk_runtime import abi, device as d, stage_io as sio

THREADS = 256
TILE = THREADS
N_TILES, N_BLOCKS = 64, 16


def _f32(v):
    return arith.ConstantOp(ir.F32Type.get(), ir.FloatAttr.get(ir.F32Type.get(), float(v))).result


def _elem(base, tile, tid):
    i = arith.AddIOp(arith.MulIOp(d.as_i64(tile), d.c_i64(TILE)).result, d.as_i64(tid)).result
    return d.addr(base, arith.MulIOp(i, d.c_i64(4)).result)


def _owned_tiles(bid, shift, body):
    b = arith.RemUIOp(arith.AddIOp(d.as_i32(bid), d.c_i32(N_BLOCKS - shift % N_BLOCKS)).result,
                      d.c_i32(N_BLOCKS)).result
    for k in range((N_TILES + N_BLOCKS - 1) // N_BLOCKS):
        t = arith.AddIOp(d.c_i32(k * N_BLOCKS), b).result
        with d.when(d._cmp(arith.CmpIPredicate.ult, t, d.c_i32(N_TILES))):
            body(t)


def _store_f32(io, address, v):
    if io.direct:
        d.store_coherent(address, arith.BitcastOp(ir.IntegerType.get_signless(32), v).result)
    else:
        d.store_elem(address, v, "f32")


def _load_f32(io, address):
    if io.direct:
        return arith.BitcastOp(ir.F32Type.get(), d.load_coherent(address, 4)).result
    return d.load_elem(address, "f32")


def stage_a(io, *, x, y, bid, tid, drop):
    def tile(t):
        a = _elem(x, t, tid)
        _store_f32(io, _elem(y, t, tid), arith.AddFOp(d.load_elem(a, "f32"), _f32(1.0)).result)
        io.publish("A.y", t, enabled=d._cmp(arith.CmpIPredicate.ne, t, d.as_i32(drop)))
    _owned_tiles(bid, 0, tile)


def stage_b(io, *, y, z, bid, tid, wait_all=False):
    if wait_all:
        io.wait_all("A.y", THREADS)

    def tile(t):
        ok = d._true() if wait_all else io.wait("A.y", t)
        with d.when(ok):
            v = _load_f32(io, _elem(y, t, tid))
            d.store_elem(_elem(z, t, tid), arith.MulFOp(v, _f32(2.0)).result, "f32")
    _owned_tiles(bid, 1, tile)


def _vec_f32(bits, scale, add):
    f4 = ir.VectorType.get([4], ir.F32Type.get())
    i4 = ir.VectorType.get([4], ir.IntegerType.get_signless(32))

    def splat(c):
        return arith.ConstantOp(f4, ir.DenseElementsAttr.get_splat(f4, ir.FloatAttr.get(ir.F32Type.get(), c))).result
    v = arith.MulFOp(arith.BitcastOp(f4, bits).result, splat(scale)).result
    return arith.BitcastOp(i4, arith.AddFOp(v, splat(add)).result).result


def _vec_tiles(bid, tid, shift, data, after=None):
    """16 bytes per thread: ``data(t, byte offset)`` on the TILE // 4 threads that cover tile t, then
    ``after(t)`` on every thread."""
    def tile(t):
        with d.when(d._cmp(arith.CmpIPredicate.ult, d.as_i32(tid), d.c_i32(TILE // 4))):
            data(t, arith.AddIOp(arith.MulIOp(d.as_i64(t), d.c_i64(TILE * 4)).result,
                                 arith.MulIOp(d.as_i64(tid), d.c_i64(16)).result).result)
        if after:
            after(t)
    _owned_tiles(bid, shift, tile)


def stage_a_vec(io, *, x, y, bid, tid):
    _vec_tiles(bid, tid, 0, lambda t, off: io.store(y, off, _vec_f32(io.load(x, off, 16), 1.0, 1.0)),
               lambda t: io.publish("A.y", t))


def stage_b_vec(io, *, y, z, bid, tid):
    from flydsl._mlir.dialects import llvm

    def tile(t):
        ok = io.wait("A.y", t)
        lane = d._cmp(arith.CmpIPredicate.ult, d.as_i32(tid), d.c_i32(TILE // 4))
        with d.when(arith.AndIOp(ok, lane).result):
            off = arith.AddIOp(arith.MulIOp(d.as_i64(t), d.c_i64(TILE * 4)).result,
                               arith.MulIOp(d.as_i64(tid), d.c_i64(16)).result).result
            llvm.StoreOp(_vec_f32(io.load(y, off, 16), 2.0, 0.0), d._ptr(d.addr(z, off)), alignment=16)
    _owned_tiles(bid, 1, tile)


def build_skeleton_vec():
    @flyc.kernel(name="mk_test_io_layer_vec", known_block_size=[THREADS, 1, 1])
    def k(region: Int64, x: Int64, y: Int64, z: Int64, timeout_ticks: Int64):
        tid, bid = fx.thread_idx.x, fx.block_idx.x
        seq = d.launch_begin(region)
        io = sio.SkeletonIO(region=region, seq=seq, tid=tid, deadline=d.deadline_after(timeout_ticks),
                            ports={"A.y": (0, N_TILES)}, sites={"A.y": 11}, direct=True)
        stage_a_vec(io, x=x, y=y, bid=bid, tid=tid)
        stage_b_vec(io, y=y, z=z, bid=bid, tid=tid)
        d.launch_end(region, seq, N_BLOCKS, tid)

    @flyc.jit
    def run(region: Int64, x: Int64, y: Int64, z: Int64, timeout_ticks: Int64, stream: Stream = Stream(None)):
        k(region, x, y, z, timeout_ticks).launch(grid=(N_BLOCKS, 1, 1), block=(THREADS, 1, 1), stream=stream)

    return run


def build_skeleton(wait_all=False, direct=False):
    name = f"mk_test_io_layer{'_all' if wait_all else ''}{'_direct' if direct else ''}"

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def k(region: Int64, x: Int64, y: Int64, z: Int64, drop: Int32, timeout_ticks: Int64):
        tid, bid = fx.thread_idx.x, fx.block_idx.x
        seq = d.launch_begin(region)
        io = sio.SkeletonIO(region=region, seq=seq, tid=tid, deadline=d.deadline_after(timeout_ticks),
                            ports={"A.y": (0, N_TILES)}, sites={"A.y": 11}, direct=direct)
        stage_a(io, x=x, y=y, bid=bid, tid=tid, drop=drop)
        stage_b(io, y=y, z=z, bid=bid, tid=tid, wait_all=wait_all)
        d.launch_end(region, seq, N_BLOCKS, tid)

    @flyc.jit
    def run(region: Int64, x: Int64, y: Int64, z: Int64, drop: Int32, timeout_ticks: Int64,
            stream: Stream = Stream(None)):
        k(region, x, y, z, drop, timeout_ticks).launch(grid=(N_BLOCKS, 1, 1), block=(THREADS, 1, 1), stream=stream)

    return run


def build_standalone(stage):
    def body(src, dst, bid, tid):
        if stage == "A":
            stage_a(sio.StandaloneIO(), x=src, y=dst, bid=bid, tid=tid, drop=-1)
        else:
            stage_b(sio.StandaloneIO(), y=src, z=dst, bid=bid, tid=tid)

    @flyc.kernel(name=f"mk_test_io_stage_{stage}", known_block_size=[THREADS, 1, 1])
    def k(src: Int64, dst: Int64):
        body(src, dst, fx.block_idx.x, fx.thread_idx.x)

    @flyc.jit
    def run(src: Int64, dst: Int64, stream: Stream = Stream(None)):
        k(src, dst).launch(grid=(N_BLOCKS, 1, 1), block=(THREADS, 1, 1), stream=stream)

    return run


def _err(region):
    return abi.decode_error(int(region[abi.OFF_ERROR // 8].item()) & ((1 << 64) - 1))


@unittest.skipUnless(HAVE_GPU, "needs torch + FlyDSL + a GPU")
class StageIoGpuTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = torch.device("cuda", 0)
        cls.layer = staticmethod(build_skeleton())
        cls.layer_all = staticmethod(build_skeleton(wait_all=True))
        cls.layer_direct = staticmethod(build_skeleton(direct=True))
        cls.layer_all_direct = staticmethod(build_skeleton(wait_all=True, direct=True))

    def setUp(self):
        self.region = torch.zeros(abi.region_bytes(N_TILES) // 8, dtype=torch.int64, device=self.dev)
        self.x = torch.randn(N_TILES * TILE, device=self.dev)
        self.want = (self.x + 1) * 2
        self.st = torch.cuda.current_stream()

    def launch(self, y, z, drop, us, wait_all=False, direct=False):
        run = {(False, False): self.layer, (True, False): self.layer_all,
               (False, True): self.layer_direct, (True, True): self.layer_all_direct}[(wait_all, direct)]
        run(Int64(self.region.data_ptr()), Int64(self.x.data_ptr()), Int64(y.data_ptr()),
            Int64(z.data_ptr()), Int32(drop), Int64(d.ticks_for_us(us)), stream=self.st)
        torch.cuda.synchronize()

    def test_wait_all_hands_off_every_tile_and_still_times_out(self):
        y, z = torch.empty_like(self.x), torch.empty_like(self.x)
        for _ in range(3):
            z.fill_(float("nan"))
            self.launch(y, z, -1, 200_000, wait_all=True)
            self.assertTrue(torch.equal(z, self.want))
            self.assertIsNone(_err(self.region))
        self.launch(y, z, 5, 20_000, wait_all=True)
        err = _err(self.region)
        self.assertEqual((err.cause, err.site), ("timeout", 11))

    def test_skeleton_hand_off_is_exact_across_launches(self):
        y, z = torch.empty_like(self.x), torch.empty_like(self.x)
        for _ in range(3):
            y.fill_(float("nan"))
            z.fill_(float("nan"))
            self.launch(y, z, -1, 200_000)
            self.assertTrue(torch.equal(z, self.want))
            self.assertIsNone(_err(self.region))
        self.assertEqual(int(self.region[abi.OFF_LAUNCHES // 8].item()), 3)

    def test_direct_hand_off_is_exact_and_still_times_out(self):
        y, z = torch.empty_like(self.x), torch.empty_like(self.x)
        for wait_all in (False, True):
            self.region.zero_()
            for _ in range(3):
                y.fill_(float("nan"))
                z.fill_(float("nan"))
                self.launch(y, z, -1, 200_000, wait_all=wait_all, direct=True)
                self.assertTrue(torch.equal(z, self.want), f"wait_all={wait_all}")
                self.assertIsNone(_err(self.region))
            self.launch(y, z, 21, 20_000, wait_all=wait_all, direct=True)
            err = _err(self.region)
            self.assertEqual((err.cause, err.site), ("timeout", 11))

    def test_vector_hand_off_through_io_load_store_is_exact_and_sc1(self):
        import os
        import tempfile
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
        import isa_resources

        dump = tempfile.mkdtemp()
        saved = {k: os.environ.get(k) for k in ("FLYDSL_DUMP_IR", "FLYDSL_DUMP_DIR")}
        os.environ.update(FLYDSL_DUMP_IR="1", FLYDSL_DUMP_DIR=dump)
        try:
            run = build_skeleton_vec()
            y, z = torch.empty_like(self.x), torch.empty_like(self.x)
            for _ in range(3):
                y.fill_(float("nan"))
                z.fill_(float("nan"))
                run(Int64(self.region.data_ptr()), Int64(self.x.data_ptr()), Int64(y.data_ptr()),
                    Int64(z.data_ptr()), Int64(d.ticks_for_us(200_000)), stream=self.st)
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(z, self.want))
                self.assertIsNone(_err(self.region))
        finally:
            for k, v in saved.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        ops = isa_resources.read_dump(dump).get("mk_test_io_layer_vec")
        self.assertIsNotNone(ops, "the ISA dump has the layer kernel")
        # Data through io.load / io.store and the runtime's own accesses are sc1; the only plain stores are
        # z's, one per tile a block owns (the tile loop is unrolled).
        self.assertEqual(ops["loads"], ops["coherent_loads"], ops)
        self.assertEqual(ops["stores"] - ops["coherent_stores"], -(-N_TILES // N_BLOCKS), ops)

    def test_standalone_bodies_give_the_same_result(self):
        y = torch.full_like(self.x, float("nan"))
        z = torch.full_like(self.x, float("nan"))
        build_standalone("A")(Int64(self.x.data_ptr()), Int64(y.data_ptr()), stream=self.st)
        build_standalone("B")(Int64(y.data_ptr()), Int64(z.data_ptr()), stream=self.st)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(z, self.want))

    def test_dropped_publish_times_out_and_only_its_tile_is_missing(self):
        y = torch.full_like(self.x, float("nan"))
        z = torch.full_like(self.x, float("nan"))
        t0 = time.time()
        self.launch(y, z, 37, 20_000)
        self.assertLess(time.time() - t0, 2.0)
        err = _err(self.region)
        self.assertEqual((err.cause, err.site), ("timeout", 11))
        zt, wt = z.view(N_TILES, TILE), self.want.view(N_TILES, TILE)
        self.assertEqual([t for t in range(N_TILES) if torch.isnan(zt[t]).all()], [37])
        self.assertTrue(all(torch.equal(zt[t], wt[t]) for t in range(N_TILES) if t != 37))


if __name__ == "__main__":
    unittest.main()
