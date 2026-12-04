"""Stage scratch on real hardware: a toy split stage, standalone.

  task (g, s), s = 0, 1:  p_s[j] = x[g, s, 0, j] + x[g, s, 1, j] + ... (fp32, in k order)
  segment 0 stores p_0 into the scratch and posts its flag; segment 1 (the owner: the higher task
  index) waits for the flag, reads p_0 back and writes y[g, j] = p_0[j] + p_1[j].

Checked bit for bit against the same sums in torch, standalone at 1, 2 and 2 G blocks (1 block: the
owner runs after its segment 0 on the same block); then a CUDA graph of each
replayed 3 times with new inputs every time (a stale flag or stale scratch from the previous replay
would be accepted / read and fail the comparison). A negative: the owner without its wait reads the
previous launch's partial and fails.

Single GPU, device 0 of the visible set:

    bash kernel_workflow/scripts/gpu_lock.sh 0 python3 -m unittest test_scratch_gpu
"""

import importlib
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

RT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RT))

try:
    import torch
    import flydsl  # noqa: F401
    HAVE_GPU = torch.cuda.is_available()
except Exception:  # pragma: no cover - CPU-only boxes
    HAVE_GPU = False

G, K, J, THREADS = 3, 5, 256, 256
TASKS = 2 * G
PART_ELEMS = G * 2 * J                    # f32 partials [g, s, j]
FLAG_OFF = PART_ELEMS * 4                  # then one u64 flag per (g, s)
SCRATCH_ELEMS = PART_ELEMS + 2 * TASKS     # u32 elements

TOY_SRC = '''
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, scf
from mk_runtime import device as d, scratch as S

G, K, J, TASKS, FLAG_OFF = {G}, {K}, {J}, {TASKS}, {FLAG_OFF}
WAIT = {WAIT}


def _f32(bits):
    return arith.BitcastOp(ir.F32Type.get(), bits).result


def _bits(v):
    return arith.BitcastOp(ir.IntegerType.get_signless(32), v).result


def stage_t(ctx, io, *, tid, bid, n_blocks, x, y, part):
    i32 = lambda v: d.c_i32(v)
    nb = d.as_i32(n_blocks)
    rem = arith.MaxSIOp(arith.SubIOp(i32(TASKS), d.as_i32(bid)).result, i32(0)).result
    cnt = arith.DivUIOp(arith.SubIOp(arith.AddIOp(rem, nb).result, i32(1)).result, nb).result
    idx = ir.IndexType.get()
    loop = scf.ForOp(arith.ConstantOp(idx, ir.IntegerAttr.get(idx, 0)).result,
                     arith.IndexCastOp(idx, cnt).result,
                     arith.ConstantOp(idx, ir.IntegerAttr.get(idx, 1)).result)
    with ir.InsertionPoint(loop.body):
        t = arith.IndexCastOp(ir.IntegerType.get_signless(32), loop.induction_variable).result
        task = arith.AddIOp(d.as_i32(bid), arith.MulIOp(t, nb).result).result
        g = arith.DivUIOp(task, i32(2)).result
        s = arith.RemUIOp(task, i32(2)).result
        j = d.as_i32(tid)
        acc = None
        for k in range(K):
            e = arith.AddIOp(arith.MulIOp(arith.AddIOp(arith.MulIOp(arith.AddIOp(arith.MulIOp(g, i32(2)).result, s).result,
                                                                         i32(K)).result, i32(k)).result, i32(J)).result, j).result
            v = d.load_elem(d.addr(x, arith.MulIOp(d.as_i64(e), d.c_i64(4)).result), "f32")
            acc = v if acc is None else arith.AddFOp(acc, v).result
        pe = arith.AddIOp(arith.MulIOp(arith.AddIOp(arith.MulIOp(g, i32(2)).result, s).result, i32(J)).result, j).result
        poff = arith.MulIOp(d.as_i64(pe), d.c_i64(4)).result
        foff = arith.AddIOp(d.c_i64(FLAG_OFF), arith.MulIOp(d.as_i64(task), d.c_i64(8)).result).result
        seg0 = d._cmp(arith.CmpIPredicate.eq, s, i32(0))
        with d.when(seg0):
            S.store(part, poff, _bits(acc))
        S.post(ctx, part, foff, tid=tid, enabled=seg0)
        with d.when(d.not_(seg0)):
            # the owner: segment 0 of the same g is task - 1 (a lower index)
            other = arith.SubIOp(poff, d.c_i64(J * 4)).result
            if WAIT:
                S.wait(ctx, part, arith.SubIOp(foff, d.c_i64(8)).result)
            p0 = _f32(S.load(part, other, 4))
            out = arith.AddIOp(arith.MulIOp(g, i32(J)).result, j).result
            d.store_elem(d.addr(y, arith.MulIOp(d.as_i64(out), d.c_i64(4)).result), arith.AddFOp(p0, acc).result, "f32")
        scf.YieldOp([])
'''


def _write_stage(dirpath, wait=True):
    os.makedirs(dirpath, exist_ok=True)
    with open(os.path.join(dirpath, "stage_t.py"), "w") as fh:
        fh.write(TOY_SRC.format(G=G, K=K, J=J, TASKS=TASKS, FLAG_OFF=FLAG_OFF, WAIT=wait))


def _expected(x):
    p = x[:, :, 0].clone()
    for k in range(1, K):
        p = p + x[:, :, k]
    return p[:, 0] + p[:, 1]


@unittest.skipUnless(HAVE_GPU, "needs a GPU and FlyDSL")
class ScratchGpuTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="scratch_gpu_")
        cls.dev = torch.device("cuda", 0)
        torch.cuda.set_device(cls.dev)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _standalone(self, nb, wait=True):
        import flydsl.compiler as flyc
        import flydsl.expr as fx
        from flydsl.expr.typing import Int64, Stream
        from mk_runtime import scratch as S, stage_io as sio
        d = os.path.join(self.tmp, f"sa_{nb}_{int(wait)}")
        _write_stage(d, wait)
        sys.path.insert(0, d)
        sys.modules.pop("stage_t", None)
        mod = importlib.import_module("stage_t")
        sys.path.remove(d)

        @flyc.kernel(known_block_size=[THREADS, 1, 1])
        def toy_k(x: Int64, y: Int64, part: Int64, ctl: Int64):
            tid = fx.thread_idx.x
            ctx = S.StandaloneCtx(ctl, n_blocks=nb, tid=tid)
            mod.stage_t(ctx, sio.StandaloneIO(), tid=tid, bid=fx.block_idx.x, n_blocks=nb, x=x, y=y, part=part)
            ctx.end()

        @flyc.jit
        def run(x: Int64, y: Int64, part: Int64, ctl: Int64, stream: Stream = Stream(None)):
            toy_k(x, y, part, ctl).launch(grid=(nb, 1, 1), block=(THREADS, 1, 1), stream=stream)

        run.func.__name__ = f"toy_scratch_nb{nb}_w{int(wait)}"
        part = torch.zeros(SCRATCH_ELEMS, dtype=torch.int32, device=self.dev)
        ctl = torch.zeros(S.CTL_BYTES // 4, dtype=torch.int32, device=self.dev)

        def call(x, y):
            run(x.data_ptr(), y.data_ptr(), part.data_ptr(), ctl.data_ptr(),
                stream=torch.cuda.current_stream().cuda_stream)
        return call

    def _check_with_graph(self, call):
        x = torch.randn(G, 2, K, J, device=self.dev)
        y = torch.zeros(G, J, device=self.dev)
        for _ in range(2):  # eager, twice (the second launch sees the first one's flags)
            x.copy_(torch.randn(G, 2, K, J, device=self.dev))
            call(x, y)
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(y, _expected(x)))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call(x, y)
        for _ in range(3):
            x.copy_(torch.randn(G, 2, K, J, device=self.dev) * 3)
            graph.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(y, _expected(x)), "graph replay")

    def test_standalone_at_one_two_and_all_blocks(self):
        for nb in (1, 2, TASKS):
            with self.subTest(n_blocks=nb):
                self._check_with_graph(self._standalone(nb))

    def test_without_the_wait_the_owner_reads_a_stale_partial(self):
        call = self._standalone(TASKS, wait=False)
        x = torch.randn(G, 2, K, J, device=self.dev)
        y = torch.zeros(G, J, device=self.dev)
        bad = 0
        for _ in range(20):
            x.copy_(torch.randn(G, 2, K, J, device=self.dev))
            call(x, y)
            torch.cuda.synchronize()
            bad += int(not torch.equal(y, _expected(x)))
        # the owner and its segment 0 run concurrently on different blocks: without the flag the owner
        # reads whatever is in the scratch (often the previous launch's partial)
        self.assertGreater(bad, 0)


if __name__ == "__main__":
    unittest.main()
