"""CPU tests (T6c2 A3): native-behaviour models and the derived term for re-roundings inside a stage.

* ``split_decode_attention``: the split-K sparse decode as the ROCm Triton kernel runs it (per-split running
  max from -inf, tiles inside each segment's slice, P rounded to bf16 in the numerator only, sink at the
  combine). Checked against a literal fp32 transcription of the kernel loop (partial + reduce) and against the
  exact softmax.
* ``requant_flip_bound``: an fp8 activation quant (or bf16 P) inside a stage fed a value off by delta: RMS
  error sqrt(min(1, delta/u)) * 2u of the next sum, checked by Monte Carlo (an upper estimate, never far off).

``MK_C2_SCRIPTS`` selects the scripts dir (default: this tree); the pre-edit copy errors (no such helpers).
"""

import importlib.util
import math
import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.abspath(os.environ.get("MK_C2_SCRIPTS") or os.path.join(os.path.dirname(_HERE), "scripts"))

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


def _lib():
    mod_name = "_c2num_ref_stage_lib"
    if mod_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(mod_name, os.path.join(_SCRIPTS, "ref_stage_lib.py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = m
        try:
            spec.loader.exec_module(m)
        except BaseException:
            sys.modules.pop(mod_name, None)
            raise
    return sys.modules[mod_name]


def _kernel_fp32(q, segs, scale, sink, splits, block_k=32):
    """Literal fp32 transcription of vLLM's _sparse_attn_decode_partial_kernel + _sparse_attn_decode_reduce_kernel
    (rocm_aiter_mla_sparse.py) for one query: q [H, D] bf16, segs [(k [L, D] bf16)] (V = K)."""
    neg_large = -3.4028234663852886e38
    H = q.shape[0]
    qf = q.float()
    parts = []
    for s in range(splits):
        m_i = torch.full((H,), neg_large, dtype=torch.float32)
        l_i = torch.zeros(H, dtype=torch.float32)
        acc = torch.zeros(H, q.shape[1], dtype=torch.float32)
        for k in segs:
            n = k.shape[0]
            chunk = (n + splits - 1) // splits
            lo, hi = s * chunk, min(s * chunk + chunk, n)
            for a in range(lo, hi, block_k):
                kb = k[a:min(a + block_k, hi)]
                sc = (qf @ kb.float().t()) * scale
                m_new = torch.maximum(m_i, sc.max(1).values)
                alpha = torch.exp(m_i - m_new)
                p = torch.exp(sc - m_new[:, None])
                l_i = l_i * alpha + p.sum(1)
                acc = acc * alpha[:, None] + p.to(torch.bfloat16).float() @ kb.float()
                m_i = m_new
        parts.append((m_i, l_i, acc))
    m_all = torch.stack([m for m, _, _ in parts])
    m_final = torch.maximum(m_all.max(0).values, sink.float())
    w = torch.exp(m_all - m_final)
    l_final = (w * torch.stack([l for _, l, _ in parts])).sum(0) + torch.exp(sink.float() - m_final)
    acc = sum(w[i][:, None] * parts[i][2] for i in range(splits))
    return acc / l_final[:, None]


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class SplitDecodeTest(unittest.TestCase):
    def setUp(self):
        self.L = _lib()
        g = torch.Generator().manual_seed(3)
        self.H, self.D = 8, 64
        self.q = (torch.randn(self.H, self.D, generator=g) * 2).to(torch.bfloat16)
        self.swa = torch.randn(40, self.D, generator=g).to(torch.bfloat16)
        self.sel = (torch.randn(70, self.D, generator=g) * 0.5).to(torch.bfloat16)
        self.sink = torch.randn(self.H, generator=g)
        self.scale = self.D ** -0.5

    def _segs(self):
        return [(self.swa.unsqueeze(1), self.swa.unsqueeze(1)), (self.sel.unsqueeze(1), self.sel.unsqueeze(1))]

    def test_exact_softmax_whatever_the_split(self):
        L = self.L
        kall = torch.cat([self.swa, self.sel]).unsqueeze(1)
        want = L.decode_attention(self.q.unsqueeze(0), [kall], [kall], scale=self.scale, sinks=self.sink)[0]
        for sp in (1, 3, 16):
            got = L.split_decode_attention(self.q, self._segs(), scale=self.scale, sinks=self.sink, splits=sp)
            self.assertLess(float((got - want).abs().max()), 1e-12, sp)

    def test_matches_the_kernel_loop(self):
        L = self.L
        for sp in (1, 4, 16):
            kern = _kernel_fp32(self.q, [self.swa, self.sel], self.scale, self.sink, sp).double()
            got = L.split_decode_attention(self.q, self._segs(), scale=self.scale, sinks=self.sink,
                                           p_fmt="bf16", tile=32, splits=sp)
            exact = L.split_decode_attention(self.q, self._segs(), scale=self.scale, sinks=self.sink, splits=sp)
            e_model, e_exact = L.max_rel_err(kern, got), L.max_rel_err(kern, exact)
            self.assertLess(e_model, 2e-5, sp)                  # fp32 vs float64 arithmetic only
            self.assertGreater(e_exact, 20 * e_model, sp)       # the bf16 P is what the exact softmax misses
        # the split count is part of the model: another count is as wrong as no model
        k16 = _kernel_fp32(self.q, [self.swa, self.sel], self.scale, self.sink, 16).double()
        g4 = L.split_decode_attention(self.q, self._segs(), scale=self.scale, sinks=self.sink, p_fmt="bf16",
                                      splits=4)
        g16 = L.split_decode_attention(self.q, self._segs(), scale=self.scale, sinks=self.sink, p_fmt="bf16",
                                       splits=16)
        self.assertGreater(L.max_rel_err(k16, g4), 20 * L.max_rel_err(k16, g16))

    def test_nan_keys_read_as_zero(self):
        L = self.L
        k = self.sel.double().clone()
        k[3, 5] = float("nan")
        segs = [(k.unsqueeze(1), k.unsqueeze(1))]
        out = L.split_decode_attention(self.q, segs, scale=self.scale, nan_keys_zero=True, splits=2)
        self.assertTrue(torch.isfinite(out).all())
        k0 = torch.nan_to_num(k, nan=0.0)
        want = L.split_decode_attention(self.q, [(k0.unsqueeze(1), k0.unsqueeze(1))], scale=self.scale, splits=2)
        self.assertTrue(torch.equal(out, want))
        self.assertTrue(torch.isnan(L.split_decode_attention(self.q, segs, scale=self.scale)).any())


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class RequantFlipBoundTest(unittest.TestCase):
    def setUp(self):
        self.L = _lib()

    def test_formula_and_replacement(self):
        L = self.L
        up = L.dot(4096, "fp32")
        b = L.requant_flip_bound(up, "fp8_e4m3fnuz")
        u = 2.0 ** -4
        self.assertAlmostEqual(b.value, math.sqrt(up.value / u) * 2 * u, places=15)
        self.assertEqual(b.why[:len(up.why)], up.why)             # the derivation carries the upstream terms
        self.assertIn("replaces delta", b.why[-1])
        self.assertAlmostEqual(L.requant_flip_bound(1.0, "bf16").value, 2 * 2.0 ** -8)   # p capped at 1
        self.assertEqual(L.requant_flip_bound(0.0).value, 0.0)   # identical input (the stage's own input): no term

    def test_max_over(self):
        L = self.L
        b = L.max_over(L.Bound(0.01, ["x"]), 4096)
        self.assertAlmostEqual(b.value, 0.01 * math.sqrt(2 * math.log(4096)))
        self.assertIn("sqrt(2 ln n)", b.why[-1])

    def test_monte_carlo_fp8_act_quant(self):
        """x perturbed by a relative delta, both sides through the same dynamic group-128 fp8 quant (the
        backend's fp32 steps), then the same GEMM: the measured RMS relative error stays below the bound and
        within a factor 4 of it."""
        L = self.L
        g = torch.Generator().manual_seed(11)
        K, N, T = 1024, 256, 64
        x = torch.randn(T, K, generator=g, dtype=torch.float64)
        w = torch.randn(N, K, generator=g, dtype=torch.float64)
        for delta in (1e-5, 1e-4, 1e-3):
            xp = x * (1 + delta * torch.randn(T, K, generator=g, dtype=torch.float64))
            qa = L.act_quant_fp8(x.float(), 128, "fp8_e4m3fnuz", scale_op="mul_recip", q_op="mul_recip")
            qb = L.act_quant_fp8(xp.float(), 128, "fp8_e4m3fnuz", scale_op="mul_recip", q_op="mul_recip")
            ya, yb = qa @ w.t(), qb @ w.t()
            meas = float((ya - yb).pow(2).mean().sqrt() / ya.pow(2).mean().sqrt())
            bound = L.requant_flip_bound(delta * math.sqrt(2 / math.pi), "fp8_e4m3fnuz").value  # E|N(0, d)|
            self.assertLessEqual(meas, bound, delta)
            self.assertGreater(meas, bound / 4, delta)


if __name__ == "__main__":
    unittest.main()
