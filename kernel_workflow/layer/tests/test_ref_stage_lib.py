"""ref_stage_lib: bound arithmetic (stdlib) and float64 references checked against torch ops (CPU)."""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import ref_stage_lib as R  # noqa: E402

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


def _gpu_usable():
    try:
        torch.zeros(1, device="cuda:0")
        return True
    except Exception:
        return False


class BoundTest(unittest.TestCase):
    def test_bounds_add_and_carry_their_derivation(self):
        b = R.compose(R.rmsnorm_bound(4096, "bf16"), R.gemm_bound(4096, "bf16", "bf16"))
        self.assertAlmostEqual(b.value, 2 * (64 * 2 ** -24) + 2 * 2 ** -24 + 2 * 2 ** -8)
        self.assertTrue(any("K=4096" in w for w in b.why))
        t = b.as_tol(safety=2.0)
        self.assertAlmostEqual(t["tol"], 2 * b.value)
        self.assertIn("safety", t["derivation"][-1])

    def test_worst_case_is_looser(self):
        self.assertGreater(R.dot(4096, "fp32", worst_case=True).value, R.dot(4096, "fp32").value)

    def test_floor_is_recorded(self):
        t = R.rounding("fp32").as_tol(floor=1e-3)
        self.assertEqual(t["tol"], 1e-3)
        self.assertIn("floored", t["derivation"][-1])

    def test_exact_outputs(self):
        self.assertEqual(R.exact("kv write")["max_abs"], 0.0)

    def test_unknown_format(self):
        with self.assertRaises(KeyError):
            R.unit_roundoff("fp4")


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class ReferenceTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_rmsnorm_matches_torch(self):
        x, w = torch.randn(3, 64), torch.randn(64)
        ref = torch.nn.functional.rms_norm(x.double(), (64,), w.double(), eps=1e-6)
        self.assertTrue(torch.allclose(R.rmsnorm(x, w, 1e-6), ref))
        n, h = R.add_rmsnorm(x, x, w, 1e-6)
        self.assertTrue(torch.allclose(h, 2 * x.double()))

    def test_rmsnorm_rounding_points(self):
        x, r, w = torch.randn(3, 64), torch.randn(3, 64), torch.randn(64)
        exact_n, exact_h = R.add_rmsnorm(x, r, w, 1e-6)
        # the defaults (and "") are the exact model
        for kw in ({"sum_fmt": None, "norm_fmt": None}, {"sum_fmt": "", "norm_fmt": ""}):
            n, h = R.add_rmsnorm(x, r, w, 1e-6, **kw)
            self.assertTrue(torch.equal(n, exact_n) and torch.equal(h, exact_h))
        # sum_fmt: the variance and the returned residual see the bf16 sum
        n, h = R.add_rmsnorm(x, r, w, 1e-6, sum_fmt="bf16")
        hb = (x.double() + r.double()).to(torch.bfloat16).double()
        self.assertTrue(torch.equal(h, hb))
        self.assertTrue(torch.equal(n, R.rmsnorm(hb, w, 1e-6)))
        # norm_fmt: h * inv lands on the bf16 grid before the weight
        n = R.rmsnorm(x, w, 1e-6, norm_fmt="bf16")
        xd = x.double()
        normed = (xd * (xd.pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt()).float().to(torch.bfloat16)
        self.assertTrue(torch.equal(n, normed.double() * w.double()))
        self.assertFalse(torch.equal(n, R.rmsnorm(x, w, 1e-6)))

    def test_block_dequant(self):
        wq = torch.ones(4, 6)
        s = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        w = R.dequant_block(wq, s, block=(2, 4))
        self.assertEqual(w[0, 0].item(), 1.0)
        self.assertEqual(w[0, 5].item(), 2.0)
        self.assertEqual(w[3, 0].item(), 3.0)
        self.assertEqual(w[3, 5].item(), 4.0)

    def test_rope_is_a_rotation_and_neox_matches_cache(self):
        q, k = torch.randn(5, 4, 16), torch.randn(5, 2, 16)
        pos = torch.arange(5) * 7
        rq, rk = R.rope(q, k, pos, rotary_dim=16)
        self.assertTrue(torch.allclose(rq.norm(dim=-1), q.double().norm(dim=-1)))
        inv = 1.0 / (10000.0 ** (torch.arange(0, 16, 2, dtype=torch.float64) / 16))
        ang = torch.arange(64, dtype=torch.float64)[:, None] * inv
        cache = torch.cat([ang.cos(), ang.sin()], -1)
        cq, ck = R.rope(q, k, pos, rotary_dim=16, cos_sin_cache=cache)
        self.assertTrue(torch.allclose(cq, rq) and torch.allclose(ck, rk))
        self.assertTrue(torch.allclose(R.rope(q, k, torch.zeros(5, dtype=torch.long), rotary_dim=16)[0], q.double()))

    def test_partial_rotary_keeps_the_tail(self):
        q, k = torch.randn(2, 1, 16), torch.randn(2, 1, 16)
        rq, _ = R.rope(q, k, torch.tensor([3, 4]), rotary_dim=8, is_neox=False)
        self.assertTrue(torch.equal(rq[..., 8:], q.double()[..., 8:]))

    def test_decode_attention_matches_sdpa_with_gqa_and_window(self):
        B, Hq, Hk, D = 2, 8, 2, 16
        q = torch.randn(B, Hq, D)
        ks = [torch.randn(L, Hk, D) for L in (5, 9)]
        vs = [torch.randn(L, Hk, D) for L in (5, 9)]
        out = R.decode_attention(q, ks, vs, scale=D ** -0.5, window=6)
        for b in range(B):
            k, v = ks[b][-6:].double(), vs[b][-6:].double()
            kk = k.repeat_interleave(Hq // Hk, 1).transpose(0, 1)   # [Hq, L, D]
            vv = v.repeat_interleave(Hq // Hk, 1).transpose(0, 1)
            ref = torch.nn.functional.scaled_dot_product_attention(q[b].double()[:, None], kk, vv)[:, 0]
            self.assertTrue(torch.allclose(out[b], ref))

    def test_sinks_only_shrink_the_weights(self):
        q = torch.randn(1, 2, 8)
        k, v = [torch.randn(4, 2, 8)], [torch.ones(4, 2, 8)]
        plain = R.decode_attention(q, k, v, scale=1.0)
        sunk = R.decode_attention(q, k, v, scale=1.0, sinks=torch.zeros(2))
        self.assertTrue(torch.allclose(plain, torch.ones_like(plain)))
        self.assertTrue(bool((sunk < plain).all()))

    def test_fp8_attention_backend_quantizes_the_probabilities(self):
        """``p_fmt`` must round only the numerator, so a uniform V no longer comes back exactly."""
        q = torch.randn(1, 4, 8)
        k, v = [torch.randn(40, 1, 8)], [torch.ones(40, 1, 8)]
        exact = R.decode_attention(q, k, v, scale=0.5)
        self.assertTrue(torch.allclose(exact, torch.ones_like(exact)))
        quant = R.decode_attention(q, k, v, scale=0.5, p_fmt="fp8_e4m3fnuz", p_tile=32)
        off = (quant - 1.0).abs().max()
        self.assertGreater(float(off), 1e-3)          # an fp8 ulp of the weights, not of V
        self.assertLess(float(off), 0.1)
        # the tile decides where each probability lands on the fp8 grid
        self.assertFalse(torch.equal(
            quant, R.decode_attention(q, k, v, scale=0.5, p_fmt="fp8_e4m3fnuz", p_tile=16)))
        # one tile, no rounding => the exact model, and q_fmt alone only perturbs the logits
        self.assertTrue(torch.allclose(
            R.decode_attention(q, k, v, scale=0.5, p_fmt=None, p_tile=4), exact))
        self.assertTrue(torch.allclose(
            R.decode_attention(q, k, v, scale=0.5, q_fmt="fp8_e4m3fnuz"), exact))

    def test_flash_decoding_split_moves_the_probabilities_onto_another_fp8_grid(self):
        """``p_segments`` gives each segment its own running max, so P rounds differently."""
        q = torch.randn(1, 4, 8)
        k, v = [torch.randn(96, 1, 8)], [torch.randn(96, 1, 8)]
        kw = {"scale": 0.5, "p_fmt": "fp8_e4m3fnuz", "p_tile": 32}
        flat = R.decode_attention(q, k, v, **kw)
        split = R.decode_attention(q, k, v, p_segments=16, **kw)      # 3 tiles -> 3 segments
        self.assertFalse(torch.equal(flat, split))
        self.assertLess(float((flat - split).abs().max() / split.abs().max()), 0.1)
        # one segment is the unsplit model; so is a split too coarse to cut the window
        self.assertTrue(torch.equal(flat, R.decode_attention(q, k, v, p_segments=1, **kw)))
        short = [k[0][:20]], [v[0][:20]]                 # one tile: nothing left to split
        self.assertTrue(torch.equal(R.decode_attention(q, *short, **kw),
                                    R.decode_attention(q, *short, p_segments=16, **kw)))
        # without p_fmt the split is exact arithmetic and cannot change the answer
        self.assertTrue(torch.allclose(R.decode_attention(q, k, v, scale=0.5),
                                       R.decode_attention(q, k, v, scale=0.5, p_tile=32,
                                                          p_segments=16)))

    def test_sliding_window_tiles_by_absolute_position(self):
        """A capture holding only the window's keys (``first_pos``) is the full sequence, masked:
        the window moves no tile boundary, so P lands on the same fp8 grid either way."""
        q = torch.randn(1, 4, 8)
        k, v = torch.randn(100, 1, 8), torch.randn(100, 1, 8)
        kw = {"scale": 0.5, "p_fmt": "fp8_e4m3fnuz", "p_tile": 32, "p_segments": 2, "window": 50}
        full = R.decode_attention(q, [k], [v], **kw)
        held = R.decode_attention(q, [k[40:]], [v[40:]], first_pos=40, **kw)
        self.assertTrue(torch.equal(full, held))
        # the window's own index 0 is not position 0: tiling it from there is another grid
        moved = R.decode_attention(q, [k[50:]], [v[50:]], **kw)
        self.assertFalse(torch.equal(full, moved))
        # pruning the tiles before the window is pure performance
        self.assertTrue(torch.equal(full, R.decode_attention(q, [k[32:]], [v[32:]], first_pos=32, **kw)))
        # per-sequence first positions
        two = R.decode_attention(q.expand(2, -1, -1), [k, k[40:]], [v, v[40:]], first_pos=[0, 40], **kw)
        self.assertTrue(torch.equal(two[0], full[0]) and torch.equal(two[1], full[0]))

    def test_bf16_numerator_is_a_rounding_between_none_and_fp8(self):
        q = torch.randn(1, 4, 8)
        k, v = [torch.randn(70, 1, 8)], [torch.randn(70, 1, 8)]
        kw = {"scale": 0.5, "p_tile": 16}
        exact = R.decode_attention(q, k, v, **kw)
        bf = R.decode_attention(q, k, v, p_fmt="bf16", **kw)
        f8 = R.decode_attention(q, k, v, p_fmt="fp8_e4m3fnuz", **kw)
        self.assertFalse(torch.equal(exact, bf))
        self.assertLess(float((bf - exact).abs().max()), float((f8 - exact).abs().max()))

    def test_fp8_attention_keeps_the_sink_in_the_denominator(self):
        q = torch.randn(1, 2, 8)
        k, v = [torch.randn(8, 2, 8)], [torch.ones(8, 2, 8)]
        kw = {"scale": 1.0, "p_fmt": "fp8_e4m3fnuz", "p_tile": 4}
        sunk = R.decode_attention(q, k, v, sinks=torch.zeros(2), **kw)
        self.assertTrue(bool((sunk < R.decode_attention(q, k, v, **kw)).all()))

    def test_topk_softmax_and_biased_sigmoid(self):
        logits = torch.tensor([[0.0, 3.0, 1.0, 2.0]])
        w, ids = R.topk_route(logits, 2)
        self.assertEqual(ids.tolist(), [[1, 3]])
        self.assertAlmostEqual(float(w.sum()), 1.0)
        w, ids = R.topk_route(logits, 1, scoring="sigmoid", renormalize=False, bias=torch.tensor([10.0, 0, 0, 0]))
        self.assertEqual(ids.tolist(), [[0]])
        self.assertAlmostEqual(float(w), 1 / (1 + math.exp(0.0)))

    def test_topk_tie_rule(self):
        logits = torch.tensor([[1.0, 2.0, 2.0, 0.0, 2.0]])
        self.assertEqual(R.topk_route(logits, 2)[1].tolist(), [[1, 2]])
        _, ids = R.topk_route(logits, 2, tie="higher_id")
        self.assertEqual(sorted(ids[0].tolist()), [2, 4])
        with self.assertRaises(ValueError):
            R.topk_route(logits, 2, tie="random")

    def test_grouped_topk_drops_losing_groups(self):
        logits = torch.tensor([[5.0, 4.0, 0.0, 0.0, 3.0, 3.0, 0.0, 0.0]])
        _, ids = R.topk_route(logits, 2, scoring="sigmoid", n_group=4, topk_group=1)
        self.assertEqual(sorted(ids[0].tolist()), [0, 1])

    def test_grouped_topk_max_group_score(self):
        logits = torch.tensor([[3.0, 3.0, 0.0, 0.0, 3.5, -9.0, 0.0, 0.0]])
        _, ids = R.topk_route(logits, 1, scoring="sigmoid", n_group=4, topk_group=1)
        self.assertEqual(ids.tolist(), [[0]])                       # top-2 sum: group 0 wins
        _, ids = R.topk_route(logits, 1, scoring="sigmoid", n_group=4, topk_group=1, group_score="max")
        self.assertEqual(ids.tolist(), [[4]])                       # max: group 2 wins
        with self.assertRaises(ValueError):
            R.topk_route(logits, 1, n_group=4, topk_group=1, group_score="mean")

    def test_topk_unbias_eps_and_id_order(self):
        logits = torch.tensor([[0.3, 2.0, -1.0, 1.0]])
        bias = torch.tensor([0.1, 0.0, 5.0, 0.0])
        w, ids = R.topk_route(logits, 2, scoring="sigmoid", bias=bias, renormalize=False)
        self.assertEqual(ids.tolist(), [[2, 1]])
        w32, _ = R.topk_route(logits, 2, scoring="sigmoid", bias=bias, renormalize=False, unbias="fp32_sub")
        s = logits.double().sigmoid()
        want = (s[0, 2] + 5.0).float().double() - 5.0
        self.assertEqual(float(w32[0, 0]), float(want))
        self.assertNotEqual(float(w32[0, 0]), float(w[0, 0]))
        with self.assertRaises(ValueError):
            R.topk_route(logits, 2, unbias="fp32_sub")             # needs a bias
        we, _ = R.topk_route(logits, 2, renorm_eps=0.5)
        w0, _ = R.topk_route(logits, 2, renormalize=False)
        self.assertTrue(torch.allclose(we, w0 / (w0.sum() + 0.5)))
        wa, ia = R.topk_route(logits, 3, id_order="expert_asc")
        wd, idd = R.topk_route(logits, 3)
        self.assertEqual(ia.tolist(), [sorted(idd[0].tolist())])
        self.assertEqual(dict(zip(ia[0].tolist(), wa[0].tolist())), dict(zip(idd[0].tolist(), wd[0].tolist())))

    def test_moe_skips_foreign_experts(self):
        x = torch.randn(2, 4)
        w13 = [torch.randn(6, 4)]
        w2 = [torch.randn(4, 3)]
        out = R.moe(x, w13, w2, torch.tensor([[1.0, 1.0]] * 2), torch.tensor([[0, 5]] * 2))
        h = R.silu_and_mul(x.double() @ w13[0].double().t())
        self.assertTrue(torch.allclose(out, h @ w2[0].double().t()))

    def test_moe_mapping_callable_and_bf16_intermediate(self):
        x = torch.randn(1, 4)
        a, b = torch.randn(6, 4), torch.randn(4, 3)
        wts, ids = torch.tensor([[0.5, 0.5]]), torch.tensor([[7, 9]])
        out = R.moe(x, {7: a}, {7: b}, wts, ids)
        h = R.silu_and_mul(x.double() @ a.double().t())
        self.assertTrue(torch.allclose(out, 0.5 * h @ b.double().t()))
        calls = []
        lazy = R.moe(x, lambda e: (calls.append(e), a)[1], lambda e: b, wts, ids, act_round="bf16")
        self.assertEqual(calls, [7, 9])
        hr = h.to(torch.bfloat16).double()
        self.assertTrue(torch.allclose(lazy, hr @ b.double().t()))

    def test_moe_rounds_each_weighted_expert_row(self):
        x = torch.randn(1, 4)
        a, b = torch.randn(6, 4), torch.randn(4, 3)
        wts, ids = torch.tensor([[0.3, 0.7]]), torch.tensor([[0, 1]])
        out = R.moe(x, [a, a], [b, b], wts, ids, out_round="bf16")
        y = R.silu_and_mul(x.double() @ a.double().t()) @ b.double().t()
        want = (0.3 * y).to(torch.bfloat16).double() + (0.7 * y).to(torch.bfloat16).double()
        self.assertTrue(torch.equal(out, want))

    def test_moe_swigluoai_interleaved_with_biases(self):
        x = torch.randn(1, 4) * 4
        a, b = torch.randn(6, 4), torch.randn(4, 3)
        b13, b2 = torch.randn(6), torch.randn(4)
        out = R.moe(x, [a], [b], torch.tensor([[0.25]]), torch.tensor([[0]]), act="swigluoai",
                    gate_up="interleaved", act_alpha=1.702, act_limit=7.0, act_residual=True,
                    b13=[b13], b2={0: b2})
        gu = x.double()[0] @ a.double().t() + b13.double()
        g, u = gu[0::2].clamp(max=7.0), gu[1::2].clamp(-7.0, 7.0)
        h = g * torch.sigmoid(1.702 * g) * (u + 1.0)
        self.assertTrue(torch.equal(out[0], 0.25 * (h @ b.double().t() + b2.double())))
        plain = R.moe(x, [a], [b], torch.tensor([[1.0]]), torch.tensor([[0]]), act="swigluoai")
        concat = R.moe(x, [a], [b], torch.tensor([[1.0]]), torch.tensor([[0]]))
        self.assertTrue(torch.allclose(plain, concat))
        self.assertTrue(torch.equal(R.moe(x, [a], [b], torch.tensor([[1.0]]), torch.tensor([[0]]), act="gelu"),
                                    R.moe(x, [a], [b], torch.tensor([[1.0]]), torch.tensor([[0]]),
                                          act="gelu_tanh")))
        with self.assertRaises(ValueError):
            R.moe(x, [a], [b], torch.tensor([[1.0]]), torch.tensor([[0]]), act="relu2")

    def test_act_quant_fp8_is_per_group_and_idempotent(self):
        x = torch.randn(1, 256, dtype=torch.bfloat16)
        x[0, 0] = 100.0
        q = R.act_quant_fp8(x)
        self.assertEqual(float(q[0, 0]), 100.0)                        # the group amax maps to fp8 max exactly
        self.assertTrue(torch.allclose(R.act_quant_fp8(q), q))
        g1 = x[0, 128:].double()
        self.assertLess(float((q[0, 128:] - g1).abs().max()), float(g1.abs().max()) / 8)  # own scale, not group 0's
        w, s = torch.randn(8, 256).to(torch.float8_e4m3fnuz), torch.ones(1, 2)
        y = R.fp8_block_linear(x, w, s)
        self.assertTrue(torch.allclose(y, q @ w.double().t()))
        self.assertFalse(torch.allclose(R.fp8_block_linear(x, w, s, dynamic_act=False), y))

    def test_act_quant_fp8_fp32_steps(self):
        torch.manual_seed(3)
        x = torch.randn(4, 512).to(torch.bfloat16)
        xg = x.float().reshape(-1, 128)
        amax = xg.abs().amax(-1, keepdim=True)
        for scale_op, q_op in (("div", "div"), ("mul_recip", "div"), ("div", "mul_recip")):
            scale = amax / 240.0 if scale_op == "div" else amax * torch.tensor(1 / 240.0)
            q = xg / scale if q_op == "div" else xg * (1 / scale)
            want = (q.to(torch.float8_e4m3fnuz).double() * scale.double()).reshape(x.shape)
            got = R.act_quant_fp8(x, scale_op=scale_op, q_op=q_op)
            self.assertTrue(torch.equal(got, want), (scale_op, q_op))
        self.assertFalse(torch.equal(R.act_quant_fp8(x, scale_op="div"), R.act_quant_fp8(x)))  # fp64 != fp32 scale
        e8 = R.act_quant_fp8(x, scale_op="div", ue8m0=True).reshape(-1, 128)
        p2 = torch.exp2(torch.ceil(torch.log2((amax / 240.0).double())))
        self.assertTrue(torch.equal((e8 / p2).to(torch.float8_e4m3fnuz).double(), e8 / p2))
        with self.assertRaises(ValueError):
            R.act_quant_fp8(x, q_op="mul_recip")                    # an fp32 step without scale_op
        with self.assertRaises(ValueError):
            R.act_quant_fp8(x, scale_op="exact")

    def test_allreduce_of_rounded_partials(self):
        torch.manual_seed(5)
        k, n = 768, 2880
        for tp in (2, 4):
            x = torch.randn(1, k * tp).to(torch.bfloat16)
            w = (torch.randn(n, k * tp) / math.sqrt(k * tp)).to(torch.bfloat16)
            parts = [(x[:, r * k:(r + 1) * k].float() @ w[:, r * k:(r + 1) * k].float().t()).to(torch.bfloat16)
                     for r in range(tp)]
            out = sum(p.float() for p in parts).to(torch.bfloat16)
            exact = R.linear(x, w)
            err = R.max_rel_err(out, exact)
            tol = R.compose(R.dot(k), R.allreduce_bound(tp)).as_tol()["tol"]
            self.assertLessEqual(err, tol, tp)
            self.assertLess(tol, R.allreduce_bound(tp, worst_case=True).as_tol()["tol"])
            rounded = R.allreduce([p.double() for p in parts], partial_fmt="bf16")
            self.assertTrue(torch.equal(rounded, sum(p.double() for p in parts)))
            self.assertLessEqual(R.max_rel_err(out, rounded),
                                 R.allreduce_bound(tp, partial_fmt=None).as_tol()["tol"])
            trunc = (sum(p.float() for p in parts).view(torch.int32) & -65536).view(torch.float32)
            self.assertLessEqual(R.max_rel_err(trunc, rounded),
                                 R.allreduce_bound(tp, partial_fmt=None, out_round="trunc").as_tol()["tol"])
            self.assertAlmostEqual(R.allreduce_bound(tp, out_round="trunc").value
                                   - R.allreduce_bound(tp).value, R.unit_roundoff("bf16"))
        with self.assertRaises(ValueError):
            R.allreduce_bound(2, out_round="floor")
        self.assertAlmostEqual(R.rmsnorm_bound(4096, "bf16", out_round="trunc").value
                               - R.rmsnorm_bound(4096, "bf16").value, R.unit_roundoff("bf16"))

    def test_linear_bias_points(self):
        torch.manual_seed(4)
        x, w, b = torch.randn(2, 256).to(torch.bfloat16), torch.randn(8, 256), torch.randn(8)
        y = x.double() @ w.double().t()
        self.assertTrue(torch.equal(R.linear(x, w, b), y + b.double()))
        self.assertTrue(torch.equal(R.linear(x, w, b, bias_fmt="bf16"),
                                    y.float().to(torch.bfloat16).double() + b.double()))
        wq, s = torch.randn(8, 256).to(torch.float8_e4m3fnuz), torch.ones(1, 2)
        got = R.fp8_block_linear(x, wq, s, scale_op="mul_recip", q_op="div", eps=1e-10, bias=b, bias_fmt="bf16")
        xa = R.act_quant_fp8(x, scale_op="mul_recip", eps=1e-10)
        self.assertTrue(torch.equal(got, (xa @ wq.double().t()).float().to(torch.bfloat16).double() + b.double()))
        with self.assertRaises(ValueError):
            R.fp8_block_linear(x, wq, s, dynamic_act=False, scale_op="div")

    def test_mxfp4_roundtrip_through_strided_storage(self):
        e, n, k = 2, 6, 64
        codes = torch.randint(0, 16, (e, n, k))
        scales = torch.randint(120, 130, (e, n, k // 32), dtype=torch.uint8)
        table = torch.tensor(R.FP4_E2M1, dtype=torch.float64)
        want = table[codes] * torch.exp2(scales.double() - 127).repeat_interleave(32, -1)   # [E, N, K]
        packed = (codes[..., 0::2] | (codes[..., 1::2] << 4)).to(torch.uint8)               # [E, N, K/2]
        data, sc = packed.transpose(1, 2), scales.transpose(1, 2)                           # vLLM's swizzle view
        self.assertTrue(torch.equal(R.dequant_mxfp4(data, sc), want))
        self.assertTrue(torch.equal(R.dequant_mxfp4(data, sc, 1), want[1]))
        inter = torch.stack([want[0, :3], want[0, 3:]], 1).reshape(n, k)                   # g0,u0,g1,u1,...
        self.assertTrue(torch.equal(R.deinterleave_gate_up(inter), want[0]))

    def test_gather_paged_kv_window_blocks(self):
        bs, hk, kd, vd = 4, 2, 3, 2
        seq = 10                                     # positions 0..9; capture kept blocks 1.. only
        rows = torch.arange(seq * hk * (kd + vd), dtype=torch.float32).reshape(seq, hk, kd + vd)
        pages = torch.zeros(3, hk, bs, kd + vd)
        for p in range(4, seq):
            pages[p // bs - 1, :, p % bs] = rows[p]
        K, V = R.gather_paged_kv(pages, seq, block_size=bs, k_dim=kd, v_dim=vd, first_block=1, fmt=None, v_scale=2.0)
        self.assertEqual(tuple(K.shape), (6, hk, kd))
        self.assertTrue(torch.equal(K, rows[4:, :, :kd].double()))
        self.assertTrue(torch.equal(V, 2 * rows[4:, :, kd:].double()))

    def test_work_device_cpu_is_a_no_op_and_env_forces_cpu(self):
        R.set_work_device(torch.device("cpu"))
        self.assertIsNone(R._WORK_DEVICE)
        old = os.environ.get("MK_REF_DEVICE")
        os.environ["MK_REF_DEVICE"] = "cpu"
        try:
            R.set_work_device("cuda:0")
            self.assertIsNone(R._WORK_DEVICE)
        finally:
            os.environ.pop("MK_REF_DEVICE") if old is None else os.environ.__setitem__("MK_REF_DEVICE", old)
            R.set_work_device(None)

    @unittest.skipUnless(_gpu_usable(), "needs a usable GPU")
    def test_work_device_gives_the_cpu_results_back_on_the_cpu(self):
        e, n, k = 3, 8, 64
        packed = torch.randint(0, 256, (e, k // 2, n), dtype=torch.uint8)
        sc = torch.randint(120, 130, (e, k // 32, n), dtype=torch.uint8)
        w2p = torch.randint(0, 256, (e, n // 4, k), dtype=torch.uint8)
        w2s = torch.randint(120, 130, (e, n // 2 // 32 + 1, k), dtype=torch.uint8)
        x, wts, ids = torch.randn(2, k), torch.rand(2, 2), torch.tensor([[0, 2], [1, 2]])
        wq, ws = torch.randn(16, 256).to(torch.float8_e4m3fnuz), torch.rand(1, 2)
        pages = torch.randn(3, 2, 4, 5)
        q, ks, vs = torch.randn(1, 4, 3), [torch.randn(9, 2, 3)], [torch.randn(9, 2, 3)]

        def run():
            w13 = lambda i: R.deinterleave_gate_up(R.dequant_mxfp4(packed, sc, i))
            w2 = lambda i: R.dequant_mxfp4(w2p, w2s, i)[:, : n // 2]
            return (R.dequant_mxfp4(packed, sc), R.moe(x, w13, w2, wts, ids, act_round="bf16"),
                    R.dequant_block(wq, ws), *R.gather_paged_kv(pages, 10, block_size=4, k_dim=3, v_dim=2, fmt=None),
                    R.decode_attention(q, ks, vs, scale=0.5, window=5, sinks=torch.randn(4)))

        torch.manual_seed(0)
        cpu = run()
        R.set_work_device("cuda:0")
        try:
            torch.manual_seed(0)
            gpu = run()
        finally:
            R.set_work_device(None)
        for c, g in zip(cpu, gpu):
            self.assertEqual(g.device.type, "cpu")
            self.assertTrue(torch.allclose(c, g, rtol=1e-12, atol=1e-12))
        self.assertEqual(R._KEEP_ON_WORK, 0)

    def test_within_and_max_rel_err_agree(self):
        ref = torch.randn(100).double()
        out = ref + 0.01 * ref.abs().mean()
        e = R.max_rel_err(out, ref)
        self.assertTrue(R.within(out, ref, {"tol": e * 1.01}))
        self.assertFalse(R.within(out, ref, {"tol": e * 0.5}))
        self.assertTrue(R.within(ref, ref.clone(), R.exact("same path")))
        self.assertFalse(R.within(out, ref, R.exact("same path")))


if __name__ == "__main__":
    unittest.main()
