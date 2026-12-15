"""ref_stage_lib float64 blocks for stream-mixing residuals, packed multi-cache KV records,
pre-shuffled weights, KV compression and sparse indexing (T6c c3). CPU only, no GPU needed.

The fixture ``fixtures/dsv4_kv_records.pt`` holds real bytes captured from a frozen TP4 layer
(an SWA record, a compressed record and an index-key row, each from one decode step) plus the
float64 inputs that reproduce them; the record tests check the helpers byte for byte against it.
"""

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

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "dsv4_kv_records.pt")


def _mhc_pre_port(residual, fn, hc_scale, hc_base, rms_eps, pre_eps, sk_eps, post_mult, repeat):
    """vLLM ``mhc_pre_torch`` (model_executor/kernels/mhc/torch.py), transcribed in float64."""
    hc, hidden = residual.shape[-2], residual.shape[-1]
    x = residual.reshape(-1, hc * hidden).double()
    mixes = x @ fn.double().t()
    mixes = mixes * torch.rsqrt(x.square().sum(-1, keepdim=True) / (hc * hidden) + rms_eps)
    pre = torch.sigmoid(mixes[:, :hc] * hc_scale[0] + hc_base[:hc]) + pre_eps
    post = torch.sigmoid(mixes[:, hc:2 * hc] * hc_scale[1] + hc_base[hc:2 * hc]) * post_mult
    comb = mixes[:, 2 * hc:].view(-1, hc, hc) * hc_scale[2] + hc_base[2 * hc:].view(1, hc, hc)
    comb = torch.softmax(comb, -1) + sk_eps
    comb = comb / (comb.sum(-2, keepdim=True) + sk_eps)
    for _ in range(repeat - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + sk_eps)
        comb = comb / (comb.sum(-2, keepdim=True) + sk_eps)
    li = (pre.unsqueeze(-1) * residual.reshape(-1, hc, hidden).double()).sum(1)
    return post.view(*residual.shape[:-2], hc, 1), comb.view(*residual.shape[:-2], hc, hc), li.view(*residual.shape[:-2], hidden)


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class HyperConnectionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.n, self.h = 4, 64
        self.stream = torch.randn(3, self.n, self.h).to(torch.bfloat16)
        self.fn = torch.randn(2 * self.n + self.n * self.n, self.n * self.h) * 0.05
        self.scale = torch.tensor([0.5, 0.3, 0.7])
        self.base = torch.randn(2 * self.n + self.n * self.n)
        self.kw = dict(rms_eps=1e-6, pre_eps=1e-6, sinkhorn_eps=1e-6, post_mult=2.0, iters=20)

    def test_hc_pre_matches_vllm_torch_reference(self):
        post, comb, li = R.hc_pre(self.stream, self.fn, self.scale, self.base, collapse_fmt=None, **self.kw)
        p2, c2, l2 = _mhc_pre_port(self.stream, self.fn, self.scale.double(), self.base.double(),
                                   1e-6, 1e-6, 1e-6, 2.0, 20)
        self.assertEqual(tuple(post.shape), (3, self.n, 1))
        self.assertTrue(torch.allclose(post, p2, rtol=1e-12, atol=0))
        self.assertTrue(torch.allclose(comb, c2, rtol=1e-12, atol=0))
        self.assertTrue(torch.allclose(li, l2, rtol=1e-12, atol=1e-15))
        # the default stores layer_in in bf16, as vLLM does
        _, _, lb = R.hc_pre(self.stream, self.fn, self.scale, self.base, **self.kw)
        self.assertTrue(torch.equal(lb, l2.float().to(torch.bfloat16).double()))

    def test_sinkhorn_is_doubly_stochastic(self):
        c = R.sinkhorn(torch.randn(5, 4, 4), eps=1e-6, iters=20)
        self.assertTrue(torch.allclose(c.sum(-2), torch.ones(5, 4, dtype=torch.float64), atol=1e-5))
        self.assertTrue(torch.allclose(c.sum(-1), torch.ones(5, 4, dtype=torch.float64), atol=1e-3))
        self.assertTrue(bool((c > 0).all()))

    def test_hc_pre_folded_norm_and_rounding_modes(self):
        w = torch.rand(self.h) + 0.5
        _, _, coll = R.hc_pre(self.stream, self.fn, self.scale, self.base, collapse_fmt=None, **self.kw)
        # norm_var="rounded": an RMSNorm of the stored (bf16) layer input
        _, _, li = R.hc_pre(self.stream, self.fn, self.scale, self.base, norm_weight=w, norm_eps=1e-6,
                            out_fmt=None, **self.kw)
        stored = coll.float().to(torch.bfloat16).double()
        self.assertTrue(torch.allclose(li, R.rmsnorm(stored, w, 1e-6), rtol=1e-13, atol=0))
        # norm_var="exact" + trunc: variance of the unrounded collapse, both stores truncated
        _, _, lt = R.hc_pre(self.stream, self.fn, self.scale, self.base, norm_weight=w, norm_eps=1e-6,
                            round_mode="trunc", norm_var="exact", **self.kw)
        st = R.round_to(coll, "bf16", "trunc")
        want = R.round_to(st * (coll.pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt() * w.double(), "bf16", "trunc")
        self.assertTrue(torch.equal(lt, want))
        with self.assertRaises(ValueError):
            R.hc_pre(self.stream, self.fn, self.scale, self.base, norm_weight=w, **self.kw)
        # mix_stream: the mixes come from it, the collapse from the stored stream
        exact = self.stream.double() + 1e-3
        p1, _, l1 = R.hc_pre(self.stream, self.fn, self.scale, self.base, mix_stream=exact, collapse_fmt=None, **self.kw)
        p2, _, _ = R.hc_pre(exact, self.fn, self.scale, self.base, collapse_fmt=None, **self.kw)
        self.assertTrue(torch.allclose(p1, p2, rtol=1e-14, atol=0))

    def test_hc_post_matches_vllm_torch_reference(self):
        x = torch.randn(3, self.h).to(torch.bfloat16)
        post = torch.rand(3, self.n, 1)
        comb = torch.rand(3, self.n, self.n)
        out = R.hc_post(x, self.stream, post, comb, out_fmt=None)
        ref = torch.einsum("...ij,...ih->...jh", comb.double(), self.stream.double()) + post.double() * x.double().unsqueeze(-2)
        self.assertTrue(torch.allclose(out, ref, rtol=1e-14, atol=0))
        self.assertTrue(torch.equal(R.hc_post(x, self.stream, post, comb), ref.float().to(torch.bfloat16).double()))
        tr = R.hc_post(x, self.stream, post, comb, round_mode="trunc")
        self.assertTrue(bool((tr.abs() <= ref.abs().float().double() + 0).all()))   # toward zero

    def test_round_to_trunc(self):
        v = torch.tensor([1.0 + 2 ** -8 + 2 ** -10, -(1.0 + 2 ** -8 + 2 ** -10), 3.0], dtype=torch.float64)
        self.assertEqual(R.round_to(v, "bf16", "trunc").tolist(), [1.0, -1.0, 3.0])
        self.assertEqual(R.round_to(v, "bf16").tolist(), [1.0078125, -1.0078125, 3.0])
        self.assertEqual(R.round_to(torch.tensor([1 + 2 ** -30], dtype=torch.float64), "fp32").item(), 1.0)
        with self.assertRaises(ValueError):
            R.round_to(v, "fp8_e4m3fnuz", "trunc")


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class SelectionTest(unittest.TestCase):
    def test_hash_routing_fixed_ids(self):
        torch.manual_seed(1)
        logits = torch.randn(3, 16)
        table = torch.randint(0, 16, (100, 4), dtype=torch.int32)
        tok = torch.tensor([5, 17, 99])
        w, ids = R.topk_route(logits, 4, scoring="sqrtsoftplus", fixed_ids=table[tok], routed_scale=1.5)
        self.assertTrue(torch.equal(ids, table[tok].long()))
        s = torch.nn.functional.softplus(logits.double()).sqrt().gather(1, ids)
        self.assertTrue(torch.allclose(w, 1.5 * s / s.sum(-1, keepdim=True), rtol=1e-14, atol=0))
        # bias does not change hash-routed weights (vLLM: scores.gather, the bias only picks)
        w2, _ = R.topk_route(logits, 4, scoring="sqrtsoftplus", fixed_ids=table[tok], routed_scale=1.5,
                             bias=torch.randn(16))
        self.assertTrue(torch.equal(w, w2))
        with self.assertRaises(ValueError):
            R.topk_route(logits, 3, fixed_ids=table[tok])

    def test_topk_ties_plain_and_nan(self):
        s = torch.tensor([[0.1, 0.5, 0.5, 0.9, float("nan"), 0.3]])
        ids, adopted = R.topk_ties(s, 3)
        self.assertEqual(ids.tolist(), [[4, 3, 1]])        # NaN first, equal scores to the lower index
        self.assertEqual(adopted.tolist(), [0])
        ids, _ = R.topk_ties(s, 3, nan="last")
        self.assertEqual(ids.tolist(), [[3, 1, 2]])
        self.assertEqual(R.topk_ties(torch.tensor([2.0, 1.0]), 5)[0].tolist(), [0, 1])
        # "native": NaN entries follow the kernel's own choice (index 4 kept here)
        s2 = torch.tensor([[0.1, 0.5, float("nan"), 0.9, float("nan"), 0.3]])
        ids, adopted = R.topk_ties(s2, 3, nan="native", native_ids=torch.tensor([[4, 3, 1]]))
        self.assertEqual(ids.tolist(), [[4, 3, 1]])
        self.assertEqual(adopted.tolist(), [1])
        ids, adopted = R.topk_ties(s2, 3, nan="native", native_ids=torch.tensor([[3, 1, -1]]))
        self.assertEqual(ids.tolist(), [[3, 1, 5]])
        self.assertEqual(adopted.tolist(), [0])
        with self.assertRaises(ValueError):
            R.topk_ties(s2, 3, nan="native")

    def test_topk_ties_no_candidates(self):
        # N == 0 (e.g. an indexer before its first complete block): empty ids, nothing adopted, no reshape error
        for shape in ([0], [1, 0], [2, 3, 0]):
            for k in (0, 5):
                ids, adopted = R.topk_ties(torch.zeros(shape), k)
                self.assertEqual(list(ids.shape), shape, (shape, k))
                self.assertEqual(ids.dtype, torch.int64)
                self.assertEqual(list(adopted.shape), shape[:-1], (shape, k))
                self.assertEqual(adopted.dtype, torch.int64)
                self.assertEqual(int(adopted.sum()), 0)
        # with the kernel's own (padded) selection and every nan mode
        for nan in ("first", "last", "native"):
            ids, adopted = R.topk_ties(torch.zeros(1, 0), 4, tie_rel=1e-3, nan=nan,
                                       native_ids=torch.full((1, 4), -1))
            self.assertEqual(list(ids.shape), [1, 0])
            self.assertEqual(adopted.tolist(), [0])
        with self.assertRaises(ValueError):
            R.topk_ties(torch.zeros(1, 0), 4, nan="native")
        # k == 0 with candidates keeps its shape [..., 0]
        ids, adopted = R.topk_ties(torch.tensor([[2.0, 1.0]]), 0)
        self.assertEqual((list(ids.shape), ids.dtype, adopted.tolist()), ([1, 0], torch.int64, [0]))

    def test_topk_ties_adopts_native_inside_band_only(self):
        s = torch.tensor([10.0, 9.0, 5.0005, 5.0, 4.9996, 1.0])
        # plain top-3: 0, 1, 2. Kernel chose 4 instead of 2: both within 1e-3 of s_k=5.0005
        ids, ad = R.topk_ties(s, 3, tie_rel=1e-3, native_ids=torch.tensor([0, 1, 4]))
        self.assertEqual(sorted(ids.tolist()), [0, 1, 4])
        self.assertEqual(int(ad), 1)
        # a kernel choice below the band is not excused
        ids, ad = R.topk_ties(s, 3, tie_rel=1e-3, native_ids=torch.tensor([0, 1, 5]))
        self.assertEqual(sorted(ids.tolist()), [0, 1, 2])
        self.assertEqual(int(ad), 0)
        # without tie_rel the native ids are ignored
        ids, _ = R.topk_ties(s, 3, native_ids=torch.tensor([0, 1, 4]))
        self.assertEqual(ids.tolist(), [0, 1, 2])


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class PackedRecordTest(unittest.TestCase):
    def test_ds_mla_round_trip_both_formats(self):
        torch.manual_seed(2)
        k = torch.randn(5, 512).to(torch.bfloat16).double()
        for fmt, mx in (("fp8_e4m3fnuz", 224.0), ("fp8_e4m3", None)):
            rec = R.ds_mla_encode(k, fmt=fmt, fp8_max=mx)
            self.assertEqual(tuple(rec.shape), (5, 584))
            self.assertEqual(rec.dtype, torch.uint8)
            self.assertEqual(rec[:, 583].tolist(), [0] * 5)                    # pad scale byte
            dec = R.ds_mla_decode(rec, fmt=fmt, layout="token")
            self.assertTrue(torch.equal(dec[:, 448:], k[:, 448:]))              # rope part stored bf16
            self.assertLess(R.max_rel_err(dec[:, :448], k[:, :448]), 2 ** -3)  # one fp8 rounding
            # block layout: all tokens' data then all scales; split/join are inverse
            page = R._block_join(rec[:, :576], rec[:, 576:])
            self.assertTrue(torch.equal(R.ds_mla_decode(page, fmt=fmt), dec))
            self.assertTrue(torch.equal(page.reshape(-1)[5 * 576:5 * 576 + 8], rec[0, 576:]))

    def test_ds_mla_scales_are_powers_of_two(self):
        k = torch.zeros(1, 512, dtype=torch.float64)
        k[0, 0], k[0, 64] = 100.0, 1e-9
        rec = R.ds_mla_encode(k, fmt="fp8_e4m3")
        e = rec[0, 576:583].to(torch.int64) - 127
        self.assertEqual(int(e[0]), math.ceil(math.log2(100.0 / 448.0)))
        self.assertEqual(int(e[1]), math.ceil(math.log2(1e-4 / 448.0)))       # amax floor 1e-4

    def test_fp8_rows_decode(self):
        vals = torch.tensor([[0.5, -1.0, 2.0, 0.25]]).to(torch.float8_e4m3fn)
        sc = torch.tensor([0.125], dtype=torch.float32)
        tok = torch.cat([vals.view(torch.uint8), sc.view(torch.uint8).reshape(1, 4)], -1)   # [1, 8]
        v, s = R.fp8_rows_decode(tok, dim=4, fmt="fp8_e4m3", layout="token")
        self.assertEqual(v.tolist(), [[0.0625, -0.125, 0.25, 0.03125]])
        self.assertEqual(s.tolist(), [0.125])
        blk = R._block_join(tok[:, :4], tok[:, 4:])
        v2, _ = R.fp8_rows_decode(blk, dim=4, fmt="fp8_e4m3")
        self.assertTrue(torch.equal(v, v2))

    @unittest.skipUnless(os.path.exists(FIXTURE), "fixture missing")
    def test_captured_records_byte_exact(self):
        fx = torch.load(FIXTURE, weights_only=False)
        # SWA record: fused q/kv insert kernel (e4m3fnuz, fp8 max 224, block layout)
        sw = fx["swa"]
        data, scale = R._block_split(sw["page"].unsqueeze(0), 576, 8)
        rec = R.ds_mla_encode(sw["kv_row"], fmt=sw["fmt"], fp8_max=sw["fp8_max"])
        off = sw["offset"]
        self.assertTrue(torch.equal(rec[:576], data[0, off]))
        self.assertTrue(torch.equal(rec[576:], scale[0, off]))
        dec = R.ds_mla_decode(sw["page"], fmt=sw["fmt"])[off]
        self.assertTrue(torch.equal(dec, R.ds_mla_decode(rec, fmt=sw["fmt"], layout="token")))
        # the e4m3 reading of the same bytes is wrong by a factor of ~2: the format is the writer's
        self.assertGreater(R.max_rel_err(R.ds_mla_decode(sw["page"], fmt="fp8_e4m3")[off, :448], dec[:448]), 0.3)
        # compressed record: pooled state -> RMSNorm -> GPT-J rope at the group start -> e4m3 record
        for name, cfg in (("compressed", None), ("index", None)):
            c = fx[name]
            rows = c["state_rows"].double()
            half = rows.shape[-1] // 2
            pooled = R.compress_pool(rows[:, :half], rows[:, half:], ratio=c["ratio"], overlap=True)
            normed = R.rmsnorm(pooled, c["norm_weight"], 1e-6)
            ent = R.rope_tail(normed.unsqueeze(0), torch.tensor([0]), c["cos_sin_row"].unsqueeze(0), 64)[0]
            if name == "compressed":
                rec = R.ds_mla_encode(ent, fmt="fp8_e4m3")
                d, s = R._block_split(c["page"].unsqueeze(0), 576, 8)
                self.assertTrue(torch.equal(rec[:576], d[0, c["offset"]]))
                self.assertTrue(torch.equal(rec[576:], s[0, c["offset"]]))
            else:
                q, e = R.ue8m0_quant(R.round_to(ent, "bf16"), "fp8_e4m3")
                v, sc = R.fp8_rows_decode(c["page"], dim=128, fmt="fp8_e4m3")
                self.assertEqual(float(sc[c["offset"]]), 2.0 ** int(e[0]))
                self.assertTrue(torch.equal(v[c["offset"]], q * 2.0 ** int(e[0])))


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class PreshuffleTest(unittest.TestCase):
    def test_round_trip_and_tile_layout(self):
        w = torch.arange(32 * 64, dtype=torch.int32).remainder(251).to(torch.uint8).reshape(32, 64)
        s = R.shuffle_bpreshuffle(w)
        self.assertTrue(torch.equal(R.unshuffle_bpreshuffle(s), w))
        # first 16-byte vector: row 0, K 0..15; second: row 1, K 0..15 (16 rows x 16 B per K32 tile half)
        self.assertTrue(torch.equal(s.reshape(-1)[:16], w[0, :16]))
        self.assertTrue(torch.equal(s.reshape(-1)[16:32], w[1, :16]))
        self.assertTrue(torch.equal(s.reshape(-1)[256:272], w[0, 16:32]))
        f8 = w.view(torch.float8_e4m3fnuz)
        self.assertTrue(torch.equal(R.unshuffle_bpreshuffle(R.shuffle_bpreshuffle(f8)).view(torch.uint8), w))
        with self.assertRaises(ValueError):
            R.shuffle_bpreshuffle(torch.zeros(24, 64, dtype=torch.uint8))

    def test_matches_aiter_shuffle_weight_when_installed(self):
        try:
            from aiter.ops.shuffle import shuffle_weight
        except Exception:
            self.skipTest("aiter not importable")
        w = torch.randint(0, 255, (48, 256), dtype=torch.uint8).view(torch.float8_e4m3fnuz)
        a = shuffle_weight(w, layout=(16, 16))
        self.assertTrue(torch.equal(a.view(torch.uint8), R.shuffle_bpreshuffle(w).view(torch.uint8)))
        self.assertTrue(torch.equal(R.unshuffle_bpreshuffle(a).view(torch.uint8), w.view(torch.uint8)))


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class RopeCompressIndexTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        P, rd = 64, 8
        inv = 1.0 / (10000 ** (torch.arange(0, rd, 2, dtype=torch.float64) / rd))
        ang = torch.arange(P, dtype=torch.float64)[:, None] * inv[None, :]
        self.cs = torch.cat([ang.cos(), ang.sin()], -1).float()
        self.rd = rd

    def test_rope_tail_gptj_and_inverse(self):
        x = torch.randn(3, 2, 12)
        pos = torch.tensor([0, 5, 63])
        y = R.rope_tail(x, pos, self.cs, self.rd)
        self.assertTrue(torch.equal(y[..., :4], x[..., :4].double()))       # leading dims untouched
        ref_q, _ = R.rope(x[..., 4:], x[..., 4:], pos, rotary_dim=self.rd, is_neox=False, cos_sin_cache=self.cs)
        self.assertTrue(torch.allclose(y[..., 4:], ref_q, rtol=1e-12, atol=1e-15))
        back = R.inverse_rope(y, pos, self.cs, self.rd)          # cos^2 + sin^2 = 1 to fp32 accuracy
        self.assertTrue(torch.allclose(back, x.double(), rtol=0, atol=1e-6))
        yn = R.rope_tail(x, pos, self.cs, self.rd, is_neox=True)
        rn, _ = R.rope(x[..., 4:], x[..., 4:], pos, rotary_dim=self.rd, is_neox=True, cos_sin_cache=self.cs)
        self.assertTrue(torch.allclose(yn[..., 4:], rn, rtol=1e-12, atol=1e-15))

    def test_compress_pool_overlap(self):
        ratio, d = 4, 3
        kv = torch.randn(2 * ratio, 2 * d)
        sc = torch.randn(2 * ratio, 2 * d)
        out = R.compress_pool(kv, sc, ratio=ratio, overlap=True)
        k2 = torch.cat([kv[:ratio, :d], kv[ratio:, d:]]).double()
        s2 = torch.cat([sc[:ratio, :d], sc[ratio:, d:]]).double()
        want = torch.stack([(s2[:, j].softmax(0) * k2[:, j]).sum() for j in range(d)])
        self.assertTrue(torch.allclose(out, want, rtol=1e-13, atol=0))
        # no overlap: plain softmax pooling over ratio rows
        o1 = R.compress_pool(kv[:ratio, :d], sc[:ratio, :d], ratio=ratio)
        self.assertTrue(torch.allclose(o1, (sc[:ratio, :d].double().softmax(0) * kv[:ratio, :d].double()).sum(0)))
        # the first group of a sequence: rows before position 0 are absent and masked out
        o2 = R.compress_pool(kv[ratio:], sc[ratio:], ratio=ratio, overlap=True)
        self.assertTrue(torch.allclose(o2, (sc[ratio:, d:].double().softmax(0) * kv[ratio:, d:].double()).sum(0)))
        with self.assertRaises(ValueError):
            R.compress_pool(kv, sc, ratio=ratio)

    def test_indexer_scores_match_paged_logits_torch_formula(self):
        q = torch.randn(4, 16)
        k = torch.randn(10, 16)
        w = torch.randn(4)
        ks = torch.rand(10)
        s = R.indexer_scores(q, k, w, k_scale=ks)
        # vLLM fp8_paged_mqa_logits_torch: relu(k @ q.T) * w, summed over heads, times the key scale
        want = (torch.relu(k.double() @ q.double().t()) * w.double()[None, :]).sum(1) * ks.double()
        self.assertTrue(torch.allclose(s, want, rtol=1e-13, atol=1e-14))

    def test_ue8m0_quant(self):
        x = torch.tensor([[3.0, -0.5, 0.0, 100.0]])
        q, e = R.ue8m0_quant(x, "fp8_e4m3fnuz", fp8_max=224.0)
        self.assertEqual(e.tolist(), [[math.ceil(math.log2(100.0 / 224.0))]])
        self.assertTrue(torch.allclose(q * 2.0 ** e[0, 0], x.double(), rtol=2 ** -3))
        q, e = R.ue8m0_quant(torch.randn(2, 8), "fp8_e4m3", group=4)
        self.assertEqual(tuple(e.shape), (2, 2))

    def test_grouped_linear(self):
        x = torch.randn(2, 3 * 5)
        w = torch.randn(3 * 4, 5)
        y = R.grouped_linear(x, w, 3)
        want = torch.cat([x[:, g * 5:(g + 1) * 5].double() @ w[g * 4:(g + 1) * 4].double().t() for g in range(3)], -1)
        self.assertTrue(torch.allclose(y, want, rtol=1e-13, atol=1e-14))
        self.assertTrue(torch.equal(R.grouped_linear(x, w.reshape(3, 4, 5), 3), y))


@unittest.skipUnless(HAVE_TORCH, "torch")
class FixerRegressionTest(unittest.TestCase):
    """T6c fixer: native NaN choices under -1 padding, and a gated activation rounded inside the product."""

    def test_topk_ties_native_nan_survives_minus_one_padding(self):
        s = torch.tensor([[float("nan"), 5.0, 4.0, 3.0, 2.0, 1.0]])
        for nat in ([[0, 1, -1]], [[1, 0]], [[0, 1, -1, -1, -1]]):
            ids, adopted = R.topk_ties(s, 2, native_ids=torch.tensor(nat), nan="native")
            self.assertEqual(sorted(ids[0].tolist()), [0, 1], nat)   # the kernel chose NaN key 0
            self.assertEqual(int(adopted[0]), 1, nat)
        ids, adopted = R.topk_ties(s, 2, native_ids=torch.tensor([[1, 2, -1]]), nan="native")
        self.assertEqual(ids[0].tolist(), [1, 2])                   # NaN key 0 not chosen: dropped
        self.assertEqual(int(adopted[0]), 0)

    def test_gated_act_inner_round(self):
        torch.manual_seed(0)
        gu = torch.randn(3, 64, dtype=torch.float64) * 4
        g, u = gu[:, :32], gu[:, 32:]
        lim = 3.0
        gc, uc = g.clamp(max=lim), u.clamp(-lim, lim)
        want = R.round_to(gc * torch.sigmoid(gc), "bf16") * uc
        got = R._gated_act(gu, act="silu", gate_up="concat", alpha=1.0, limit=lim, residual=False,
                           inner_round="bf16")
        self.assertTrue(torch.equal(got, want))
        old = R._gated_act(gu, act="silu", gate_up="concat", alpha=1.0, limit=lim, residual=False)
        self.assertTrue(torch.equal(old, gc * torch.sigmoid(gc) * uc))   # default path unchanged
        self.assertFalse(torch.equal(old, got))
        plain = R._gated_act(gu, act="silu", gate_up="concat", alpha=1.0, limit=None, residual=False,
                             inner_round="bf16")
        self.assertTrue(torch.equal(plain, R.round_to(torch.nn.functional.silu(g), "bf16") * u))

    def test_moe_act_inner_round(self):
        torch.manual_seed(1)
        x = torch.randn(2, 16, dtype=torch.float64)
        w13 = [torch.randn(16, 16, dtype=torch.float64) for _ in range(3)]
        w2 = [torch.randn(16, 8, dtype=torch.float64) for _ in range(3)]
        ids = torch.tensor([[0, 2], [1, 0]])
        wts = torch.tensor([[0.6, 0.4], [0.3, 0.7]], dtype=torch.float64)
        got = R.moe(x, w13, w2, wts, ids, act_limit=2.0, act_inner_round="bf16")
        want = torch.zeros(2, 16, dtype=torch.float64)
        for t in range(2):
            for j in range(2):
                e = int(ids[t, j])
                gu = x[t] @ w13[e].t()
                h = R._gated_act(gu, act="silu", gate_up="concat", alpha=1.0, limit=2.0, residual=False,
                                 inner_round="bf16")
                want[t] += wts[t, j] * (h @ w2[e].t())
        self.assertTrue(torch.allclose(got, want, rtol=0, atol=1e-12))
        self.assertFalse(torch.allclose(got, R.moe(x, w13, w2, wts, ids, act_limit=2.0), rtol=0, atol=1e-9))


if __name__ == "__main__":
    unittest.main()
