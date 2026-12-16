"""CPU tests of the decoder-layer comparison (layer_compare.py) and where it plugs in: the router tap in
cases_vllm, meta.compare in freeze_layer, LAYER in contract_stage."""

import math
import os
import shutil
import sys
import tempfile
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.join(os.path.dirname(_HERE), "scripts")
sys.path.insert(0, _SCRIPTS)


def _cases_vllm():
    # Other test modules' task-dir guards may have taken the scripts dir off sys.path.
    if _SCRIPTS not in sys.path:
        sys.path.insert(0, _SCRIPTS)
    import cases_vllm
    return cases_vllm

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

import layer_compare as LC  # noqa: E402

H, E, K = 64, 16, 4


def _old_err(out, ref):
    """harness_lib.correct's number: |d| / (|ref| + tol * RMS(ref)) at tol 1, for comparison."""
    return float(((out - ref).abs() / (ref.abs() + ref.pow(2).mean().sqrt())).max())


@unittest.skipUnless(HAVE_TORCH, "torch")
class MetricTest(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(0)
        self.s = torch.randn(2, H, generator=g, dtype=torch.float64)            # stream in
        self.attn = 0.015 * torch.randn(2, H, generator=g, dtype=torch.float64)  # 1.5% of the stream
        self.rr = self.s + self.attn
        self.br = 0.004 * torch.randn(2, H, generator=g, dtype=torch.float64)    # below the stream's ulp
        self.gap = torch.tensor([0.5, 0.5], dtype=torch.float64)

    def err(self, b, r, gap=None, tie=0.0):
        return LC.decoder_err((b, r), (self.br, self.rr), (self.s, self.gap if gap is None else gap), tie_rel=tie)

    def test_a_wrong_attention_scale_is_seen_against_the_increment(self):
        r = self.s + 1.5 * self.attn
        self.assertLess(_old_err(r, self.rr), 0.02)          # the residual stream dilutes it
        self.assertGreater(self.err(self.br, r)[0], 0.3)

    def test_one_unit_of_the_output_format_is_free(self):
        r = self.rr * (1 + 0.9 * LC.U_BF16 * torch.sign(torch.randn(2, H, dtype=torch.float64)))
        self.assertEqual(self.err(self.br, r)[0], 0.0)
        r = self.rr * (1 + 3 * LC.U_BF16)
        self.assertGreater(self.err(self.br, r)[0], 0.02)

    def test_two_roundings_of_a_small_increment_are_free(self):
        g = torch.Generator().manual_seed(5)
        attn = 1e-3 * torch.randn(2, H, generator=g, dtype=torch.float64)     # below the stream's ulp
        x = self.s + attn
        rr = x.to(torch.bfloat16).double()
        nudge = 0.3 * LC.ulp(x) * torch.randn(2, H, generator=g, dtype=torch.float64).sign()
        r = (x + nudge).to(torch.bfloat16).double()
        self.assertGreater(int((r != rr).sum()), 0)                          # some elements flip
        self.assertEqual(LC.decoder_err((self.br, r), (self.br, rr), (self.s, self.gap))[0], 0.0)
        self.assertEqual(float(LC.ulp(torch.tensor([1.0, 1.5, -3.0], dtype=torch.float64))[0]), 2.0 ** -7)
        self.assertEqual(LC.ulp(torch.tensor([1.5, -3.0], dtype=torch.float64)).tolist(), [2.0 ** -7, 2.0 ** -6])

    def test_the_branch_floor_is_one_unit_of_what_the_next_layer_adds_it_to(self):
        b = self.br + 0.5 * LC.U_BF16 * (self.br + self.rr).abs()
        self.assertGreater(_old_err(b, self.br), 0.1)        # harness_lib would fail this
        self.assertEqual(self.err(b, self.rr)[0], 0.0)
        self.assertGreater(self.err(2 * self.br + 0.01, self.rr)[0], 0.1)

    def test_a_router_near_tie_token_is_not_compared_on_the_branch(self):
        b = self.br.clone()
        b[0] += 0.05                                         # another expert on token 0
        gap = torch.tensor([1e-4, 0.5], dtype=torch.float64)
        self.assertGreater(self.err(b, self.rr, gap)[0], 1.0)
        self.assertEqual(self.err(b, self.rr, gap, tie=1e-3), (0.0, 1))
        b[1] += 0.05
        self.assertGreater(self.err(b, self.rr, gap, tie=1e-3)[0], 1.0)
        nan = torch.tensor([float("nan")] * 2, dtype=torch.float64)
        self.assertGreater(self.err(b, self.rr, nan, tie=1e-3)[0], 1.0)

    def test_a_near_tie_token_passes_against_either_routing_and_nothing_else(self):
        other = self.br.clone()
        other[0] += 0.05                                     # the native run with the other expert
        gap = torch.tensor([1e-4, 0.5], dtype=torch.float64)
        alt = torch.full_like(self.br, float("nan"))
        alt[0] = other[0]

        def err(b, a):
            return LC.decoder_err((b, self.rr), (self.br, self.rr), (self.s, gap, a), tie_rel=1e-3)
        self.assertEqual(err(other, alt), (0.0, 0))
        self.assertEqual(err(self.br, alt), (0.0, 0))
        wrong = self.br.clone()
        wrong[0] += 0.1
        self.assertGreater(err(wrong, alt)[0], 1.0)
        self.assertEqual(err(wrong, torch.full_like(self.br, float("nan")))[1], 1)   # no alternative: skipped
        wrong[1] += 0.1
        self.assertGreater(err(wrong, alt)[0], 1.0)

    def test_the_exchange_moves_only_the_kth_choice(self):
        g = torch.Generator().manual_seed(3)
        logits = torch.randn(4, E, generator=g, dtype=torch.float64)
        bias = 0.1 * torch.randn(E, generator=g, dtype=torch.float64)

        def chosen(lg, b, scoring):
            return set(LC.choice_scores(lg, scoring=scoring, bias=b).topk(K, -1).indices[0].tolist())
        for r in range(4):
            s_k, i_k, s_k1, i_k1 = LC.router_boundary(logits[r:r + 1], topk=K, scoring="sigmoid", bias=bias)
            before = chosen(logits[r:r + 1], bias, "sigmoid")
            nb = LC.exchange_bias(bias, s_k[0], i_k[0], s_k1[0], i_k1[0])
            self.assertEqual(chosen(logits[r:r + 1], nb, "sigmoid"), before - {int(i_k[0])} | {int(i_k1[0])})
        bnd = LC.router_boundary(logits, topk=K, scoring="softmax")
        x = LC.exchange_logits(logits, [1, 3], bnd[1], bnd[3])
        for r in range(4):
            before = chosen(logits[r:r + 1], None, "softmax")
            want = before - {int(bnd[1][r])} | {int(bnd[3][r])} if r in (1, 3) else before
            self.assertEqual(chosen(x[r:r + 1], None, "softmax"), want)

    def test_non_finite_or_misshaped_output_fails(self):
        r = self.rr.clone()
        r[0, 0] = float("nan")
        self.assertEqual(self.err(self.br, r)[0], math.inf)
        self.assertEqual(self.err(self.br[:1], self.rr)[0], math.inf)

    def test_make_correct_takes_the_native_side_aux(self):
        calls = []
        h = types.SimpleNamespace(flatten_outputs=lambda x: list(x) if isinstance(x, (tuple, list)) else [x],
                                  correct=lambda o, r, t: calls.append(t) or (True, 0.0))
        c = LC.make_correct(h, {"form": "decoder_residual"})
        wrong = (self.br, self.s + 1.5 * self.attn)
        ok, err = c(wrong + (self.s + 9, self.gap), (self.br, self.rr, self.s, self.gap), 0.02)
        self.assertFalse(ok)                                 # the reference's stream_in, not the candidate's
        ok, _ = c((self.br, self.rr, self.s, self.gap), (self.br, self.rr), 0.02)
        self.assertTrue(ok)                                  # native vs its capture: the output's aux
        self.assertEqual(c(self.br, self.br, 0.02), (True, 0.0))
        self.assertEqual(calls, [0.02])

    def test_router_gaps(self):
        logits = torch.tensor([[0.0, 1.0, 2.0, 2.0 + 1e-3]], dtype=torch.float64)
        g = LC.router_gaps(logits, topk=2, scoring="softmax")
        p = logits.softmax(-1)[0]
        self.assertAlmostEqual(float(g[0]), float((p[2] - p[1]) / p[2]), places=12)
        bias = torch.tensor([0.0, 0.0, -10.0, 0.0], dtype=torch.float64)
        g = LC.router_gaps(logits, topk=1, scoring="sigmoid", bias=bias)
        s = logits.sigmoid()[0]
        self.assertAlmostEqual(float(g[0]), float((s[3] - s[1]) / s[3]), places=12)
        g = LC.router_gaps(logits, topk=1, scoring="sigmoid", n_group=2, topk_group=1)
        self.assertAlmostEqual(float(g[0]), float((s[3] - s[2]) / s[3]), places=12)


class _Gate(torch.nn.Module if HAVE_TORCH else object):
    def __init__(self, w, bias):
        super().__init__()
        self.weight = torch.nn.Parameter(w, requires_grad=False)
        self.e_score_correction_bias = torch.nn.Parameter(bias, requires_grad=False)

    def forward(self, x):
        return x @ self.weight.t(), None


class _Layer(torch.nn.Module if HAVE_TORCH else object):
    def __init__(self, w, bias):
        super().__init__()
        self.mlp = torch.nn.Module()
        self.mlp.gate = _Gate(w, bias)

    def forward(self, positions, hidden_states, residual):
        res = hidden_states + residual
        self.mlp.gate(res)
        return 0.01 * res, res


@unittest.skipUnless(HAVE_TORCH, "torch")
class RouterTapTest(unittest.TestCase):
    def test_tap_reads_the_native_gate_and_stays_out_of_timing(self):
        cases_vllm = _cases_vllm()
        g = torch.Generator().manual_seed(1)
        w, bias = torch.randn(E, H, generator=g), 0.1 * torch.randn(E, generator=g)
        layer = _Layer(w, bias)
        spec = {"module": "mlp.gate", "bias": "mlp.gate.e_score_correction_bias", "topk": K, "scoring": "sigmoid"}
        tap = cases_vllm.RouterTap(layer, spec)
        x = torch.randn(3, H, generator=g)
        layer(None, x, x)
        self.assertTrue(bool(tap.gaps(3, "cpu").isnan().all()))      # inactive: nothing copied
        tap.active = True
        layer(None, x, x)
        want = LC.router_gaps((2 * x) @ w.t(), topk=K, scoring="sigmoid", bias=bias).float()
        self.assertTrue(torch.allclose(tap.gaps(3, "cpu"), want))
        tap.reset()
        self.assertTrue(bool(tap.gaps(3, "cpu").isnan().all()))


class _MoeLayer(torch.nn.Module if HAVE_TORCH else object):
    """A routed layer: top-k by sigmoid (+ bias) or softmax scores of the gate, weights the un-biased scores."""

    def __init__(self, w, bias, experts, scoring):
        super().__init__()
        self.mlp = torch.nn.Module()
        self.mlp.gate = _Gate(w, bias if bias is not None else torch.zeros(w.shape[0]))
        self.experts, self.scoring, self.use_bias = experts, scoring, bias is not None

    def route(self, logits, bias):
        scores = logits.sigmoid() if self.scoring == "sigmoid" else logits.softmax(-1)
        idx = (scores + bias if bias is not None else scores).topk(K, -1).indices
        wt = scores.gather(-1, idx)
        return idx, wt / wt.sum(-1, keepdim=True)

    def forward(self, positions, hidden_states, residual):
        res = hidden_states + residual
        logits, _ = self.mlp.gate(res)
        idx, wt = self.route(logits, self.mlp.gate.e_score_correction_bias if self.use_bias else None)
        out = torch.stack([sum(wt[t, j] * (res[t] @ self.experts[idx[t, j]]) for j in range(K))
                           for t in range(res.shape[0])])
        return out, res


@unittest.skipUnless(HAVE_TORCH, "torch")
class AltBranchTest(unittest.TestCase):
    def _run(self, scoring, with_bias):
        cases_vllm = _cases_vllm()
        g = torch.Generator().manual_seed(4)
        w = torch.randn(E, H, generator=g, dtype=torch.float64)
        bias = 0.1 * torch.randn(E, generator=g, dtype=torch.float64) if with_bias else None
        layer = _MoeLayer(w, bias, torch.randn(E, H, H, generator=g, dtype=torch.float64) / 8, scoring)
        router = {"module": "mlp.gate", "topk": K, "scoring": scoring, "tie_rel": 10.0}
        if with_bias:
            router["bias"] = "mlp.gate.e_score_correction_bias"
        c = cases_vllm.DecoderCases("/nonexistent", target="m:L", prefix="p", contexts=[1], widths=[1])
        c.compare = {"form": "decoder_residual", "hidden_arg": 1, "residual_arg": 2, "router": router}
        c.tap = cases_vllm.RouterTap(layer, router)
        c.call = lambda args: layer(*args[0], **args[1])
        hid, res = torch.randn(3, H, generator=g, dtype=torch.float64), torch.randn(3, H, generator=g, dtype=torch.float64)
        out = c.compare_call(((None, hid, res), {}, None))
        self.assertEqual(len(out), 5)
        b, r, s, gaps, alt = out
        x = hid + res
        logits = x @ w.t()
        scores = logits.sigmoid() if scoring == "sigmoid" else logits.softmax(-1)
        choose = scores + bias if bias is not None else scores
        order = choose.topk(K + 1, -1).indices
        for t in range(3):
            idx = torch.cat([order[t, :K - 1], order[t, K:K + 1]])
            wt = scores[t, idx] / scores[t, idx].sum()
            want = sum(wt[j] * (x[t] @ layer.experts[idx[j]]) for j in range(K))
            tol = 1e-12 if with_bias else 1e-2 * float(want.abs().max())   # the logit exchange moves weights a hair
            self.assertLess(float((alt[t] - want).abs().max()), tol)
        if bias is not None:
            self.assertTrue(torch.equal(layer.mlp.gate.e_score_correction_bias, bias))   # put back
        self.assertIsNone(c.tap.swap)
        return c, layer, hid, res

    def test_sigmoid_router_with_bias_exchanges_per_token(self):
        self._run("sigmoid", True)

    def test_softmax_router_without_bias_exchanges_the_logits(self):
        self._run("softmax", False)

    def test_an_exchange_the_layer_did_not_see_gives_no_alternative(self):
        c, layer, hid, res = self._run("sigmoid", True)
        layer.use_bias = False                      # a backend that reads no bias
        alt = c.compare_call(((None, hid, res), {}, None))[4]
        self.assertTrue(bool(alt.isnan().all()))


def _decoder_task(root, steps=3, attn_scale=0.03):
    """A synthetic decoder-layer task: (positions, hidden, residual) -> (moe, residual_out), router on 'mlp'."""
    g = torch.Generator().manual_seed(2)
    task = os.path.join(root, "layers", "d_task")
    for d in ("reference_io", "layer_weights"):
        os.makedirs(os.path.join(task, d))
    w = torch.randn(E, H, generator=g).to(torch.bfloat16)
    bias = 0.1 * torch.randn(E, generator=g)
    st = []
    for i in range(steps):
        hid = torch.randn(1, H, generator=g).to(torch.bfloat16)
        res = torch.randn(1, H, generator=g).to(torch.bfloat16)
        attn = (attn_scale * torch.randn(1, H, generator=g)).to(torch.bfloat16)
        r2 = (hid.double() + res.double() + attn.double()).to(torch.bfloat16)
        x = (r2.double() * (r2.double().pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt()).to(torch.bfloat16)
        moe = (0.01 * x.double()).to(torch.bfloat16)
        st.append({"args": [torch.tensor([i]), hid, res], "kwargs": {}, "out": (moe, r2), "extra": {},
                   "boundaries": {"mlp": [{"args": [x], "kwargs": {}, "out": moe}],
                                  "self_attn": [{"args": [], "kwargs": {}, "out": attn}]}})
    torch.save({"layer": "m:L", "boundaries": ["mlp", "self_attn"], "steps": st},
               os.path.join(task, "reference_io", "rank0.pt"))
    torch.save({"params": {"mlp.gate.weight": w, "mlp.gate.e_score_correction_bias": bias},
                "buffers": {}, "attrs": {}, "deep": {}}, os.path.join(task, "layer_weights", "rank0.pt"))
    loaded = {"params": {"mlp.gate.weight": [[E, H], "bfloat16"], "mlp.gate.e_score_correction_bias": [[E], "float32"]}}
    return task, st, loaded


@unittest.skipUnless(HAVE_TORCH, "torch")
class FreezeAndContractTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.task, self.steps, self.loaded = _decoder_task(self.root)
        self.cfg = {"num_experts_per_tok": K, "scoring_func": "sigmoid", "n_group": 1, "topk_group": 1}

    def tearDown(self):
        shutil.rmtree(self.root)

    def test_freeze_writes_compare_for_a_decoder_layer(self):
        import freeze_layer as FL
        spec = FL.compare_spec(self.task, _Layer, self.steps, self.loaded, self.cfg)
        self.assertEqual((spec["form"], spec["hidden_arg"], spec["residual_arg"], spec["unit"]),
                         ("decoder_residual", 1, 2, 2.0 ** -8))
        r = spec["router"]
        self.assertEqual((r["module"], r["input_boundary"], r["bias"], r["topk"], r["scoring"]),
                         ("mlp.gate", "mlp", "mlp.gate.e_score_correction_bias", K, "sigmoid"))
        self.assertGreater(r["tie_rel"], 0)
        self.assertLess(r["tie_rel"], 0.1)
        self.assertIsNone(FL.router_spec({"params": {}}, self.cfg, H))

        class NotDecoder(torch.nn.Module):
            def forward(self, x):
                return x
        self.assertIsNone(FL.compare_spec(self.task, NotDecoder, self.steps, self.loaded, self.cfg))

    def test_contract_layer_is_judged_like_the_unittest(self):
        import contract_stage as CS
        import freeze_layer as FL
        cmp = FL.compare_spec(self.task, _Layer, self.steps, self.loaded, self.cfg)
        CS._write_json(os.path.join(self.task, "meta.json"), {"tp": 1, "tol": 0.02, "compare": cmp})
        S = CS.Session(self.task)

        def layer(scale):
            def fn(S, i):
                st = S.step(0, i)
                attn = S.boundary(0, i, "self_attn")["out"].double()
                r2 = st["args"][1].double() + st["args"][2].double() + scale * attn
                return [(0, "branch", st["out"][0].double(), st["out"][0]), (0, "residual", r2, st["out"][1])]
            return fn
        good = CS.run_layer(S, layer(1.0), 0.02, range(3))
        self.assertTrue(good["ok"], good)
        self.assertLess(good["max_err"], 0.02)
        bad = CS.run_layer(S, layer(1.5), 0.02, range(3))
        self.assertFalse(bad["ok"])
        self.assertGreater(bad["max_err"], 0.3)
        del cmp["router"]
        CS._write_json(os.path.join(self.task, "meta.json"), {"tp": 1, "tol": 0.02, "compare": cmp})
        self.assertTrue(CS.run_layer(CS.Session(self.task), layer(1.0), 0.02, range(3))["ok"])


if __name__ == "__main__":
    unittest.main()
