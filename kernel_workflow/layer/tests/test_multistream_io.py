"""CPU tests of T6b b4-b6: a layer whose IO is not (positions, hidden, residual) -> (hidden, residual).

A fake hyper-connection capture (shapes as a DeepSeek-V4 layer, scaled down): args (x [T,H], positions,
input_ids, post_mix [T,S,1] >= 0, res_mix [T,S,S] >= 0 column-stochastic, residual [T,S,H]) and outputs
(x, residual, post_mix, res_mix); the layer folds its inputs into the stream in a boundary call
(``mhc`` call 0) and adds its attention part to that. Checked: the learned IO roles and draw policies
(freeze_layer.io_roles), the ``carried`` compare spec and rule (freeze_layer.carried_spec,
layer_compare.carried_err), the role-driven draws / fresh positions / compare_call / replay of
cases_vllm.DecoderCases, table-routed routers (no tie logic, wrong_experts on the table), the within_tol
control of verify_freeze for the carried form, and mp_harness installing the carried ``correct``. The
classic decoder IO keeps the old behaviour exactly.
"""

import importlib.util
import json
import math
import os
import shutil
import sys
import tempfile
import textwrap
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.join(os.path.dirname(_HERE), "scripts")
sys.path.insert(0, _SCRIPTS)

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

import freeze_layer as FL  # noqa: E402

if HAVE_TORCH:
    import cases_vllm as CV  # noqa: E402
    import layer_compare as LC  # noqa: E402

T, S, H, E, K, V = 2, 4, 16, 8, 2, 50
NAMES = ["x", "positions", "input_ids", "post_mix", "res_mix", "residual"]


class HcLayerSig(object):
    """Only the forward signature matters for compare_spec."""

    def forward(self, x, positions, input_ids, post_mix=None, res_mix=None, residual=None):
        raise NotImplementedError


def _colstoch(g, shape):
    m = torch.rand(shape, generator=g) + 1e-3
    return m / m.sum(-2, keepdim=True)


def _fold(x, residual, post, res):
    """The stream the layer adds to: post * x + res^T @ residual (per token)."""
    return post * x.float()[:, None, :] + torch.einsum("tij,tih->tjh", res, residual.float())


def _hc_steps(n=6, seed=0, attn_scale=0.3):
    g = torch.Generator().manual_seed(seed)
    steps = []
    scales = torch.tensor([0.1, 1.0, 3.0, 0.5])
    for i in range(n):
        x = torch.randn(T, H, generator=g).to(torch.bfloat16)
        residual = (torch.randn(T, S, H, generator=g) * scales[None, :, None]).to(torch.bfloat16)
        post = torch.rand(T, S, 1, generator=g) ** 3 * 1.5
        res = _colstoch(g, (T, S, S))
        F = _fold(x, residual, post, res)
        attn = attn_scale * torch.randn(T, H, generator=g)
        post2 = torch.rand(T, S, 1, generator=g)
        res2 = _colstoch(g, (T, S, S))
        out_res = (F + post2 * attn[:, None, :]).to(torch.bfloat16)
        normed = (out_res.float().mean(1)).to(torch.bfloat16)
        branch = (0.5 * normed.float()).to(torch.bfloat16)
        seq = [100 + 7 * t + i for t in range(T)]
        positions = torch.tensor([s - 1 for s in seq])
        ids = torch.randint(0, V, (T,), generator=g, dtype=torch.int32)
        w = torch.randn(3, 5, generator=g)
        steps.append({
            "args": [x, positions, ids, post, res, residual], "kwargs": {},
            "out": (branch, out_res, post2, res2),
            "extra": {"seq_lens": torch.tensor(seq, dtype=torch.int32)},
            "boundaries": {
                "mhc": [{"args": [x, residual, post, res, w], "kwargs": {},
                         "out": (F.to(torch.bfloat16), torch.rand(T, S, 1, generator=g), _colstoch(g, (T, S, S)),
                                 x)},
                        {"args": [attn.to(torch.bfloat16), F.to(torch.bfloat16), post2, res2, w], "kwargs": {},
                         "out": (out_res, post2, res2, normed)}],
                "ffn": [{"args": [normed, ids], "kwargs": {}, "out": branch}],
            }})
    return steps


def _write_task(root, steps, params):
    task = os.path.join(root, "layers", "hc_task")
    for d in ("reference_io", "layer_weights"):
        os.makedirs(os.path.join(task, d), exist_ok=True)
    torch.save({"layer": "m:L", "boundaries": ["mhc", "ffn"], "steps": steps},
               os.path.join(task, "reference_io", "rank0.pt"))
    torch.save({"params": params, "buffers": {}, "attrs": {}, "deep": {}},
               os.path.join(task, "layer_weights", "rank0.pt"))
    loaded = {"params": {n: [list(t.shape), str(t.dtype).replace("torch.", "")] for n, t in params.items()}}
    return task, loaded


# ---------------------------------------------------------------------------------------------------------
# b4: roles and draw policies
# ---------------------------------------------------------------------------------------------------------

@unittest.skipUnless(HAVE_TORCH, "torch")
class IoRolesTest(unittest.TestCase):
    def setUp(self):
        self.steps = _hc_steps()
        self.io = FL.io_roles(NAMES, self.steps)

    def test_roles(self):
        a = {r["name"]: r for r in self.io["args"]}
        self.assertEqual((a["positions"]["role"], a["positions"]["sub"]), ("context", "positions"))
        self.assertEqual((a["input_ids"]["role"], a["input_ids"]["sub"]), ("context", "ids"))
        # outputs paired in order among the same shape / dtype
        self.assertEqual([o["arg"] for o in self.io["outputs"]], [0, 5, 3, 4])
        self.assertEqual({n: a[n]["out"] for n in ("x", "residual", "post_mix", "res_mix")},
                         {"x": 0, "residual": 1, "post_mix": 2, "res_mix": 3})
        self.assertTrue(all(a[n]["role"] == "carried" for n in ("x", "residual", "post_mix", "res_mix")))

    def test_draw_policies(self):
        a = {r["name"]: r["draw"] for r in self.io["args"] if r["role"] == "carried"}
        self.assertEqual(a["x"], {"kind": "gauss"})
        self.assertEqual(a["residual"], {"kind": "gauss"})
        self.assertEqual(a["post_mix"]["kind"], "resample")
        self.assertNotIn("sum_dim", a["post_mix"])
        self.assertEqual((a["res_mix"]["kind"], a["res_mix"]["sum_dim"]), ("resample", -2))

    def test_none_and_ids_that_happen_to_look_like_positions_in_one_step(self):
        steps = _hc_steps(n=3)
        for s in steps:
            s["args"] = s["args"][:5] + [None]
        steps[0]["args"][2] = steps[0]["args"][1].to(torch.int32)     # ids = positions in one step only
        io = FL.io_roles(NAMES, steps)
        self.assertIsNone(io)          # the residual output has no arg to pair with: not this IO
        steps = _hc_steps(n=3)
        steps[0]["args"][2] = steps[0]["args"][1].clone()
        a = {r["name"]: r for r in FL.io_roles(NAMES, steps)["args"]}
        self.assertEqual(a["input_ids"]["sub"], "ids")

    def test_output_without_a_partner_is_not_this_form(self):
        class Lay:
            def forward(self, positions, x):
                pass
        steps = [{"args": [torch.tensor([3]), torch.randn(1, 4)], "out": (torch.randn(1, 8),),
                  "extra": {"seq_lens": torch.tensor([4])}}]
        self.assertIsNone(FL.compare_spec("/nonexistent", Lay, steps, {}, {}))


# ---------------------------------------------------------------------------------------------------------
# b5: the carried compare spec and rule
# ---------------------------------------------------------------------------------------------------------

@unittest.skipUnless(HAVE_TORCH, "torch")
class CarriedSpecTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.root)

    def test_stream_is_an_increment_of_the_fold_and_the_rest_own(self):
        steps = _hc_steps()
        spec = FL.compare_spec("/nonexistent", HcLayerSig, steps, {}, {})
        self.assertEqual(spec["form"], "carried")
        rules = [o["rule"] for o in spec["outputs"]]
        self.assertEqual(rules, ["own", "increment", "own", "own"])
        self.assertEqual(spec["outputs"][1]["base"], {"module": "mhc", "call": 0, "out": 0})
        self.assertLess(spec["outputs"][1]["ratio"], FL.INC_MAX)
        self.assertEqual([o["unit"] for o in spec["outputs"]], [2.0 ** -8, 2.0 ** -8, 2.0 ** -24, 2.0 ** -24])
        self.assertNotIn("router", spec)
        self.assertEqual([a["name"] for a in spec["io"]["args"]], NAMES)

    def test_hidden_states_residual_names_with_four_outputs_are_carried(self):
        """An mHC decoder layer named like the classic IO (positions, hidden_states, residual, post, comb) whose
        call returns four carried streams: the carried form (it was None: no compare, no router near-tie
        handling). The classic two-output layer keeps decoder_residual."""
        class GlmLike(object):
            def forward(self, hidden_states, positions, input_ids, post=None, comb=None, residual=None):
                raise NotImplementedError
        spec = FL.compare_spec("/nonexistent", GlmLike, _hc_steps(), {}, {})
        self.assertEqual(spec["form"], "carried")
        self.assertEqual([o["rule"] for o in spec["outputs"]], ["own", "increment", "own", "own"])
        self.assertEqual([a["name"] for a in spec["io"]["args"]],
                         ["hidden_states", "positions", "input_ids", "post", "comb", "residual"])

    def test_no_fold_captured_falls_back_to_the_paired_arg(self):
        steps = _hc_steps(attn_scale=0.05)
        for s in steps:
            s["boundaries"].pop("mhc")
            x, _, _, post, res, residual = s["args"]
            s["args"][4] = torch.eye(S).expand(T, S, S).contiguous()      # identity mix: residual = stream
            s["args"][3] = post * 0
            s["out"] = (s["out"][0], (residual.float() + 0.05 * torch.randn(T, S, H)).to(torch.bfloat16),
                        s["out"][2], s["out"][3])
        spec = FL.compare_spec("/nonexistent", HcLayerSig, steps, {}, {})
        self.assertEqual(spec["outputs"][1]["rule"], "increment")
        self.assertEqual(spec["outputs"][1]["base"], {"arg": 5})

    def test_a_recomputed_small_output_is_not_judged_as_an_increment(self):
        steps = _hc_steps()
        for s in steps:      # res_mix out = res_mix in + a hair: close, but not the stream
            s["out"] = (s["out"][0], s["out"][1], s["out"][2], s["args"][4] * 1.001)
        spec = FL.compare_spec("/nonexistent", HcLayerSig, steps, {}, {})
        self.assertEqual(spec["outputs"][3]["rule"], "own")
        self.assertLess(spec["outputs"][3]["ratio"], 0.01)

    def test_a_large_stream_change_is_not_judged_as_an_increment(self):
        """The stream output is an increment only when its median ratio is below INC_MAX and every ratio below 1."""
        spec = FL.compare_spec("/nonexistent", HcLayerSig, _hc_steps(attn_scale=8.0), {}, {})
        o = spec["outputs"][1]
        self.assertGreaterEqual(o["ratio"], FL.INC_MAX)
        self.assertEqual(o["rule"], "own")
        self.assertNotIn("base", o)
        steps = _hc_steps()
        F = steps[2]["boundaries"]["mhc"][0]["out"][0]
        steps[2]["out"] = (steps[2]["out"][0], (-F.float()).to(torch.bfloat16)) + tuple(steps[2]["out"][2:])
        o = FL.compare_spec("/nonexistent", HcLayerSig, steps, {}, {})["outputs"][1]
        self.assertLess(o["ratio"], FL.INC_MAX)          # the median is small ...
        self.assertGreaterEqual(o["ratio_max"], 1.0)     # ... one step is not
        self.assertEqual(o["rule"], "own")

    def test_router_branch_and_tie(self):
        g = torch.Generator().manual_seed(9)
        w = torch.randn(E, H, generator=g).to(torch.bfloat16)
        bias = 0.1 * torch.randn(E, generator=g)
        steps = _hc_steps()
        task, loaded = _write_task(self.root, steps, {"ffn.gate.weight": w, "ffn.gate.e_score_correction_bias": bias})
        cfg = {"num_experts_per_tok": K, "scoring_func": "sqrtsoftplus"}
        spec = FL.compare_spec(task, HcLayerSig, steps, loaded, cfg)
        self.assertEqual(spec["branch"], 0)
        r = spec["router"]
        self.assertEqual((r["module"], r["input_boundary"], r["bias"], r["scoring"]),
                         ("ffn.gate", "ffn", "ffn.gate.e_score_correction_bias", "sqrtsoftplus"))
        self.assertGreater(r["tie_rel"], 0)

    def test_table_routed_router_has_no_tie_logic(self):
        g = torch.Generator().manual_seed(9)
        params = {"ffn.gate.weight": torch.randn(E, H, generator=g).to(torch.bfloat16),
                  "ffn.gate.tid2eid": torch.randint(0, E, (V, K), generator=g, dtype=torch.int32)}
        steps = _hc_steps()
        task, loaded = _write_task(self.root, steps, params)
        cfg = {"num_experts_per_tok": K, "scoring_func": "sqrtsoftplus"}
        self.assertIsNone(FL.router_spec(loaded, cfg, H))
        spec = FL.compare_spec(task, HcLayerSig, steps, loaded, cfg)
        self.assertNotIn("router", spec)
        self.assertNotIn("branch", spec)


@unittest.skipUnless(HAVE_TORCH, "torch")
class CarriedErrTest(unittest.TestCase):
    def setUp(self):
        self.steps = _hc_steps(n=2)
        self.spec = FL.compare_spec("/nonexistent", HcLayerSig, self.steps, {}, {})
        self.spec.pop("io")
        s = self.steps[0]
        self.ref = list(s["out"])
        self.F = s["boundaries"]["mhc"][0]["out"][0].float()
        self.aux = (self.F, torch.full((T,), float("nan")), torch.full((T, H), float("nan")))

    def err(self, out, aux=None, spec=None, tie_rel=0.0):
        return LC.carried_err(out, self.ref, aux or self.aux, spec or self.spec, tie_rel=tie_rel)[0]

    def _stream(self, f):
        o = list(self.ref)
        o[1] = (self.F + f * (self.ref[1].float() - self.F)).to(torch.bfloat16)
        return o

    def test_identity_and_one_ulp(self):
        self.assertEqual(self.err(self.ref), 0.0)
        o = list(self.ref)
        bump = self.ref[1].clone().view(torch.int16)
        bump += 1                                                         # one bf16 ulp up everywhere
        o[1] = bump.view(torch.bfloat16)
        self.assertLessEqual(self.err(o), 1e-12)

    def test_the_layers_part_of_the_stream_is_judged_on_its_own_size(self):
        self.assertGreater(self.err(self._stream(1.10)), 0.05)
        self.assertLess(self.err(self._stream(1.10)), 0.15)
        self.assertLess(self.err(self._stream(1.005)), 0.02)

    def test_the_increment_is_measured_from_the_base(self):
        """ref = F + inc with |inc| ~ 0.1 |F|: a 6% error in the increment is 3x tol against the base F, but
        ~0.3% of the stream judged on its own size."""
        g = torch.Generator().manual_seed(4)
        F = torch.randn(T, S, H, generator=g)
        inc = 0.1 * torch.randn(T, S, H, generator=g)
        ref, cand = [F + inc], [F + 1.06 * inc]
        spec = {"outputs": [{"rule": "increment", "unit": 2.0 ** -24}]}
        aux = (F, torch.full((T,), float("nan")), torch.full((T, H), float("nan")))
        e = LC.carried_err(cand, ref, aux, spec)[0]
        self.assertGreater(e, 0.04)
        self.assertLess(e, 0.08)
        own = LC.carried_err(cand, ref, aux, {"outputs": [{"rule": "own", "unit": 2.0 ** -24}]})[0]
        self.assertLess(own, 0.02)                       # what judging without the base would let through
        self.assertEqual(LC.carried_err(ref, ref, aux, spec)[0], 0.0)

    def test_generic_control_shapes(self):
        scaled = [(t.float() * 1.08).to(t.dtype) for t in self.ref]
        self.assertGreater(self.err(scaled), 0.02)
        stale = list(self.steps[1]["out"])
        self.assertGreater(self.err(stale), 1.0)
        own = [(t.float() * 1.002).to(t.dtype) if k != 1 else t for k, t in enumerate(self.ref)]
        self.assertLess(self.err(own), 0.02)
        b = list(self.ref)
        b[0] = (b[0].float() * 1.05).to(torch.bfloat16)
        self.assertGreater(self.err(b), 0.02)
        m = list(self.ref)
        m[3] = m[3].clone()
        m[3][0, 0, 0] *= 1.5
        self.assertGreater(self.err(m), 0.02)

    def test_bad_shapes_and_nonfinite(self):
        o = list(self.ref)
        o[2] = o[2].clone()
        o[2][0, 0, 0] = float("nan")
        self.assertTrue(math.isinf(self.err(o)))
        self.assertTrue(math.isinf(self.err(self.ref[:3])))
        self.assertTrue(math.isinf(self.err(self.ref, aux=(self.F[:1],) + self.aux[1:])))

    def test_branch_ties(self):
        spec = dict(self.spec, branch=0)
        wrong = list(self.ref)
        wrong[0] = self.ref[0].clone()
        wrong[0][1] = (wrong[0][1].float() * 2).to(torch.bfloat16)
        gaps = torch.tensor([1.0, 0.0])                                  # token 1 near a tie
        alt = torch.full((T, H), float("nan"))
        self.assertGreater(self.err(wrong, spec=spec), 0.5)                # no tie handling: fails
        e, skipped = LC.carried_err(wrong, self.ref, (self.F, gaps, alt), spec, tie_rel=0.01)
        self.assertEqual((e, skipped), (0.0, 1))                           # tied, no alternative: skipped
        alt[1] = wrong[0][1].float()
        e, skipped = LC.carried_err(wrong, self.ref, (self.F, gaps, alt), spec, tie_rel=0.01)
        self.assertEqual((e, skipped), (0.0, 0))                           # the alternative routing matches

    def test_make_correct(self):
        h = types.SimpleNamespace(flatten_outputs=lambda o: [t for t in o],
                                  correct=lambda out, ref, tol: ("orig", len(out), len(ref)))
        spec = dict(self.spec, form="carried")
        c = LC.make_correct(h, spec)
        full = tuple(self.ref) + self.aux
        self.assertEqual(c(full, full, 0.02), (True, 0.0))
        ok, e = c(tuple(self._stream(1.1)) + self.aux, tuple(self.ref), 0.02)   # aux from the output
        self.assertFalse(ok)
        self.assertGreater(e, 0.05)
        bad_aux = (self.ref[1].float() * 0 + 1e9,) + self.aux[1:]
        ok, _ = c(tuple(self.ref) + bad_aux, full, 0.02)                    # the reference's aux wins
        self.assertTrue(ok)
        self.assertEqual(c(tuple(self.ref), tuple(self.ref), 0.02), ("orig", 4, 4))
        dec = LC.make_correct(h, {"form": "decoder_residual"})
        self.assertNotEqual(dec.__code__, c.__code__)


# ---------------------------------------------------------------------------------------------------------
# b4 / b5 replay side: DecoderCases with meta.io
# ---------------------------------------------------------------------------------------------------------

class _Mhc(torch.nn.Module if HAVE_TORCH else object):
    def forward(self, x, residual, post, res, w):
        F = _fold(x, residual, post, res).to(torch.bfloat16)
        return F, post, res, F.float().mean(1).to(torch.bfloat16)


class _Ffn(torch.nn.Module if HAVE_TORCH else object):
    def forward(self, x, ids):
        return (0.5 * x.float()).to(torch.bfloat16)


class HcLayer(torch.nn.Module if HAVE_TORCH else object):
    """A runnable toy of the fake capture's layer (CPU)."""

    def __init__(self, fold=True):
        super().__init__()
        self.mhc = _Mhc() if fold else None
        self.ffn = _Ffn()
        self.w = torch.zeros(3, 5)
        self.calls = []

    def forward(self, x, positions, input_ids, post_mix=None, res_mix=None, residual=None):
        self.calls.append((positions.clone(), input_ids.clone()))
        if self.mhc is not None:
            F, _, _, normed = self.mhc(x, residual, post_mix, res_mix, self.w)
        else:
            F = _fold(x, residual, post_mix, res_mix).to(torch.bfloat16)
        attn = 0.1 * F.float().mean(1)
        out_res = (F.float() + attn[:, None, :]).to(torch.bfloat16)
        post2 = torch.sigmoid(out_res.float().mean(-1, keepdim=True))
        res2 = torch.softmax(out_res.float()[..., :S], -2)
        if self.mhc is not None:
            _, _, _, normed2 = self.mhc(attn.to(torch.bfloat16), out_res, post2, res2, self.w)
        else:
            normed2 = out_res.float().mean(1).to(torch.bfloat16)
        return self.ffn(normed2, input_ids), out_res, post2, res2


class _Env:
    def __init__(self, steps, layer):
        self.ref = {"steps": steps}
        self.device = torch.device("cpu")
        self.layer = layer
        self.fresh = []

    def forward(self, kv, *a, **kw):
        return self.layer(*a, **kw)

    def fresh_kv(self, seq_lens, bs, page_shape, bps, *, cache=None, seed=None):
        self.fresh.append(list(seq_lens))
        return CV.DecodeKV(torch.zeros(2), None, None, torch.tensor(seq_lens))


def _dc(steps, layer, meta):
    dc = CV.DecoderCases("/nonexistent", target="m:L", prefix="p", contexts=[100], widths=[T], slack=100)
    dc.env = _Env(steps, layer)
    cmp = meta.get("compare") or {}
    dc.compare = cmp if cmp.get("form") in ("decoder_residual", "carried") else None
    dc.io = meta.get("io") if cmp.get("form") == "carried" else None
    dc.stream_taps = dc._stream_taps(layer)
    dc.kv = lambda step, cache=None, pages=True: "KV"
    return dc


def _meta(steps):
    spec = FL.compare_spec("/nonexistent", HcLayerSig, steps, {}, {})
    io = spec.pop("io")
    return {"compare": spec, "io": io}


@unittest.skipUnless(HAVE_TORCH, "torch")
class DrawTest(unittest.TestCase):
    def setUp(self):
        self.steps = _hc_steps(n=6)
        self.meta = _meta(self.steps)
        self.dc = _dc(self.steps, HcLayer(), self.meta)

    def test_only_carried_floats_are_redrawn_with_their_invariants(self):
        s = self.steps[0]
        a, kw, kv = self.dc.random_args(s, torch.Generator().manual_seed(11))
        self.assertEqual(kv, "KV")
        x, pos, ids, post, res, residual = a
        self.assertTrue(torch.equal(pos, s["args"][1]))
        self.assertTrue(torch.equal(ids, s["args"][2]))               # token ids never redrawn
        for j in (0, 3, 4, 5):
            self.assertFalse(torch.equal(a[j], s["args"][j]))
            self.assertEqual((a[j].shape, a[j].dtype), (s["args"][j].shape, s["args"][j].dtype))
        self.assertGreaterEqual(float(post.min()), 0.0)
        self.assertGreaterEqual(float(res.min()), 0.0)
        self.assertTrue(torch.allclose(res.sum(-2), torch.ones(T, S), atol=1e-5))
        # per-stream scale kept (streams 0.1 / 1 / 3 / 0.5)
        rms = residual.float().pow(2).mean(-1).sqrt()
        want = s["args"][5].float().pow(2).mean(-1).sqrt()
        self.assertTrue(bool(((rms / want) > 0.4).all() and ((rms / want) < 2.5).all()), (rms, want))
        self.assertGreater(float(rms[:, 2].min()) / float(rms[:, 0].max()), 5)

    def test_a_context_float_arg_is_kept_as_captured(self):
        steps = _hc_steps(n=3)
        for s in steps:
            s["args"].append(torch.randn(T, 3))           # a float input no output replaces
        meta = _meta(_hc_steps(n=3))
        meta["io"] = dict(meta["io"], args=meta["io"]["args"] + [
            {"index": 6, "name": "scale", "role": "context", "sub": "float"}])
        dc = _dc(steps, HcLayer(), meta)
        a = dc.random_args(steps[0], torch.Generator().manual_seed(11))[0]
        self.assertTrue(torch.equal(a[6], steps[0]["args"][6]))
        self.assertFalse(torch.equal(a[0], steps[0]["args"][0]))

    def test_seeds(self):
        s = self.steps[0]
        a1 = self.dc.random_args(s, torch.Generator().manual_seed(11))[0]
        a2 = self.dc.random_args(s, torch.Generator().manual_seed(11))[0]
        a3 = self.dc.random_args(s, torch.Generator().manual_seed(12))[0]
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(a1, a2)))
        self.assertFalse(any(torch.equal(x, y) for x, y in zip(a1, a3) if x.is_floating_point()))

    def test_fresh_sequence_rewrites_only_positions(self):
        for s in self.steps:     # the single-cache path: a kv_window record
            s["extra"] = {"block_size": 4, "kv_block_dim": 0, "slot_mapping": torch.tensor([0] * T),
                          "kv_window": [{"seq_len": 100 + 7 * t, "first_block": 0, "block_ids": [],
                                         "pages": torch.zeros(1, 4, 2)} for t in range(T)]}
        for s in self.steps:
            s["args"][1] = torch.tensor([kw["seq_len"] - 1 for kw in s["extra"]["kv_window"]])
        self.dc.fresh_steps = 5
        fresh = self.dc.fresh_sequence()
        self.assertEqual(len(fresh), 5)
        s = self.steps[0]
        for t, c in enumerate(fresh, 1):
            a = c["args"][0]
            self.assertTrue(torch.equal(a[1], torch.full_like(s["args"][1], t - 1)))
            self.assertTrue(torch.equal(a[2], s["args"][2]))          # input_ids kept

    def test_fresh_multi_rewrites_only_positions(self):
        class MEnv(_Env):
            caches = [types.SimpleNamespace(geom=None)]

            def cache_records(self, extra):
                return {"c": {"kv_window": [{}] * T}}

            def fresh_multi_kv(self, seq_lens, n, recs):
                return "MKV"
        self.dc.env = MEnv(self.steps, HcLayer())
        self.dc.sigs = lambda: [("w2_ctx100", T, 100, [0])]
        self.dc.fresh_steps = 3
        fresh = self.dc.fresh_sequence()
        s = self.steps[0]
        self.assertEqual([int(c["args"][0][1][0]) for c in fresh], [0, 1, 2])
        self.assertTrue(all(torch.equal(c["args"][0][2], s["args"][2]) for c in fresh))


def _classic_dc(steps):
    """DecoderCases as a classic (no meta.io) task sees it, through the pre-T6b API only."""
    dc = CV.DecoderCases("/nonexistent", target="m:L", prefix="p", contexts=[100], widths=[T], slack=100)
    dc.env = _Env(steps, HcLayer())
    dc.kv = lambda step, cache=None, pages=True: "KV"
    return dc


@unittest.skipUnless(HAVE_TORCH, "torch")
class ClassicUnchangedTest(unittest.TestCase):
    """Without meta.io the draws and the fresh positions are the old ones (passes before and after T6b)."""

    def test_draws(self):
        steps = _hc_steps(n=3)
        dc = _classic_dc(steps)
        s = steps[0]
        a = dc.random_args(s, torch.Generator().manual_seed(5))[0]
        g = torch.Generator().manual_seed(5)
        for t, got in zip(s["args"], a):
            if not t.is_floating_point():
                self.assertTrue(torch.equal(got, t))
                continue
            rms = float(t.float().pow(2).mean().sqrt())
            want = (torch.randn(tuple(t.shape), generator=g, dtype=torch.float32) * max(rms, 1e-3)).to(t.dtype)
            self.assertTrue(torch.equal(got, want))

    def test_fresh_rewrites_every_int_of_batch_width(self):
        steps = _hc_steps(n=3)
        for s in steps:
            s["extra"] = {"block_size": 4, "kv_block_dim": 0, "slot_mapping": torch.tensor([0] * T),
                          "kv_window": [{"seq_len": 100 + 7 * t, "first_block": 0, "block_ids": [],
                                         "pages": torch.zeros(1, 4, 2)} for t in range(T)]}
        dc = _classic_dc(steps)
        dc.fresh_steps = 2
        a = dc.fresh_sequence()[1]["args"][0]
        self.assertTrue(torch.equal(a[1], torch.full_like(steps[0]["args"][1], 1)))
        self.assertTrue(torch.equal(a[2], torch.full_like(steps[0]["args"][2], 1)))

    def test_decoder_control_text(self):
        import verify_freeze as VF
        src = VF.render_control("within_tol", "/x/mk_adapter.py", "MkL", 0.05, "/x/layer_capture.py", decoder=True)
        self.assertIn("CONTROL, TOL, DECODER = 'within_tol', 0.05, True\n", src)
        self.assertIn("            return type(out)([_map(out[0], f)] + list(out[1:]))\n", src)
        self.assertNotIn("OWN", src)


@unittest.skipUnless(HAVE_TORCH, "torch")
class CompareCallTest(unittest.TestCase):
    def setUp(self):
        self.steps = _hc_steps(n=4)
        self.meta = _meta(self.steps)

    def _args(self, dc, seed=3):
        return dc.random_args(self.steps[0], torch.Generator().manual_seed(seed))

    def test_bases_from_the_native_fold(self):
        dc = _dc(self.steps, HcLayer(), self.meta)
        args = self._args(dc)
        out = dc.compare_call(args)
        self.assertEqual(len(out), 4 + 1 + 2)
        x, _, _, post, res, residual = args[0]
        want = _fold(x, residual, post, res).to(torch.bfloat16).float()
        self.assertTrue(torch.equal(out[4], want))                    # the fold's call 0, not call 1
        self.assertTrue(bool(out[5].isnan().all()) and out[5].shape == (T,))
        self.assertTrue(bool(out[6].isnan().all()) and out[6].shape == out[0].shape)
        h = types.SimpleNamespace(flatten_outputs=lambda o: list(o), correct=None)
        c = LC.make_correct(h, self.meta["compare"])
        self.assertEqual(c(out, dc.compare_call(args), 0.02), (True, 0.0))

    def test_a_candidate_without_the_fold_uses_the_paired_input(self):
        dc = _dc(self.steps, HcLayer(fold=False), self.meta)
        self.assertEqual(dc.stream_taps, {})
        args = self._args(dc)
        out = dc.compare_call(args)
        self.assertTrue(torch.equal(out[4], args[0][5].float()))

    def test_a_fold_skipped_on_a_later_call_falls_back_to_the_paired_input(self):
        """The tap's buffer from an earlier call is stale: a call that does not run the fold uses the input."""
        layer = HcLayer()
        dc = _dc(self.steps, layer, self.meta)
        args = self._args(dc)
        dc.compare_call(args)                             # the fold ran: the tap holds its output
        layer.mhc = None                                  # same module object stays hooked, no longer called
        args2 = self._args(dc, seed=4)
        out = dc.compare_call(args2)
        self.assertTrue(torch.equal(out[4], args2[0][5].float()))

    def test_alt_branch_reads_the_branch_output(self):
        import contextlib
        dc = _dc(self.steps, HcLayer(), self.meta)
        dc.compare = dict(self.meta["compare"], branch=2, router={"tie_rel": 0.5})
        n = T
        outs = (torch.zeros(n, 3), torch.ones(n, 3), torch.full((n, 3), 7.0))
        dc.tap = types.SimpleNamespace(grouped=False, buf=torch.zeros(1), bias=None, boundary=lambda m: None,
                                       exchanged=lambda group, bnd: contextlib.nullcontext())
        dc.call = lambda args: outs
        branch = torch.full((n, 3), 2.0)
        alt = dc._alt_branch("ARGS", branch, torch.tensor([0.1, 1.0]))
        self.assertTrue(torch.equal(alt[0], torch.full((3,), 7.0)))   # tied token: output 2, not output 0
        self.assertTrue(bool(alt[1].isnan().all()))

    def test_replay_reads_back_the_bases(self):
        dc = _dc(self.steps, HcLayer(), self.meta)
        dc.sigs = lambda: [("w2_ctx100", T, 100, [0])]
        r = dc.replay(None, None)
        self.assertEqual(len(r["cases"]), dc.replay_draws)
        r["fill"](r["cases"][1])
        r["run"]()
        got = r["read_out"]()
        self.assertEqual(len(got), 7)
        g = torch.Generator().manual_seed(201)
        a = dc.random_args(self.steps[0], g)[0]
        self.assertTrue(torch.equal(got[4], _fold(a[0], a[5], a[3], a[4]).to(torch.bfloat16).float()))


# ---------------------------------------------------------------------------------------------------------
# b6: controls
# ---------------------------------------------------------------------------------------------------------

class RoutingTableAndNumericsTest(unittest.TestCase):
    def test_routing_table_shape(self):
        self.assertEqual(FL.routing_table({"ffn.gate.tid2eid": [[V, K], "int32"]}, "ffn.gate"), "ffn.gate.tid2eid")
        for entry in ([[K, V], "int32"], [[V, V], "int32"], [[V], "int32"], [[V, K, 1], "int32"],
                      [[V, K], "float32"], [[V, 0], "int32"]):
            self.assertIsNone(FL.routing_table({"ffn.gate.t": entry}, "ffn.gate"), entry)
        self.assertIsNone(FL.routing_table({"ffn.other.t": [[V, K], "int32"]}, "ffn.gate"))

    def test_numerics_dropped_when_the_io_roles_change(self):
        old = {"numerics": {"x": 1}, "tol": 0.02, "compare": {"form": "carried"}, "io": {"args": [1]}}
        self.assertTrue(FL.keeps_numerics(old, dict(old)))
        self.assertFalse(FL.keeps_numerics(old, dict(old, io={"args": [2]})))
        self.assertFalse(FL.keeps_numerics(old, dict(old, tol=0.03)))
        self.assertFalse(FL.keeps_numerics(old, dict(old, compare={"form": "decoder_residual"})))
        self.assertFalse(FL.keeps_numerics(dict(old, numerics=None), dict(old)))


class PlanControlsTest(unittest.TestCase):
    BASE = {"attn_norm.weight": [[H], "bfloat16"], "ffn_norm.weight": [[H], "bfloat16"],
            "attn.attn_sink": [[4], "float32"], "ffn.gate.weight": [[E, H], "bfloat16"],
            "hc_attn_fn": [[24, 64], "float32"]}

    def test_names(self):
        plan = FL.plan_controls({"params": self.BASE}, "fp8", 4, True)
        self.assertEqual({n: c.get("path") for n, c in plan.items()},
                         {"skip_all_reduce": None, "scale_attn_norm": "attn_norm.weight",
                          "scale_ffn_norm": "ffn_norm.weight", "wrong_experts": "ffn.gate.weight",
                          "drop_attention_sink": "attn.attn_sink"})

    def test_table_routed_router_rolls_the_table(self):
        params = dict(self.BASE, **{"ffn.gate.tid2eid": [[V, K], "int32"]})
        c = FL.plan_controls({"params": params}, "fp8", 4, True)["wrong_experts"]
        self.assertEqual((c["kind"], c["path"]), ("roll_rows", "ffn.gate.tid2eid"))
        self.assertIn("id -> experts", c["bug"])


@unittest.skipUnless(HAVE_TORCH, "torch")
class WithinTolControlTest(unittest.TestCase):
    def setUp(self):
        import verify_freeze as VF
        self.VF = VF
        self.d = tempfile.mkdtemp()
        self.orig = os.path.join(self.d, "mk_adapter.py")
        with open(self.orig, "w") as fh:
            fh.write(textwrap.dedent('''
                import torch
                class MkL(torch.nn.Module):
                    def forward(self, x):
                        return x * 1.0, x * 2.0, x * 3.0
            '''))

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def _cls(self, name, **kw):
        src = self.VF.render_control(name, self.orig, "MkL", 0.05, os.path.join(_SCRIPTS, "layer_capture.py"), **kw)
        mod = types.ModuleType(f"ctl_{name}")
        exec(compile(src, name, "exec"), mod.__dict__)
        return mod.MkL(), src

    def test_carried_scales_only_the_own_outputs(self):
        meta = {"compare": {"form": "carried", "outputs": [{"rule": "own"}, {"rule": "increment"}, {"rule": "own"}]}}
        own = self.VF.own_outputs(meta)
        self.assertEqual(own, [0, 2])
        m, _ = self._cls("within_tol", own=own)
        x = torch.ones(3)
        a, b, c = m(x)
        self.assertTrue(torch.allclose(a, x * 1.005) and torch.equal(b, x * 2) and torch.allclose(c, x * 3 * 1.005))
        m, _ = self._cls("within_tol", own=own, multi_cache=True)
        self.assertTrue(torch.equal(m(x)[1], x * 2))

    def test_other_forms_render_as_before(self):
        self.assertIsNone(self.VF.own_outputs({"compare": {"form": "decoder_residual"}}))
        self.assertIsNone(self.VF.own_outputs({}))
        m, _ = self._cls("within_tol", decoder=True)
        a, b, c = m(torch.ones(3))
        self.assertTrue(torch.allclose(a, torch.ones(3) * 1.005) and torch.equal(b, torch.ones(3) * 2))


@unittest.skipUnless(HAVE_TORCH, "torch")
class HarnessInstallsCarriedCorrectTest(unittest.TestCase):
    def test_rank_setup(self):
        d = tempfile.mkdtemp()
        try:
            shutil.copy(os.path.join(_SCRIPTS, "layer_compare.py"), d)
            with open(os.path.join(d, "harness_lib.py"), "w") as fh:
                fh.write("def _torch():\n    import torch\n    return torch\n"
                         "def correct(out, ref, tol):\n    return 'orig'\n"
                         "def flatten_outputs(o):\n    return list(o)\n")
            with open(os.path.join(d, "cases.py"), "w") as fh:
                fh.write("def setup(h, meta, rank, world):\n    pass\n")
            steps = _hc_steps(n=2)
            spec = FL.compare_spec("/nonexistent", HcLayerSig, steps, {}, {})
            io = spec.pop("io")
            with open(os.path.join(d, "meta.json"), "w") as fh:
                json.dump({"compare": spec, "io": io}, fh)
            spec_ = importlib.util.spec_from_file_location("mp_harness_t", os.path.join(_SCRIPTS, "mp_harness.py"))
            mp = importlib.util.module_from_spec(spec_)
            saved_path = list(sys.path)     # mp_harness drops its own directory from sys.path on import
            try:
                spec_.loader.exec_module(mp)
            finally:
                sys.path[:] = saved_path
            old = {k: os.environ.get(k) for k in ("RANK", "WORLD_SIZE")}
            os.environ.update(RANK="0", WORLD_SIZE="1")
            try:
                r = mp._Rank(d)
            finally:
                for k, v in old.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
            s = steps[0]
            full = tuple(s["out"]) + (s["boundaries"]["mhc"][0]["out"][0].float(), torch.full((T,), float("nan")),
                                      torch.full((T, H), float("nan")))
            self.assertEqual(r.h.correct(full, full, 0.02), (True, 0.0))
        finally:
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
