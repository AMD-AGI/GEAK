"""CPU tests of the O2 runnable draft of the stream-mixing residual stages (contract_ref_emit_hc) on synthetic
facts (hc_mult 2, 3 Sinkhorn iterations, hidden 8): the generated stage function equals the direct
``ref_stage_lib`` calls the backend table's ref parameters describe; the native replays the captured call with
the layer's tensors; any missing / disagreeing fact keeps the stub; the assembled file runs its check on a fake
session; with no family the stub file is byte-identical to the pre-O2 stub."""

import copy
import json
import os
import shutil
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

import torch  # noqa: E402

import contract_draft as CD  # noqa: E402
import contract_ref_emit as RE  # noqa: E402
import contract_ref_emit_hc  # noqa: E402,F401  (registers the family)
import ref_stage_lib as L  # noqa: E402

N, H, ITERS, EPS, POST = 2, 8, 3, 1e-6, 2.0
CALL_ARGS = ["x", "residual", "post_mix", "res_mix", "fn", "scale", "base", "rms_eps", "pre_eps", "sinkhorn_eps",
             "post_mult", "iters"]


def _t(shape, dtype):
    return {"shape": list(shape), "dtype": dtype}


def _stage():
    return {"id": "hc_attn", "tp": 1, "native_op": "stream mix",
            "inputs": [{"name": "x", "dtype": "bf16"}, {"name": "residual", "dtype": "bf16"},
                       {"name": "post_mix", "dtype": "fp32"}, {"name": "res_mix", "dtype": "fp32"}],
            "outputs": [{"name": "residual1", "dtype": "bf16"}, {"name": "post_mix1", "dtype": "fp32"},
                        {"name": "res_mix1", "dtype": "fp32"}, {"name": "ln1_out", "dtype": "bf16"}],
            "weights": ["hc_attn_fn", "hc_attn_base", "hc_attn_scale", "attn_norm.weight"]}


def _call(iters=ITERS, post=POST, norm=True):
    c = {"args": [_t([1, H], "bfloat16"), _t([1, N, H], "bfloat16"), _t([1, N, 1], "float32"),
                  _t([1, N, N], "float32"), _t([2 * N + N * N, N * H], "float32"), _t([3], "float32"),
                  _t([2 * N + N * N], "float32"), EPS, EPS, EPS, post, iters],
         "kwargs": {"norm_weight": _t([H], "bfloat16"), "norm_eps": EPS} if norm else {},
         "out": [_t([1, N, H], "bfloat16"), _t([1, N, 1], "float32"), _t([1, N, N], "float32"),
                 _t([1, H], "bfloat16")]}
    return c


def _facts(**kw):
    f = {"hc_mult": N, "hc_sinkhorn_iters": ITERS, "hc_eps": EPS, "eps": EPS, "hidden": H, "gfx": "gfx942",
         "widths": [1], "tp": 1, "capture_args": {"mhc_fused_post_pre": [_call()]},
         "_captured_boundary": lambda role: "mhc_fused_post_pre" if role == "hc_post_pre" else role}
    f.update(kw)
    return f


SPECS = {"hc_attn": {"recipe": "hc_stream_attn", "native": [["aiter_mhc", "hc_post_pre"]],
                     "ref_weights": {"fn": "hc.attn_fn", "base": "hc.attn_base", "scale": "hc.attn_scale",
                                     "norm_weight": "input_layernorm"}}}
CHECKS = [{"name": "hc_attn", "stages": ["hc_attn"], "boundary": "hc_post_pre", "call": 0}]


def _weights(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"hc_attn_fn": torch.randn(2 * N + N * N, N * H, generator=g) * 0.1,
            "hc_attn_scale": torch.rand(3, generator=g) + 0.5,
            "hc_attn_base": torch.randn(2 * N + N * N, generator=g) * 0.1,
            "attn_norm.weight": (torch.rand(H, generator=g) + 0.5).to(torch.bfloat16)}


def _inputs(seed=1):
    g = torch.Generator().manual_seed(seed)
    comb = torch.rand(1, N, N, generator=g)
    return {"x": torch.randn(1, H, generator=g).to(torch.bfloat16),
            "residual": torch.randn(1, N, H, generator=g).to(torch.bfloat16),
            "post_mix": torch.rand(1, N, 1, generator=g), "res_mix": comb / comb.sum(-2, keepdim=True)}


def _exec(code):
    ns = {"L": L, "torch": torch}
    exec(compile(code, "<draft>", "exec"), ns)
    return ns


class HcFamilyTest(unittest.TestCase):
    def _code(self, facts=None, specs=SPECS, tables_root=RE.TABLES_ROOT):
        ctx = RE.Ctx(facts or _facts(), [_stage()], CHECKS, specs, tables_root=tables_root)
        return RE.emit_stage(ctx, "hc_attn")

    def test_generated_function_equals_the_direct_helper_calls(self):
        c = self._code()
        ns = _exec(c.defs)
        w, x = _weights(), _inputs()
        got = ns["hc_attn"](x["x"], x["residual"], x["post_mix"], x["res_mix"], lambda n: w[n])
        new = L.hc_post(x["x"], x["residual"], x["post_mix"], x["res_mix"], round_mode="trunc")
        mix = L.hc_post(x["x"], x["residual"], x["post_mix"], x["res_mix"], out_fmt=None)
        post, comb, row = L.hc_pre(new, w["hc_attn_fn"], w["hc_attn_scale"], w["hc_attn_base"], rms_eps=EPS,
                                   pre_eps=EPS, sinkhorn_eps=EPS, post_mult=POST, iters=ITERS,
                                   norm_weight=w["attn_norm.weight"], norm_eps=EPS, round_mode="trunc",
                                   mix_stream=mix, norm_var="exact")
        for a, b in zip(got, (new, post, comb, row)):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(c.ref, "hc_attn(X[r]['x'], X[r]['residual'], X[r]['post_mix'], X[r]['res_mix'], _W(S, r))")

    def test_numerics_are_derived_per_output(self):
        n = self._code().numerics
        self.assertEqual(sorted(n), ["ln1_out", "post_mix1", "res_mix1", "residual1"])
        u = 2.0 ** -8
        for k, v in n.items():
            self.assertGreater(v["tol"], 0)
            self.assertTrue(any("safety" in d for d in v["derivation"]))
        # one truncation crossing (2u) of the streams; two (collapse + normed row) on the layer input
        self.assertGreater(n["residual1"]["tol"], 2 * 2 * u)
        self.assertLess(n["residual1"]["tol"], 2 * 2 * u * 1.01)
        self.assertGreater(n["ln1_out"]["tol"], 2 * 4 * u)
        self.assertLess(n["post_mix1"]["tol"], 1e-4)
        self.assertIn("Sinkhorn", " ".join(n["res_mix1"]["derivation"]))

    def test_native_replays_the_captured_call_with_the_layer_tensors(self):
        c = self._code()
        seen = {}

        class Norm:
            weight = "W_NORM"

        class Layer:
            hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm = "W_FN", "W_SCALE", "W_BASE", Norm()

            def mhc_fused_post_pre(self, *a, **kw):
                seen.update(args=a, kwargs=kw)
                return "out"

        def _attr(obj, dotted):
            for p in dotted.split("."):
                obj = getattr(obj, p)
            return obj
        ns = {"_attr": _attr}
        exec(c.native, ns)
        self.assertEqual(ns["_native_hc_attn"](Layer(), "X", "R", "P", "C"), "out")
        self.assertEqual(seen["args"], ("X", "R", "P", "C", "W_FN", "W_SCALE", "W_BASE", EPS, EPS, EPS, POST, ITERS))
        self.assertEqual(seen["kwargs"], {"norm_weight": "W_NORM", "norm_eps": EPS})

    def test_missing_or_disagreeing_facts_keep_the_stub(self):
        cases = {
            "iters": _facts(hc_sinkhorn_iters=ITERS + 1),
            "hc_mult": _facts(hc_mult=N + 1),
            "eps": _facts(eps=1e-5),
            "no hc_eps": _facts(hc_eps=None),
            "widths": _facts(widths=[1, 256]),
            "no call": _facts(capture_args={}),
            "scalar missing": _facts(capture_args={"mhc_fused_post_pre": [dict(_call(), args=_call()["args"][:10])]}),
        }
        for what, f in cases.items():
            with self.subTest(what):
                with self.assertRaises(RE.Gap):
                    self._code(f)

    def test_a_table_without_ref_parameters_keeps_the_stub(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        os.makedirs(os.path.join(tmp, "vllm"))
        t = json.load(open(os.path.join(RE.TABLES_ROOT, "vllm", "aiter_mhc.json")))
        for drop in ("store_round", "call_args"):
            t2 = copy.deepcopy(t)
            del t2["ops"]["hc_post_pre"]["ref"][drop]
            json.dump(t2, open(os.path.join(tmp, "vllm", "aiter_mhc.json"), "w"))
            with self.subTest(drop):
                with self.assertRaisesRegex(RE.Gap, drop):
                    self._code(tables_root=tmp)

    def test_rne_store_and_unfused_norm_follow_the_parameters(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        os.makedirs(os.path.join(tmp, "vllm"))
        t = json.load(open(os.path.join(RE.TABLES_ROOT, "vllm", "aiter_mhc.json")))
        ref = t["ops"]["hc_post_pre"]["ref"]
        ref["store_round"]["value"], ref["mix_from"]["value"] = "rne", "stored"
        json.dump(t, open(os.path.join(tmp, "vllm", "aiter_mhc.json"), "w"))
        f = _facts(capture_args={"mhc_fused_post_pre": [_call(norm=False)]})
        c = self._code(f, tables_root=tmp)
        self.assertNotIn("trunc", c.defs)
        self.assertNotIn("mix_stream", c.defs)
        self.assertNotIn("norm_weight", c.defs)
        ns = _exec(c.defs)
        w, x = _weights(), _inputs()
        got = ns["hc_attn"](x["x"], x["residual"], x["post_mix"], x["res_mix"], lambda n: w[n])
        new = L.hc_post(x["x"], x["residual"], x["post_mix"], x["res_mix"])
        want = (new,) + L.hc_pre(new, w["hc_attn_fn"], w["hc_attn_scale"], w["hc_attn_base"], rms_eps=EPS,
                                 pre_eps=EPS, sinkhorn_eps=EPS, post_mult=POST, iters=ITERS)
        for a, b in zip(got, want):
            self.assertTrue(torch.equal(a, b))


class FakeSession:
    """contract_stage.Session's surface over synthetic tensors (one rank, one step)."""

    def __init__(self, w, args, out, kwargs=None):
        self.tp, self.ranks, self.meta = 1, [0], {}
        self._w, self._b = w, {"args": args, "kwargs": kwargs or {}, "out": out}

    def w(self, r, name):
        return self._w[name]

    def boundary(self, r, i, name, call=0):
        assert name == "mhc_fused_post_pre" and call == 0
        return self._b

    def step(self, r, i):
        return {"args": [], "out": [], "boundaries": {}}

    def extra(self, r, i):
        return {}


class AssembledFileTest(unittest.TestCase):
    def _emit(self, specs):
        st = _stage()
        stub = {"id": "attn", "tp": 1, "native_op": "attention", "inputs": [{"name": "ln1_out", "dtype": "bf16"}],
                "outputs": [{"name": "attn_out", "dtype": "bf16"}], "weights": []}
        checks = CHECKS + [{"name": "self_attn", "stages": ["attn"], "boundary": "self_attn"}]
        facts = {k: v for k, v in _facts().items() if not k.startswith("_")}
        facts.update(_recipes=["hc_stream_attn", "x"], _ref_specs=specs, _ref_emit_report={}, task="",
                     layer_out_arity=1)
        with unittest.mock.patch.object(CD, "_captured_boundary",
                                        lambda F, role: "mhc_fused_post_pre" if role == "hc_post_pre" else role):
            text = CD.emit_stub_ref_stages(facts, [st, stub], checks, {})
        return text, facts["_ref_emit_report"]

    def test_runnable_check_runs_on_a_session_and_stubs_stay(self):
        text, rep = self._emit(SPECS)
        self.assertIn("runnable draft", text.splitlines()[0])
        self.assertEqual(rep["runnable"], ["hc_attn"])
        self.assertIn("attn", rep["stubs"])
        self.assertEqual(rep["checks"]["hc_attn"], "runnable")
        ns = _exec(text.replace("import layer_capture as LC", "LC = None").replace(
            "_STAGES = json.load(open(os.path.join(os.path.dirname(__file__), \"stages.json\")))", "_STAGES = {}"))
        self.assertNotIn("numerics", ns["CHECKS"]["hc_attn"])          # the stage's own numerics apply
        self.assertEqual(ns["CHECKS"]["self_attn"]["numerics"], {"tol": 0.5})
        with self.assertRaises(NotImplementedError):
            ns["attn"](None, None)
        with self.assertRaises(NotImplementedError):
            ns["LAYER"](None, 0)
        self.assertNotIn("STAGE_IO", ns)                                  # only once every stage is drafted
        w, x = _weights(), _inputs()
        args = [x["x"], x["residual"], x["post_mix"], x["res_mix"], w["hc_attn_fn"], w["hc_attn_scale"],
                w["hc_attn_base"], EPS, EPS, EPS, POST, ITERS]
        ref = ns["hc_attn"](x["x"], x["residual"], x["post_mix"], x["res_mix"], lambda n: w[n])
        cap = [L.round_to(ref[0], "bf16").to(torch.bfloat16), ref[1].float(), ref[2].float(),
               ref[3].to(torch.bfloat16)]
        S = FakeSession(w, args, cap, {"norm_weight": w["attn_norm.weight"], "norm_eps": EPS})
        got = ns["_check_hc_attn"](S, 0)
        self.assertEqual([g[1] for g in got], ["residual1", "post_mix1", "res_mix1", "ln1_out"])
        for (_, _, r_, c_), want in zip(got, cap):
            self.assertIs(c_, want)
            self.assertLess(L.max_rel_err(c_, r_), 1e-6)

    def test_no_family_gives_the_stub_file_byte_for_byte(self):
        st = _stage()
        facts = {k: v for k, v in _facts().items() if not k.startswith("_")}
        facts.update(_recipes=["r"], task="", layer_out_arity=1)
        old = CD.emit_stub_ref_stages(dict(facts), [st], CHECKS, {})
        none = {"hc_attn": dict(SPECS["hc_attn"], recipe="some_other_recipe")}
        new = CD.emit_stub_ref_stages(dict(facts, _ref_specs=none, _ref_emit_report={}), [st], CHECKS, {})
        self.assertEqual(old, new)
        self.assertIn("(stub)", old.splitlines()[0])


import unittest.mock  # noqa: E402

if __name__ == "__main__":
    unittest.main()
