"""backend_table: the rule evaluator, table validation, and TRITON_ATTN_DIFFKV's resolved op_params."""

import copy
import importlib.util
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import backend_table as B  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "_da_params", os.path.join(B.TEMPLATES, "decode_attention", "params.py"))
DA = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(DA)


def deploy(**kw):
    """A decode deployment of an fp8-cache GQA layer on gfx942 under full CUDA graphs."""
    d = {"gfx": "gfx942", "model_dtype": "bf16", "kv_cache_dtype": "fp8", "num_q_heads": 16,
         "num_kv_heads": 1, "head_size_qk": 192, "head_size_v": 128, "block_size": 32, "width": 1,
         "decode_cudagraph": True, "capture_sizes": [1, 2, 4, 8, 16, 24, 32, 64, 128, 256],
         "softmax_scale": 192 ** -0.5, "kv_cache_stride": [32 * 320, 32 * 320, 320, 1],
         "block_table_stride": 64,
         # the sink tensor's dtype has no default (a weight fact): '' for a layer without sinks
         "sink_dtype": ""}
    d.update(kw)
    return d


class ConditionalRequiredTest(unittest.TestCase):
    """Invariant 4: keys a template requires only under a switch value are covered for every value
    the table's rule for that switch can produce."""

    COND = {"kv_write": {"paged": ["kv_fmt", "kv_strides"], "none": []}}

    def test_rule_values(self):
        self.assertEqual(B.rule_values("'none'"), {"none"})
        self.assertEqual(B.rule_values("'paged' if fused else 'none'"), {"paged", "none"})
        self.assertIsNone(B.rule_values("mode"))
        self.assertIsNone(B.rule_values("'a' if c else mode"))

    def test_a_literal_switch_only_needs_its_own_keys(self):
        ops = {"kv_write": {"expr": "'none'"}}
        self.assertEqual(B.conditional_gaps(self.COND, ops), [])
        ops = {"kv_write": {"expr": "'paged'"}}
        self.assertEqual(B.conditional_gaps(self.COND, ops), [("kv_write", "paged", ["kv_fmt", "kv_strides"])])
        ops["kv_fmt"], ops["kv_strides"] = {"expr": "x"}, {"expr": "y"}
        self.assertEqual(B.conditional_gaps(self.COND, ops), [])

    def test_a_computed_switch_needs_every_value_covered(self):
        ops = {"kv_write": {"expr": "mode"}, "kv_fmt": {"expr": "x"}}
        self.assertEqual(B.conditional_gaps(self.COND, ops), [("kv_write", "paged", ["kv_strides"])])

    def test_validate_reports_it(self):
        import tempfile
        d = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, d)
        os.makedirs(os.path.join(d, "toy"))
        with open(os.path.join(d, "toy", "params.py"), "w") as fh:
            fh.write("REQUIRED = ('kv_write',)\nCONDITIONAL_REQUIRED = {'kv_write': {'paged': ['kv_fmt']}}\n")
        old = B.TEMPLATES
        B.TEMPLATES = d
        try:
            t = {"schema": 1, "framework": "vllm", "backend": "x", "source": {}, "ops": {"toy": {
                "template": "toy", "inputs": {"m": {"how": "h"}}, "derived": {},
                "op_params": {"kv_write": {"expr": "'paged' if m else 'none'", "facts": []}}, "facts": []}}}
            self.assertTrue(any("requires when kv_write = 'paged'" in p for p in B.validate(t)), B.validate(t))
            t["ops"]["toy"]["op_params"]["kv_write"]["expr"] = "'none'"
            self.assertEqual(B.validate(t), [])
        finally:
            B.TEMPLATES = old


class SourceRootTest(unittest.TestCase):
    def test_the_checkout_is_found_above_a_nested_tree(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "vllm", "vllm"))
            open(os.path.join(d, "vllm", "vllm", "__init__.py"), "w").close()
            wf = os.path.join(d, "a", "b", "tree", "monokernel_workflow")
            os.makedirs(wf)
            old = os.environ.pop("MK_VLLM_SRC", None)
            try:
                self.assertEqual(B._find_src(wf), os.path.join(d, "vllm"))
            finally:
                if old is not None:
                    os.environ["MK_VLLM_SRC"] = old


class EvaluateTest(unittest.TestCase):
    def test_grammar(self):
        env = {"a": 3, "xs": [1, 4, 9], "d": {"k": 2}, "s": "gfx1100"}
        self.assertEqual(B.evaluate("a * 2 + a // 2 - a % 2", env), 6)
        self.assertEqual(B.evaluate("'x' if a > 2 and not False else 'y'", env), "x")
        self.assertEqual(B.evaluate("xs[1] + d['k'] + d.get('z', 5)", env), 11)
        self.assertTrue(B.evaluate("s[:5] == 'gfx11' and 1 < a <= 3 and a in xs + [3]", env))
        self.assertEqual(B.evaluate("nearest(xs, 6)", env), 4)

    def test_nearest_breaks_ties_like_vllm(self):
        # vLLM: min(capture_sizes, key=abs distance) -> the first of equals in list order
        self.assertEqual(B.evaluate("nearest([8, 16], 12)", {}), 8)
        self.assertEqual(B.evaluate("nearest([16, 8], 12)", {}), 16)

    def test_refuses_code(self):
        for bad in ("__import__('os')", "a.__class__", "(lambda: 1)()", "[x for x in xs]",
                    "open('f')", "xs.append(1)"):
            with self.assertRaises(B.RuleError, msg=bad):
                B.evaluate(bad, {"a": 1, "xs": []})

    def test_names(self):
        self.assertEqual(B.names("nearest(xs, a) if b else c[0]"), {"xs", "a", "b", "c"})


class ValidateTest(unittest.TestCase):
    def setUp(self):
        self.t = B.load("TRITON_ATTN_DIFFKV")

    def test_shipped_tables_are_valid(self):
        for fw, be in B._all_tables():
            src = B.src_for(fw)                  # each framework's tables cite its own source tree
            src = src if src and os.path.isdir(src) else None
            self.assertEqual(B.validate(B.load(be, fw), src), [], f"{fw}/{be}")

    def test_covers_the_template_required_params(self):
        t = copy.deepcopy(self.t)
        del t["ops"]["decode_attention"]["op_params"]["p_fmt"]
        self.assertTrue(any("p_fmt" in p for p in B.validate(t)))

    def test_catches_unknown_names_facts_and_statuses(self):
        t = copy.deepcopy(self.t)
        o = t["ops"]["decode_attention"]
        o["op_params"]["tile"] = {"expr": "tile_sz", "facts": ["nope"]}
        o["facts"][0]["status"] = "probably"
        probs = "\n".join(B.validate(t))
        for s in ("tile_sz", "nope", "probably"):
            self.assertIn(s, probs)

    def test_catches_stale_citations(self):
        if not os.path.isdir(B.SRC_DEFAULT):
            self.skipTest("no framework checkout")
        t = copy.deepcopy(self.t)
        t["ops"]["decode_attention"]["facts"][0]["source"] = ["vllm/v1/attention/backends/triton_attn_diffkv.py:9000-9001"]
        self.assertTrue(any("outside" in p for p in B.validate(t, B.SRC_DEFAULT)))


class DiffKVResolveTest(unittest.TestCase):
    def setUp(self):
        self.t = B.load("TRITON_ATTN_DIFFKV")

    def r(self, **kw):
        return B.resolve(self.t, "decode_attention", deploy(**kw))

    def test_fp8_query_split_k(self):
        r = self.r()
        self.assertTrue(r["ok"], r)
        p = r["op_params"]
        self.assertEqual((p["tile"], p["segments"]), (32, 16))
        self.assertEqual((p["q_fmt"], p["p_fmt"], p["kv_fmt"]), ("fp8_e4m3fnuz",) * 3)
        self.assertEqual(p["kv_strides"], {"page": 10240, "head": 10240, "pos": 320, "v_offset": 192})
        self.assertIn("query_quant", r["defaulted"])

    def test_bf16_query_rounds_p_to_bf16_and_tiles_16(self):
        p = self.r(kv_cache_dtype="auto", num_kv_heads=8)["op_params"]
        self.assertEqual((p["q_fmt"], p["p_fmt"], p["kv_fmt"]), ("", "bf16", "bf16"))
        self.assertEqual((p["tile"], p["segments"]), (16, 16))

    def test_model_without_query_quant(self):
        p = self.r(query_quant=False)["op_params"]
        self.assertEqual((p["q_fmt"], p["p_fmt"], p["kv_fmt"]), ("", "bf16", "fp8_e4m3fnuz"))
        self.assertEqual(p["tile"], 16)
        # gfx90a cannot take an fp8 query, so the same deployment there keeps it bf16
        self.assertEqual(self.r(gfx="gfx90a")["op_params"]["q_fmt"], "")

    def test_threshold_snaps_to_a_capture_size(self):
        # 128 // 8 = 16; with captures [1, 2, 4, 8, 24] the nearest is 8 (|8-16| < |24-16|)
        kw = {"num_kv_heads": 8, "capture_sizes": [1, 2, 4, 8, 24]}
        self.assertEqual(self.r(width=8, **kw)["op_params"]["segments"], 16)
        wide = self.r(width=16, **kw)["op_params"]
        self.assertEqual((wide["segments"], wide["tile"]), (1, 32))
        # without CUDA graphs the raw threshold holds
        self.assertEqual(self.r(width=16, decode_cudagraph=False, **kw)["op_params"]["segments"], 16)
        self.assertEqual(self.r(batch_invariant=True)["op_params"]["segments"], 1)

    def test_scales_fold_into_scale(self):
        p = self.r(q_scale=0.5, k_scale=2.0, softmax_scale=0.1)
        self.assertFalse(p["ok"])                       # q / q_scale is not what Q_FMT models
        self.assertAlmostEqual(self.r(k_scale=2.0, softmax_scale=0.1)["op_params"]["scale"], 0.2)
        self.assertAlmostEqual(self.r(kv_cache_dtype="auto", k_scale=2.0, softmax_scale=0.1)
                               ["op_params"]["scale"], 0.1)

    def test_window_and_sinks(self):
        p = self.r(sliding_window=128, has_sinks=True, sink_dtype="bf16")["op_params"]
        self.assertEqual((p["window"], p["sinks"], p["sink_fmt"]), (128, True, "bf16"))

    def test_out_of_scope(self):
        for kw in ({"max_query_len": 4}, {"gfx": "sm_90"}, {"model_dtype": "fp16"}, {"v_scale": 0.5},
                   {"softcap": 30.0}, {"alibi": True}, {"sliding_window": 16}):
            r = self.r(**kw)
            self.assertFalse(r["ok"], kw)
            self.assertTrue(r["out_of_scope"], kw)

    def test_missing_fact_is_not_guessed(self):
        d = deploy()
        del d["kv_cache_stride"]
        r = B.resolve(self.t, "decode_attention", d)
        self.assertFalse(r["ok"])
        self.assertEqual(r["missing"], ["kv_cache_stride"])

    def test_unverified_parameters_are_reported(self):
        r = self.r()
        self.assertIn("scale", r["unverified"])
        self.assertIn("kv_strides", r["unverified"])
        self.assertNotIn("q_fmt", r["unverified"])

    def test_resolved_params_derive_in_the_template(self):
        for kw in ({}, {"kv_cache_dtype": "auto", "num_kv_heads": 8, "num_q_heads": 32,
                        "head_size_qk": 128, "head_size_v": 128, "block_size": 16,
                        "kv_cache_stride": [16 * 8 * 256, 16 * 256, 256, 1]}):
            d = deploy(**kw)
            r = B.resolve(self.t, "decode_attention", d)
            hq, hk, qk, v = d["num_q_heads"], d["num_kv_heads"], d["head_size_qk"], d["head_size_v"]
            # V2: this backend writes the current token inside the attention call -> kv_write 'fold',
            # and the stage takes that token's k / v (the recipe's attn stage)
            self.assertEqual(r["op_params"]["kv_write"], "fold")
            self.assertEqual(r["op_params"]["kv_scale"], "div" if d["kv_cache_dtype"] == "fp8" else "")
            fold = {"inputs": [{"name": "q_rot", "shape": f"[1, {hq}, {qk}]"},
                               {"name": "k_rot", "shape": f"[1, {hk}, {qk}]"},
                               {"name": "v", "shape": f"[1, {hk}, {v}]"}],
                    "outputs": [{"name": "attn", "shape": f"[1, {hq * v}]"}], "widths": [1]}
            got = DA.derive(fold, r["op_params"], gfx=d["gfx"])
            self.assertTrue(got["ok"], (kw, got["reasons"]))
            # a cut whose cache another stage already wrote: q only, kv_write 'none'
            spec = {"inputs": [{"name": "q", "shape": f"[1, {hq}, {qk}]"}],
                    "outputs": [{"name": "out", "shape": f"[1, {hq}, {v}]"}], "widths": [1]}
            got = DA.derive(spec, dict(r["op_params"], kv_write="none"), gfx=d["gfx"])
            self.assertTrue(got["ok"], (kw, got["reasons"]))
            # and fold without the current token's k / v is refused, not guessed
            self.assertFalse(DA.derive(spec, r["op_params"], gfx=d["gfx"])["ok"])

    def test_a_model_v_multiply_inside_the_attention_stage_is_out_of_scope(self):
        self.assertFalse(B.resolve(self.t, "decode_attention", deploy(v_scaled_by_model=True))["ok"])

    def test_native_sources_carry_framework_and_commit(self):
        ns = B.native_sources(self.t, "decode_attention")
        self.assertTrue(ns and all(s["framework"] == "vllm" and s["commit"] for s in ns))


class RmsNormResolveTest(unittest.TestCase):
    """vLLM's IR RMSNorm: the provider decides the rounding points."""

    def setUp(self):
        self.t = B.load("ir_rms_norm")

    def r(self, **kw):
        d = {"gfx": "gfx942", "norm_class": "RMSNorm", "residual": True, "x_dtype": "bf16",
             "param_dtype": "bf16", "eps": 1e-6, "inductor": False, "cudagraph": False}
        d.update(kw)
        return B.resolve(self.t, "rmsnorm", d)

    def test_eager_capture_runs_vllm_c(self):
        r = self.r()
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["op_params"], {"eps": 1e-6, "unit_offset": False, "weight_fmt": "bf16",
                                          "sum_fmt": "bf16", "norm_fmt": ""})
        self.assertIn("priority", r["defaulted"])

    def test_native_rounds_before_the_weight_and_keeps_the_sum(self):
        p = self.r(priority=["native"])["op_params"]
        self.assertEqual((p["sum_fmt"], p["norm_fmt"]), ("", "bf16"))
        # vllm_c with a strided residual falls back to the native code
        p = self.r(contiguous=False)["op_params"]
        self.assertEqual((p["sum_fmt"], p["norm_fmt"]), ("", "bf16"))
        # an fp32 weight fails vllm_c's dtype guard and the native cast to fp32 rounds nothing
        p = self.r(param_dtype="fp32")["op_params"]
        self.assertEqual((p["sum_fmt"], p["norm_fmt"], p["weight_fmt"]), ("", "", "fp32"))

    def test_gemma_is_native_with_unit_offset(self):
        p = self.r(norm_class="GemmaRMSNorm")["op_params"]
        self.assertEqual((p["unit_offset"], p["weight_fmt"], p["sum_fmt"], p["norm_fmt"]),
                         (True, "bf16", "", ""))

    def test_aiter_and_inductor_are_not_guessed(self):
        r = self.r(cudagraph=True, use_aiter=True)
        self.assertFalse(r["ok"])
        self.assertTrue(any("aiter" in w for w in r["out_of_scope"]))
        self.assertFalse(self.r(inductor=True)["ok"])
        # the default priority under inductor drops vllm_c entirely
        self.assertFalse(self.r(cudagraph=True, use_aiter=True, gfx="gfx90a", inductor=True)["ok"])

    def test_resolved_params_derive_in_the_template(self):
        params = os.path.join(B.TEMPLATES, "rmsnorm", "params.py")
        if not os.path.isfile(params):
            self.skipTest("no rmsnorm template")
        spec = importlib.util.spec_from_file_location("_rms_params", params)
        RP = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(RP)
        op_spec = {"inputs": [{"name": "x", "shape": "[1, 2048]", "dtype": "bf16"},
                              {"name": "residual", "shape": "[1, 2048]", "dtype": "bf16"}],
                   "outputs": [{"name": "normed", "shape": "[1, 2048]", "dtype": "bf16"},
                               {"name": "new_residual", "shape": "[1, 2048]", "dtype": "bf16"}],
                   "weights": ["model.layers.0.post_attention_layernorm.weight"], "widths": [1]}
        for kw in ({}, {"priority": ["native"]}, {"norm_class": "GemmaRMSNorm"}):
            got = RP.derive(op_spec, self.r(**kw)["op_params"])
            self.assertTrue(got["ok"], (kw, got["reasons"]))


def _linear_params():
    params = os.path.join(B.TEMPLATES, "linear", "params.py")
    if not os.path.isfile(params):
        return None
    spec = importlib.util.spec_from_file_location("_linear_params", params)
    LP = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(LP)
    return LP


def _linear_spec(k, n, weights):
    return {"inputs": [{"name": "attn_out", "shape": f"[1, {k}]", "dtype": "bf16"}],
            "outputs": [{"name": "o_proj_out", "shape": f"[1, {n}]", "dtype": "bf16"}],
            "weights": weights, "widths": [1]}


class Fp8BlockLinearResolveTest(unittest.TestCase):
    """vLLM's block fp8 linear on ROCm: loaded weight format, activation quant, bias point."""

    def setUp(self):
        self.t = B.load("fp8_block_linear")

    def r(self, **kw):
        d = {"gfx": "gfx942", "use_aiter": True, "weight_block": [128, 128],
             "weight_stride": [2048, 1], "scale_stride": [16, 1]}
        d.update(kw)
        return B.resolve(self.t, "linear", d)

    def test_fp8_weight_rows_are_padded_like_vllm_does(self):
        """L5 finding: a 512-byte-multiple row pitch gets +256 bytes; the rule is idempotent, so the
        live (padded) stride and an old Freeze's contiguous copy give the same kernel stride."""
        for given, live in (([2048, 1], 2304), ([2304, 1], 2304), ([4096, 1], 4352), ([4352, 1], 4352),
                            ([2880, 1], 2880)):
            self.assertEqual(self.r(weight_stride=given)["op_params"]["w_strides"], {"row": live, "col": 1}, given)
        self.assertEqual(self.r(weight_stride=[4096, 1], fp8_padding=False)["op_params"]["w_strides"]["row"], 4096)

    def test_aiter_on_gfx942_is_fnuz_ck_with_hip_quant(self):
        r = self.r()
        self.assertTrue(r["ok"], r)
        p = r["op_params"]
        self.assertEqual((p["weight_fmt"], p["act_fmt"], p["act_group"], p["act_scale"]),
                         ("fp8_e4m3fnuz", "fp8_e4m3fnuz", 128, "fp32"))
        self.assertEqual((p["block"], p["w_strides"], p["scale_strides"], p["w_preshuffle"]),
                         # 2048-byte rows are padded by 256 bytes (fp8_row_padding)
                         ({"n": 128, "k": 128}, {"row": 2304, "col": 1}, {"row": 16, "col": 1}, False))
        # V14: aiter's HIP kernel is mul_recip / mul_recip (real-op probe), not its torch reference's div / div
        self.assertEqual((p["act_scale_op"], p["act_q_op"], p["bias_fmt"]), ("mul_recip", "mul_recip", ""))

    def test_quant_variant_follows_provider_and_contiguity(self):
        p = self.r(use_aiter=False)["op_params"]
        self.assertEqual((p["act_scale_op"], p["act_q_op"]), ("div", "mul_recip"))
        p = self.r(x_contiguous=False)["op_params"]
        self.assertEqual((p["act_scale_op"], p["act_q_op"]), ("mul_recip", "div"))
        self.assertEqual(self.r(gfx="gfx950")["op_params"]["weight_fmt"], "fp8_e4m3")

    def test_bias_is_added_after_the_cast(self):
        self.assertEqual(self.r(bias=True)["op_params"]["bias_fmt"], "bf16")
        self.assertFalse(self.r(bias=True, bias_dtype="fp32")["ok"])
        self.assertFalse(self.r(gfx="gfx90a")["ok"])

    def test_resolved_params_derive_in_the_template(self):
        LP = _linear_params()
        if LP is None:
            self.skipTest("no linear template")
        spec = _linear_spec(2048, 512, ["proj.weight", "proj.weight_scale_inv"])
        for kw in ({}, {"use_aiter": False}, {"x_contiguous": False}):
            got = LP.derive(spec, self.r(**kw)["op_params"], gfx="gfx942")
            self.assertTrue(got["ok"], (kw, got["reasons"]))


class UnquantizedLinearResolveTest(unittest.TestCase):
    """vLLM's bf16 linear on ROCm: the kernel is picked per call from the shape."""

    def setUp(self):
        self.t = B.load("unquantized_linear")

    def r(self, **kw):
        d = {"gfx": "gfx942", "x_dtype": "bf16", "n": 2, "m": 2560, "k": 2880,
             "weight_stride": [2880, 1]}
        d.update(kw)
        return B.resolve(self.t, "linear", d)

    def test_skinny_kernel_adds_the_bias_in_fp32(self):
        r = self.r(bias=True)
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["op_params"], {"weight_fmt": "bf16", "w_strides": {"row": 2880, "col": 1},
                                          "w_preshuffle": False, "bias_fmt": "", "acc": "fp32",
                                          # V4: no epilogue unless the stage carries the MLP's activation
                                          "epilogue": "", "gate_up_layout": "concat", "epi_in_fmt": "",
                                          "epi_act_fmt": "", "epi_alpha": 0.0, "epi_limit": 0.0,
                                          # V14: the SiTU constants, off without a situ epilogue
                                          "epi_beta": 0.0, "epi_linear_beta": None})

    def test_the_epilogue_follows_the_activation_and_its_dispatch(self):
        p = self.r(epilogue_act="silu", act_custom_op=False)["op_params"]
        self.assertEqual((p["epilogue"], p["gate_up_layout"], p["epi_in_fmt"], p["epi_act_fmt"]),
                         ("silu_mul", "concat", "bf16", ""))
        self.assertEqual(self.r(epilogue_act="silu", act_custom_op=True)["op_params"]["epi_act_fmt"], "bf16")
        p = self.r(epilogue_act="swigluoai", act_custom_op=False)["op_params"]
        self.assertEqual((p["gate_up_layout"], p["epi_alpha"], p["epi_limit"]), ("interleaved", 1.702, 7.0))
        self.assertFalse(self.r(epilogue_act="silu")["ok"], "an epilogue needs the custom-op dispatch recorded")
        self.assertFalse(self.r(epilogue_act="gelu_tanh", act_custom_op=False)["ok"])

    def test_llmm1_and_unread_bias_points_are_out_of_scope(self):
        # LLMM1 only gets the calls wvSplitK leaves (2 <= m <= 8)
        self.assertTrue(self.r(n=1)["ok"])
        self.assertFalse(self.r(n=1, m=8)["ok"])
        # n > 5 leaves the skinny kernels: hipBLASLt, whose bias point is not readable
        self.assertTrue(self.r(n=8)["ok"])
        self.assertFalse(self.r(n=8, bias=True)["ok"])

    def test_shape_gates_are_derived_not_inputs(self):
        """I2: aiter_triton_shape / fits_wvsplitkrc are computed from (n, m, k), as vLLM does."""
        inputs = self.t["ops"]["linear"]["inputs"]
        self.assertNotIn("aiter_triton_shape", inputs)
        self.assertNotIn("fits_wvsplitkrc", inputs)
        # off FNUZ, a listed (m, k) takes the aiter Triton GEMM when aiter is on
        d = {"gfx": "gfx950", "x_dtype": "bf16", "n": 1, "m": 2880, "k": 4096, "weight_stride": [4096, 1],
             "use_aiter": True}
        self.assertFalse(B.resolve(self.t, "linear", d)["out_of_scope"])
        env = self._env(d)
        self.assertTrue(env["aiter_triton_shape"])
        self.assertEqual(env["provider"], "aiter_triton")
        # never on gfx942 (FNUZ)
        self.assertEqual(self._env(dict(d, gfx="gfx942"))["provider"], "wvSplitK")
        # gfx950 with 10 <= n <= 128 needs the CU count, which is not guessed
        r = B.resolve(self.t, "linear", dict(d, n=16, m=1024, k=1024))
        self.assertTrue(any("CU count" in w for w in r["out_of_scope"]), r)
        # CuNeeded = 16 * 2 * 1 = 32 <= 256 CUs and 16 * 1024 * 2 partials fit the workspace
        self.assertEqual(self._env(dict(d, n=16, m=1024, k=1024, cu_count=256))["provider"], "wvSplitKrc")
        # too many CUs needed for this device: falls through
        self.assertNotEqual(self._env(dict(d, n=16, m=4096, k=4096, cu_count=256))["provider"], "wvSplitKrc")

    def _env(self, d):
        o = self.t["ops"]["linear"]
        env = dict(d)
        for n, s in o["inputs"].items():
            if n not in env:
                env[n] = B.evaluate(s["default"], env)
        for n, rule in o["derived"].items():
            env[n] = B.evaluate(rule, env)
        return env

    def test_resolved_params_derive_in_the_template(self):
        LP = _linear_params()
        if LP is None:
            self.skipTest("no linear template")
        for kw, weights in (({}, ["proj.weight"]), ({"bias": True}, ["proj.weight", "proj.bias"])):
            got = LP.derive(_linear_spec(2880, 2560, weights), self.r(**kw)["op_params"], gfx="gfx942")
            self.assertTrue(got["ok"], (kw, got["reasons"]))


class AiterW4A16MoeResolveTest(unittest.TestCase):
    """vLLM's monolithic aiter mxfp4 w4a16 MoE: the router top-k and the experts of one call."""

    def setUp(self):
        self.t = B.load("aiter_w4a16_moe")

    def router(self, **kw):
        d = {"routing_method": "DeepSeekV3", "topk": 8, "n_experts": 256, "logits_dtype": "fp32",
             "gate_weight_dtype": "bf16", "correction_bias": True, "tokens": 1}
        d.update(kw)
        return B.resolve(self.t, "router_topk", d)

    def experts(self, **kw):
        d = {"gfx": "gfx942", "tp": 4, "activation": "silu", "w13_stride": [1024, 1, 4096],
             "w13_scale_stride": [64, 1, 64], "w2_stride": [512, 1, 2048], "w2_scale_stride": [32, 1, 32],
             "local_experts": 256, "inter_per_rank": 512}
        d.update(kw)
        return B.resolve(self.t, "moe_experts", d)

    def test_routing_method_follows_vllms_rule(self):
        """I2: without an explicit routing_method the table applies get_routing_method_type."""
        base = {"topk": 8, "n_experts": 256, "logits_dtype": "fp32", "gate_weight_dtype": "bf16", "tokens": 1}
        cases = (({"scoring_func": "sigmoid", "renormalize": True, "correction_bias": True,
                   "num_expert_group": 1}, "sigmoid"),           # DeepSeekV3 (grouped, biased)
                 ({"scoring_func": "softmax", "renormalize": True}, "softmax"))   # RenormalizeNaive
        for kw, scoring in cases:
            r = B.resolve(self.t, "router_topk", dict(base, **kw))
            self.assertTrue(r["ok"], (kw, r))
            self.assertEqual(r["op_params"]["scoring"], scoring)
        # biased sigmoid without groups is MiniMax2, sigmoid without bias SigmoidRenorm: not this backend's
        for kw in ({"scoring_func": "sigmoid", "renormalize": True, "correction_bias": True},
                   {"scoring_func": "sigmoid", "renormalize": True}, {}):
            self.assertFalse(B.resolve(self.t, "router_topk", dict(base, **kw))["ok"], kw)

    def test_sigmoid_router_selects_on_the_biased_score(self):
        r = self.router()
        self.assertTrue(r["ok"], r)
        p = r["op_params"]
        self.assertEqual((p["scoring"], p["logits_fmt"], p["bias_fmt"], p["renormalize"], p["routed_scale"]),
                         ("sigmoid", "", "fp32", True, 1.0))
        self.assertEqual((p["n_group"], p["topk_group"], p["tie_break"], p["id_order"], p["unbias"]),
                         (1, 1, "higher_id", "expert_asc", "fp32_sub"))

    def test_flat_router_and_unread_paths(self):
        p = self.router(routing_method="Renormalize", correction_bias=False, logits_dtype="bf16")["op_params"]
        self.assertEqual((p["scoring"], p["logits_fmt"], p["bias_fmt"], p["weight_out_fmt"]),
                         ("softmax", "bf16", "", "bf16"))
        self.assertFalse(self.router(herd=True, tokens=32)["ok"])
        self.assertTrue(self.router(herd=True, tokens=1)["ok"])
        self.assertFalse(self.router(num_expert_group=8, topk_group=4)["ok"])
        self.assertFalse(self.router(routing_method="DeepseekV4")["ok"])
        self.assertFalse(self.router(routing_method="Renormalize", routed_scaling_factor=2.5)["ok"])

    def test_experts_store_bf16_between_and_after_the_gemms(self):
        r = self.experts()
        self.assertTrue(r["ok"], r)
        p = r["op_params"]
        self.assertEqual((p["gate_up"], p["act_alpha"], p["act_limit"], p["act_residual"], p["scale_swizzle"]),
                         ("interleaved", 1.0, None, False, ""))
        self.assertEqual((p["inter_fmt"], p["gamma_at"], p["expert_out_fmt"], p["combine_fmt"]),
                         ("bf16", "gemm2_out", "bf16", "fp32"))
        self.assertEqual(p["w13_strides"], {"e": 1024, "k": 1, "n": 4096})
        p = self.experts(activation="swigluoai", gemm1_alpha=1.702, gfx="gfx950", tp=2)["op_params"]
        self.assertEqual((p["act_alpha"], p["act_limit"], p["act_residual"], p["scale_swizzle"]),
                         (1.702, 7.0, True, "cdna4"))
        self.assertFalse(self.experts(gfx="gfx1250")["ok"])
        self.assertFalse(self.experts(expert_parallel=True)["ok"])

    def test_router_params_derive_in_the_template(self):
        params = os.path.join(B.TEMPLATES, "router_topk", "params.py")
        if not os.path.isfile(params):
            self.skipTest("no router_topk template")
        spec = importlib.util.spec_from_file_location("_router_params", params)
        RP = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(RP)
        op_spec = {"inputs": [{"name": "hidden", "shape": "[1, 4096]", "dtype": "bf16"}],
                   "outputs": [{"name": "topk_w", "shape": "[1, 8]", "dtype": "fp32"},
                               {"name": "topk_ids", "shape": "[1, 8]", "dtype": "int32"}],
                   "weights": ["mlp.gate.weight", "mlp.gate.e_score_correction_bias"], "widths": [1]}
        got = RP.derive(op_spec, self.router()["op_params"])
        self.assertTrue(got["ok"], got.get("reasons"))

    def test_experts_params_derive_in_the_template(self):
        tdir = os.path.join(B.TEMPLATES, "moe_experts")
        if not os.path.isfile(os.path.join(tdir, "params.py")):
            self.skipTest("no moe_experts template")
        mods = {}
        for f in ("params", "op_model"):
            spec = importlib.util.spec_from_file_location(f"_moe_{f}", os.path.join(tdir, f"{f}.py"))
            mods[f] = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mods[f])
        name = "mxfp4_silu_e256_k8_h4096_i512"
        want = mods["op_model"].op_params(name)
        st = lambda s: [s[k] for k in "ekn"]  # noqa: E731
        r = self.experts(local_experts=want["n_experts"], inter_per_rank=want["inter"],
                         w13_stride=st(want["w13_strides"]), w13_scale_stride=st(want["w13_scale_strides"]),
                         w2_stride=st(want["w2_strides"]), w2_scale_stride=st(want["w2_scale_strides"]))
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["op_params"], want)
        got = mods["params"].derive(mods["op_model"].op_spec(name), r["op_params"], gfx="gfx942")
        self.assertTrue(got["ok"], got.get("reasons"))


class TpAllReduceResolveTest(unittest.TestCase):
    """vLLM's TP all-reduce on ROCm: which backend takes a decode message decides how the sum is stored."""

    def setUp(self):
        self.t = B.load("tp_all_reduce")

    def r(self, op="all_reduce", **kw):
        d = ({"gfx": "gfx942", "world_size": 4, "numel": 4096} if op == "all_reduce" else
             {"gfx": "gfx942", "world_size": 4, "use_aiter": True, "tokens": 1, "hidden": 4096, "eps": 1e-6,
              "max_num_batched_tokens": 8192})
        d.update(kw)
        return B.resolve(self.t, op, d)

    def test_aiter_custom_truncates_on_gfx942_only(self):
        for kw, want in (({"use_aiter": True}, "trunc"), ({}, "rne"), ({"world_size": 2}, "rne"),
                         ({"use_aiter": True, "gfx": "gfx950"}, "rne"),
                         ({"use_aiter": True, "disable_custom_all_reduce": True, "world_size": 2}, "rne")):
            r = self.r(**kw)
            self.assertTrue(r["ok"], (kw, r))
            self.assertEqual(r["op_params"]["ar_round"], want, kw)
        self.assertEqual(self.r(use_aiter=True)["op_params"]["partial_fmt"], "bf16")

    def test_quick_reduce_rccl_tp4_and_other_dtypes_are_out_of_scope(self):
        self.assertTrue(self.r(use_aiter=True, qr_quant="INT4", qr_min_bytes=2 * 2 ** 20)["ok"])
        self.assertFalse(self.r(use_aiter=True, qr_quant="INT4", qr_min_bytes=1024)["ok"])
        self.assertFalse(self.r(disable_custom_all_reduce=True)["ok"])
        self.assertFalse(self.r(dtype="fp16")["ok"])

    def test_an_eager_capture_is_not_fused(self):
        r = self.r("fused_allreduce_rmsnorm")
        self.assertTrue(r["ok"], r)
        self.assertEqual((r["op_params"]["fused_kernel"], r["op_params"]["norm_input"], r["op_params"]["ar_round"]),
                         ("1stage", "fp32_sum", "trunc"))
        r = self.r("fused_allreduce_rmsnorm", optimization_level=0)
        self.assertFalse(r["ok"])
        self.assertIn("separate ops", r["out_of_scope"][0])


class RopeKVResolveTest(unittest.TestCase):
    """TRITON_ATTN_DIFFKV's rope_kv: which rope runs decides the math, the cache dtype the write."""

    def setUp(self):
        self.t = B.load("TRITON_ATTN_DIFFKV")

    def r(self, **kw):
        d = {"gfx": "gfx942", "model_dtype": "bf16", "kv_cache_dtype": "fp8", "head_size_qk": 192,
             "block_size": 32, "kv_cache_stride": [32 * 320, 32 * 320, 320, 1], "rotary_dim": 64,
             "is_neox_style": True, "rope_kind": "plain", "custom_ops": ["none"], "compiled": True}
        d.update(kw)
        return B.resolve(self.t, "rope_kv", d)

    def test_inductor_compiles_the_native_rope_in_fp32(self):
        r = self.r()
        self.assertTrue(r["ok"], r)
        # V1: vLLM rotates in the model forward and writes the cache inside the attention call, so the
        # rope stage never writes (kv_write 'none'); no model v multiply unless the deployment says so
        self.assertEqual(r["op_params"], {
            "rotary_dim": 64, "rope_style": "neox", "cos_sin_fmt": "bf16", "rope_math": "fp32",
            "k_round": "bf16", "kv_fmt": "fp8_e4m3fnuz", "kv_scale": "div", "block_size": 32,
            "kv_strides": {"page": 32 * 320, "head": 32 * 320, "pos": 320, "v_offset": 192},
            "kv_write": "none", "v_mul": 1.0, "qkv_layout": "q|k|v",
            # V6: no q / k norm in the stage (qk_norm default False): pre_norm off, its detail keys unread
            "pre_norm": "", "pre_norm_eps": None, "pre_norm_weight": None, "pre_norm_fmt": "", "pre_norm_round": ""})
        self.assertIn("rope_math", r["unverified"])

    def test_the_model_v_multiplier_and_the_packed_layout(self):
        self.assertEqual(self.r(v_multiplier=0.707)["op_params"]["v_mul"], 0.707)
        self.assertEqual(self.r(qkv_chunk_rows=256)["op_params"]["qkv_layout"], "kv_chunked")

    def test_which_rope_runs(self):
        self.assertEqual(self.r(custom_ops=["all"], compiled=False)["op_params"]["rope_math"], "fp32")
        self.assertEqual(self.r(custom_ops=["none", "+rotary_embedding"])["op_params"]["rope_math"], "fp32")
        self.assertEqual(self.r(custom_ops=["all", "-rotary_embedding"], compiled=False)["op_params"]["rope_math"],
                         "bf16_ops")
        self.assertEqual(self.r(inductor_emulate_casts=True)["op_params"]["rope_math"], "bf16_ops")

    def test_bf16_cache_has_no_scale(self):
        p = self.r(kv_cache_dtype="auto", is_neox_style=False)["op_params"]
        self.assertEqual((p["kv_fmt"], p["kv_scale"], p["rope_style"]), ("bf16", "", "gptj"))

    def test_out_of_scope(self):
        for kw in ({"custom_ops": ["all"], "use_aiter": True, "aiter_triton_rope": True},
                   {"rope_kind": "MRotaryEmbedding"}, {"k_scaled_by_model": True}, {"model_dtype": "fp16"}):
            with self.subTest(**{k: str(v) for k, v in kw.items()}):
                self.assertFalse(self.r(**kw)["ok"])

    def test_resolved_params_derive_in_the_template(self):
        params = os.path.join(B.TEMPLATES, "rope_kv", "params.py")
        if not os.path.isfile(params):
            self.skipTest("no rope_kv template")
        spec = importlib.util.spec_from_file_location("_rope_params", params)
        RP = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(RP)
        heads = lambda n, h, d: {"name": n, "shape": f"[1, {h}, {d}]", "dtype": "bf16"}  # noqa: E731
        op_spec = {"inputs": [heads("q", 16, 192), heads("k", 1, 192), heads("v", 1, 128),
                              {"name": "positions", "shape": "[1]", "dtype": "int64"}],
                   "outputs": [heads("q_rot", 16, 192)], "widths": [1]}
        for kw in ({}, {"custom_ops": ["all", "-rotary_embedding"], "compiled": False}):
            got = RP.derive(op_spec, self.r(**kw)["op_params"])
            self.assertTrue(got["ok"], (kw, got["reasons"]))


class KnowledgeTablesTest(unittest.TestCase):
    """T6c c2: template-less knowledge tables (native_sources + facts, no template / rules) for the
    DeepSeek-V4-style kernels; recipe stages cite them by literal id and op name."""

    TABLES = {"rocm_sparse_mla_dsv4": ("sparse_mla_decode",),
              "dsv4_compressor_indexer": ("compress", "index_topk"),
              "aiter_mhc": ("hc_post_pre",),
              "triton_unfused_mxfp4_moe": ("router", "experts"),
              "fp8_bpreshuffle_linear": ()}
    # OT (A1 - A4): tables that also carry template-rule ops ({op: template}) next to their template-less
    # knowledge ops (fp8_bpreshuffle_linear's one op became the linear template's rule table, OT-A1)
    TEMPLATE_OPS = {"aiter_mhc": {"hc_stream": "hc_stream"},
                    "triton_unfused_mxfp4_moe": {"router_topk": "router_topk", "moe_experts": "moe_experts"},
                    "fp8_bpreshuffle_linear": {"linear": "linear"},
                    # the sparse latent attention template's rule op next to the sparse_mla_decode knowledge op
                    "rocm_sparse_mla_dsv4": {"sparse_latent_attn": "sparse_latent_attn"}}

    @staticmethod
    def _cd():
        import contract_draft as CD
        return CD

    def test_tables_ship_with_the_named_template_less_ops(self):
        src = B.SRC_DEFAULT if os.path.isdir(B.SRC_DEFAULT) else None
        for name, ops in self.TABLES.items():
            with self.subTest(table=name):
                self.assertTrue(os.path.isfile(B.path("vllm", name)))
                t = B.load(name)
                self.assertEqual((t["framework"], t["backend"]), ("vllm", name))
                templated = self.TEMPLATE_OPS.get(name, {})
                self.assertEqual(sorted(t["ops"]), sorted(tuple(ops) + tuple(templated)))
                self.assertEqual(B.validate(t, src), [])
                for op, o in t["ops"].items():
                    if op in templated:
                        # a template-rule op: names its template, has inputs / op_params, and keeps the
                        # knowledge assertions below (native sources, facts with their sources)
                        self.assertEqual(o.get("template"), templated[op], op)
                        for k in ("inputs", "op_params"):
                            self.assertTrue(o.get(k), (op, k))
                        self.assertTrue(o["native_sources"], op)
                        self.assertTrue(o["facts"], op)
                        for f in o["facts"]:
                            self.assertTrue(f.get("source") or f.get("external"), (op, f["id"]))
                        continue
                    self.assertIsNone(o.get("template"), op)
                    for k in ("inputs", "derived", "op_params", "out_of_scope"):
                        self.assertFalse(o.get(k), (op, k))
                    self.assertTrue(o["native_sources"], op)
                    self.assertTrue(o["facts"], op)
                    for f in o["facts"]:
                        self.assertTrue(f.get("source") or f.get("external"), (op, f["id"]))

    def test_external_citations_are_installed_files_and_line_ranges(self):
        CD = self._cd()
        roots = CD.source_roots()
        if not (roots.get("vllm") and roots.get("aiter")):
            self.skipTest("needs the installed vllm and aiter")
        n = 0
        for name in self.TABLES:
            for op, o in B.load(name)["ops"].items():
                refs = [e["external"] for e in o["native_sources"] if e.get("external")]
                refs += [r for f in o["facts"] for r in f.get("external", [])]
                for ref in refs:
                    with self.subTest(table=name, ref=ref):
                        entry, why = CD.native_source_entry({"external": ref, "symbol": "s", "role": "r"}, roots)
                        self.assertIsNone(why)
                        lines = ref.split(":")[2] if ref.count(":") >= 2 else ""
                        if lines:
                            a, _, b = lines.partition("-")
                            with open(entry["file"], errors="replace") as fh:
                                total = sum(1 for _ in fh)
                            self.assertTrue(1 <= int(a) <= int(b or a) <= total, (ref, total))
                        n += 1
        self.assertGreater(n, 10)

    def test_native_sources_resolve_and_name_symbols_in_their_files(self):
        CD = self._cd()
        import contract_stage as CS
        roots = CD.source_roots()
        if not (roots.get("vllm") and roots.get("aiter")):
            self.skipTest("needs the installed vllm and aiter")
        for name, ops in self.TABLES.items():
            for op in tuple(ops) + tuple(self.TEMPLATE_OPS.get(name, {})):
                report = {}
                entries = CD._native_entries({"id": "s", "native": {"backend": name, "op": op}}, {}, report, roots)
                with self.subTest(table=name, op=op):
                    self.assertEqual(report.get("native_source_errors", []), [])
                    self.assertEqual(report.get("native_source_dropped", []), [])
                    self.assertEqual(len(entries), len(B.load(name)["ops"][op]["native_sources"]))
                    for e in entries:
                        with open(e["file"], errors="replace") as fh:
                            self.assertTrue(CS.symbol_in_source(e["symbol"], fh.read()), (e["symbol"], e["file"]))

    def test_knowledge_tables_are_template_backends_only_with_rules(self):
        # design T6c section 5, as amended by OT-A2 / A3: a knowledge table becomes a template backend (mapped
        # in MOE_BACKEND_TO_TABLE / ATTN_BACKEND_TO_TABLE) only when it carries the template-rule ops of every
        # template the recipes request from such a backend, each with deploy_map rules (else a kept template
        # request could not resolve); its knowledge ops stay (the ref draft reads their ref block)
        import contract_aliases as CA
        CD = self._cd()
        self.assertEqual(CA.MOE_BACKEND_TO_TABLE.get("TRITON_UNFUSED"), "triton_unfused_mxfp4_moe")
        self.assertEqual(CA.MOE_BACKEND_TO_KNOWLEDGE_TABLE.get("TRITON_UNFUSED"), "triton_unfused_mxfp4_moe")
        moe = set(CA.MOE_BACKEND_TO_TABLE.values())
        mapped = moe | set(CA.ATTN_BACKEND_TO_TABLE.values())
        rules = CD.load_deploy_map().get("tables") or {}
        for name in mapped & set(self.TABLES):
            with self.subTest(table=name):
                need = ("router_topk", "moe_experts") if name in moe else ()
                self.assertTrue(need)            # only MoE knowledge tables are mapped so far
                ops = B.load(name)["ops"]
                for op in need:
                    self.assertEqual((ops.get(op) or {}).get("template"), op)
                    self.assertTrue((rules.get(name) or {}).get(op), (name, op))
                for op in self.TABLES[name]:
                    self.assertIn("ref", ops[op], (name, op))
        self.assertEqual(mapped & set(self.TABLES), {"triton_unfused_mxfp4_moe"})

    def test_bpreshuffle_rule_table_resolves_the_shared_gate_up(self):
        # OT-A1 R6: fp8_bpreshuffle_linear is the linear template's rule table (the expected deploy of a
        # B-preshuffled fp8 shared-expert gate_up with a clamped SwiGLU)
        t = B.load("fp8_bpreshuffle_linear")
        self.assertEqual(B.validate(t, B.SRC_DEFAULT if os.path.isdir(B.SRC_DEFAULT) else None), [])
        dep = {"gfx": "gfx942", "use_aiter": True, "w_shuffled": True, "weight_shape": [1024, 4096],
               "weight_stride": [4096, 1], "weight_dtype": "fp8_e4m3fnuz", "scale_attr": "_gateup_scale",
               "scale_shape": [8, 32], "scale_stride": [32, 1], "scale_dtype": "fp32", "weight_block": [128, 128],
               "out_dtype": "bf16", "epilogue_act": "silu", "act_limit": 10.0, "act_custom_op": True,
               "act_alpha": 1.0, "act_beta": 0.0}
        r = B.resolve(t, "linear", dep)
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["op_params"]["w_preshuffle"],
                         {"n": 16, "k": 16, "n_tile": 65536, "k_tile": 256, "n_in": 16, "k_in": 1})
        self.assertEqual((r["op_params"]["epilogue"], r["op_params"]["epi_limit"]), ("silu_mul_clamp", 10.0))
        self.assertEqual(r["op_params"]["w_scale_attr"], "_gateup_scale")
        self.assertEqual(B.resolve(t, "linear", dict(dep, act_limit=None))["op_params"]["epilogue"], "silu_mul")
        for kw in ({"w_shuffled": False}, {"use_aiter": False}, {"act_custom_op": None}, {"act_alpha": 1.702},
                   {"act_beta": 1.0}, {"act_alpha": "not_recorded"}, {"act_beta": "not_recorded"},
                   {"scale_dtype": "float8_e8m0fnu"}, {"weight_shape": [1000, 4096]}):
            self.assertFalse(B.resolve(t, "linear", dict(dep, **kw))["ok"], kw)
        del dep["act_limit"]                         # not recorded -> out of scope, never a guess
        self.assertFalse(B.resolve(t, "linear", dep)["ok"])

    def test_mxfp4_moe_tables_state_the_gate_up_roundings(self):
        # OT-A3 R6: moe_experts requires gu_fmt / gate_act_fmt for mxfp4 weights (no silent default); every
        # table whose moe_experts op resolves mxfp4 states both
        for name in ("aiter_w4a16_moe", "triton_unfused_mxfp4_moe"):
            with self.subTest(table=name):
                op = B.load(name)["ops"]["moe_experts"]["op_params"]
                self.assertIn("gu_fmt", op)
                self.assertIn("gate_act_fmt", op)
        op = B.load("aiter_w4a16_moe")["ops"]["moe_experts"]["op_params"]
        self.assertEqual((op["gu_fmt"]["expr"], op["gate_act_fmt"]["expr"]), ("''", "''"))


if __name__ == "__main__":
    unittest.main()
