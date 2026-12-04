"""CPU tests of contract_draft + contract_aliases (generalization)."""

import json
import os
import sys
import tempfile
import unittest
from copy import deepcopy

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

import contract_aliases as CA  # noqa: E402
import contract_draft as CD  # noqa: E402

_RUN = os.path.abspath(os.path.join(
    _HERE, "..", "..", "..", "..", "..",
    "runs", "mimo_tp4_20261113_110933", "mono_MiMo-V2.6-Flash-MOPD_20261113_111159"))
_DENSE = os.path.join(_RUN, "layers", "MiMo-V2.6-Flash-MOPD_full_dense_tp4_task")
_MOE = os.path.join(_RUN, "layers", "MiMo-V2.6-Flash-MOPD_full_moe_tp4_task")
_SWA = os.path.join(_RUN, "layers", "MiMo-V2.6-Flash-MOPD_swa_moe_tp4_task")
HAVE_DENSE = os.path.isdir(_DENSE) and os.path.isfile(os.path.join(_DENSE, "meta.json"))
HAVE_MOE = os.path.isdir(_MOE) and os.path.isfile(os.path.join(_MOE, "meta.json"))
HAVE_SWA = os.path.isdir(_SWA) and os.path.isfile(os.path.join(_SWA, "meta.json"))


class AliasTest(unittest.TestCase):
    def test_boundary_aliases_cover_sglang_style(self):
        self.assertTrue(CA.boundary_hit("self_attn", ["attention"]))
        self.assertTrue(CA.boundary_hit("mlp", ["feed_forward"]))
        self.assertTrue(CA.boundary_hit("input_layernorm", ["attn_norm"]))
        self.assertTrue(CA.boundary_hit("post_attention_layernorm", ["ffn_norm"]))

    def test_weight_aliases_gate_up_vs_split(self):
        fused = ["mlp.gate_up_proj.weight", "mlp.down_proj.weight"]
        split = ["mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"]
        self.assertTrue(CA.has_weight("mlp.gate_up_proj", fused))
        self.assertFalse(CA.has_weight("mlp.gate_up_proj", split))
        self.assertTrue(CA.has_weight("mlp.gate_proj", split))
        self.assertTrue(CA.has_weight("mlp.up_proj", split))
        # fused gate_up must not satisfy MoE router role
        self.assertFalse(CA.has_weight("mlp.router", fused))

    def test_moe_router_not_confused_with_gate_proj(self):
        names = ["mlp.gate.weight", "mlp.experts.w13"]
        self.assertTrue(CA.has_weight("mlp.router", names))
        self.assertFalse(CA.has_weight("mlp.gate_proj", names))


class BackendParseTest(unittest.TestCase):
    def test_no_silent_moe_default(self):
        be = CA.parse_backends({}, [], framework="vllm", tables_root=CD.TABLES_ROOT)
        self.assertIsNone(be["moe_table"])
        self.assertIsNone(be["attn_table"])
        self.assertIsNone(be["ar_raw"])

    def test_regime_maps_known_moe(self):
        be = CA.parse_backends({"moe_backend": "aiter_triton_mxfp4_bf16"}, [],
                               framework="vllm", tables_root=CD.TABLES_ROOT)
        self.assertEqual(be["moe_table"], "aiter_w4a16_moe")

    def test_unknown_moe_stays_unresolved(self):
        be = CA.parse_backends({"moe_backend": "some_future_fp8_moe"}, [],
                               framework="vllm", tables_root=CD.TABLES_ROOT)
        self.assertEqual(be["moe_raw"], "some_future_fp8_moe")
        self.assertIsNone(be["moe_table"])

    def test_attn_and_ar_from_log(self):
        lines = [
            "Using TRITON_ATTN_DIFFKV for attention.",
            "Using ['QUICK_REDUCE', 'AITER_CUSTOM', 'PYNCCL'] all-reduce backends "
            "(in dispatch order) for group 'tp:0' out of potential backends: [].",
        ]
        be = CA.parse_backends({}, lines, framework="vllm", tables_root=CD.TABLES_ROOT)
        self.assertEqual(be["attn_raw"], "TRITON_ATTN_DIFFKV")
        self.assertEqual(be["attn_table"], "TRITON_ATTN_DIFFKV")
        # log first = dispatch candidate only; not the size-gated selection
        self.assertEqual(be["ar_log_first"], "quick_reduce")
        self.assertIsNone(be["ar_regime"])

    def test_ar_regime_preferred(self):
        be = CA.parse_backends({"ar_backend": "aiter_custom"}, [],
                               framework="vllm", tables_root=CD.TABLES_ROOT)
        self.assertEqual(be["ar_regime"], "aiter_custom")
        self.assertEqual(be["ar_raw"], "aiter_custom")


class RecipesTest(unittest.TestCase):
    def test_five_recipes_ship(self):
        ids = {r["id"] for r in CD.list_recipes()}
        self.assertEqual(ids, {
            "attn_qkv_paged", "attn_mla", "dense_mlp", "dense_mlp_split", "moe_routed",
            "linear_attn_gdn",  # N2 (tests/test_contract_draft_mla_gdn.py)
            # T6c (tests/test_contract_draft_stream_sparse.py)
            "hc_stream_attn", "hc_stream_ffn", "attn_sparse_latent",
            # I4 (tests/test_contract_draft_indexed.py)
            "attn_mla_indexed",
        })

    def test_split_mlp_recipe_matches_llama_style_names(self):
        facts = {
            "boundaries": ["attn_norm", "attention", "ffn_norm", "feed_forward"],
            "all_names": [
                "attn_norm.weight", "attention.wqkv.weight", "attention.wo.weight",
                "ffn_norm.weight", "feed_forward.gate_proj.weight", "feed_forward.up_proj.weight",
                "feed_forward.down_proj.weight",
            ],
            "params": {}, "deep": {},
            "is_moe": False, "is_dense_mlp": False, "is_split_mlp": True, "is_mla": False,
        }
        # normalize boundaries to canonical via match aliases
        facts["boundaries"] = ["input_layernorm", "self_attn", "post_attention_layernorm", "mlp"]
        # use SGLang-like weight names through aliases
        facts["all_names"] = [
            "input_layernorm.weight", "self_attn.qkv_proj.weight", "self_attn.o_proj.weight",
            "post_attention_layernorm.weight",
            "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
        ]
        split = next(r for r in CD.list_recipes() if r["id"] == "dense_mlp_split")
        fused = next(r for r in CD.list_recipes() if r["id"] == "dense_mlp")
        self.assertEqual(CA.recipe_match_reason(split, boundaries=facts["boundaries"],
                                                names=facts["all_names"]), "")
        self.assertIn("missing", CA.recipe_match_reason(fused, boundaries=facts["boundaries"],
                                                        names=facts["all_names"]))

    def test_mla_recipe_matches_low_rank_weights(self):
        names = ["self_attn.q_a_proj.weight", "self_attn.kv_a_proj_with_mqa.weight",
                 "self_attn.o_proj.weight", "input_layernorm.weight"]
        mla = next(r for r in CD.list_recipes() if r["id"] == "attn_mla")
        qkv = next(r for r in CD.list_recipes() if r["id"] == "attn_qkv_paged")
        self.assertEqual(CA.recipe_match_reason(mla, boundaries=["self_attn"], names=names), "")
        why_qkv = CA.recipe_match_reason(qkv, boundaries=["self_attn"], names=names)
        self.assertTrue(why_qkv)  # must not match: missing fused qkv and/or forbidden MLA weights
        self.assertTrue("missing" in why_qkv or "forbidden" in why_qkv)


class SyntheticSecondModelTest(unittest.TestCase):
    """Stand-in for a second, structurally different model (no local non-MiMo checkpoint)."""

    def _facts(self, **over):
        base = {
            "boundaries": ["self_attn", "mlp", "input_layernorm", "post_attention_layernorm"],
            "params": {
                "input_layernorm.weight": [[4096], "bfloat16"],
                "post_attention_layernorm.weight": [[4096], "bfloat16"],
                "self_attn.qkv_proj.weight": [[6144, 4096], "bfloat16"],
                "self_attn.o_proj.weight": [[4096, 4096], "bfloat16"],
                "mlp.gate_proj.weight": [[11008, 4096], "bfloat16"],
                "mlp.up_proj.weight": [[11008, 4096], "bfloat16"],
                "mlp.down_proj.weight": [[4096, 11008], "bfloat16"],
            },
            "deep": {},
            "all_names": [],
            "tp": 2, "gfx": "gfx942", "hidden": 4096, "nh": 16, "nkv": 16, "hd": 128, "vhd": 128,
            "attn_out": 2048, "rotary_dim": 128, "eps": 1e-5, "v_scale": 1.0, "rope_theta": 10000.0,
            "attn_scale": 128 ** -0.5, "qkv_dtype": "bf16", "o_proj_dtype": "bf16",
            "mlp_weight_dtype": "bf16", "mlp_dynamic_act": False, "gate_up": 0, "inter": 11008,
            "moe_inter_per_rank": 0, "n_experts": 0, "topk": 0, "router_scoring": "softmax",
            "norm_topk_prob": True, "n_group": 0, "topk_group": 0, "router_bias": False,
            "has_input_layernorm": True, "has_post_layernorm": True, "has_sinks": False,
            "has_shared_expert": False, "sliding_window": None, "input_norm_residual": True,
            "layer_index": 1, "layer_kind": "dense", "widths": [1], "target": "",
            "qkv_backend": "unquantized_linear", "qkv_backend_path": "vllm/unquantized_linear",
            "o_proj_backend": "unquantized_linear", "o_proj_backend_path": "vllm/unquantized_linear",
            "mlp_linear_backend": "unquantized_linear", "mlp_linear_backend_path": "vllm/unquantized_linear",
            "attn_backend": "TRITON_ATTN_DIFFKV", "attn_backend_path": "vllm/TRITON_ATTN_DIFFKV",
            "moe_backend": "", "moe_backend_path": "", "moe_raw": None, "attn_raw": "TRITON_ATTN_DIFFKV",
            "ar_backend": "aiter_custom", "ar_round": "trunc", "ar_round_source": "backend_table",
            "backend_unresolved": [], "block": (128, 128),
            "is_dense_mlp": False, "is_split_mlp": True, "is_moe": False, "is_mla": False,
            "kv_lora": 0, "rope_dim": 128, "nope_dim": 0, "backend_lines": [], "weight_resolved": {},
            "cfg": {}, "meta": {},
        }
        base["all_names"] = list(base["params"])
        base.update(over)
        if "params" in over:
            base["all_names"] = list(base["params"]) + list(base.get("deep") or [])
        return base

    def test_llama_like_split_selects_dense_mlp_split(self):
        stages, _, report = CD.build_stages(self._facts())
        self.assertIn("dense_mlp_split", report["recipes"])
        self.assertNotIn("dense_mlp", report["recipes"])
        self.assertNotIn("moe_routed", report["recipes"])
        ids = [s["id"] for s in stages]
        self.assertEqual(ids[:2], ["input_norm", "qkv_proj"])
        self.assertIn("gate_proj", ids)
        self.assertIn("up_proj", ids)

    def test_mla_plus_shared_moe(self):
        params = {
            "input_layernorm.weight": [[7168], "bfloat16"],
            "post_attention_layernorm.weight": [[7168], "bfloat16"],
            "self_attn.q_a_proj.weight": [[1536, 7168], "bfloat16"],
            "self_attn.kv_a_proj_with_mqa.weight": [[576, 7168], "bfloat16"],
            "self_attn.o_proj.weight": [[7168, 16384], "bfloat16"],
            "mlp.gate.weight": [[256, 7168], "bfloat16"],
            "mlp.shared_experts.gate_proj.weight": [[2048, 7168], "bfloat16"],
        }
        deep = {"mlp.experts.w13_weight.storage.data": [[256, 1, 1], "uint8"]}
        f = self._facts(
            params=params, deep=deep, hidden=7168, is_split_mlp=False, is_dense_mlp=False,
            is_moe=True, is_mla=True, has_shared_expert=True, n_experts=256, topk=8,
            moe_backend="aiter_w4a16_moe", moe_backend_path="vllm/aiter_w4a16_moe",
            moe_raw="aiter_triton_mxfp4_bf16",
            attn_backend="TRITON_ATTN_DIFFKV", attn_backend_path="vllm/TRITON_ATTN_DIFFKV",
        )
        stages, _, report = CD.build_stages(f)
        self.assertIn("attn_mla", report["recipes"])
        self.assertIn("moe_routed", report["recipes"])
        self.assertNotIn("attn_qkv_paged", report["recipes"])
        ids = [s["id"] for s in stages]
        self.assertIn("mla_absorb", ids)
        self.assertIn("shared_experts", ids)
        self.assertIn("router", ids)

    def test_unknown_moe_backend_omits_templates(self):
        f = self._facts(
            is_split_mlp=False, is_dense_mlp=False, is_moe=True,
            params={
                "input_layernorm.weight": [[4096], "bfloat16"],
                "post_attention_layernorm.weight": [[4096], "bfloat16"],
                "self_attn.qkv_proj.weight": [[6144, 4096], "bfloat16"],
                "self_attn.o_proj.weight": [[4096, 4096], "bfloat16"],
                "mlp.gate.weight": [[64, 4096], "bfloat16"],
            },
            deep={"mlp.experts.x": 1},
            moe_backend="", moe_backend_path="", moe_raw="unknown_moe",
            n_experts=64, topk=4,
        )
        stages, _, report = CD.build_stages(f)
        self.assertIn("moe_routed", report["recipes"])
        by_id = {s["id"]: s for s in stages}
        self.assertIsNone(by_id["router"].get("template"))
        self.assertIsNone(by_id["experts_ar"].get("template"))


def _rowmajor(shape):
    out, acc = [], 1
    for s in reversed(shape):
        out.append(acc)
        acc *= s
    return list(reversed(out))


def _synthetic(kind):
    """Freeze facts of a synthetic layer (no checkpoint): ``dense_bf16`` (Llama-like, split MLP),
    ``dense_fp8`` (fused gate_up, fp8 block weights), ``moe`` (mxfp4 routed experts), ``mla``."""
    H = 7168 if kind == "mla" else 4096
    idx = {"input_layernorm.weight": [[H], "bfloat16"], "post_attention_layernorm.weight": [[H], "bfloat16"]}
    fp8 = kind == "dense_fp8"
    wdt = "float8_e4m3fnuz" if fp8 else "bfloat16"
    if kind == "mla":
        idx.update({"self_attn.q_a_proj.weight": [[1536, H], "bfloat16"],
                    "self_attn.kv_a_proj_with_mqa.weight": [[576, H], "bfloat16"],
                    "self_attn.o_proj.weight": [[H, 4096], "bfloat16"]})
    else:
        idx.update({"self_attn.qkv_proj.weight": [[3072, H], wdt], "self_attn.o_proj.weight": [[H, 2048], "bfloat16"]})
        if fp8:
            idx["self_attn.qkv_proj.weight_scale_inv"] = [[24, 32], "float32"]
    if kind == "dense_bf16":
        idx.update({"mlp.gate_proj.weight": [[5504, H], "bfloat16"], "mlp.up_proj.weight": [[5504, H], "bfloat16"],
                    "mlp.down_proj.weight": [[H, 5504], "bfloat16"]})
    if kind == "dense_fp8":
        idx.update({"mlp.gate_up_proj.weight": [[11008, H], wdt], "mlp.gate_up_proj.weight_scale_inv": [[86, 32], "float32"],
                    "mlp.down_proj.weight": [[H, 5504], wdt], "mlp.down_proj.weight_scale_inv": [[32, 43], "float32"]})
    deep = {}
    if kind in ("moe", "mla"):
        idx.update({"mlp.gate.weight": [[64, H], "bfloat16"], "mlp.gate.e_score_correction_bias": [[64], "float32"]})
        deep = {"mlp.experts|w13_weight.storage.data": [[64, H // 2, 1024], "uint8", [H // 2 * 1024, 1, H // 2]],
                "mlp.experts|quant_method.moe_quant_config._w1.scale.b_mx_scale.storage.data":
                    [[64, H // 32, 1024], "uint8", [H // 32 * 1024, 1024, 1]],
                "mlp.experts|w2_weight.storage.data": [[64, 256, H], "uint8", [256 * H, 1, 256]],
                "mlp.experts|quant_method.moe_quant_config._w2.scale.b_mx_scale.storage.data":
                    [[64, 16, H], "uint8", [16 * H, H, 1]]}
    for n, e in idx.items():
        e.append(_rowmajor(e[0]))
    widx = dict(idx, **deep)
    names = list(widx)
    moe = kind in ("moe", "mla")
    f = {
        "boundaries": ["self_attn", "mlp", "input_layernorm", "post_attention_layernorm"],
        "params": idx, "deep": deep, "buffers": {}, "all_names": names, "weight_index": widx,
        "weight_strides": {n: e[2] for n, e in widx.items()}, "stride_source": {n: "index" for n in widx},
        "tp": 2, "gfx": "gfx942", "hidden": H, "nh": 16, "nkv": 4, "hd": 128, "vhd": 128, "attn_out": 2048,
        "qkv_out": 3072, "rotary_dim": 128, "eps": 1e-5, "v_scale": 1.0, "rope_theta": 1e6,
        "attn_scale": 128 ** -0.5, "qkv_dtype": "fp8_e4m3fnuz" if fp8 else "bf16", "o_proj_dtype": "bf16",
        "mlp_weight_dtype": "fp8_e4m3fnuz" if fp8 else "bf16", "mlp_dynamic_act": fp8, "gate_up": 11008,
        "inter": 5504, "moe_inter_per_rank": 512, "n_experts": 64 if moe else 0, "topk": 4 if moe else 0,
        "router_scoring": "sigmoid", "norm_topk_prob": True, "n_group": 1, "topk_group": 1, "router_bias": moe,
        "has_input_layernorm": True, "has_post_layernorm": True, "has_sinks": False, "has_shared_expert": False,
        "sliding_window": None, "sliding_window_or_0": 0, "input_norm_residual": True, "layer_index": 3,
        "layer_kind": kind, "widths": [1], "target": "", "block": (128, 128),
        "qkv_backend": "fp8_block_linear" if fp8 else "unquantized_linear",
        "qkv_backend_path": "vllm/fp8_block_linear" if fp8 else "vllm/unquantized_linear",
        "o_proj_backend": "unquantized_linear", "o_proj_backend_path": "vllm/unquantized_linear",
        "mlp_linear_backend": "fp8_block_linear" if fp8 else "unquantized_linear",
        "mlp_linear_backend_path": "vllm/fp8_block_linear" if fp8 else "vllm/unquantized_linear",
        "attn_backend": "TRITON_ATTN_DIFFKV", "attn_backend_path": "vllm/TRITON_ATTN_DIFFKV",
        "moe_backend": "aiter_w4a16_moe" if moe else "", "moe_backend_path": "vllm/aiter_w4a16_moe" if moe else "",
        "moe_raw": None, "attn_raw": "TRITON_ATTN_DIFFKV", "ar_backend": "aiter_custom", "ar_round": "trunc",
        "ar_round_source": "backend_table", "backend_unresolved": [],
        "is_dense_mlp": kind == "dense_fp8", "is_split_mlp": kind == "dense_bf16", "is_moe": moe,
        "is_mla": kind == "mla", "kv_lora": 512, "rope_dim": 64, "nope_dim": 128, "backend_lines": [],
        "weight_resolved": {}, "meta": {},
        "cfg": {"quantization_config": {"weight_block_size": [128, 128]}} if fp8 else {},
        "env": {"VLLM_ROCM_USE_AITER": "1"}, "model_dtype": "bf16", "width": 1,
        "golden": {"inductor": False, "cudagraph": False, "full_decode_cudagraph": False, "capture_sizes": [],
                   "custom_ops": ["all"]},
        "model_src": {"attrs": {"input_layernorm": "RMSNorm", "post_attention_layernorm": "RMSNorm",
                                **({} if moe else {"mlp": "ToyMLP", "ToyMLP.act_fn": "SiluAndMul"})},
                      "calls": {"FusedMoE": [{"scoring_func": "sigmoid"}]} if moe else {}},
        # the paged-attention facts the qk_rope (rope_kv) / attn (decode_attention) requests read: a bf16
        # [blocks, kv_heads 4, block 16, qk 128 + v 128] cache
        "kv_cache_dtype": "auto", "kv_block_size": 16, "kv_cache_stride": [4 * 16 * 256, 16 * 256, 256, 1],
        "block_table_stride": 64, "rotary_dim_or_none": 128, "rope_is_neox": True, "rope_kind": "plain",
        "softmax_scale": 128 ** -0.5, "v_multiplier": 1.0, "max_model_len": 4096,
        "moe_routed_scaling_factor": 1.0 if moe else None,
        "router_logits_dtype": "fp32" if moe else None, "router_renormalize": True if moe else None,
        "n_group_cfg": 1 if moe else None, "topk_group_cfg": 1 if moe else None,
        "expert_parallel": False, "ir_op_priority": None,
    }
    return f


class DeployMapTest(unittest.TestCase):
    """I2: deploy comes from Freeze facts through deploy_map.json; nothing is defaulted by stage id."""

    def test_lint_recipes_passes_on_the_shipped_recipes(self):
        self.assertEqual(CD.lint_recipes(), [])

    def test_a_situ_epilogue_reads_its_constants_from_the_config(self):
        f = _synthetic("dense_fp8")
        f["model_src"]["attrs"]["ToyMLP.act_fn"] = "SituAndMul"
        f["cfg"] = dict(f["cfg"], activation_situ_beta=4.0, activation_situ_linear_beta=None)
        stages, _, report = CD.build_stages(f)
        gu = next(s for s in stages if s["id"] == "gate_up")["template"]
        self.assertTrue(gu["resolve_ok"], report["resolve_notes"])
        self.assertEqual((gu["deploy"]["epilogue_act"], gu["deploy"]["situ_beta"], gu["deploy"]["situ_linear_beta"]),
                         ("situ", 4.0, None))
        self.assertEqual((gu["op_params"]["epilogue"], gu["op_params"]["epi_beta"], gu["op_params"]["epi_linear_beta"]),
                         ("situ_mul", 4.0, None))
        # no config fields: the constants are not given and the stage is out of scope, not defaulted
        f = _synthetic("dense_fp8")
        f["model_src"]["attrs"]["ToyMLP.act_fn"] = "SituAndMul"
        stages, _, report = CD.build_stages(f)
        gu = next(s for s in stages if s["id"] == "gate_up")["template"]
        self.assertFalse(gu["resolve_ok"])
        self.assertTrue(next(n for n in report["resolve_notes"] if n["stage"] == "gate_up")["out_of_scope"])

    def test_the_norm_priority_is_the_captured_one_for_the_stage_residual(self):
        f = _synthetic("dense_fp8")
        f["ir_op_priority"] = {"rms_norm": ["native"], "fused_add_rms_norm": ["vllm_c", "native"]}
        stages, _, _ = CD.build_stages(f)
        post = next(s for s in stages if s["id"] == "post_norm")["template"]
        self.assertEqual((post["deploy"]["priority"], post["deploy_sources"]["priority"]), (["vllm_c", "native"], "expr"))
        # not recorded: no deploy value, the table's default recomputes vLLM's choice
        stages, _, _ = CD.build_stages(_synthetic("dense_fp8"))
        self.assertNotIn("priority", next(s for s in stages if s["id"] == "post_norm")["template"]["deploy"])

    def test_a_required_rule_that_reads_nothing_is_missing_despite_the_table_default(self):
        """gate_up absorbs mlp.act_fn: an act class the rule cannot map (or read) must not fall back to the
        linear table's no-activation default; an unreadable routed scale must not fall to 'unscaled'."""
        f = _synthetic("dense_fp8")
        f["model_src"]["attrs"]["ToyMLP.act_fn"] = "GeluAndMul"
        stages, _, report = CD.build_stages(f)
        gu = next(s for s in stages if s["id"] == "gate_up")["template"]
        self.assertFalse(gu["resolve_ok"])
        note = next(n for n in report["resolve_notes"] if n["stage"] == "gate_up")
        self.assertIn("epilogue_act", note["missing"])
        self.assertIn("never the table's no-activation default", note["missing_how"]["epilogue_act"]["why"])
        # the same layer with a mapped activation resolves (the fixture's SiluAndMul)
        stages, _, _ = CD.build_stages(_synthetic("dense_fp8"))
        gu = next(s for s in stages if s["id"] == "gate_up")["template"]
        self.assertTrue(gu["resolve_ok"])
        self.assertEqual(gu["op_params"]["epilogue"], "silu_mul")
        # a stage without "act" (down_ar) does not read the rule at all
        dn = next(s for s in stages if s["id"] == "down_ar")["template"]
        self.assertNotIn("epilogue_act", dn["deploy"])
        self.assertEqual(dn["op_params"]["epilogue"], "")
        f = _synthetic("moe")
        f["moe_routed_scaling_factor"] = None
        stages, _, report = CD.build_stages(f)
        ex = next(s for s in stages if s["id"] == "experts_ar")["template"]
        self.assertFalse(ex["resolve_ok"])
        self.assertIn("routed_scaling_factor",
                      next(n for n in report["resolve_notes"] if n["stage"] == "experts_ar")["missing"])

    def test_lint_catches_a_stray_deploy_key_and_an_uncovered_input(self):
        r = {"id": "x", "stages": [{"id": "s", "template": {"op": "linear", "backend": "vllm/unquantized_linear",
                                                           "weight": "self_attn.o_proj",
                                                           "deploy": {"block_k": 128}}}]}
        probs = CD.lint_recipes([r])
        self.assertTrue(any("'block_k' is not an input" in p for p in probs), probs)
        probs = CD.lint_recipes([r], dmap={"tables": {}})
        self.assertTrue(any("has no rule for the table inputs" in p for p in probs), probs)
        r["stages"][0]["template"].pop("weight")
        self.assertTrue(any("$weight role" in p for p in CD.lint_recipes([r])))

    def test_every_recipe_resolves_on_synthetic_facts(self):
        seen = set()
        for kind in ("dense_bf16", "dense_fp8", "moe", "mla"):
            stages, _, report = CD.build_stages(_synthetic(kind))
            seen.update(report["recipes"])
            for st in stages:
                t = st.get("template")
                if not t:
                    continue
                with self.subTest(kind=kind, stage=st["id"]):
                    self.assertTrue(t.get("resolve_ok"), (t.get("deploy"), report.get("resolve_notes"),
                                                          report.get("resolve_errors")))
        # linear_attn_gdn: its delta_rule stage reads facts Freeze does not record yet (state dtype /
        # strides), so it resolves only once they are supplied: tests/test_contract_draft_mla_gdn.py
        # T6c: the stream-mix / sparse latent attention recipes request no template (template-less knowledge
        # tables only); they are drafted on DSv4-shaped facts in tests/test_contract_draft_stream_sparse.py
        # I4: attn_mla_indexed's attention reads two measured inputs of a binary kernel (no default), so it
        # resolves only once they are supplied; drafted on indexed-MLA facts in tests/test_contract_draft_indexed.py
        self.assertEqual(seen, {r["id"] for r in CD.list_recipes()}
                         - {"linear_attn_gdn", "hc_stream_attn", "hc_stream_ffn", "attn_sparse_latent",
                            "attn_mla_indexed"})

    def test_scale_stride_comes_from_the_index(self):
        stages, _, _ = CD.build_stages(_synthetic("dense_fp8"))
        gu = next(s for s in stages if s["id"] == "gate_up")["template"]
        self.assertEqual(gu["deploy"]["scale_stride"], [32, 1])
        self.assertEqual(gu["deploy"]["weight_stride"], [4096, 1])
        self.assertEqual(gu["deploy"]["weight_block"], [128, 128])
        self.assertEqual(gu["deploy_sources"]["scale_stride"], "weight_stride")

    def test_a_missing_stride_is_reported_never_defaulted(self):
        f = _synthetic("dense_fp8")
        for n in list(f["weight_strides"]):
            if "gate_up_proj" in n:
                del f["weight_strides"][n]
                f["stride_source"][n] = "missing"
        stages, _, report = CD.build_stages(f)
        gu = next(s for s in stages if s["id"] == "gate_up")["template"]
        self.assertFalse(gu["resolve_ok"])
        self.assertNotIn("scale_stride", gu["deploy"])
        self.assertNotIn([1, 1], list(gu["deploy"].values()))
        note = next(n for n in report["resolve_notes"] if n["stage"] == "gate_up")
        self.assertIn("scale_stride", note["missing"])
        self.assertIn("how", note["missing_how"]["scale_stride"])
        self.assertIn("stride", note["missing_how"]["scale_stride"]["why"])

    def test_the_attention_stage_declares_its_kv_write(self):
        """I5: a kv stage gets kv_write with the cache layout from the attention table's own rules."""
        f = _synthetic("dense_bf16")
        f.update(kv_cache_dtype="fp8", kv_block_size=16, kv_cache_stride=[10240, 5120, 320, 1], nkv=2, hd=192,
                 vhd=128)
        stages, _, report = CD.build_stages(f)
        a = next(s for s in stages if s["id"] == "attn")
        self.assertEqual(a["kv_write"]["layout"], {
            "kv_strides": {"page": 10240, "head": 5120, "pos": 320, "v_offset": 192}, "kv_fmt": "fp8_e4m3fnuz",
            "kv_heads": 2, "qk": 192, "v": 128, "block_size": 16})
        self.assertGreater(a["kv_write"]["numerics"]["tol"], 0.0625)
        # no captured cache geometry: the layout is left to the Contract and reported
        f = _synthetic("dense_bf16")
        f.update(kv_cache_dtype="fp8", kv_block_size=None, kv_cache_stride=None)
        stages, _, report = CD.build_stages(f)
        a = next(s for s in stages if s["id"] == "attn")
        self.assertIsNone(a["kv_write"]["layout"])
        self.assertTrue(any(n["op"] == "kv_write" for n in report["resolve_notes"]))

    def test_no_stage_id_defaults_in_the_source(self):
        import ast
        src = open(os.path.join(os.path.join(os.path.dirname(_HERE), "scripts"), "contract_draft.py")).read()
        tree = ast.parse(src)
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_fill_template")
        calls = [ast.unparse(n) for n in ast.walk(fn) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute) and n.func.attr == "setdefault"
                 and isinstance(n.func.value, ast.Name) and n.func.value.id == "deploy"]
        self.assertEqual(calls, [], "deploy defaults by stage id are back in _fill_template")
        ids = {"o_proj_ar", "gate_up", "down_ar"}
        consts = {n.value for n in ast.walk(fn) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        self.assertFalse(ids & consts, ids & consts)


class WeightStrideTest(unittest.TestCase):
    """I1: strides come from the weight index, else rank0.pt, else they are missing (never guessed)."""

    def _task(self, d, index, payload=None):
        os.makedirs(os.path.join(d, "layer_weights"))
        with open(os.path.join(d, "layer_weights", "rank0.json"), "w") as fh:
            json.dump(index, fh)
        with open(os.path.join(d, "meta.json"), "w") as fh:
            json.dump({"tp": 1}, fh)
        if payload is not None:
            import torch
            torch.save(payload, os.path.join(d, "layer_weights", "rank0.pt"))
        return d

    def test_new_index_carries_the_stride(self):
        with tempfile.TemporaryDirectory() as d:
            self._task(d, {"params": {"a.weight": [[8, 4], "bfloat16", [1, 8]]}})
            f = CD.collect_facts(d)
            self.assertEqual(CD.weight_stride(f, "a.weight"), ([1, 8], "index"))

    def test_old_index_falls_back_to_the_pt(self):
        try:
            import torch
        except ImportError:
            self.skipTest("needs torch")
        with tempfile.TemporaryDirectory() as d:
            w = torch.zeros(4, 8, dtype=torch.bfloat16).t()          # [8, 4], stride (1, 8)
            s = torch.zeros(3, 32, dtype=torch.float32)                # contiguous [32, 1]
            self._task(d, {"params": {"a.weight": [[8, 4], "bfloat16"], "a.weight_scale_inv": [[3, 32], "float32"]}},
                       {"params": {"a.weight": w, "a.weight_scale_inv": s}, "buffers": {}, "attrs": {},
                        "deep": {}, "layer_class": "x:Y"})
            f = CD.collect_facts(d)
            self.assertEqual(CD.weight_stride(f, "a.weight"), ([1, 8], "pt"))
            self.assertEqual(CD.weight_stride(f, "a.weight_scale_inv"), ([32, 1], "pt"))
            self.assertEqual(f["stride_source"]["a.weight"], "pt")

    def test_no_index_stride_and_no_pt_is_missing(self):
        with tempfile.TemporaryDirectory() as d:
            self._task(d, {"params": {"a.weight": [[8, 4], "bfloat16"]}})
            f = CD.collect_facts(d)
            self.assertEqual(CD.weight_stride(f, "a.weight"), (None, "missing"))
            self.assertEqual(CD.weight_stride(f, "not.there"), (None, "missing"))


class ModelSourceTest(unittest.TestCase):
    """Facts read off the layer's model source: constructor keywords, submodule classes, the scale."""

    SRC = '''
import torch
class ToyAttention:
    def __init__(self, config):
        self.head_dim = config.head_dim
        self.scaling = self.head_dim ** -0.5
        self.attn = Attention(self.num_heads, self.head_dim, self.scaling, num_kv_heads=2)
class MsAttention:
    def __init__(self, config):
        self.scaling = self.qk_head_dim ** -0.5
        self.scaling = self.scaling * mscale * mscale
        self.attn = Attention(4, 8, self.scaling)
class ToyMoE:
    def __init__(self, config):
        self.gate = GateLinear(8, 4, out_dtype=torch.float32)
        self.experts = FusedMoE(num_experts=4, renormalize=config.norm_topk_prob, scoring_func="softmax",
                                router_logits_dtype=self.gate.out_dtype)
class ToyDecoderLayer:
    def __init__(self, config):
        self.self_attn = {attn}(config)
        self.input_layernorm = RMSNorm(8, eps=1e-5)
        self.mlp = ToyMoE(config)
'''

    def _src(self, attn):
        import model_source as MS
        d = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, d)
        os.makedirs(os.path.join(d, "pkg"))
        with open(os.path.join(d, "pkg", "toy.py"), "w") as fh:
            fh.write(self.SRC.replace("{attn}", attn))
        return MS, MS.read("pkg.toy:ToyDecoderLayer.forward", d, {"norm_topk_prob": False})

    def test_keywords_classes_and_scale(self):
        MS, s = self._src("ToyAttention")
        moe = ("FusedMoE",)
        self.assertEqual(MS.kw(s, moe, "scoring_func"), "softmax")
        self.assertIs(MS.kw(s, moe, "renormalize"), False)                 # config.norm_topk_prob resolved
        self.assertEqual(MS.kw(s, moe, "router_logits_dtype"), "fp32")      # through self.gate's out_dtype
        self.assertEqual(MS.kw(s, moe, "activation", absent="silu"), "silu")
        self.assertEqual(MS.kw(s, ("RMSNorm",), "eps"), 1e-5)
        self.assertEqual(MS.attr_class(s, "input_layernorm"), "RMSNorm")
        self.assertAlmostEqual(MS.attention_scale(s, {"head_dim": 64}), 0.125)

    def test_an_ambiguous_scale_is_not_guessed(self):
        MS, s = self._src("MsAttention")                                    # assigned twice (an mscale fix-up)
        self.assertIsNone(MS.attention_scale(s, {"qk_head_dim": 64}))
        MS, s = self._src("attn_cls")                                       # class chosen through a variable
        self.assertIsNone(MS.attention_scale(s, {"head_dim": 64}))


class HeadsFromWeightsTest(unittest.TestCase):
    def test_loaded_shapes_win_over_a_config_of_another_layer_type(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "layer_weights"))
            cfg = os.path.join(d, "model")
            os.makedirs(cfg)
            # the config describes the other layer type: 4 kv heads (1 per rank at tp 4)
            json.dump({"num_attention_heads": 64, "num_key_value_heads": 4, "head_dim": 192, "v_head_dim": 128,
                       "hidden_size": 4096}, open(os.path.join(cfg, "config.json"), "w"))
            json.dump({"params": {"self_attn.qkv_proj.weight": [[3712, 4096], "bfloat16", [4096, 1]],
                                  "self_attn.o_proj.weight": [[4096, 2048], "bfloat16", [2048, 1]]}},
                      open(os.path.join(d, "layer_weights", "rank0.json"), "w"))
            json.dump({"tp": 4, "model_path": cfg}, open(os.path.join(d, "meta.json"), "w"))
            f = CD.collect_facts(d)
            self.assertEqual((f["nh"], f["nkv"], f["qkv_out"], f["heads_source"]), (16, 2, 3712, "weights"))


@unittest.skipUnless(HAVE_SWA, "swa_moe freeze not on disk")
class MimoStrideTest(unittest.TestCase):
    def test_strides_of_the_captured_layer(self):
        f = CD.collect_facts(_SWA)
        self.assertEqual(CD.weight_stride(f, "self_attn.qkv_proj.weight_scale_inv")[0], [32, 1])
        self.assertEqual(CD.weight_stride(f, "self_attn.o_proj.weight")[0], [2048, 1])
        self.assertIn(f["stride_source"]["self_attn.o_proj.weight"], ("index", "pt"))


@unittest.skipUnless(HAVE_DENSE, "full_dense freeze not on disk")
class DenseDraftTest(unittest.TestCase):
    def test_facts_and_recipes(self):
        f = CD.collect_facts(_DENSE)
        self.assertEqual(f["hidden"], 4096)
        self.assertTrue(f["is_dense_mlp"])
        self.assertFalse(f["is_moe"])
        self.assertFalse(f["is_mla"])
        # strict: only set when Freeze said so
        self.assertTrue(f["moe_backend"] in ("", "aiter_w4a16_moe") or f["moe_raw"])
        stages, checks, report = CD.build_stages(f)
        self.assertEqual(report["recipes"], ["attn_qkv_paged", "dense_mlp"])
        ids = [s["id"] for s in stages]
        self.assertEqual(ids, ["input_norm", "qkv_proj", "qk_rope", "attn", "o_proj_ar",
                               "post_norm", "gate_up", "down_ar"])
        gu = next(s for s in stages if s["id"] == "gate_up")
        # the act-and-mul is the gate_up stage's epilogue: [w, inter] out, consumed by down_ar
        self.assertEqual([o["name"] for o in gu["outputs"]], ["act"])
        self.assertEqual(next(s for s in stages if s["id"] == "down_ar")["inputs"][0]["name"], "act")

    def test_draft_writes_files(self):
        with tempfile.TemporaryDirectory() as d:
            r = CD.draft(_DENSE, d)
            self.assertTrue(r["ok"])
            for name in ("stages.json", "ref_stages.py", "native_sources.json", "draft_report.json"):
                self.assertTrue(os.path.isfile(os.path.join(d, name)), name)
            rep = json.load(open(os.path.join(d, "draft_report.json")))
            self.assertIn("backends", rep)


@unittest.skipUnless(HAVE_MOE, "full_moe freeze not on disk")
class MoeDraftTest(unittest.TestCase):
    def test_moe_split_for_templates(self):
        f = CD.collect_facts(_MOE)
        self.assertTrue(f["is_moe"])
        # regime should map aiter_triton_mxfp4_bf16 → table
        self.assertEqual(f["moe_backend"], "aiter_w4a16_moe")
        # AR: table size-gate, not log's first dispatch candidate
        self.assertEqual(f["ar_backend"], "aiter_custom")
        self.assertEqual(f["ar_round"], "trunc")
        stages, _, report = CD.build_stages(f)
        self.assertEqual(report["recipes"], ["attn_qkv_paged", "moe_routed"])
        tmpl = {s["id"]: (s.get("template") or {}).get("op") if isinstance(s.get("template"), dict) else None
                for s in stages}
        self.assertEqual(tmpl["router"], "router_topk")
        self.assertEqual(tmpl["experts_ar"], "moe_experts")


@unittest.skipUnless(HAVE_SWA, "swa_moe freeze not on disk")
class SwaDraftTest(unittest.TestCase):
    def test_sinks_and_window(self):
        f = CD.collect_facts(_SWA)
        self.assertTrue(f["has_sinks"])
        self.assertEqual(f["sliding_window"], 128)


if __name__ == "__main__":
    unittest.main()


# (appended for V2; run with ``python3 -m unittest tests.test_contract_draft``)
class AttnBackendLogTest(unittest.TestCase):
    """parse_backends recognises the ROCm attention backends from the server log and maps them to
    their tables; ambiguous or unknown names stay unresolved (no silent substitute)."""

    def _be(self, lines, regime=None):
        return CA.parse_backends(regime or {}, lines, framework="vllm", tables_root=CD.TABLES_ROOT)

    def test_platform_selection_line(self):
        be = self._be(["INFO 11-14 [rocm.py:903] Using ROCM_ATTN backend out of potential backends: "
                       "['ROCM_ATTN', 'ROCM_AITER_UNIFIED_ATTN', 'TRITON_ATTN']."])
        self.assertEqual((be["attn_raw"], be["attn_table"]), ("ROCM_ATTN", "ROCM_ATTN"))
        self.assertNotIn("attn", be["unresolved"])

    def test_selected_via_flag(self):
        be = self._be(["Using ROCM_AITER_UNIFIED_ATTN backend (selected via --attention-backend)."])
        self.assertEqual(be["attn_table"], "ROCM_AITER_UNIFIED_ATTN")

    def test_override_line(self):
        be = self._be(["Found incompatible backend(s) [ROCM_ATTN] with decoder. Overriding with "
                       "ROCM_AITER_UNIFIED_ATTN out of potential backends: ['ROCM_AITER_UNIFIED_ATTN']."])
        self.assertEqual(be["attn_table"], "ROCM_AITER_UNIFIED_ATTN")

    def test_impl_line(self):
        be = self._be(["INFO Using aiter unified attention for RocmAiterUnifiedAttentionImpl"])
        self.assertEqual(be["attn_raw"], "ROCM_AITER_UNIFIED_ATTN")
        self.assertEqual(be["attn_table"], "ROCM_AITER_UNIFIED_ATTN")

    def test_model_override_wins_over_the_platform_line(self):
        be = self._be(["Using ROCM_ATTN backend out of potential backends: ['ROCM_ATTN'].",
                       "[model.py:342] Using TRITON_ATTN_DIFFKV for attention."])
        self.assertEqual(be["attn_table"], "TRITON_ATTN_DIFFKV")
        self.assertEqual(set(be["attn_candidates"]), {"ROCM_ATTN", "TRITON_ATTN_DIFFKV"})

    def test_two_backends_on_equal_lines_are_ambiguous(self):
        be = self._be(["Using ROCM_ATTN backend out of potential backends: ['ROCM_ATTN'].",
                       "Using ROCM_AITER_UNIFIED_ATTN backend out of potential backends: ['ROCM_AITER_UNIFIED_ATTN']."])
        self.assertIsNone(be["attn_raw"])
        self.assertIsNone(be["attn_table"])
        self.assertIn("attn", be["unresolved"])

    def test_unknown_backend_stays_unresolved(self):
        be = self._be(["Using FLEX_ATTENTION backend out of potential backends: ['FLEX_ATTENTION']."])
        self.assertEqual(be["attn_raw"], "FLEX_ATTENTION")
        self.assertIsNone(be["attn_table"])
        self.assertIn("attn", be["unresolved"])

    def test_vit_and_all_reduce_lines_are_not_attention(self):
        be = self._be(["Using AITER Flash Attention backend for ViT model.",
                       "Using ['QUICK_REDUCE', 'PYNCCL'] all-reduce backends (in dispatch order) for group 'tp:0' "
                       "out of potential backends: []."])
        self.assertIsNone(be["attn_raw"])
        self.assertEqual(be["attn_candidates"], [])

    def test_regime_wins(self):
        be = self._be(["Using ROCM_ATTN backend out of potential backends: ['ROCM_ATTN']."],
                      regime={"attn_backend": "ROCM_AITER_UNIFIED_ATTN"})
        self.assertEqual(be["attn_table"], "ROCM_AITER_UNIFIED_ATTN")

    def test_new_tables_ship_and_validate(self):
        import backend_table as BT
        for name in ("ROCM_ATTN", "ROCM_AITER_UNIFIED_ATTN"):
            with self.subTest(table=name):
                self.assertTrue(CA.table_exists("vllm", name, CD.TABLES_ROOT))
                self.assertEqual(BT.validate(BT.load(name)), [])
                self.assertIn("decode_attention", BT.load(name)["ops"])

    def test_pending_tables_stay_out_of_the_lint_set(self):
        # deploy_map does not cover them yet; lint_recipes checks ATTN_BACKEND_TO_TABLE only
        self.assertFalse(set(CA.ATTN_BACKEND_TO_TABLE_PENDING_DEPLOY) & set(CA.ATTN_BACKEND_TO_TABLE))

    def test_rocm_tables_are_listed_and_covered_by_the_deploy_map(self):
        dmap = CD.load_deploy_map()
        for name in ("ROCM_ATTN", "ROCM_AITER_UNIFIED_ATTN"):
            with self.subTest(table=name):
                self.assertEqual(CA.ATTN_BACKEND_TO_TABLE.get(name), name)
                self.assertIn(name, dmap.get("tables") or {})


class MoeV8BackendNamesTest(unittest.TestCase):
    """V7 / V8: the fp8 block-scaled and the unquantized MoE tables, and the names that select them.

    The names wait for deploy_map.json (lint-recipes needs a rule for every input of every table in
    MOE_BACKEND_TO_TABLE); until then they must not map anywhere else, and once listed they must map
    to these tables."""

    V8_NAMES = {"aiter_fp8_block_moe": "aiter_fp8_block_moe", "AiterFp8BlockExperts": "aiter_fp8_block_moe",
                "unquantized_moe": "unquantized_moe",
                "AiterUnquantizedExperts": "unquantized_moe", "ROCm AITER:Unquantized": "unquantized_moe",
                "TRITON:Unquantized": "unquantized_moe"}

    def test_the_tables_ship_and_validate(self):
        import backend_table as BT
        for name in sorted(set(self.V8_NAMES.values())):
            with self.subTest(table=name):
                self.assertTrue(CA.table_exists("vllm", name, CD.TABLES_ROOT))
                self.assertEqual(BT.validate(BT.load(name)), [])
                self.assertEqual(set(BT.load(name)["ops"]), {"router_topk", "moe_experts"})

    def test_a_name_maps_to_its_table_or_to_nothing(self):
        for raw, table in self.V8_NAMES.items():
            with self.subTest(name=raw):
                be = CA.parse_backends({"moe_backend": raw}, [], framework="vllm", tables_root=CD.TABLES_ROOT)
                self.assertEqual(be["moe_raw"], raw)
                if raw in CA.MOE_BACKEND_TO_TABLE:
                    self.assertEqual(be["moe_table"], table)
                else:
                    self.assertIsNone(be["moe_table"])

    def test_all_names_are_listed(self):
        for raw, table in self.V8_NAMES.items():
            self.assertEqual(CA.MOE_BACKEND_TO_TABLE.get(raw), table, raw)

    def test_oracle_log_lines(self):
        cases = {"Using ROCm AITER Unquantized MoE backend out of potential backends: ['ROCm AITER'].":
                 ("ROCm AITER:Unquantized", "unquantized_moe"),
                 "Using TRITON Unquantized MoE backend out of potential backends: ['TRITON'].":
                 ("TRITON:Unquantized", "unquantized_moe"),
                 # block / tensor / channel experts all log "AITER Fp8": not attributed
                 "Using AITER Fp8 MoE backend out of potential backends: ['AITER'].": ("AITER:Fp8", None)}
        for line, (raw, table) in cases.items():
            with self.subTest(line=line):
                be = CA.parse_backends({}, ["INFO " + line], framework="vllm", tables_root=CD.TABLES_ROOT)
                self.assertEqual((be["moe_raw"], be["moe_table"]), (raw, table))

    def test_listed_tables_are_covered_by_the_deploy_map(self):
        """The condition for listing them: every listed MoE table has deploy_map rules (lint stays clean)."""
        dmap = CD.load_deploy_map()
        for table in set(CA.MOE_BACKEND_TO_TABLE.values()):
            with self.subTest(table=table):
                self.assertIn(table, (dmap.get("tables") or {}))


class NativeSourcesFormatTest(unittest.TestCase):
    """The draft's native_sources.json has the format its consumers read (T1: every architect had to
    rewrite it, the dense build failed on the table's relative 'file' / 'role' entries)."""

    def test_symbol_in_source(self):
        import contract_stage as CS
        text = "class IrOp:\n    def dispatch(self): pass\n__global__ void topk_gating_kernel_prefill_n() {}\n"
        self.assertTrue(CS.symbol_in_source("IrOp.dispatch", text))
        self.assertTrue(CS.symbol_in_source("topk_gating_kernel_prefill_n (softmax)", text))
        self.assertTrue(CS.symbol_in_source("IrOp.dispatch(), topk_gating_kernel_prefill_n", text))
        self.assertFalse(CS.symbol_in_source("IrOp.missing", text))

    def test_table_entry_to_contract_entry(self):
        with tempfile.TemporaryDirectory() as d:
            for rel in ("vllm/layers/norm.py", "aiter/ops/route.py", "aiter_meta/csrc/k.cu"):
                os.makedirs(os.path.join(d, os.path.dirname(rel)), exist_ok=True)
                open(os.path.join(d, rel), "w").write("def f(): pass\n")
            roots = {p: os.path.join(d, p) for p in ("vllm", "aiter", "aiter_meta")}
            e, why = CD.native_source_entry({"file": "vllm/layers/norm.py", "symbol": "f", "role": "the norm"}, roots)
            self.assertIsNone(why)
            self.assertEqual((e["file"], e["symbol"], e["what"]), (os.path.join(d, "vllm/layers/norm.py"), "f", "the norm"))
            e, _ = CD.native_source_entry({"external": "amd-aiter 0.1.26:ops/route.py:10-20", "symbol": "g", "role": "routing"}, roots)
            self.assertEqual(e["file"], os.path.join(d, "aiter/ops/route.py"))
            self.assertIn("lines 10-20", e["what"])
            e, _ = CD.native_source_entry({"external": "aiter 0.1.26:csrc/k.cu", "symbol": "k", "role": "kernel"}, roots)
            self.assertEqual(e["file"], os.path.join(d, "aiter_meta/csrc/k.cu"))
            e, why = CD.native_source_entry({"file": "csrc/rocm/skinny_gemms.cu", "symbol": "s", "role": "x"}, roots)
            self.assertIsNone(e)
            self.assertIn("not in the installed packages", why)

    def test_external_entry_of_an_editable_install(self):
        # SGLang image: aiter is an editable checkout (/sgl-workspace/aiter, package dir aiter/), and the
        # sglang tables cite paths from the checkout root ("aiter <commit>:aiter/ops/x.py", ":csrc/...").
        with tempfile.TemporaryDirectory() as d:
            for rel in ("aiter/aiter/ops/rmsnorm.py", "aiter/csrc/kernels/k.cu"):
                os.makedirs(os.path.join(d, os.path.dirname(rel)), exist_ok=True)
                open(os.path.join(d, rel), "w").write("def f(): pass\n")
            roots = {"aiter": os.path.join(d, "aiter", "aiter")}
            e, why = CD.native_source_entry({"external": "aiter 285579b6:aiter/ops/rmsnorm.py", "symbol": "f"}, roots)
            self.assertIsNone(why)
            self.assertEqual(e["file"], os.path.join(d, "aiter/aiter/ops/rmsnorm.py"))
            e, why = CD.native_source_entry({"external": "aiter 285579b6:csrc/kernels/k.cu", "symbol": "k"}, roots)
            self.assertEqual(e["file"], os.path.join(d, "aiter/csrc/kernels/k.cu"))

    @unittest.skipUnless(CD.source_roots().get("vllm"), "needs the installed framework")
    def test_every_table_entry_passes_the_contract_checks(self):
        import backend_table as BT
        import contract_stage as CS
        import stage_scaffold as SS
        n = 0
        for fw, name in BT._all_tables():
            for op in BT.load(name, fw)["ops"]:
                if not BT.load(name, fw)["ops"][op].get("native_sources"):
                    continue
                report = {}
                entries = CD._native_entries({"id": "s", "native": {"backend": name, "op": op}}, {"framework": fw},
                                             report)
                self.assertEqual(report.get("native_source_errors", []), [], (name, op))
                if not entries:
                    continue
                n += 1
                with tempfile.TemporaryDirectory() as d:
                    json.dump({"stages": [{"id": "s"}]}, open(os.path.join(d, "stages.json"), "w"))
                    json.dump({"s": entries}, open(os.path.join(d, "native_sources.json"), "w"))
                    problems, _ = CS.native_sources_problems(d)
                    self.assertEqual(problems, [], (name, op))
                SS.native_authoring(entries)   # the AUTHORING.md section must render
        self.assertGreater(n, 10)
