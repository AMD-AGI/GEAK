"""CPU tests of contract_aliases (T6c additions): the stream-mix boundary roles, the ffn.* MoE aliases
appended after the MiMo / Qwen names, the sparse latent attention roles, the hash table role, the
recipe match keys require_boundary_calls / require_facts / forbid_facts, and alias_name."""

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

import contract_aliases as CA  # noqa: E402


class StreamSparseAliasTest(unittest.TestCase):
    def test_hc_boundary_roles(self):
        caps = ["attn", "ffn", "mhc_pre", "mhc_post", "mhc_fused_post_pre"]
        self.assertTrue(CA.boundary_hit("hc_post_pre", caps))
        self.assertTrue(CA.boundary_hit("hc_pre", caps))
        self.assertTrue(CA.boundary_hit("hc_post", caps))
        self.assertFalse(CA.boundary_hit("hc_post_pre", ["attn", "ffn"]))

    def test_ffn_router_and_moe_roles(self):
        self.assertEqual(CA.role_of("ffn.gate.weight"), "mlp.router")
        self.assertEqual(CA.role_of("ffn.gate.tid2eid"), "mlp.router")       # under the router module
        self.assertEqual(CA.resolve_weight("mlp.router", ["ffn.gate.weight", "ffn.gate.tid2eid"]), "ffn.gate.weight")
        self.assertEqual(CA.resolve_weight("mlp.router_hash_table", ["ffn.gate.weight", "ffn.gate.tid2eid"]),
                         "ffn.gate.tid2eid")
        self.assertTrue(CA.has_weight("mlp.experts", ["ffn.experts.routed_experts|w13_weight.storage.data"]))
        self.assertTrue(CA.has_weight("mlp.shared_experts", ["ffn.shared_experts.down_proj.weight"]))
        self.assertEqual(CA.resolve_weight("mlp.shared_experts.gate_up_proj",
                                           ["ffn.shared_experts.gate_up_proj.weight"]),
                         "ffn.shared_experts.gate_up_proj.weight")

    def test_precedence_kept(self):
        # a dense split MLP under ffn stays gate_proj (not the router); MiMo / Qwen names hit first
        self.assertEqual(CA.role_of("ffn.gate_proj.weight"), "mlp.gate_proj")
        self.assertEqual(CA.role_of("ffn.gate_up_proj.weight"), "mlp.gate_up_proj")
        self.assertEqual(CA.role_of("mlp.gate.weight"), "mlp.router")
        self.assertEqual(CA.resolve_weight("mlp.router", ["mlp.gate.weight", "ffn.gate.weight"]), "mlp.gate.weight")
        self.assertEqual(CA.role_of("ffn_norm.weight"), "post_attention_layernorm")
        self.assertEqual(CA.role_of("attn_norm.weight"), "input_layernorm")

    def test_sparse_latent_attention_roles(self):
        names = ["attn.fused_wqa_wkv.weight", "attn.wq_b.weight", "attn.wo_a.weight", "attn.wo_b.weight",
                 "attn.kv_norm.weight", "attn.compressor.ape", "attn.indexer.wq_b.weight"]
        self.assertEqual(CA.resolve_weight("self_attn.q_lora_kv_proj", names), "attn.fused_wqa_wkv.weight")
        self.assertEqual(CA.resolve_weight("self_attn.q_b_proj", names), "attn.wq_b.weight")
        self.assertEqual(CA.resolve_weight("self_attn.o_a_proj", names), "attn.wo_a.weight")
        self.assertEqual(CA.resolve_weight("self_attn.o_b_proj", names), "attn.wo_b.weight")
        self.assertTrue(CA.has_weight("self_attn.compressor", names))
        self.assertTrue(CA.has_weight("self_attn.indexer", names))
        # the indexer's own wq_b is not the attention's q_b projection
        self.assertEqual(CA.role_of("attn.indexer.wq_b.weight"), "self_attn.indexer")
        self.assertEqual(CA.role_of("hc_attn_fn"), "hc.attn_fn")
        self.assertEqual(CA.role_of("hc_ffn_scale"), "hc.ffn_scale")

    def test_alias_name_and_expand(self):
        names = ["ffn.gate.weight", "ffn.gate.e_score_correction_bias",
                 "ffn.shared_experts.down_proj.weight", "ffn.shared_experts.down_proj.weight_scale_inv"]
        self.assertEqual(CA.alias_name("mlp.shared_experts.down_proj.weight_scale_inv", names),
                         "ffn.shared_experts.down_proj.weight_scale_inv")
        self.assertIsNone(CA.alias_name("mlp.shared_experts.down_proj.bias", names))
        self.assertEqual(CA.expand_weight_list(["mlp.gate.weight", "mlp.gate.e_score_correction_bias"], names),
                         ["ffn.gate.weight", "ffn.gate.e_score_correction_bias"])
        self.assertEqual(CA.expand_weight_list(["mlp.shared_experts.down_proj",
                                                "mlp.shared_experts.down_proj.weight_scale_inv"], names),
                         ["ffn.shared_experts.down_proj.weight", "ffn.shared_experts.down_proj.weight_scale_inv"])
        # a name present as written is never re-aliased
        mimo = ["mlp.gate.weight", "mlp.gate.e_score_correction_bias", "ffn.gate.weight"]
        self.assertEqual(CA.expand_weight_list(["mlp.gate.weight"], mimo), ["mlp.gate.weight"])

    def test_knowledge_moe_table_with_template_rules_is_a_template_table(self):
        # OT-A2 / A3: the table now carries router_topk / moe_experts rules -> the logged token resolves to it;
        # its knowledge ops stay the recipes' native_fallback
        self.assertEqual(CA.MOE_BACKEND_TO_KNOWLEDGE_TABLE.get("TRITON_UNFUSED"), "triton_unfused_mxfp4_moe")
        be = CA.parse_backends({}, ["Using 'TRITON_UNFUSED' Mxfp4 MoE backend."])
        self.assertEqual((be["moe_raw"], be["moe_table"]), ("TRITON_UNFUSED", "triton_unfused_mxfp4_moe"))
        self.assertEqual(be["unresolved"], [])
        import backend_table as BT
        root = os.path.join(os.path.dirname(os.path.join(os.path.dirname(_HERE), "scripts")), "knowledge", "backends")
        be = CA.parse_backends({}, ["Using 'TRITON_UNFUSED' Mxfp4 MoE backend."], tables_root=root)
        self.assertEqual(be["moe_table"], "triton_unfused_mxfp4_moe")
        ops = BT.load("triton_unfused_mxfp4_moe")["ops"]
        self.assertTrue({"router", "experts", "router_topk", "moe_experts"} <= set(ops))
        # an unknown Mxfp4 token stays unresolved (never mapped by similarity)
        be = CA.parse_backends({}, ["Using 'SOME_FUTURE' Mxfp4 MoE backend."])
        self.assertIsNone(be["moe_table"])
        self.assertIn("moe", be["unresolved"])

    def test_prepare_finalize_class_from_the_log(self):
        # OT-A3 R3: the modular MoE kernel's prepare / finalize class (oracle/mxfp4.py:2303); None when not logged
        lines = ["INFO [mxfp4.py:827] Using 'TRITON_UNFUSED' Mxfp4 MoE backend.",
                 "INFO [mxfp4.py:2303] Using MoEPrepareAndFinalizeNoDPEPModular",
                 "INFO [mxfp4.py:2304] Using UnfusedOAITritonExperts"]
        self.assertEqual(CA.parse_backends({}, lines)["moe_prepare_finalize"], "MoEPrepareAndFinalizeNoDPEPModular")
        self.assertIsNone(CA.parse_backends({}, lines[:1] + lines[2:])["moe_prepare_finalize"])
        self.assertIsNone(CA.parse_backends({}, [])["moe_prepare_finalize"])


class MatchKeysTest(unittest.TestCase):
    R = {"match": {"require_boundaries": ["hc_post_pre"], "require_boundary_calls": {"hc_post_pre": 2},
                   "require_weight_roles": ["hc.attn_fn"]}}
    B = ["attn", "mhc_fused_post_pre"]
    N = ["hc_attn_fn"]

    def test_boundary_call_count(self):
        self.assertEqual(CA.boundary_call_count("hc_post_pre", {"mhc_fused_post_pre": 2, "attn": 1}), 2)
        self.assertIsNone(CA.boundary_call_count("hc_post_pre", {"attn": 1}))
        self.assertIsNone(CA.boundary_call_count("hc_post_pre", None))
        self.assertEqual(CA.boundary_call_count("input_layernorm", {"attn_norm": 0}), 0)

    def test_require_boundary_calls(self):
        ok = CA.recipe_match_reason(self.R, boundaries=self.B, names=self.N,
                                    boundary_calls={"mhc_fused_post_pre": 2})
        self.assertEqual(ok, "")
        self.assertIn("called 1 times", CA.recipe_match_reason(self.R, boundaries=self.B, names=self.N,
                                                               boundary_calls={"mhc_fused_post_pre": 1}))
        # counts not recorded: no match (never assumed)
        self.assertIn("not recorded", CA.recipe_match_reason(self.R, boundaries=self.B, names=self.N))

    def test_require_and_forbid_facts(self):
        r = {"match": {"require_facts": ["a"], "forbid_facts": ["b"]}}
        facts = {"a": True, "b": False}
        when = lambda w: bool(facts.get(w))  # noqa: E731
        self.assertEqual(CA.recipe_match_reason(r, boundaries=[], names=[], when=when), "")
        facts["b"] = True
        self.assertIn("forbidden fact", CA.recipe_match_reason(r, boundaries=[], names=[], when=when))
        facts.update(a=False, b=False)
        self.assertIn("does not hold", CA.recipe_match_reason(r, boundaries=[], names=[], when=when))
        # no evaluator: no match
        self.assertNotEqual(CA.recipe_match_reason(r, boundaries=[], names=[]), "")

    def test_old_recipes_unchanged(self):
        r = {"match": {"require_boundaries": ["mlp"], "require_weight_roles": ["mlp.router"]}}
        self.assertEqual(CA.recipe_match_reason(r, boundaries=["mlp"], names=["mlp.gate.weight"]), "")


if __name__ == "__main__":
    unittest.main()
