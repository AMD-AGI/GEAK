"""CPU tests (fc_test_v3, T5 prep): Freeze plan / prune on configs whose per-layer lists carry the MTP
layers' entries, whose first-K variants are given as a ``num_<x>_layers`` count, whose checkpoint keys
have no ``model.`` prefix, and whose vLLM registry entry is an absolute module that re-exports the model
class from a platform submodule (shapes of DeepSeek-V4; nothing here is model-specific in the code).

P1 freeze_plan.layer_class: absolute registry module, class defined in a submodule.
P2 freeze_plan.layer_signatures: lists of length n + num_nextn_predict_layers; num_<x>_layers split.
P3 prune_checkpoint: top-level ``layers.N.`` keys are decoder layers; refuse a prune that drops nothing;
   prune_config / keep_for_layer with n + MTP lists.
"""

import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

_SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
sys.path.insert(0, _SCRIPTS)

import freeze_plan as FP  # noqa: E402
import prune_checkpoint as PC  # noqa: E402

# 7 decoder layers + 1 MTP layer: ratios per layer (last entry = MTP), first 3 layers hash-routed.
CFG = {"num_hidden_layers": 7, "num_nextn_predict_layers": 1, "num_hash_layers": 3,
       "compress_ratios": [0, 0, 4, 128, 4, 128, 4, 0]}


class PlanKindsTest(unittest.TestCase):
    def test_mtp_extended_list_and_first_k_count(self):
        kinds = FP.draft_kinds(CFG)
        self.assertEqual([k["layer_indices"] for k in kinds], [[0, 1], [2], [3, 5], [4, 6]])
        self.assertEqual(kinds[0]["signature"], {"compress_ratios": 0, "num_hash_layers": True})
        self.assertEqual(kinds[3]["signature"], {"compress_ratios": 4, "num_hash_layers": False})
        self.assertEqual(kinds[0]["representative_index"], 1)

    def test_counts_that_are_not_first_k(self):
        cfg = {"num_hidden_layers": 4, "num_nextn_predict_layers": 2, "num_mtp_layers": 1,
               "num_hash_layers": 0, "num_experts": 3}
        self.assertEqual([k["layer_indices"] for k in FP.draft_kinds(cfg)], [[0, 1, 2, 3]])

    def test_list_of_other_length_is_ignored(self):
        cfg = {"num_hidden_layers": 4, "num_nextn_predict_layers": 1, "x": [1, 2, 1, 2, 1, 2]}
        self.assertEqual(len(FP.draft_kinds(cfg)), 1)


class LayerClassTest(unittest.TestCase):
    def _fake(self):
        import torch
        pkg = types.ModuleType("vllm.models.fakemodel")
        sub = types.ModuleType("vllm.models.fakemodel.rocm_model")

        class FakeDecoderLayer(torch.nn.Module):
            pass

        class FakeForCausalLM(torch.nn.Module):
            pass

        for c in (FakeDecoderLayer, FakeForCausalLM):
            c.__module__ = sub.__name__
            setattr(sub, c.__name__, c)
        pkg.FakeForCausalLM = FakeForCausalLM          # re-export only
        reg = types.ModuleType("vllm.model_executor.models.registry")
        reg._VLLM_MODELS = {"FakeForCausalLM": ("vllm.models.fakemodel", "FakeForCausalLM")}
        return {"vllm.models.fakemodel": pkg, "vllm.models.fakemodel.rocm_model": sub,
                "vllm.model_executor.models.registry": reg}

    def test_absolute_registry_module_and_platform_submodule(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("needs torch")
        with mock.patch.dict(sys.modules, self._fake()):
            cls, cands = FP.layer_class("FakeForCausalLM")
        self.assertEqual(cls, "vllm.models.fakemodel.rocm_model:FakeDecoderLayer")
        self.assertEqual(cands, [cls])


class PruneTopLevelKeysTest(unittest.TestCase):
    def test_top_level_layer_keys(self):
        self.assertEqual(PC.decoder_layer("layers.2.attn.wq_a.weight"), 2)
        self.assertTrue(PC.keep_key("layers.1.ffn.gate.weight", 2))
        self.assertFalse(PC.keep_key("layers.2.ffn.gate.weight", 2))
        self.assertFalse(PC.keep_key("mtp.0.attn.wq_a.weight", 2))
        self.assertTrue(PC.keep_key("hc_head_fn", 2))
        # encoders and MTP stay out, as before
        self.assertIsNone(PC.decoder_layer("audio_encoder.input_local_transformer.layers.1.w"))
        self.assertIsNone(PC.decoder_layer("encoder.layers.1.w"))

    def test_prune_config_keeps_the_mtp_entries(self):
        out = PC.prune_config(CFG, 4)
        self.assertEqual(out["num_hidden_layers"], 4)
        self.assertEqual(out["compress_ratios"], [0, 0, 4, 128, 0])

    def test_keep_for_layer_sees_mtp_extended_lists(self):
        self.assertEqual(PC.keep_for_layer(CFG, 1), 4)

    def test_build_refuses_a_prune_that_drops_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            model = os.path.join(d, "m")
            os.makedirs(model)
            with open(os.path.join(model, "config.json"), "w") as fh:
                json.dump({"num_hidden_layers": 4}, fh)
            with open(os.path.join(model, PC.INDEX), "w") as fh:
                json.dump({"weight_map": {"blk.0.w": "a.safetensors", "blk.3.w": "a.safetensors"}}, fh)
            with self.assertRaises(ValueError):
                PC.build(model, os.path.join(d, "out"), 2)


if __name__ == "__main__":
    unittest.main()
