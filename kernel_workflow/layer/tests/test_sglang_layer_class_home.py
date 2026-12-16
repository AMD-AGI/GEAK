"""fw_sglang.sglang_layer_class follows the model class's MRO to the module that builds the layers (G2 of the
w300_eval GLM-5.3 assessment: SGLang GlmMoeDsaForCausalLM subclasses deepseek_v2.DeepseekV2ForCausalLM)."""
import os
import sys
import types
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))

import fw_sglang as FS  # noqa: E402


def _fake(child_init=False, parent_layers=("ParentDecoderLayer",)):
    import torch
    a = types.ModuleType("sglang.srt.models.fake_parent")
    b = types.ModuleType("sglang.srt.models.fake_child")
    for n in parent_layers:
        c = type(n, (torch.nn.Module,), {"__module__": a.__name__})
        setattr(a, n, c)

    class ParentForCausalLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
    ParentForCausalLM.__module__ = a.__name__
    a.ParentForCausalLM = ParentForCausalLM
    body = {"__module__": b.__name__}
    if child_init:
        body["__init__"] = lambda self: torch.nn.Module.__init__(self)
    ChildForCausalLM = type("ChildForCausalLM", (ParentForCausalLM,), body)
    ChildDecoderLayer = type("ChildDecoderLayer", (torch.nn.Module,), {"__module__": b.__name__})
    b.ChildForCausalLM, b.ChildDecoderLayer, b.ParentForCausalLM = ChildForCausalLM, ChildDecoderLayer, ParentForCausalLM
    reg = types.ModuleType("sglang.srt.models.registry")

    class _Reg:
        @staticmethod
        def resolve_model_cls(archs):
            return {"ChildForCausalLM": ChildForCausalLM, "ParentForCausalLM": ParentForCausalLM}[archs[0]], archs[0]
    reg.ModelRegistry = _Reg
    return {a.__name__: a, b.__name__: b, "sglang.srt.models.registry": reg}


class SglangLayerClassHomeTest(unittest.TestCase):
    def setUp(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("needs torch")

    def test_inherited_init_resolves_to_the_parent_module_layer(self):
        with mock.patch.dict(sys.modules, _fake()):
            cls, cands = FS.sglang_layer_class("ChildForCausalLM")
        self.assertEqual(cls, "sglang.srt.models.fake_parent:ParentDecoderLayer")
        self.assertIn("sglang.srt.models.fake_child:ChildDecoderLayer", cands)

    def test_own_init_keeps_its_module(self):
        with mock.patch.dict(sys.modules, _fake(child_init=True)):
            cls, cands = FS.sglang_layer_class("ChildForCausalLM")
        self.assertEqual(cls, "sglang.srt.models.fake_child:ChildDecoderLayer")
        self.assertEqual(cands, [cls])

    def test_ambiguous_home_never_falls_back_to_the_registered_module(self):
        with mock.patch.dict(sys.modules, _fake(parent_layers=("ADecoderLayer", "BDecoderLayer"))):
            cls, cands = FS.sglang_layer_class("ChildForCausalLM")
        self.assertIsNone(cls)
        self.assertEqual(len(cands), 3)

    def test_unknown_architecture(self):
        with mock.patch.dict(sys.modules, _fake()):
            self.assertEqual(FS.sglang_layer_class("Nope"), (None, []))


class SglangLayerClassRealTreeTest(unittest.TestCase):
    def test_glm_moe_dsa_resolves_to_deepseek_v2(self):
        try:
            import sglang.srt.models.glm4_moe as G
        except Exception as exc:  # noqa: BLE001 -- the real tree is optional (L0 has no sglang)
            self.skipTest(f"sglang glm4_moe not importable: {exc!r}")
        if not hasattr(G, "GlmMoeDsaForCausalLM"):
            self.skipTest("this sglang has no GlmMoeDsaForCausalLM")
        cls, _ = FS.sglang_layer_class("GlmMoeDsaForCausalLM")
        self.assertEqual(cls, "sglang.srt.models.deepseek_v2:DeepseekV2DecoderLayer")


if __name__ == "__main__":
    unittest.main()
