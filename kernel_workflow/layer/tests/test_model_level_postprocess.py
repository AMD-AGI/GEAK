"""CPU tests (fc_test_v3 P7): a layer rebuilt outside its model gets the model class's own
process_weights_after_loading (vLLM's loader runs it after the per-module quant pass); the DeepSeek-V4 ROCm
hook aliases a block-scale Parameter under a new name, and without it a strict restore of the server's dump
fails (missing weight_scale_inv / unexpected _wqa_wkv_scale). Model classes without a hook: no-op."""

import os
import sys
import unittest

_SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
sys.path.insert(0, _SCRIPTS)

try:
    import torch
    from torch import nn
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

if HAVE_TORCH:
    import layer_capture as LC

    class _Linear(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(4, 4), requires_grad=False)
            self.weight_scale_inv = nn.Parameter(torch.ones(1, 1), requires_grad=False)

    class _Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.fused = _Linear()
            self._fused_scale = None

        def prepare_preshuffle(self):
            self.weight_shuffled = True
            self._fused_scale = self.fused.weight_scale_inv      # alias: registers a 2nd name

    class _Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = _Attn()

    class _ModelWithHook(nn.Module):
        def process_weights_after_loading(self):
            for m in self.modules():
                if isinstance(m, _Attn):
                    m.prepare_preshuffle()

    class _ModelNoHook(nn.Module):
        pass

    class _ModelNeedsConfig(nn.Module):
        def process_weights_after_loading(self):
            return self.config.hidden_size


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class ModelLevelPostprocessTest(unittest.TestCase):
    def _server_dump(self):
        server = _Layer()
        _ModelWithHook.process_weights_after_loading(server)       # what the server's loader did
        server.attn.fused.weight.data.fill_(3.0)
        server.attn.fused.weight_scale_inv.data.fill_(0.5)
        return {k: {n: v.clone() for n, v in d.items()} for k, d in LC.layer_tensors(server).items()}

    def test_hook_runs_on_the_layer_and_strict_restore_matches_the_server_dump(self):
        dump = self._server_dump()
        rebuilt = _Layer()
        names = []
        LC.restore_layer_weights(rebuilt, dump, strict=True, postprocess=lambda l: names.append(
            LC.model_level_postprocess(l, None, model_cls=_ModelWithHook)))
        self.assertEqual(names, ["_ModelWithHook.process_weights_after_loading"])
        self.assertTrue(getattr(rebuilt.attn, "weight_shuffled", False))
        self.assertTrue(torch.equal(rebuilt.attn.fused.weight, torch.full((4, 4), 3.0)))
        self.assertIs(rebuilt.attn._fused_scale, rebuilt.attn.fused.weight_scale_inv)
        self.assertEqual(float(rebuilt.attn.fused.weight_scale_inv), 0.5)

    def test_without_the_hook_strict_restore_fails(self):
        with self.assertRaises(KeyError):
            LC.restore_layer_weights(_Layer(), self._server_dump(), strict=True)

    def test_no_hook_is_a_noop(self):
        self.assertIsNone(LC.model_level_postprocess(_Layer(), None, model_cls=_ModelNoHook))

    def test_hook_needing_more_than_the_layer_names_itself(self):
        with self.assertRaises(RuntimeError) as cm:
            LC.model_level_postprocess(_Layer(), None, model_cls=_ModelNeedsConfig)
        self.assertIn("_ModelNeedsConfig.process_weights_after_loading", str(cm.exception))

    def test_vllm_postprocess_runs_the_model_hook_after_the_module_pass(self):
        """vllm_postprocess (the restore postprocess cases_vllm passes) resolves the architecture class
        through vLLM's get_model_architecture and runs its hook after the per-module pass."""
        import types
        from unittest import mock
        calls, mc = [], types.SimpleNamespace(name="model_config")
        vc = types.ModuleType("vllm.config")
        vc.get_current_vllm_config = lambda: types.SimpleNamespace(model_config=mc)
        mu = types.ModuleType("vllm.model_executor.model_loader.utils")
        mu.process_weights_after_loading = lambda layer, cfg, dev: calls.append(("module", cfg is mc, str(dev)))

        def arch(cfg):
            calls.append(("arch", cfg is mc))
            return _ModelWithHook, "_ModelWithHook"
        mu.get_model_architecture = arch
        mods = {"vllm": types.ModuleType("vllm"), "vllm.config": vc, "vllm.model_executor": types.ModuleType("x"),
                "vllm.model_executor.model_loader": types.ModuleType("y"),
                "vllm.model_executor.model_loader.utils": mu}
        dump = self._server_dump()
        rebuilt = _Layer()
        with mock.patch.dict(sys.modules, mods):
            LC.restore_layer_weights(rebuilt, dump, strict=True, postprocess=LC.vllm_postprocess)
        self.assertEqual(calls, [("module", True, "cpu"), ("arch", True)])
        self.assertTrue(getattr(rebuilt.attn, "weight_shuffled", False))
        self.assertIs(rebuilt.attn._fused_scale, rebuilt.attn.fused.weight_scale_inv)


if __name__ == "__main__":
    unittest.main()
