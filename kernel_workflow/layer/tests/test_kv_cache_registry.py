"""CPU tests (fc_test_v3 P6): a layer's KV cache is found through vLLM's static_forward_context registry
(the name its spec / metadata / forward context use), not only through a ``layer_name`` attribute.

DeepSeek-V4's SWA cache module registers under its prefix and has no ``layer_name``; its attention module
registers too but keeps an empty cache on sliding-window-only layers. ``find_kv_cache`` (single-cache callers:
replay, the skip_kv_write control) refuses a layer with several allocated caches with the list; the capture
records all of them (test_multicache_capture).
"""

import os
import sys
import types
import unittest
from unittest import mock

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

    class _Cache(nn.Module):
        """A KV-cache module like DeepseekV4SWACache: kv_cache + prefix, no layer_name."""

        def __init__(self, prefix, blocks=0, block_size=4, window_size=None):
            super().__init__()
            self.prefix = prefix
            self.kv_cache = torch.arange(blocks * block_size * 2, dtype=torch.float32).view(
                blocks, block_size, 2) if blocks else torch.tensor([])
            if window_size:
                self.window_size = window_size

    class _Attn(nn.Module):
        def __init__(self, prefix, swa_blocks=6, compressed_blocks=0):
            super().__init__()
            self.prefix = prefix
            self.kv_cache = torch.zeros(compressed_blocks, 4, 2) if compressed_blocks else torch.tensor([])
            self.swa_cache = _Cache(prefix + ".swa_cache", swa_blocks, window_size=6)

    class _Layer(nn.Module):
        def __init__(self, i=1, compressed_blocks=0):
            super().__init__()
            self.attn = _Attn(f"model.layers.{i}.attn", compressed_blocks=compressed_blocks)
            self.ffn = nn.Linear(2, 2)

    class _Std(nn.Module):
        """A vLLM Attention-like module: layer_name == its registry key."""

        def __init__(self, name):
            super().__init__()
            self.layer_name = name
            self.kv_cache = torch.zeros(3, 4, 2)

    def _registry(layer):
        return {m.prefix: m for m in layer.modules() if hasattr(m, "prefix") and hasattr(m, "kv_cache")}


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class KvCacheRegistryTest(unittest.TestCase):
    def test_cache_module_without_layer_name(self):
        layer = _Layer()
        name, path, m = LC.find_kv_cache(layer, _registry(layer))
        self.assertEqual((name, path), ("model.layers.1.attn.swa_cache", "attn.swa_cache"))
        self.assertIs(m, layer.attn.swa_cache)
        self.assertEqual(LC.find_attention(layer, _registry(layer)), ("attn.swa_cache", m))

    def test_rebuilt_layer_selects_by_spec_names(self):
        layer = _Layer()
        layer.attn.swa_cache.kv_cache = torch.tensor([])          # nothing allocated yet
        name, _, m = LC.find_kv_cache(layer, _registry(layer), names={"model.layers.1.attn.swa_cache", "x"})
        self.assertEqual(name, "model.layers.1.attn.swa_cache")

    def test_single_cache_lookup_refuses_several_with_the_list(self):
        layer = _Layer(compressed_blocks=2)
        with self.assertRaises(ValueError) as cm:
            LC.find_kv_cache(layer, _registry(layer))
        self.assertIn("2 KV caches", str(cm.exception))
        self.assertIn("model.layers.1.attn.swa_cache", str(cm.exception))

    def test_standard_attention_with_and_without_registry(self):
        layer = nn.Module()
        layer.self_attn = nn.Module()
        layer.self_attn.attn = _Std("model.layers.3.self_attn.attn")
        self.assertEqual(LC.find_kv_cache(layer, {})[:2], ("model.layers.3.self_attn.attn", "self_attn.attn"))
        reg = {"model.layers.3.self_attn.attn": layer.self_attn.attn, "model.layers.3.mlp.experts": nn.Linear(1, 1)}
        self.assertEqual(LC.find_kv_cache(layer, reg)[0], "model.layers.3.self_attn.attn")

    def test_window_size_attribute(self):
        self.assertEqual(LC._window_of(_Cache("p", window_size=128)), 128)

    def test_capture_records_the_registered_cache(self):
        """kv_window_extra inside a (fake) vLLM forward context: metadata keyed by the cache's prefix."""
        layer = _Layer()
        swa = layer.attn.swa_cache
        md = types.SimpleNamespace(block_table=torch.tensor([[2, 4, 5, 0]]), seq_lens=torch.tensor([11]),
                                   slot_mapping=torch.tensor([22]), query_start_loc=torch.tensor([0, 1]))
        ctx = types.SimpleNamespace(attn_metadata={swa.prefix: md}, no_compile_layers=_registry(layer))
        fc = types.ModuleType("vllm.forward_context")
        fc.get_forward_context = lambda: ctx
        fc.is_forward_context_available = lambda: True
        with mock.patch.dict(sys.modules, {"vllm.forward_context": fc}):
            rec = LC.kv_window_extra()(layer, (), {}, None)
        self.assertNotIn("_error", rec, rec.get("_error"))
        self.assertEqual(rec["layer_name"], swa.prefix)
        self.assertEqual(rec["block_size"], 4)
        self.assertEqual(rec["window"], 6)
        page = rec["kv_window"][0]
        # seq_len 11, window 6 -> tokens 5..10 -> blocks 1..2 of the table -> physical 4, 5
        self.assertEqual(page["block_ids"].tolist(), [4, 5])
        self.assertTrue(torch.equal(page["pages"], swa.kv_cache.index_select(0, torch.tensor([4, 5]))))


if __name__ == "__main__":
    unittest.main()
