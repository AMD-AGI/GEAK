"""CPU tests of freeze_layer.layer_prefix: the layer's module path for the generated cases.py.

A model that wraps its text decoder (``language_model.model.layers.<i>``) registers its KV caches under
that path; replaying the layer as ``model.layers.<i>`` makes the rebuilt caches miss the captured ones.
"""

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

import freeze_layer as FL  # noqa: E402


def _res(*keys):
    return {"ranks": [{"kv_caches": [{"key": k} for k in keys]}, {"kv_caches": [{"key": k} for k in keys]}]}


class LayerPrefixTest(unittest.TestCase):
    def test_explicit_prefix_wins(self):
        self.assertEqual(FL.layer_prefix({"index": 3, "prefix": "x.layers.3"},
                                         _res("language_model.model.layers.3.self_attn.attn")), "x.layers.3")

    def test_wrapped_text_model(self):
        res = _res("language_model.model.layers.3.self_attn.attn",
                   "language_model.model.layers.3.self_attn.attn.index_cache")
        self.assertEqual(FL.layer_prefix({"index": 3}, res), "language_model.model.layers.3")

    def test_plain_model_unchanged(self):
        self.assertEqual(FL.layer_prefix({"index": 1}, _res("model.layers.1.self_attn.attn")), "model.layers.1")

    def test_other_index_not_matched(self):
        self.assertEqual(FL.layer_prefix({"index": 3}, _res("model.layers.30.self_attn.attn")), "model.layers.3")

    def test_no_capture_or_no_kv_falls_back(self):
        self.assertEqual(FL.layer_prefix({"index": 2}), "model.layers.2")
        self.assertEqual(FL.layer_prefix({"index": 2}, {"ranks": [{}]}), "model.layers.2")

    def test_ambiguous_falls_back(self):
        res = _res("a.layers.3.attn", "b.layers.3.attn")
        self.assertEqual(FL.layer_prefix({"index": 3}, res), "model.layers.3")


if __name__ == "__main__":
    unittest.main()
