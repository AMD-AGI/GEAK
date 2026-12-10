"""CPU tests of one kernel_src for plain decode AND MTP target_verify deployments (D2): mk_runtime.guard ``variants``
(the top-level layout or one variant admits; ``spec_decode`` num_speculative_tokens 0 = a plain-decode layout that
refuses a speculative deployment; malformed variants are spec problems) and ``fuse_gate.guard_variants`` (one
mk_guard.json from a decode task and a verify task, refused when the tasks differ outside the layout keys)."""

import json
import os
import sys
import tempfile
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))
sys.path.insert(0, _HERE)
_RT = os.path.join(os.path.dirname(_HERE), "runtime")
if _RT not in sys.path:
    sys.path.insert(0, _RT)

import torch  # noqa: E402

from mk_runtime import guard as G  # noqa: E402


def _cache_spec(page):
    return {"role": "cache", "cache": "layers.4.self_attn", "dtype": ["torch.int8"], "elem_bytes": 1,
            "tail_shape": [1, 1, page], "stride": [None, page, page, 1], "min_stride0": page}


def _owner(*num_spec):
    return types.SimpleNamespace(modules=lambda: [types.SimpleNamespace(num_spec=v) for v in num_spec])


def _page(n_pages, page):
    t = torch.zeros(n_pages * page, dtype=torch.int8)
    return t.as_strided((n_pages, 1, 1, page), (page, page, page, 1))


class GuardVariantsTest(unittest.TestCase):
    DEC, VER = 1085440 // 64, 1122304 // 64        # small stand-ins for the decode / k=3 page sizes

    def _ks(self, d, guard):
        ks = os.path.join(d, "kernel_src")
        os.makedirs(ks)
        json.dump(dict({"schema": G.SCHEMA, "framework": {}}, **guard), open(os.path.join(ks, G.GUARD_FILE), "w"))
        json.dump({"cache": "contract"}, open(os.path.join(ks, G.KV_LAYOUT_FILE), "w"))
        G._STATE["specs"].pop(os.path.abspath(ks), None)
        return ks

    def _guard(self):
        return {"name": "decode", "tensors": {"self_attn": _cache_spec(self.DEC)},
                "spec_decode": {"num_speculative_tokens": 0},
                "variants": [{"name": "target_verify_k3", "tensors": {"self_attn": _cache_spec(self.VER)},
                              "spec_decode": {"num_speculative_tokens": 3}}]}

    def test_top_level_or_variant(self):
        with tempfile.TemporaryDirectory() as d:
            spec = G.load_spec(self._ks(d, self._guard()))
            self.assertEqual(spec["problems"], [])
            self.assertEqual([v["name"] for v in spec["variants"]], ["target_verify_k3"])
            # a decode deployment: the top level
            self.assertEqual(G.variant_problems(_owner(0), {"self_attn": _page(3, self.DEC)}, spec), ([], None))
            # a k=3 deployment: the variant
            self.assertEqual(G.variant_problems(_owner(3), {"self_attn": _page(3, self.VER)}, spec),
                             ([], "target_verify_k3"))

    def test_refusals(self):
        with tempfile.TemporaryDirectory() as d:
            spec = G.load_spec(self._ks(d, self._guard()))
            # the decode page size in a k=3 deployment (a padded page): the top level's k=0 refuses it, the variant's
            # page does not match -> refused, with both reasons
            p, v = G.variant_problems(_owner(3), {"self_attn": _page(3, self.DEC)}, spec)
            self.assertIsNone(v)
            self.assertTrue(any("num_spec [3] != 0" in x for x in p))
            self.assertTrue(any(x.startswith("variant target_verify_k3:") for x in p))
            # k=1: neither
            p, v = G.variant_problems(_owner(1), {"self_attn": _page(3, self.VER)}, spec)
            self.assertIsNone(v)
            self.assertTrue(p)

    def test_without_variants_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            g = self._guard()
            g.pop("variants")
            g.pop("spec_decode")
            spec = G.load_spec(self._ks(d, g))
            self.assertNotIn("variants", spec)
            self.assertEqual(G.variant_problems(_owner(3), {"self_attn": _page(3, self.DEC)}, spec), ([], None))
            p, v = G.variant_problems(_owner(0), {"self_attn": _page(3, self.VER)}, spec)
            self.assertTrue(p)
            self.assertIsNone(v)

    def test_malformed_variants(self):
        with tempfile.TemporaryDirectory() as d:
            g = self._guard()
            g["variants"] = [{"name": "x"}, {"name": "y", "tensors": {"self_attn": _cache_spec(8)},
                                              "spec_decode": {"num_speculative_tokens": "3"}}]
            spec = G.load_spec(self._ks(d, g))
            self.assertEqual(len(spec["problems"]), 2)
            self.assertEqual(spec["variants"], [])
        with tempfile.TemporaryDirectory() as d:
            g = self._guard()
            g["variants"] = []
            self.assertTrue(G.load_spec(self._ks(d, g))["problems"])


def _kv_facts(task, page):
    os.makedirs(os.path.join(task, "facts"), exist_ok=True)
    json.dump({"schema": "mk.facts/1", "multi_cache": False, "caches": [
        {"key": "layers.4.self_attn", "path": "self_attn", "layer_name": "layers.4.self_attn", "block_size": 1024,
         "kv_block_dim": 0, "tokens_per_entry": 1, "entries_per_block": 1024, "page_shape": [1, 1, page],
         "page_dtype": "int8", "kv_cache_dtype": "torch.int8"}]}, open(os.path.join(task, "facts", "kv.json"), "w"))
    return task


class GuardVariantsDocTest(unittest.TestCase):
    def test_guard_variants(self):
        import fuse_gate as FG
        from test_verify_cases import _task
        import ut_manifest as UM
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "dec"))
            os.makedirs(os.path.join(d, "ver"))
            dec = _kv_facts(_task(os.path.join(d, "dec")), 1085440)
            ver = _kv_facts(_task(os.path.join(d, "ver"), verify=(3, (1, 2)), widths=()), 1122304)
            json.dump(UM.generate_prefix(ver), open(UM.manifest_path(ver), "w"))
            ks = os.path.join(d, "ks")
            os.makedirs(ks)
            r = FG.guard_variants(ks, [dec, ver])
            self.assertTrue(r["ok"], r)
            doc = json.load(open(os.path.join(ks, FG.GUARD_FILE)))
            self.assertEqual(doc["name"], "decode")
            self.assertEqual(doc["spec_decode"]["num_speculative_tokens"], 0)
            self.assertEqual([v["name"] for v in doc["variants"]], ["target_verify_k3"])
            self.assertEqual(doc["variants"][0]["spec_decode"]["num_speculative_tokens"], 3)
            self.assertEqual(doc["tensors"]["self_attn"]["tail_shape"], [1, 1, 1085440])
            self.assertEqual(doc["variants"][0]["tensors"]["self_attn"]["tail_shape"], [1, 1, 1122304])
            # the runtime reads it back
            G._STATE["specs"].pop(os.path.abspath(ks), None)
            self.assertFalse([p for p in G.load_spec(ks)["problems"] if "variant" in p])
            # two decode tasks: the same deployment twice
            self.assertFalse(FG.guard_variants(ks, [dec, dec])["ok"])
            # one task: refused
            with self.assertRaises(SystemExit):
                FG.guard_variants(ks, [dec])

    def test_guard_variants_refuses_other_framework(self):
        import fuse_gate as FG
        from test_verify_cases import _task
        with tempfile.TemporaryDirectory() as d:
            for n in ("a", "b"):
                os.makedirs(os.path.join(d, n))
            a = _task(os.path.join(d, "a"))
            b = _task(os.path.join(d, "b"), verify=(3, (1,)), widths=())
            m = json.load(open(os.path.join(b, "meta.json")))
            m["framework"] = {"name": "vllm", "version": "9.9"}
            json.dump(m, open(os.path.join(b, "meta.json"), "w"))
            r = FG.guard_variants(os.path.join(d, "a"), [a, b])
            self.assertFalse(r["ok"])
            self.assertTrue(any("framework" in p for p in r["problems"]))


if __name__ == "__main__":
    unittest.main()
