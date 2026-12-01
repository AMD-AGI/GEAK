"""CPU tests of synth_ref.py (UT-lite live reference): input source, cache keys, checks (U3)."""

import json
import os
import shutil
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.join(os.path.dirname(_HERE), "scripts")
sys.path.insert(0, _SCRIPTS)

import synth_ref as SR  # noqa: E402

try:
    import torch
    HAVE_TORCH = True
except Exception:  # noqa: BLE001
    HAVE_TORCH = False


def _lite_task(d, *, multi=False, contexts=(64, 256)):
    """A minimal prefix lite task: facts for a (positions, hidden, residual) decoder layer + its manifest."""
    os.makedirs(os.path.join(d, "facts"))
    for f in SR.GENERATOR_FILES + SR.PREFIX_FILES:
        shutil.copy(os.path.join(_SCRIPTS, f), os.path.join(d, f))
    meta = {"tp": 2, "ut_mode": "lite", "input_source": "prefix", "context_buckets": list(contexts), "widths": [1],
            "gfx": "gfx942", "model_path": "/models/M", "representative_index": 3,
            "target_callable": "m:L.forward", "regime": {"engine": {}, "env": {}}}
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
    F = os.path.join(d, "facts")
    json.dump({"layer": "m:L", "layer_index": 3, "boundaries": ["mlp"], "call_names": None,
               "args": [{"shape": [1], "dtype": "int64"}, {"shape": [1, 8], "dtype": "bfloat16"},
                        {"shape": [1, 8], "dtype": "bfloat16"}],
               "arg_roles": ["positions", "act", "act"]}, open(os.path.join(F, "layer.json"), "w"))
    prof = {"channel_rms": [1.0] * 8, "channel_mean": [0.5] * 8, "row_shape": [8]}
    json.dump({"args": [{"index": 0, "role": "positions", "replicated": True},
                        {"index": 1, "role": "act", "replicated": True, "profile": {"all": prof}},
                        {"index": 2, "role": "act", "replicated": True, "profile": {"all": prof}}],
               "buckets": {}, "pools": {}}, open(os.path.join(F, "act_stats.json"), "w"))
    cache = {"key": "model.layers.3.attn", "path": "attn", "layer_name": "model.layers.3.attn", "attn_module": "attn",
             "block_size": 16, "kv_block_dim": 0, "window": None, "tokens_per_entry": 1, "entries_per_block": 16,
             "page_shape": [2, 16, 4], "page_dtype": "bfloat16", "value_format": "bf16",
             "value_profile": {"shape": [2, 16, 4], "rms": [2.0] * 128, "mean": [0.0] * 128}}
    json.dump({"multi_cache": multi, "caches": [cache]}, open(os.path.join(F, "kv.json"), "w"))
    json.dump({"ir_op_priority": {"rms_norm": ["native"]}, "ir_torch_wrap": False}, open(os.path.join(F, "framework.json"), "w"))
    json.dump({"declaration": {}}, open(os.path.join(F, "index_sets.json"), "w"))
    json.dump({"pruned_name": "M_L4_x", "shards": {}}, open(os.path.join(F, "checkpoint.json"), "w"))
    man = {"schema": "mk.ut_manifest/1", "input_source": "prefix", "seed": 0, "weights_source": "checkpoint",
           "layer_cases": [{"sig": f"w1_ctx{c}", "regime": "decode", "width": 1, "ctx": c, "steps": 5, "seeds": [k],
                            "roles": ["timing", "correctness"]} for k, c in enumerate(contexts)]}
    json.dump(man, open(os.path.join(d, "ut_manifest.json"), "w"))
    return d, meta


class InputSourceTest(unittest.TestCase):
    def test_only_prefix(self):
        self.assertEqual(SR.input_source({"input_source": "prefix"}), "prefix")
        for m in ({}, {"input_source": "capture"}, {"input_source": "server"}):
            with self.assertRaises(SR.LiteRefError) as cm:
                SR.input_source(m)
            self.assertIn("monokernel_workflow_ut-lite", str(cm.exception))

    def test_capture_manifest_has_no_cache_key(self):
        with tempfile.TemporaryDirectory() as d:
            t, _meta = _lite_task(d)
            man = json.load(open(os.path.join(t, "ut_manifest.json")))
            man.pop("input_source")
            json.dump(man, open(os.path.join(t, "ut_manifest.json"), "w"))
            with self.assertRaises(SR.LiteRefError):
                SR.cache_key(t)

    def test_build_refuses_a_dump_task(self):
        with tempfile.TemporaryDirectory() as d:
            t, meta = _lite_task(d)
            for mode in (None, "dump"):
                m = dict(meta)
                m.pop("ut_mode")
                if mode:
                    m["ut_mode"] = mode
                json.dump(m, open(os.path.join(t, "meta.json"), "w"))
                with self.assertRaises(SR.LiteRefError) as cm:
                    SR.build(t)
                self.assertIn("monokernel_workflow_ut-lite", str(cm.exception))


@unittest.skipUnless(HAVE_TORCH, "torch")
class CacheTest(unittest.TestCase):
    def test_missing_cache_names_the_command(self):
        with tempfile.TemporaryDirectory() as d:
            t, meta = _lite_task(d)
            os.environ.pop(SR.GENERATE_ENV, None)
            with self.assertRaises(SR.LiteRefError) as cm:
                SR.load_for(t, meta, 0)
            self.assertIn("synth_ref.py build", str(cm.exception))
            os.environ[SR.GENERATE_ENV] = "1"
            try:
                ref, gen = SR.load_for(t, meta, 0)
                self.assertTrue(gen)
                self.assertIsNone(ref)                                     # the prefix vehicle generates it
            finally:
                os.environ.pop(SR.GENERATE_ENV, None)

    def test_key_changes_with_manifest_checkpoint_and_generator(self):
        with tempfile.TemporaryDirectory() as d:
            t, meta = _lite_task(d)
            k0, _ = SR.cache_key(t, meta)
            ref = {"layer": "m:L", "steps": [], "boundaries": [], "skipped": {}, "framework": {}}
            SR.save(t, 0, ref, meta)
            self.assertEqual(SR.cached(t, meta, 0), ref)
            man = json.load(open(os.path.join(t, "ut_manifest.json")))
            man["seed"] = 1
            json.dump(man, open(os.path.join(t, "ut_manifest.json"), "w"))
            k1, _ = SR.cache_key(t, meta)
            self.assertNotEqual(k0, k1)
            self.assertIsNone(SR.cached(t, meta, 0))                      # stale: never served
            with open(os.path.join(t, "facts", "kv.json"), "a") as fh:
                fh.write(" ")
            self.assertEqual(SR.cache_key(t, meta)[0], k1)                 # derived facts: not in the key
            with open(os.path.join(t, "facts", "checkpoint.json"), "a") as fh:
                fh.write(" ")
            self.assertNotEqual(SR.cache_key(t, meta)[0], k1)
            k1 = SR.cache_key(t, meta)[0]
            with open(os.path.join(t, "synth_ref.py"), "a") as fh:
                fh.write("\n")
            self.assertNotEqual(SR.cache_key(t, meta)[0], k1)
            self.assertTrue(SR.gc(t))                                       # the stale k0 files


@unittest.skipUnless(HAVE_TORCH, "torch")
class ChecksTest(unittest.TestCase):
    def _ref(self, scale=1.0, n=3):
        steps = []
        for i in range(n):
            ex = {"seq_lens": torch.tensor([65 + i], dtype=torch.int32), "kv_window": [{"seq_len": 65 + i}]}
            steps.append({"args": [torch.tensor([64 + i]), torch.ones(1, 8)], "kwargs": {},
                          "boundaries": {"mlp": [{"args": [torch.ones(1, 8)], "kwargs": {}, "out": torch.ones(1, 8) * scale}]},
                          "out": (torch.ones(1, 8) * scale, torch.ones(1, 8)), "extra": ex})
        return {"layer": "m:L", "layer_index": 3, "boundaries": ["mlp"], "steps": steps, "skipped": {}, "framework": {}}

    def test_schema_diff(self):
        a, b = self._ref(), self._ref(scale=3.0)
        self.assertEqual(SR.schema_diff(a, b), [])                     # values are not compared
        b["steps"][0]["boundaries"]["mlp"].append(b["steps"][0]["boundaries"]["mlp"][0])
        b["steps"][1]["out"] = (torch.ones(2, 8), torch.ones(1, 8))
        d = SR.schema_diff(a, b)
        self.assertTrue(any("boundaries.mlp: length" in x for x in d))
        self.assertTrue(any("step[1].out[0]" in x for x in d))

    def test_centered_steps_skipped_by_stats(self):
        man = {"layer_cases": [{"steps": 5, "seeds": [0], "centered_steps": [1]},
                               {"steps": 5, "seeds": [1], "centered_steps": [1]}]}
        self.assertEqual(SR.centered_step_indices(man), {1, 6})          # 2 cases x 5 steps, step 1 of each
        ref = {"steps": [{"out": (torch.full((1, 2), 100.0 if i in (1, 6) else 1.0),),
                          "extra": {"seq_lens": torch.tensor([65 if i < 5 else 257])}, "boundaries": {}}
                         for i in range(10)]}
        act = {"buckets": {"64": {"out": {"0": {"rms": 1.0}}}, "256": {"out": {"0": {"rms": 1.0}}}}}
        self.assertEqual(SR.stat_compare(ref, act, [64, 256], band=4.0, skip=SR.centered_step_indices(man))[1], [])
        self.assertTrue(SR.stat_compare(ref, act, [64, 256], band=4.0)[1])

    def test_stat_compare_band(self):
        act = {"buckets": {"64": {"out": {"0": {"rms": 1.0}, "1": {"rms": 1.0}},
                                  "boundaries": {"mlp": {"0": {"0": {"rms": 1.0}}}}}}}
        rows, probs = SR.stat_compare(self._ref(scale=2.0), act, [64], band=4.0)
        self.assertEqual(probs, [])
        self.assertEqual(len(rows), 3)
        _, probs = SR.stat_compare(self._ref(scale=100.0), act, [64], band=4.0)
        self.assertEqual(len(probs), 2)                                # out[0] and mlp out


if __name__ == "__main__":
    unittest.main()
