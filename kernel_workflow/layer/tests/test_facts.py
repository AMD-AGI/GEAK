"""CPU tests of facts.py (UT-lite deployment facts) and contract_draft's facts-first readings (U1)."""

import json
import os
import sys
import tempfile
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

import contract_draft as CD  # noqa: E402
import facts as F  # noqa: E402

try:
    import torch
    HAVE_TORCH = True
except Exception:  # noqa: BLE001
    HAVE_TORCH = False


def _ref(rank=0, n_steps=4, ctx=(16, 64), bs=8, per_rank_residual=False):
    """A small legacy single-cache live reference: positions, hidden, residual; one boundary; bf16 pages."""
    g = torch.Generator().manual_seed(0)
    steps = []
    for b in ctx:
        for k in range(n_steps // len(ctx)):
            L = b + 1 + k
            nblk = (L - 1) // bs + 1
            h = torch.randn(1, 8, generator=g).to(torch.bfloat16)
            r = torch.randn(1, 8, generator=g).to(torch.bfloat16)
            if per_rank_residual:
                r = r + rank
            pages = torch.randn(nblk, 2, bs, 4, generator=g).to(torch.bfloat16)
            ex = {"layer_name": "model.layers.1.self_attn.attn", "attn_module": "self_attn.attn",
                  "seq_lens": torch.tensor([L], dtype=torch.int32), "slot_mapping": torch.tensor([(nblk - 1) * bs + (L - 1) % bs]),
                  "kv_cache_shape": [1000, 2, bs, 4], "kv_cache_dtype": "torch.bfloat16", "kv_block_dim": 0,
                  "block_size": bs, "window": None, "block_table": torch.arange(nblk, dtype=torch.int32)[None],
                  "k_scale": torch.tensor(1.0),
                  "kv_window": [{"seq_len": L, "first_block": 0, "block_ids": torch.arange(nblk), "pages": pages}]}
            steps.append({"args": [torch.tensor([L - 1]), h, r], "kwargs": {},
                          "boundaries": {"mlp": [{"args": [h], "kwargs": {}, "out": h * 2}], "input_layernorm": []},
                          "out": (h, r), "extra": ex})
    return {"layer": "m:L", "layer_index": 1, "boundaries": ["mlp", "input_layernorm"], "steps": steps, "skipped": {},
            "framework": {"ir_op_priority": {"rms_norm": ["vllm_c", "native"]}, "ir_torch_wrap": False}}


def _task(d, tp=2):
    """A UT-lite prefix task dir as ``lite_convert`` finds it: meta, the loaded-tensor index (with strides) and the
    rank summaries; the live references stay in memory (``_refs``)."""
    os.makedirs(os.path.join(d, "reference_io"))
    os.makedirs(os.path.join(d, "layer_weights"))
    json.dump({"tp": tp, "context_buckets": [16, 64], "widths": [1], "gfx": "gfx942", "ut_mode": "lite",
               "input_source": "prefix", "regime": {"kv_cache_dtype": "auto"}}, open(os.path.join(d, "meta.json"), "w"))
    json.dump({"params": {"mlp.weight": [[8, 4], "float32", [1, 8]]}},
              open(os.path.join(d, "layer_weights", "rank0.json"), "w"))
    for r in range(tp):
        json.dump({"layer": "m:L", "n_steps": 4}, open(os.path.join(d, "reference_io", f"rank{r}.json"), "w"))
    return d


def _refs(tp=2, per_rank_residual=False, n_steps=4):
    return [_ref(r, n_steps=n_steps, per_rank_residual=per_rank_residual) for r in range(tp)]


@unittest.skipUnless(HAVE_TORCH, "torch")
class MigrateTest(unittest.TestCase):
    def setUp(self):
        CD._CAP_CACHE.clear()
        CD._PT_CACHE.clear()

    def test_migrate_writes_every_fact_and_check_passes(self):
        with tempfile.TemporaryDirectory() as d:
            t = _task(os.path.join(d, "t"))
            r = F.migrate(t, refs=_refs())
            self.assertTrue(r["ok"])
            for name in F.FACT_FILES:
                self.assertTrue(F.has(t, name), name)
            self.assertEqual(F.check(t), [])
            lay = F.read(t, "layer")
            self.assertEqual(lay["arg_roles"], ["positions", "act", "act"])
            self.assertEqual(lay["boundaries"], ["mlp", "input_layernorm"])
            kv = F.read(t, "kv")
            c = kv["caches"][0]
            self.assertEqual((c["block_size"], c["page_shape"], c["page_dtype"], c["value_format"]),
                             (8, [2, 8, 4], "bfloat16", "bf16"))
            self.assertEqual(c["value_profile"]["shape"], [2, 8, 4])
            wl = F.read(t, "workload")
            self.assertEqual([(x["ctx"], x["steps"]) for x in wl["runs"]], [(16, 2), (64, 2)])
            act = F.read(t, "act_stats")
            self.assertEqual(sorted(act["buckets"]), ["16", "64"])
            self.assertIn("mlp", act["buckets"]["16"]["boundaries"])

    def test_migrate_needs_the_live_references(self):
        with tempfile.TemporaryDirectory() as d:
            t = _task(os.path.join(d, "t"))
            with self.assertRaises(ValueError):
                F.migrate(t)

    def test_capture_summary_fact_equals_the_reference_reading(self):
        with tempfile.TemporaryDirectory() as d:
            t = _task(os.path.join(d, "t"))
            refs = _refs()
            want = CD._capture_summary_read(refs[0])
            F.migrate(t, refs=refs)
            CD._CAP_CACHE.clear()
            self.assertEqual(CD._capture_summary(t), json.loads(json.dumps(want)))

    def test_replicated_vs_per_rank_inputs(self):
        with tempfile.TemporaryDirectory() as d:
            t = _task(os.path.join(d, "t"))
            F.migrate(t, refs=_refs(per_rank_residual=True))
            args = {a["index"]: a for a in F.read(t, "act_stats")["args"]}
            self.assertTrue(args[1]["replicated"])
            self.assertFalse(args[2]["replicated"])
            self.assertEqual(sorted(args[2]["profile"]), ["0", "1"])
            self.assertEqual(sorted(args[1]["profile"]), ["all"])


@unittest.skipUnless(HAVE_TORCH, "torch")
class LiteConvertTest(unittest.TestCase):
    """freeze_layer.lite_convert (the end of a prefix generate): facts from the live references, meta lite prefix,
    the manifest and facts checked, no tensor file in the task."""

    def _task(self, d):
        import ut_manifest as UM
        t = _task(os.path.join(d, "t"))
        json.dump(UM.generate_prefix(t), open(os.path.join(t, "ut_manifest.json"), "w"))
        return t

    def _convert(self, t, refs):
        import freeze_layer as FL
        import synth_ref as SR
        with mock.patch.object(SR, "cached", side_effect=lambda task, meta, r: refs[r]):
            return FL.lite_convert(t)

    def test_prefix(self):
        with tempfile.TemporaryDirectory() as d:
            t = self._task(d)
            ok, detail = self._convert(t, _refs(n_steps=8))
            self.assertTrue(ok, detail)
            meta = json.load(open(os.path.join(t, "meta.json")))
            self.assertEqual((meta["ut_mode"], meta["input_source"]), ("lite", "prefix"))
            self.assertEqual(F.check(t), [])
            self.assertIn("no dump", detail)

    def test_missing_reference_or_a_tensor_file_fails(self):
        with tempfile.TemporaryDirectory() as d:
            t = self._task(d)
            ok, detail = self._convert(t, [_ref(0, n_steps=8), None])
            self.assertFalse(ok)
            self.assertIn("cache is missing", detail)
            open(os.path.join(t, "layer_weights", "rank0.pt"), "w").write("x")
            ok, detail = self._convert(t, _refs(n_steps=8))
            self.assertFalse(ok)
            self.assertIn("layer_weights/rank0.pt", detail)


class CheckTest(unittest.TestCase):
    def test_missing_facts_reported(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "facts"))
            json.dump({"context_buckets": [1024]}, open(os.path.join(d, "meta.json"), "w"))
            p = F.check(d)
            self.assertTrue(any("kv.json" in x for x in p))
            self.assertTrue(any("capture_summary.json" in x for x in p))

    def test_lite_draft_requires_facts(self):
        with tempfile.TemporaryDirectory() as d:
            json.dump({"ut_mode": "lite"}, open(os.path.join(d, "meta.json"), "w"))
            self.assertTrue(CD.lite_facts_problems(d))

    def test_nearest_bucket_and_runs(self):
        self.assertEqual(F.nearest_bucket(1025, [1024, 20480]), 1024)
        self.assertEqual(F.nearest_bucket(20487, [1024, 20480]), 20480)
        steps = [{"bucket": 1024, "width": 1, "seq_lens": [1025 + k]} for k in range(3)] + \
                [{"bucket": 20480, "width": 1, "seq_lens": [20481 + k]} for k in range(2)]
        self.assertEqual(F.runs_of(steps), [(1024, 1, 3), (20480, 1, 2)])


if __name__ == "__main__":
    unittest.main()
