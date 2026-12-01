"""CPU tests of ut_manifest.py (UT-lite prefix case manifest)."""

import json
import os
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

import ut_manifest as UM  # noqa: E402


def _task(d, contexts=(1024, 20480), widths=(1,), tp=4, steps=7):
    json.dump({"tp": tp, "context_buckets": list(contexts), "widths": list(widths)}, open(os.path.join(d, "meta.json"), "w"))
    json.dump({"steps": steps + 1}, open(os.path.join(d, "freeze_spec.json"), "w"))
    return d


class ManifestTest(unittest.TestCase):
    def test_generate_covers_every_bucket_and_validates(self):
        with tempfile.TemporaryDirectory() as d:
            t = _task(d)
            m = UM.generate_prefix(t)
            self.assertEqual([c["sig"] for c in m["layer_cases"]], ["w1_ctx1024", "w1_ctx20480"])
            self.assertEqual({c["steps"] for c in m["layer_cases"]}, {7})
            self.assertEqual(m["multi_rank"], {"tp": 4, "required_gpu_count": 4})
            self.assertEqual((m["input_source"], m["weights_source"]), ("prefix", "checkpoint"))
            self.assertEqual(m["inputs"]["tokens"]["kind"], "text")
            self.assertEqual(UM.problems(m, json.load(open(os.path.join(t, "meta.json")))), [])
            self.assertEqual(len(UM.sha(m)), 64)

    def test_missing_bucket_and_short_runs_are_problems(self):
        with tempfile.TemporaryDirectory() as d:
            t = _task(d)
            m = UM.generate_prefix(t)
            m["layer_cases"] = m["layer_cases"][:1]
            p = UM.problems(m, {"context_buckets": [1024, 20480], "widths": [1], "tp": 4})
            self.assertTrue(any("20480" in x for x in p))
            m = UM.generate_prefix(t)
            for c in m["layer_cases"]:
                c["steps"] = 2
            self.assertTrue(any("sequence" in x for x in UM.problems(m, {})))

    def test_too_few_steps_refused(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                UM.generate_prefix(_task(d), steps=3)

    def test_compress_cases_are_correctness_only(self):
        with tempfile.TemporaryDirectory() as d:
            t = _task(d, widths=(1, 4))
            m = UM.generate_prefix(t, compress_ratios=[4, 128])
            b = [c for c in m["layer_cases"] if c.get("boundary")]
            self.assertEqual([c["boundary"] for c in b], ["compress_edge"])
            self.assertTrue(all(c["roles"] == ["correctness"] for c in b))
            self.assertEqual((b[0]["ctx"], b[0]["residues"]), (1023, {"4": 3, "128": 127}))
            self.assertEqual(UM.problems(m, {"context_buckets": [1024, 20480], "widths": [1, 4], "tp": 4}), [])

    def test_only_a_prefix_manifest_is_valid(self):
        with tempfile.TemporaryDirectory() as d:
            m = UM.generate_prefix(_task(d))
            for src in (None, "capture"):
                bad = dict(m, input_source=src) if src else {k: v for k, v in m.items() if k != "input_source"}
                p = UM.problems(bad, {})
                self.assertTrue(any("monokernel_workflow_ut-lite" in x for x in p), p)
            self.assertTrue(any("weights_source" in x for x in UM.problems(dict(m, weights_source="real"), {})))
            m["layer_cases"][0]["centered_steps"] = [1]
            self.assertTrue(any("centered_steps" in x for x in UM.problems(m, {})))


class DecodeOnlyTest(unittest.TestCase):
    """K3: require_decode (the shared defence), the non-decode regime problem, a KF decode-only workload's record."""

    def test_require_decode(self):
        for ok in (None, "", "decode"):
            self.assertEqual(UM.require_decode(ok, "x"), ok)
        for bad in ("prefill", "extend", "target_verify", "draft", "prefill_chunk", "Decode"):
            with self.assertRaisesRegex(RuntimeError, f"non-decode case \\('{bad}'\\) reached x"):
                UM.require_decode(bad, "x")

    def test_non_decode_regime_is_a_problem(self):
        with tempfile.TemporaryDirectory() as d:
            m = UM.generate_prefix(_task(d))
            m["layer_cases"][0]["regime"] = "prefill"
            self.assertIn("case w1_ctx1024: regime 'prefill' (only decode is generated)", UM.problems(m, {}))

    def test_require_decode_task(self):
        with tempfile.TemporaryDirectory() as d:
            t = _task(d)
            UM.require_decode_task(t, "here")          # no manifest, no kf
            m = UM.generate_prefix(t)
            json.dump(m, open(UM.manifest_path(t), "w"))
            kf = {"cases": [{"sig": "a", "step_type": "decode"}],
                  "excluded_cases": [{"sig": "b", "step_type": "target_verify"}], "excluded_step_types": ["target_verify"]}
            json.dump({"steps": 8, "kf": kf}, open(os.path.join(t, "freeze_spec.json"), "w"))
            UM.require_decode_task(t, "here")
            self.assertEqual(UM.excluded_step_types(t), ["target_verify"])
            kf["cases"][0]["step_type"] = "draft"
            json.dump({"steps": 8, "kf": kf}, open(os.path.join(t, "freeze_spec.json"), "w"))
            with self.assertRaisesRegex(RuntimeError, r"'draft'\) reached here \(freeze_spec.json kf case a\)"):
                UM.require_decode_task(t, "here")
            json.dump({"steps": 8}, open(os.path.join(t, "freeze_spec.json"), "w"))
            self.assertEqual(UM.excluded_step_types(t), [])
            m["layer_cases"][1]["regime"] = "extend"
            json.dump(m, open(UM.manifest_path(t), "w"))
            with self.assertRaisesRegex(RuntimeError, r"'extend'\) reached here \(ut_manifest.json case w1_ctx20480\)"):
                UM.require_decode_task(t, "here")

    def test_workload_record_keys_only_when_present(self):
        with tempfile.TemporaryDirectory() as d:
            t = _task(d)
            meta = json.load(open(os.path.join(t, "meta.json")))
            meta["workload"] = {"weights": {"w1_ctx1024": 0.75, "w1_ctx20480": 0.25}, "evidence": "e"}
            json.dump(meta, open(os.path.join(t, "meta.json"), "w"))
            m = UM.generate_prefix(t)
            self.assertEqual(m["workload"], {"weighting": "observed", "weights": meta["workload"]["weights"],
                                             "evidence": "e"})
            meta["workload"].update(normalization="decode cases only", excluded_step_types=["draft"],
                                    excluded_weight=0.5, other="x")
            json.dump(meta, open(os.path.join(t, "meta.json"), "w"))
            w = UM.generate_prefix(t)["workload"]
            self.assertEqual((w["normalization"], w["excluded_step_types"], w["excluded_weight"]),
                             ("decode cases only", ["draft"], 0.5))
            self.assertNotIn("other", w)


if __name__ == "__main__":
    unittest.main()
