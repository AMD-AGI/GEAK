"""Project tools and finalizer on synthetic inputs; no simulator, no GPU."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def tool(name):
    spec = importlib.util.spec_from_file_location("project_" + name, ROOT / "tools" / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


speedups, trace, calibration = tool("speedups"), tool("trace"), tool("calibration")


def kernels_doc():
    point = lambda phase, n, us: {"phase": phase, "instances": n, "us_per_instance": us}
    return {"denominator": {"total_ms": 400.0},
            "kernels": [{"id": "k_attn", "points": [point("DECODE", 100, 1000.0), point("PREFILL", 10, 1000.0)]},
                        {"id": "k_moe", "points": [point("DECODE", 100, 1000.0)]}]}


def receipt(rows, mode="performance"):
    return {"validation_mode": mode, "performance_measured": mode == "performance",
            "gates": {"timing": {"ok": True, "aggregate": {"per_case": rows}}}}


def case(regime, calls, base, opt, included=True):
    return {"regime": regime, "calls": calls, "baseline_ms": base, "optimized_ms": opt, "included": included}


class SpeedupsTest(unittest.TestCase):
    def run_build(self, opmap, receipts):
        with tempfile.TemporaryDirectory() as d:
            paths = {}
            for task, doc in receipts.items():
                p = Path(d) / (task + ".json")
                p.write_text(json.dumps(doc))
                paths[task] = str(p)
            return speedups.build(kernels_doc(), opmap, paths)

    def opmap(self, coverage=None):
        decode = {"ops": [{"op": "attn_decode", "pool": "engine"}]}
        if coverage is not None:
            decode.update(coverage=coverage, coverage_source="guard engages half the rows")
        return {"tasks": {"attn": {"kernels": ["k_attn"],
                                   "phases": {"decode": decode,
                                              "prefill": {"ops": [{"op": "attn_prefill", "pool": "engine"}]}}}}}

    def test_full_coverage_applies_the_time_weighted_ratio(self):
        rows = [case("decode", 1000, 0.08, 0.04), case("decode", 1000, 0.02, 0.02),
                case("decode", 5, 9.0, 1.0, included=False)]
        doc, rep = self.run_build(self.opmap(), {"attn": receipt(rows)})
        self.assertEqual(len(doc["entries"]), 1)
        self.assertAlmostEqual(doc["entries"][0]["speedup"], 100.0 / 60.0, places=5)
        self.assertEqual(rep["attn"]["decode"]["coverage_source"], "computed")
        self.assertEqual(rep["attn"]["prefill"]["status"], "untimed")

    def test_stated_coverage_shrinks_the_effective_ratio(self):
        doc, rep = self.run_build(self.opmap(coverage=0.5), {"attn": receipt([case("decode", 1000, 0.1, 0.05)])})
        self.assertAlmostEqual(doc["entries"][0]["speedup"], 1.0 / (0.5 + 0.25), places=5)
        self.assertTrue(rep["attn"]["decode"]["coverage_source"].startswith("stated"))

    def test_time_basis_mismatch_is_not_credited(self):
        doc, rep = self.run_build(self.opmap(), {"attn": receipt([case("decode", 1000, 0.05, 0.025)])})
        self.assertEqual(rep["attn"]["decode"]["status"], "basis_mismatch")
        self.assertAlmostEqual(rep["attn"]["decode"]["ut_over_served"], 0.5)
        self.assertEqual(doc["entries"], [])
        doc, rep = self.run_build(self.opmap(coverage=0.5), {"attn": receipt([case("decode", 1000, 0.05, 0.025)])})
        self.assertEqual(rep["attn"]["decode"]["status"], "applied")

    def test_timed_phase_without_operations_is_not_credited(self):
        opmap = {"tasks": {"attn": {"kernels": ["k_attn"], "phases": {"decode": {"ops": [{"op": "attn_decode"}]}}}}}
        doc, rep = self.run_build(opmap, {"attn": receipt([case("decode", 1000, 0.1, 0.05),
                                                             case("prefill", 10, 1.0, 0.5)])})
        self.assertEqual(rep["attn"]["prefill"]["status"], "unmapped_phase")
        self.assertEqual([e["op"] for e in doc["entries"]], ["attn_decode"])

    def test_two_tasks_on_one_operation_are_refused(self):
        opmap = self.opmap()
        opmap["tasks"]["moe"] = {"kernels": ["k_moe"], "phases": {"decode": {"ops": [{"op": "attn_decode", "pool": "engine"}]}}}
        r = receipt([case("decode", 1000, 0.1, 0.05)])
        with self.assertRaises(SystemExit):
            self.run_build(opmap, {"attn": r, "moe": r})

    def test_correctness_receipt_is_refused(self):
        with self.assertRaises(SystemExit):
            self.run_build(self.opmap(), {"attn": receipt([case("decode", 1, 1.0, 1.0)], mode="correctness")})


def export_line(stream, root, depth, turn, phase, start_ms, end_ms, isl, osl, cached=0):
    return json.dumps({"metadata": {"x_correlation_id": stream, "root_correlation_id": root, "agent_depth": depth,
                                    "turn_index": turn, "benchmark_phase": phase,
                                    "request_start_ns": int(start_ms * 1e6), "request_end_ns": int(end_ms * 1e6)},
                       "metrics": {"input_sequence_length": {"value": isl}, "output_sequence_length": {"value": osl},
                                   "usage_prompt_cache_read_tokens": {"value": cached},
                                   "time_to_first_token": {"value": 10.0}, "request_latency": {"value": end_ms - start_ms}}})


class TraceTest(unittest.TestCase):
    def test_chains_spawns_prefix_and_repeat(self):
        with tempfile.TemporaryDirectory() as d:
            exp = Path(d) / "export.jsonl"
            exp.write_text("\n".join([
                export_line("r", "r", 0, 0, "profiling", 0, 1000, 640, 10),
                export_line("c", "r", 1, 0, "profiling", 500, 900, 320, 5, cached=256),
                export_line("r", "r", 0, 1, "profiling", 1200, 2000, 1280, 10),
            ]) + "\n")
            trace.main(["--export", str(exp), "--out", str(Path(d) / "t"), "--block-tokens", "64", "--repeat", "2"])
            rows = [json.loads(l) for l in open(Path(d) / "t.jsonl")]
            meta = json.load(open(Path(d) / "t.meta.json"))
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[1]["dep"], 0)                  # child hangs off the root turn in flight
        self.assertEqual(rows[1]["after_start_ms"], 500.0)
        self.assertEqual(rows[1]["hp"], [0, 4])              # 256 cached tokens = 4 blocks of the tree's first
        self.assertEqual(rows[2]["dep"], 0)                  # next root turn chains to the previous one
        self.assertEqual(rows[2]["joins"], [1])              # and waits for the finished child
        self.assertEqual(rows[2]["hp"], [0, 10])
        self.assertEqual(rows[5]["dep"], 3)                  # the repeat is offset
        self.assertEqual(rows[3]["sess"], 1)
        self.assertTrue(min(rows[3]["hash_ids"]) > max(h for r in rows[:3] for h in r["hash_ids"]))
        self.assertEqual(meta[4]["i"], 4)


class CalibrationTest(unittest.TestCase):
    def test_factor_is_per_token_and_unclaimed_time_is_an_extra(self):
        sim = {"kernels": [{"op": "attn_decode", "pool": "engine", "est_total_ms": 50.0},
                           {"op": "attn_decode", "pool": "engine/draft", "est_total_ms": 999.0}]}
        opmap = {"calibration": [{"op": "attn_decode", "pool": "engine", "kernels": ["k_attn"], "phase": "decode"}]}
        doc, table = calibration.build(kernels_doc(), sim, opmap, measured_tokens=1000, sim_tokens=500,
                                       gaps={"decode_gap_us": 900.0})
        self.assertAlmostEqual(doc["factors"][0]["factor"], (100.0 / 1000) / (50.0 / 500))
        self.assertAlmostEqual(doc["extras"][0]["share"], (400.0 - 100.0) / 100.0)
        self.assertEqual(doc["steps"], {"decode_gap_us": 900.0})

    def test_a_kernel_claimed_twice_is_refused(self):
        sim = {"kernels": [{"op": "a", "est_total_ms": 1.0}, {"op": "b", "est_total_ms": 1.0}]}
        opmap = {"calibration": [{"op": "a", "kernels": ["k_attn"], "phase": "decode"},
                                 {"op": "b", "kernels": ["k_attn"]}]}
        with self.assertRaises(SystemExit):
            calibration.build(kernels_doc(), sim, opmap, 1, 1, {})


class FinalizeTest(unittest.TestCase):
    def finalize(self, doc, params=None):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            if doc is not None:
                (out / "projection.json").write_text(json.dumps(doc))
            (out / "params.json").write_text(json.dumps(params or {"calibration_tolerance": 0.1}))
            env = dict(os.environ, OUT=str(out), PARAMS=str(out / "params.json"),
                       STAGE="project", STAGE_SKILL="inferasim")
            subprocess.run([sys.executable, str(ROOT / "finalize.py")], env=env, capture_output=True, text=True)
            return json.loads((out / "result.json").read_text())

    def doc(self, simulated=105.0, status="applied", source="computed", projected=2.0):
        cov = {"tasks": {"attn": {"decode": {"status": status, "coverage_source": source}}}, "escalated": []}
        return {"metric": "total_tps_per_gpu", "reference": {"name": "A", "measured": 100.0, "simulated": simulated},
                "candidates": [{"name": "c", "reference": "A", "coverage": cov, "projected_change_pct": projected}]}

    def test_missing_projection_blocks(self):
        self.assertEqual(self.finalize(None)["status"], "blocked")

    def test_calibrated_projection_passes(self):
        res = self.finalize(self.doc())
        self.assertEqual(res["status"], "ok")
        self.assertAlmostEqual(res["metrics"]["calibration_error_pct"], 5.0)

    def test_uncalibrated_reference_fails(self):
        self.assertEqual(self.finalize(self.doc(simulated=140.0))["status"], "fail")

    def test_crediting_unknown_coverage_fails(self):
        self.assertEqual(self.finalize(self.doc(source="unknown"))["status"], "fail")

    def test_null_projection_needs_a_reason(self):
        doc = self.doc(projected=None)
        self.assertEqual(self.finalize(doc)["status"], "fail")
        doc["candidates"][0]["reason"] = "all of it escalated"
        self.assertEqual(self.finalize(doc)["status"], "ok")


if __name__ == "__main__":
    unittest.main()
