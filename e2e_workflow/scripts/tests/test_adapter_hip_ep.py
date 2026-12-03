#!/usr/bin/env python3
"""bench_e2e.sh driving the hip_ep adapter.

hip-ep is the one backend with no server, so what needs pinning is that the dispatcher's
server-shaped lifecycle still completes around it: the placeholder is launched through the shared
prefix (so teardown can prove the group), health is immediate, each bench call appends one
canonical row, and the summary carries the same acceptance contract as every other backend. The
measurement itself is bench.py's and is verified on the gfx1151 box; here bench.py is a stub.

    python3 -m pytest e2e_workflow/scripts/tests/test_adapter_hip_ep.py
"""
import json
import os
import shutil
import subprocess
import tempfile
import textwrap
import unittest

SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(SCRIPTS_DIR, "bench_e2e.sh")
ADAPTER = os.path.join(SCRIPTS_DIR, "adapters", "hip_ep.sh")
BASH = shutil.which("bash")

# What the stub reports, so a test can tell the two packages apart by their numbers alone.
PACKAGES = {"base": (2046.5, 70.39), "cand": (1850.9, 70.40)}


@unittest.skipIf(BASH is None, "bash is required to exercise the shell dispatcher")
class HipEpAdapterTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="hip_ep_adapter_")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.tools = os.path.join(self.tmp, "tools")
        os.makedirs(self.tools)
        # Stands in for tools/hip_ep_e2e/bench.py: same CLI, numbers keyed by HIPEP_PKG.
        with open(os.path.join(self.tools, "bench.py"), "w", encoding="utf-8") as fh:
            fh.write(textwrap.dedent(
                """
                import argparse, json, os, sys
                PACKAGES = %r
                ap = argparse.ArgumentParser()
                ap.add_argument("cmd")
                for name in ("model", "result", "log"):
                    ap.add_argument("--" + name, required=True)
                for name in ("isl", "osl", "reps"):
                    ap.add_argument("--" + name, type=int, required=True)
                a = ap.parse_args()
                assert a.cmd == "run", a.cmd
                ttft, tpot = PACKAGES[os.path.basename(os.environ["HIPEP_PKG"])]
                with open(a.result, "a") as f:
                    f.write(json.dumps({"output_throughput": 1e3 / tpot,
                                        "median_ttft_ms": ttft, "median_tpot_ms": tpot,
                                        "isl": a.isl, "osl": a.osl, "backend": "hip_ep"}) + "\\n")
                open(a.log, "a").write("stub bench\\n")
                """ % (PACKAGES,)).lstrip())

    def run_bench(self, package, metric="ttft", **extra):
        out_dir = os.path.join(self.tmp, f"out_{package}_{metric}")
        env = dict(os.environ)
        env.update(
            ADAPTER=ADAPTER, BACKEND="hip_ep",
            MODEL=os.path.join(self.tmp, "model"), OUT_DIR=out_dir,
            HIPEP_TOOLS=self.tools, EXTRA_ENV=f"HIPEP_PKG={os.path.join(self.tmp, package)}",
            E2E_METRIC=metric, GEAK_REPEAT_MODE="warm_server", MEASUREMENT_PURPOSE="validation",
            NUM_PROMPTS="4", CONC="1", ISL="1024", OSL="128", PROFILE="0", REUSE_SERVER="0",
            SERVING_GPU_LOCK_DISABLE="1", SERVER_STOP_GRACE_S="0", REPEATS="3",
            HIPEP_HOLDER_S="120",
        )
        env.update({k: str(v) for k, v in extra.items()})
        proc = subprocess.run([BASH, BENCH], env=env, capture_output=True, text=True, timeout=180)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        with open(os.path.join(out_dir, "bench_summary.json"), encoding="utf-8") as fh:
            return proc, json.load(fh)

    def test_a_serverless_backend_completes_the_dispatcher_lifecycle(self):
        proc, summary = self.run_bench("base")
        self.assertEqual(summary["status"], "complete")
        self.assertTrue(summary["usable_for_acceptance"])
        self.assertEqual(summary["runs"], 3)
        self.assertAlmostEqual(summary["ttft_ms_median"], PACKAGES["base"][0], places=1)
        # The placeholder must go up through SERVER_LAUNCH_PREFIX, or teardown degrades from a
        # proven process group to pid+descendants.
        self.assertIn("teardown_mode=group", proc.stdout)

    def test_the_candidate_package_arrives_through_extra_env(self):
        _, base = self.run_bench("base")
        _, cand = self.run_bench("cand")
        self.assertLess(cand["ttft_ms_median"], base["ttft_ms_median"])
        gain = (base["ttft_ms_median"] - cand["ttft_ms_median"]) / base["ttft_ms_median"]
        self.assertAlmostEqual(gain, 0.0956, places=3)

    def test_the_prefill_axis_is_what_carries_the_gain(self):
        """The reason a hip-ep run must declare E2E_METRIC=ttft: on the default axis the whole
        prefill win reads as nothing, because decode is what output throughput measures."""
        _, base_out = self.run_bench("base", metric="output")
        _, cand_out = self.run_bench("cand", metric="output")
        self.assertAlmostEqual(base_out["throughput_tok_s_median"],
                               cand_out["throughput_tok_s_median"], places=2)
        _, base_ttft = self.run_bench("base")
        _, cand_ttft = self.run_bench("cand")
        self.assertEqual(base_ttft["metric_basis"], "prefill_rate_p50")
        self.assertGreater(cand_ttft["throughput_tok_s_median"],
                           base_ttft["throughput_tok_s_median"])


if __name__ == "__main__":
    unittest.main()


class HipEpAxisGuardTest(HipEpAdapterTest):
    def test_decode_is_guarded_beside_the_prefill_axis(self):
        """Our own gate accepts a candidate that wins one metric and HOLDS the other; the same
        rule through the dispatcher is the output-throughput guard beside the TTFT axis."""
        _, summary = self.run_bench("cand")
        self.assertEqual(summary["metric_basis"], "prefill_rate_p50")
        guard = summary.get("guard_aggregate_output_tok_s_median")
        self.assertIsNotNone(guard, summary)
        self.assertAlmostEqual(guard, 1e3 / PACKAGES["cand"][1], places=2)
