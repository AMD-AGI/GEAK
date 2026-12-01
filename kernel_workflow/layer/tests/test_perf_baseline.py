"""CPU tests of mp_harness ``meta.perf_baseline`` (design §6.3, D6): the timing baseline leg is the seed.

``main`` runs with its GPU pieces replaced by recorders (pools, legs, synth_ref, tp_group_lock), so the leg plan,
the pools each leg runs in and what is printed are compared with and without the marker. Without it the plan
and the output are the ones from before the change.
"""

import io
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.join(os.path.dirname(_HERE), "scripts")
sys.path.insert(0, _SCRIPTS)

import mp_harness as mp  # noqa: E402

PB = {"kind": "kernel_src", "dir": "seed_src"}


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(text)


class FakePool:
    def __init__(self, task, overlay, label):
        self.task, self.overlay, self.label = task, overlay, label
        self.profile = {"label": label}
        self.closed = False

    def close(self, kill=False):
        self.closed = True


class Recorder:
    """Stands in for open_pools / run_correctness / measure_legs / close_pools / start_legs."""

    def __init__(self, base="/ov/base", cand="/ov/cand"):
        self.base, self.cand = base, cand
        self.specs, self.pools, self.measured, self.seed_overlays = None, None, None, []
        self.late_specs, self.open_at_late = None, None

    def start_legs(self, task, meta):
        rec = self

        class H:
            UT_HARNESS_INCOMPLETE_SENTINEL = "UT_HARNESS_INCOMPLETE"

            @staticmethod
            def build_candidate_overlay(task_dir, meta):
                rec.seed_overlays.append(task_dir)
                # what the seed task dir holds when the overlay is built (it is removed afterwards)
                rec.seed_kernel_src = os.path.realpath(os.path.join(task_dir, "kernel_src"))
                rec.seed_listing = sorted(os.listdir(task_dir))
                return os.path.join(task_dir, "baseline_overlay"), os.path.join(task_dir, "_cand_overlay")

        done = mock.Mock()
        done.result.return_value = None
        return H, self.base, self.cand, done

    def open_pools(self, task, specs, timeout=3600, parallel=None):
        made = {s[0]: FakePool(s[2] if len(s) > 2 else task, s[1], s[0]) for s in specs}
        if self.specs is None:
            self.specs, self.pools = list(specs), made
        else:  # a later call (the seed pool after correctness): what is still open at that moment
            self.late_specs = list(specs)
            self.open_at_late = sorted(k for k, p in self.pools.items() if not p.closed)
            self.pools.update(made)
        return dict(made)

    def run_correctness(self, task, meta, *, base, cand, seed=0, pools=None):
        self.corr_pools = sorted(pools)
        return True, [], {"rank0": {"ok": True}}, {"max_rel_err": 0.001, "cases": 3}

    def measure_legs(self, task, meta, *, base, cand, pools, **kw):
        labels = kw.get("labels", ("native", "candidate"))
        self.measured = {"labels": tuple(labels), "baseline_pool": pools[labels[0]],
                         "candidate_pool": pools[labels[1]], "open": sorted(pools)}
        per_case = [{"sig": "w1", "regime": "", "m": 1, "baseline_ms": 2.0, "optimized_ms": 1.0, "speedup": 2.0,
                     "reps": 3, "speedup_spread": 0.0, "timing_mode": kw.get("mode", "candidate"),
                     "timing_status": "ok", "clean": 3, "pair_ratios": [2.0, 2.0, 2.0], "contended_pairs": [],
                     "ratio_spread": 0.0, "backoff_s": 0.0, "host_load": None,
                     "rank_ms": {"baseline": [2.0], "current": [1.0]}}]
        receipt = {"w1": {"baseline": {"primed": True, "host_ms": 0.1}, "current": {"primed": True, "host_ms": 0.1},
                          "cache_mode": "read_evict"}}
        return per_case, receipt

    def close_pools(self, pools, kill=False, grace=20.0):
        for p in pools.values():
            p.close()


class PerfBaselineBase(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="mk_perf_baseline_test_")
        self.task = os.path.join(self.root, "task")
        write(os.path.join(self.task, "synth_ref.py"),
              "def build(task, widen=False):\n    return {'ok': True, 'built': False, 'key': 'k', 'seconds': 0.0}\n")
        for f in ("mp_harness.py", "harness_lib.py", "cases.py", "unittest.py", "overlay_setup.py"):
            write(os.path.join(self.task, f), f"# {f}\n")
        write(os.path.join(self.task, "kernel_src", "mk_adapter.py"), "# candidate\n")
        write(os.path.join(self.task, "seed_src", "mk_adapter.py"), "# seed\n")
        write(os.path.join(self.task, "seed_src", "mk_kv_layout.json"), '{"cache": "contract"}')
        write(os.path.join(self.task, "layer_weights", "rank0.pt"), "w")
        write(os.path.join(self.task, "_cand_overlay", "sitecustomize.py"), "")
        write(os.path.join(self.task, "_baseline_random.rank0.pt"), "x")
        os.makedirs(os.path.join(self.task, "baseline_overlay"))
        self.meta = {"ut_mode": "lite", "tp": 1}

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def write_meta(self, **extra):
        write(os.path.join(self.task, "meta.json"), json.dumps(dict(self.meta, **extra)))

    def run_main(self, *argv):
        rec = Recorder()
        tgl = types.ModuleType("tp_group_lock")
        tgl.widen = lambda task, tp: (None, None)
        out = io.StringIO()
        with mock.patch.multiple(mp, start_legs=rec.start_legs, open_pools=rec.open_pools,
                                 run_correctness=rec.run_correctness, measure_legs=rec.measure_legs,
                                 close_pools=rec.close_pools), \
                mock.patch.dict(sys.modules, {"tp_group_lock": tgl}), redirect_stdout(out):
            code = mp.main(self.task, list(argv))
        lines = {}
        for ln in out.getvalue().splitlines():
            key, _, val = ln.partition(": ")
            lines.setdefault(key, val)
        return code, rec, out.getvalue(), lines


class LegPlanTest(unittest.TestCase):
    def test_without_perf_baseline_unchanged(self):
        b, c = "/b", "/c"
        self.assertEqual(mp.leg_plan(b, c, True, True), (mp.correctness_specs(b, c), ("native", "candidate"), []))
        self.assertEqual(mp.leg_plan(b, c, True, False), (mp.correctness_specs(b, c), ("native", "candidate"), []))
        self.assertEqual(mp.leg_plan(b, c, False, True),
                         ([("native", b), ("candidate", c)], ("native", "candidate"), []))
        # a seed that is not used for timing changes nothing either
        self.assertEqual(mp.leg_plan(b, c, True, False, ("/seed", "/seed/_cand_overlay")),
                         (mp.correctness_specs(b, c), ("native", "candidate"), []))

    def test_with_perf_baseline(self):
        b, c, seed = "/b", "/c", ("/seed", "/seed/_cand_overlay")
        specs, timing, late = mp.leg_plan(b, c, True, True, seed)
        self.assertEqual(timing, ("perf_baseline", "candidate"))
        # the correctness pools are untouched; the seed pool (in the seed task dir) is opened late, for timing
        self.assertEqual(specs, mp.correctness_specs(b, c))
        self.assertEqual(late, [("perf_baseline", "/seed/_cand_overlay", "/seed")])
        # timing only: no native pool at all, the seed pool up front
        specs, timing, late = mp.leg_plan(b, c, False, True, seed)
        self.assertEqual(specs, [("candidate", c), ("perf_baseline", "/seed/_cand_overlay", "/seed")])
        self.assertEqual(timing, ("perf_baseline", "candidate"))
        self.assertEqual(late, [])

    def test_open_pools_per_spec_task_dir(self):
        made = []

        class P:
            def __init__(self, task, overlay, label="", timeout=0):
                made.append((task, overlay, label))

            def wait_ready(self):
                return []

        with mock.patch.object(mp, "RankPool", P), mock.patch.object(mp, "_meta", lambda t: {}):
            pools = mp.open_pools("/task", [("native", "/b"), ("perf_baseline", "/s/ov", "/s")], parallel=1)
        self.assertEqual(sorted(pools), ["native", "perf_baseline"])
        self.assertEqual(made, [("/task", "/b", "native"), ("/s", "/s/ov", "perf_baseline")])

    def test_measure_legs_labels(self):
        seen = []
        with mock.patch.object(mp, "_measure", lambda b, c, u, r, **kw: seen.append((b, c)) or ([], {})):
            mp.measure_legs("/t", {}, base="/b", cand="/c", pools={"native": "N", "candidate": "C", "perf_baseline": "S"})
            mp.measure_legs("/t", {}, base="/b", cand="/c", pools={"native": "N", "candidate": "C", "perf_baseline": "S"},
                            labels=("perf_baseline", "candidate"))
        self.assertEqual(seen, [("N", "C"), ("S", "C")])


class PerfBaselineMarkerTest(PerfBaselineBase):
    def test_absent(self):
        self.assertIsNone(mp.perf_baseline(self.task, {}))

    def test_record(self):
        pb = mp.perf_baseline(self.task, {"perf_baseline": PB})
        self.assertEqual(pb, dict(PB, sha256=mp.sha256_tree(os.path.join(self.task, "seed_src"))))
        self.assertEqual(mp.perf_baseline(self.task, {"perf_baseline": pb}), pb)

    def test_refused(self):
        for bad, why in ((["seed_src"], "kind"), ({"kind": "native", "dir": "seed_src"}, "kind"),
                         ({"kind": "kernel_src"}, "dir"), ({"kind": "kernel_src", "dir": "kernel_src"}, "dir"),
                         ({"kind": "kernel_src", "dir": "/abs/seed"}, "dir"),
                         ({"kind": "kernel_src", "dir": "../seed_src"}, "dir"),
                         ({"kind": "kernel_src", "dir": "nope"}, "no such dir"),
                         (dict(PB, sha256="0" * 64), "changed")):
            with self.subTest(bad=bad), self.assertRaisesRegex(RuntimeError, why):
                mp.perf_baseline(self.task, {"perf_baseline": bad})

    def test_seed_task(self):
        pb = mp.perf_baseline(self.task, {"perf_baseline": PB})
        seed = mp.seed_task(self.task, pb)
        try:
            self.assertEqual(os.path.realpath(os.path.join(seed, "kernel_src")),
                             os.path.realpath(os.path.join(self.task, "seed_src")))
            names = sorted(os.listdir(seed))
            for skipped in ("_cand_overlay", "_baseline_random.rank0.pt", "seed_src"):
                self.assertNotIn(skipped, names)
            for f in ("mp_harness.py", "cases.py", "unittest.py", "synth_ref.py"):
                p = os.path.join(seed, f)
                self.assertTrue(os.path.isfile(p) and not os.path.islink(p), f)
            for d in ("layer_weights", "baseline_overlay"):
                self.assertEqual(os.readlink(os.path.join(seed, d)), os.path.join(self.task, d))
            # R5: the seed leg's KV layout is the seed's own (candidate_kv_layout reads <dir of overlay>/kernel_src)
            self.assertEqual(mp.candidate_kv_layout(os.path.join(seed, "_cand_overlay")), "contract")
            self.assertIsNone(mp.candidate_kv_layout(os.path.join(self.task, "_cand_overlay")))
        finally:
            shutil.rmtree(seed)
        self.assertTrue(os.path.isfile(os.path.join(self.task, "seed_src", "mk_adapter.py")))
        self.assertTrue(os.path.isdir(os.path.join(self.task, "layer_weights")))


class MainTest(PerfBaselineBase):
    def test_without_perf_baseline_plan_and_output_unchanged(self):
        self.write_meta()
        for argv, corr in (((), True), (("--benchmark",), False)):
            with self.subTest(argv=argv):
                code, rec, out, lines = self.run_main(*argv)
                self.assertEqual(code, 0, out)
                want = mp.correctness_specs(rec.base, rec.cand) if corr else \
                    [("native", rec.base), ("candidate", rec.cand)]
                self.assertEqual(rec.specs, want)
                self.assertEqual(rec.measured["labels"], ("native", "candidate"))
                self.assertEqual(rec.measured["baseline_pool"].overlay, rec.base)
                self.assertEqual(rec.measured["baseline_pool"].task, os.path.abspath(self.task))
                self.assertEqual(rec.seed_overlays, [])
                self.assertIsNone(rec.late_specs)
                self.assertNotIn("PERF_BASELINE", lines)
                receipt = json.loads(lines["GEAK_TIMING_RECEIPT"])
                # timing_mode / contended_cases: ut-lite S1 (stub timing robustness)
                self.assertEqual(list(receipt), ["timing_mode", "contended_cases", "all_primed", "timer_unprimed",
                                                 "cache_mode", "cases", "version", "world_size"])
                self.assertEqual(receipt["timing_mode"], "candidate")
                # geak_timing_receipt/v2 (PR636): world_size + per-leg merged ms and rank_ms, the case lines' numbers
                self.assertEqual(receipt["version"], "geak_timing_receipt/v2")
                self.assertEqual(receipt["world_size"], int(json.load(open(os.path.join(self.task, "meta.json"))).get("tp", 1)))
                for sig, legs in receipt["cases"].items():
                    for leg in ("baseline", "current"):
                        self.assertIn("ms", legs[leg])
                        self.assertIn("rank_ms", legs[leg])
                self.assertEqual(lines["GEAK_GEOMEAN_SPEEDUP"], "2.0")
                self.assertEqual(sorted(k for k in lines if k.isupper() and "_" in k or k == "CORRECTNESS"),
                                 sorted((["BASELINE_NOISE", "CORRECTNESS_REPORT", "CORRECTNESS"] if corr else [])
                                        + ["UT_LITE_REF", "GEAK_GEOMEAN_SPEEDUP", "GEAK_TIMING_RECEIPT",
                                           "POOL_PROFILE", "UT_PHASES"]))

    def test_with_perf_baseline(self):
        self.write_meta(perf_baseline=PB)
        code, rec, out, lines = self.run_main()
        self.assertEqual(code, 0, out)
        # correctness: the same pools against the native reference, and no seed pool yet
        self.assertEqual(rec.specs, mp.correctness_specs(rec.base, rec.cand))
        self.assertEqual(rec.corr_pools, ["candidate", "native", "native_refs"])
        # the seed pool opens only after native and native_refs are closed (at most three pools resident)
        self.assertEqual(rec.open_at_late, ["candidate"])
        self.assertEqual(len(rec.late_specs), 1)
        # timing: the seed pool (in the seed task dir, the seed bound as the candidate) vs the candidate
        label, overlay, seed_dir = rec.late_specs[0]
        self.assertEqual(label, "perf_baseline")
        self.assertEqual(rec.seed_overlays, [seed_dir])
        self.assertEqual(overlay, os.path.join(seed_dir, "_cand_overlay"))
        self.assertEqual(rec.seed_kernel_src, os.path.realpath(os.path.join(self.task, "seed_src")))
        self.assertEqual(rec.measured["labels"], ("perf_baseline", "candidate"))
        self.assertEqual(rec.measured["baseline_pool"].task, seed_dir)
        self.assertEqual(rec.measured["candidate_pool"].overlay, rec.cand)
        # the native pools are closed before timing (no timing role)
        self.assertEqual(rec.measured["open"], ["candidate", "perf_baseline"])
        self.assertTrue(rec.pools["native"].closed and rec.pools["native_refs"].closed)
        # recorded: what the speedup is relative to
        sha = mp.sha256_tree(os.path.join(self.task, "seed_src"))
        want = dict(PB, sha256=sha)
        self.assertEqual(json.loads(lines["PERF_BASELINE"]), want)
        self.assertEqual(json.loads(lines["GEAK_TIMING_RECEIPT"])["perf_baseline"], want)
        self.assertIn("CORRECTNESS", lines)
        # the seed task dir is scratch: gone afterwards; the task itself keeps its seed
        self.assertFalse(os.path.exists(seed_dir))
        self.assertTrue(os.path.isfile(os.path.join(self.task, "seed_src", "mk_adapter.py")))

    def test_with_perf_baseline_benchmark_only(self):
        self.write_meta(perf_baseline=PB)
        code, rec, out, lines = self.run_main("--benchmark")
        self.assertEqual(code, 0, out)
        self.assertEqual([s[0] for s in rec.specs], ["candidate", "perf_baseline"])
        self.assertIsNone(rec.late_specs)
        self.assertEqual(rec.measured["labels"], ("perf_baseline", "candidate"))
        self.assertIn("perf_baseline", json.loads(lines["GEAK_TIMING_RECEIPT"]))

    def test_with_perf_baseline_correctness_only(self):
        self.write_meta(perf_baseline=PB)
        code, rec, out, lines = self.run_main("--correctness")
        self.assertEqual(code, 0, out)
        self.assertEqual(rec.specs, mp.correctness_specs(rec.base, rec.cand))
        self.assertEqual(rec.seed_overlays, [])
        self.assertIsNone(rec.measured)
        self.assertIsNone(rec.late_specs)

    def test_with_perf_baseline_correctness_fail_opens_no_seed_pool(self):
        self.write_meta(perf_baseline=PB)
        with mock.patch.object(Recorder, "run_correctness",
                               lambda self, *a, **k: (False, [], {"rank0": {"ok": False}}, {"cases": 3})):
            code, rec, out, lines = self.run_main()
        self.assertEqual(code, mp.EXIT_FAIL, out)
        self.assertEqual(lines["CORRECTNESS"], "FAIL")
        self.assertIsNone(rec.late_specs)
        self.assertIsNone(rec.measured)

    def test_tampered_seed_refused_before_any_leg(self):
        pb = mp.perf_baseline(self.task, {"perf_baseline": PB})
        self.write_meta(perf_baseline=pb)
        write(os.path.join(self.task, "seed_src", "mk_adapter.py"), "# a slower seed\n")
        code, rec, out, lines = self.run_main()
        self.assertEqual(code, mp.EXIT_FAIL)
        self.assertIn("seed_src/ changed", lines["PERF_BASELINE"])
        self.assertTrue(lines["PERF_BASELINE"].startswith("FAIL"))
        self.assertIsNone(rec.specs)


if __name__ == "__main__":
    unittest.main()
