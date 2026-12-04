"""CPU-only checks of S1: how mp_harness._measure times a leg pair ("candidate" vs "stub" mode), the interference
("contended") detection, and how freeze_layer / verify_freeze / stage_scaffold consume it. Bands are unchanged."""

import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

_SCRIPTS = str((Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, _SCRIPTS)

import verify_freeze as VF  # noqa: E402
import freeze_layer as FL  # noqa: E402
import mp_harness as mp  # noqa: E402

if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

SIG = "w1_ctx1024"


class _Pool:
    """A RankPool stand-in: ``run("time")`` pops the next scripted per-rank timing of this leg.
    A script entry is (rank medians, p90 / p50 of the per-sample times)."""

    def __init__(self, script, sigs=(SIG,)):
        self.script = {s: list(script) for s in sigs}
        self.sigs = list(sigs)
        self.calls = {s: 0 for s in sigs}

    def run(self, mode, bucket=None, **kw):
        if mode == "list":
            return [{"sigs": self.sigs}]
        assert mode == "time"
        self.calls[bucket] += 1
        ranks, disp = self.script[bucket].pop(0)
        out = []
        for ms in ranks:
            n = 20
            samples = [ms] * (n - 4) + [ms * disp] * 4     # p50 = ms, p90 = ms * disp
            out.append({"cases": [{"sig": bucket, "ms": ms, "samples": samples, "timer": "cuda_event_graph",
                                   "primed": True, "host_ms": 0.01, "cache_condition": {"mode": "read-evict"}}]})
        return out


def tight(ms, n=4):
    return ([ms] * n, 1.02)


def measure(b, c, mode, **kw):
    slept = []
    bp, cp = _Pool(b), _Pool(c)
    per_case, receipt = mp.measure_legs(None, {}, base=None, cand=None, pools={"native": bp, "candidate": cp},
                                        mode=mode, sleep=slept.append, **kw)
    return per_case[0], receipt, slept, bp, cp


class MergeP90Test(unittest.TestCase):
    def test_p90_of_the_per_sample_slowest_rank(self):
        r0 = {"cases": [{"sig": "m", "ms": 1.0, "samples": [1.0] * 9 + [3.0]}]}
        r1 = {"cases": [{"sig": "m", "ms": 1.0, "samples": [1.0] * 10}]}
        (row,) = mp.merge_time([r0, r1])
        self.assertEqual(row["ms"], 1.0)
        self.assertAlmostEqual(row["ms_p90"], 1.2)

    def test_no_samples_no_p90(self):
        (row,) = mp.merge_time([{"cases": [{"sig": "m", "ms": 1.0}]}])
        self.assertNotIn("ms_p90", row)


class CandidateModeTest(unittest.TestCase):
    def test_a_decisive_first_pair_no_longer_stops_the_loop(self):
        # before S1: ratio 2.0 left `undecided` at reps=1
        c, _, slept, bp, cp = measure([tight(2.0), tight(2.0), tight(2.0)], [tight(1.0), tight(1.0), tight(1.0)],
                                      "candidate")
        self.assertEqual(c["reps"], 3)
        self.assertEqual((bp.calls[SIG], cp.calls[SIG]), (3, 3))
        self.assertAlmostEqual(c["speedup"], 2.0)
        self.assertEqual(c["timing_status"], "ok")
        self.assertEqual(slept, [])

    def test_one_outlier_pair_does_not_decide(self):
        # before S1: first pair 0.5 -> reps=1, speedup 0.5
        c, *_ = measure([tight(0.5), tight(1.0), tight(1.0)], [tight(1.0), tight(1.0), tight(1.0)], "candidate")
        self.assertEqual(c["reps"], 3)
        self.assertAlmostEqual(c["speedup"], 1.0)
        self.assertEqual(c["pair_ratios"], [0.5, 1.0, 1.0])

    def test_speedup_is_still_the_ratio_of_the_leg_medians(self):
        c, *_ = measure([tight(1.0), tight(2.0), tight(3.0)], [tight(1.0), tight(1.0), tight(4.0)], "candidate")
        self.assertAlmostEqual(c["baseline_ms"], 2.0)
        self.assertAlmostEqual(c["optimized_ms"], 1.0)
        self.assertAlmostEqual(c["speedup"], 2.0)

    def test_max_reps_never_below_three(self):
        c, *_ = measure([tight(1.0)] * 3, [tight(1.0)] * 3, "candidate", max_reps=1)
        self.assertEqual(c["reps"], 3)
        c, *_ = measure([tight(1.0)] * 5, [tight(1.0)] * 5, "candidate", max_reps=5)
        self.assertEqual(c["reps"], 5)

    def test_unknown_mode_refused(self):
        with self.assertRaises(ValueError):
            mp.measure_legs(None, {}, base=None, cand=None, pools={"native": None, "candidate": None}, mode="x")


class StubModeTest(unittest.TestCase):
    def test_quiet_stub_takes_the_minimum_pairs(self):
        c, rec, slept, bp, _ = measure([tight(1.0)] * 9, [tight(1.0)] * 9, "stub")
        self.assertEqual(c["reps"], mp.STUB_MIN_PAIRS)
        self.assertEqual(c["clean"], mp.STUB_MIN_PAIRS)
        self.assertEqual(c["timing_status"], "ok")
        self.assertAlmostEqual(c["speedup"], 1.0)
        self.assertEqual(slept, [])
        self.assertIs(rec[SIG]["baseline"]["primed"], True)
        self.assertEqual(rec[SIG]["cache_mode"], "read-evict")

    def test_round2_outlier_pair_is_contended_and_skipped(self):
        # $SF2 row 2: baseline ranks [3.29, 1.97, 2.15, 1.80] vs candidate tight 0.51 -> ratio 6.5 at reps=1 before S1
        b = [([3.29, 1.97, 2.15, 1.80], 1.02)] + [tight(0.51)] * 8
        c_ = [tight(0.51)] * 9
        c, _, slept, bp, cp = measure(b, c_, "stub")
        self.assertEqual(c["contended_pairs"], [0])
        self.assertEqual(c["reps"], 1 + mp.STUB_MIN_PAIRS)
        self.assertEqual(c["clean"], mp.STUB_MIN_PAIRS)
        self.assertEqual((bp.calls[SIG], cp.calls[SIG]), (c["reps"], c["reps"]))
        self.assertAlmostEqual(c["speedup"], 1.0)
        self.assertEqual(c["timing_status"], "ok")
        self.assertEqual(slept, [mp.STUB_BACKOFF_S[0]])

    def test_sample_dispersion_on_one_leg_is_contention(self):
        b = [tight(1.0)] * 9
        c_ = [([2.0] * 4, 2.0)] + [tight(1.0)] * 8      # one candidate leg 2x slower with p90/p50 = 2
        c, *_ = measure(b, c_, "stub")
        self.assertEqual(c["contended_pairs"], [0])
        self.assertAlmostEqual(c["speedup"], 1.0)

    def test_outlier_without_signature_is_outvoted_by_the_median(self):
        # a 1.47 pair with tight ranks on both legs is not flagged; the median of >= 5 pairs still decides ~1.0
        b = [tight(1.47)] + [tight(1.0)] * 8
        c, *_ = measure(b, [tight(1.0)] * 9, "stub")
        self.assertEqual(c["contended_pairs"], [])
        self.assertAlmostEqual(c["speedup"], 1.0)
        self.assertEqual(c["reps"], mp.STUB_MIN_PAIRS)

    def test_really_slow_stub_is_not_called_contended(self):
        c, *_ = measure([tight(0.8)] * 9, [tight(1.0)] * 9, "stub")
        self.assertAlmostEqual(c["speedup"], 0.8)
        self.assertEqual(c["timing_status"], "ok")
        self.assertEqual(c["reps"], mp.STUB_MIN_PAIRS)

    def test_equal_imbalance_on_both_legs_is_not_contention(self):
        # a TP-imbalanced layer: both legs spread 2x across ranks -> relative rule keeps the pair clean
        lop = ([1.0, 2.0, 1.0, 1.0], 1.02)
        c, *_ = measure([lop] * 9, [lop] * 9, "stub")
        self.assertEqual(c["contended_pairs"], [])
        self.assertEqual(c["timing_status"], "ok")

    def test_persistent_contention(self):
        bad = ([4.0, 1.0, 1.0, 1.0], 1.02)
        c, _, slept, bp, _ = measure([bad] * 9, [tight(1.0)] * 9, "stub")
        self.assertEqual(c["reps"], mp.STUB_MAX_PAIRS)
        self.assertEqual(c["clean"], 0)
        self.assertEqual(c["timing_status"], "contended")
        self.assertIsNotNone(c["speedup"])                 # never dropped: geomean consumers keep the case
        self.assertLessEqual(sum(slept), mp.STUB_BACKOFF_BUDGET_S)
        self.assertEqual(slept, list(mp.STUB_BACKOFF_S))

    def test_scattered_clean_ratios_are_contended(self):
        alt = [tight(0.7), tight(1.3)] * 5
        c, *_ = measure(alt[:9], [tight(1.0)] * 9, "stub")
        self.assertEqual(c["reps"], mp.STUB_MAX_PAIRS)
        self.assertEqual(c["timing_status"], "contended")

    def test_receipt_is_the_representative_pair(self):
        # one unprimed pair outside the median pair does not fail the receipt (as before S1: one pair's receipt)
        class P(_Pool):
            def run(self, mode, bucket=None, **kw):
                out = super().run(mode, bucket=bucket, **kw)
                if mode == "time" and self.calls[bucket] == 1:
                    for r in out:
                        r["cases"][0]["primed"] = False
                return out
        bp, cp = P([tight(1.0)] * 9), _Pool([tight(1.0)] * 9)
        per_case, rec = mp.measure_legs(None, {}, base=None, cand=None, pools={"native": bp, "candidate": cp},
                                        mode="stub", sleep=lambda s: None)
        self.assertIs(rec[SIG]["baseline"]["primed"], True)

    def test_pair_contended_names_the_leg(self):
        b = {"rank_ms": [1, 1, 1, 3], "ms": 3}
        o = {"rank_ms": [1, 1, 1, 1], "ms": 1}
        self.assertEqual(mp.pair_contended(b, o), ["baseline"])
        self.assertEqual(mp.pair_contended(o, b), ["current"])
        self.assertEqual(mp.pair_contended(o, o), [])


class ConsumersTest(unittest.TestCase):
    META = {"tp": 4, "widths": [1], "context_buckets": [1024]}

    def _row(self, sp, status, **kw):
        return dict({"sig": SIG, "speedup": sp, "reps": 5, "clean": 5, "timing_status": status,
                     "pair_ratios": [sp] * 5, "contended_pairs": [], "baseline_ms": 1.0, "optimized_ms": 1.0,
                     "rank_ms": {"baseline": [1.0] * 4, "current": [1.0] * 4}}, **kw)

    def _eval(self, row):
        rep = VF.Report() if hasattr(VF, "Report") else None
        if rep is None:
            self.skipTest("verify_freeze.Report missing")
        rec = {SIG: {"baseline": {"primed": True}, "current": {"primed": True}, "cache_mode": "read-evict"}}
        VF.eval_timing([row], rec, self.META, rep)
        return rep

    def test_verify_contended_category(self):
        rep = self._eval(self._row(0.46, "contended", contended_pairs=[0, 1, 2]))
        errs = " | ".join(rep.errors)
        self.assertIn("timing contended", errs)
        self.assertNotIn("timing w1_ctx1024: stub speedup", errs)
        self.assertTrue(rep.info.get("timing_contended"))
        self.assertEqual(rep.info["timing"][0]["timing_status"], "contended")

    def test_verify_really_slow_stub(self):
        rep = self._eval(self._row(0.8, "ok"))
        self.assertTrue(any("stub speedup 0.8 outside" in e for e in rep.errors))
        self.assertFalse(any("contended" in e for e in rep.errors))

    def test_verify_in_band_contended_passes(self):
        rep = self._eval(self._row(1.01, "contended"))
        self.assertEqual(rep.errors, [])

    LINE = ("case w1_ctx1024: baseline_ms=0.5 optimized_ms=0.5 speedup={sp} reps=9 clean=0 timing={st} "
            "pair_ratios=[0.46, 1.0] contended_pairs=[0] ratio_spread=0.3 backoff_s=37.0 host_load=[1.2, 3.4] "
            'rank_ms={{"baseline": [0.5, 0.5, 0.5, 0.5], "current": [0.5, 0.5, 0.5, 0.5]}}\n')
    TAIL = ('CORRECTNESS: PASS\nGEAK_TIMING_RECEIPT: {"all_primed": true}\n'
            'BASELINE_NOISE: {"max_rel_err": 0.0, "cases": 3}\n')

    def test_smoke_contended(self):
        ok, why = FL.smoke_verdict(self.LINE.format(sp=0.46, st="contended") + self.TAIL, 0.02)
        self.assertFalse(ok)
        self.assertIn("timing contended", why)

    def test_smoke_out_of_band_ok_status(self):
        ok, why = FL.smoke_verdict(self.LINE.format(sp=0.46, st="ok") + self.TAIL, 0.02)
        self.assertFalse(ok)
        self.assertIn("stub speedup 0.46 outside", why)
        self.assertNotIn("contended", why)

    def test_smoke_in_band(self):
        ok, why = FL.smoke_verdict(self.LINE.format(sp=1.01, st="contended") + self.TAIL, 0.02)
        self.assertTrue(ok, why)

    def test_smoke_none_speedup_fails(self):
        # before S1 a "speedup=None" line did not match the parser and was skipped
        ok, why = FL.smoke_verdict(self.LINE.format(sp=None, st="ok") + self.TAIL, 0.02)
        self.assertFalse(ok)
        self.assertIn("stub speedup None", why)

    def test_smoke_exponent_speedup_parsed_whole(self):
        ok, why = FL.smoke_verdict(self.LINE.format(sp="5e-05", st="ok") + self.TAIL, 0.02)
        self.assertFalse(ok)
        self.assertIn("5e-05", why)

    def test_line_parsers_still_match(self):
        line = self.LINE.format(sp=1.0, st="ok")
        m = re.match(r"^case (\S+): .*rank_ms=(\{.*\})\s*$", line)
        self.assertEqual(json.loads(m.group(2))["baseline"], [0.5] * 4)
        m = re.search(r"^case (\S+): baseline_ms=.*?reps=(\d+)", line, re.M)
        self.assertEqual(m.group(2), "9")

    def test_harness_has_timing_mode(self):
        here = (Path(__file__).resolve().parents[1] / "scripts")
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(FL.harness_has_timing_mode(d))
            Path(d, "mp_harness.py").write_text((here / "mp_harness.py").read_text())
            self.assertTrue(FL.harness_has_timing_mode(d))
            import stage_scaffold as SS
            self.assertTrue(SS._has_timing_mode(d))
            Path(d, "mp_harness.py").write_text("ap.add_argument('--seed')\n")
            self.assertFalse(FL.harness_has_timing_mode(d))
            self.assertFalse(SS._has_timing_mode(d))

    def test_unittest_cli_takes_the_mode(self):
        src = ((Path(__file__).resolve().parents[1] / "scripts") / "mp_harness.py").read_text()
        self.assertIn('ap.add_argument("--timing-mode", default="candidate", choices=TIMING_MODES', src)
        self.assertIn("mode=a.timing_mode", src)

    def test_verify_uses_stub_mode_only_when_the_vendored_harness_has_it(self):
        src = ((Path(__file__).resolve().parents[1] / "scripts") / "verify_freeze.py").read_text()
        self.assertIn('kw = {"mode": "stub"} if "stub" in getattr(mp, "TIMING_MODES", ()) else {}', src)

    def test_bands_unchanged(self):
        self.assertEqual(FL.SPEED_BAND, (0.90, 1.10))
        self.assertEqual(VF.SPEEDUP_BAND, (0.90, 1.10))


if __name__ == "__main__":
    unittest.main()
