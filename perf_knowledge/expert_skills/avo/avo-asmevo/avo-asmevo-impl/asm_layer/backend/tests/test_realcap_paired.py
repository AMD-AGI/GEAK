"""Offline tests for fresh paired ABBA realcap statistics."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest.mock import patch

import geak_asm_harness as harness
import gpu_lock


class EnvPatch:
    def __init__(self, **values):
        self.values = values
        self.old = {}

    def __enter__(self):
        for key, value in self.values.items():
            self.old[key] = os.environ.get(key)
            os.environ[key] = str(value)

    def __exit__(self, *_args):
        for key, value in self.old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


class TestRealcapPaired(unittest.TestCase):
    def setUp(self):
        self.old_identity = gpu_lock._device_identity
        gpu_lock._device_identity = lambda _device=None: {
            "ordinal": "0", "uuid": "uuid0", "bdf": "bdf0", "lock_key": "key0"}

    def tearDown(self):
        gpu_lock._device_identity = self.old_identity

    def _artifacts(self, work):
        capture = os.path.join(work, "capture")
        os.mkdir(capture)
        with open(os.path.join(capture, "manifest.json"), "w") as f:
            f.write("{}")
        baseline = os.path.join(work, "ref.co")
        candidate = os.path.join(work, "candidate.co")
        with open(baseline, "wb") as f:
            f.write(b"baseline")
        with open(candidate, "wb") as f:
            f.write(b"candidate")
        return capture, candidate

    def _run(self, baseline_us, candidate_us):
        old_timing = harness._realcap_timing_once

        def fake_timing(_capture, cand, _iters, _timeout, *_args):
            value = candidate_us if cand else baseline_us
            return {"avg": value, "min": value * 0.8, "max": value * 1.1}

        harness._realcap_timing_once = fake_timing
        try:
            with tempfile.TemporaryDirectory() as work:
                capture, candidate = self._artifacts(work)
                # A stale screening cache must be irrelevant to formal mode.
                with open(os.path.join(work, "realcap_baseline.json"), "w") as f:
                    json.dump({"median_us": 9999.0}, f)
                with EnvPatch(
                    GEAK_REALCAP_PAIRED_BLOCKS=5,
                    GEAK_REALCAP_AA_BLOCKS=3,
                    GEAK_REALCAP_PAIRED_WARMUP=0,
                    GEAK_REALCAP_BLOCK_HEALTH=0,
                    GEAK_REALCAP_BOOTSTRAP_SAMPLES=300,
                    GEAK_REALCAP_FORMAL_ESTIMATOR="average",
                    HIP_VISIBLE_DEVICES=0,
                ):
                    result = harness._realcap_paired(
                        capture, work, candidate, 300, 10)
                with open(result["report_path"]) as f:
                    persisted = json.load(f)
                return result, persisted
        finally:
            harness._realcap_timing_once = old_timing

    def test_screening_and_formal_baseline_overrides_are_phase_scoped(self):
        with tempfile.TemporaryDirectory() as work:
            capture = os.path.join(work, "capture")
            os.mkdir(capture)
            original = os.path.join(capture, "kernel.hsaco")
            parent = os.path.join(work, "parent.co")
            with open(original, "wb") as f:
                f.write(b"original")
            with open(parent, "wb") as f:
                f.write(b"parent")
            with patch.dict(
                    os.environ, {"GEAK_SCREENING_BASELINE_HSACO": parent},
                    clear=False):
                self.assertEqual(
                    harness._screening_baseline_hsaco(capture),
                    os.path.realpath(parent))
                self.assertEqual(
                    harness._formal_baseline_hsaco(capture), original)
            with patch.dict(
                    os.environ, {"GEAK_FORMAL_BASELINE_HSACO": parent},
                    clear=False):
                self.assertEqual(
                    harness._formal_baseline_hsaco(capture),
                    os.path.realpath(parent))

    def test_screening_baseline_override_fails_closed_when_missing(self):
        with tempfile.TemporaryDirectory() as work:
            capture = os.path.join(work, "capture")
            os.mkdir(capture)
            with patch.dict(os.environ, {
                    "GEAK_SCREENING_BASELINE_HSACO": os.path.join(work, "missing.co"),
            }, clear=False):
                with self.assertRaisesRegex(
                        RuntimeError, "screening performance baseline does not exist"):
                    harness._screening_baseline_hsaco(capture)

    def test_clear_gain_is_accepted_with_fresh_pairs(self):
        result, persisted = self._run(100.0, 90.0)
        self.assertEqual(result["status"], "accepted")
        self.assertAlmostEqual(
            result["statistics"]["speedup_estimate"], 100.0 / 90.0)
        self.assertEqual(result["statistics"]["positive_block_fraction"], 1.0)
        self.assertEqual(persisted["protocol"], "paired_abba")
        self.assertEqual(len(persisted["blocks"]), 5)

    def test_tie_is_no_significant_gain(self):
        result, _persisted = self._run(100.0, 100.0)
        self.assertEqual(result["status"], "no_significant_gain")
        self.assertEqual(result["statistics"]["speedup_estimate"], 1.0)

    def test_screening_uses_fresh_balanced_pairs_and_average_estimator(self):
        old_timing = harness._realcap_timing_once

        def fake_timing(_capture, cand, _iters, _timeout, *_args):
            value = 90.0 if cand else 100.0
            return {"avg": value, "min": value * 0.5, "max": value * 1.1}

        harness._realcap_timing_once = fake_timing
        try:
            with EnvPatch(
                    GEAK_REALCAP_SCREENING_BLOCKS=2,
                    GEAK_REALCAP_SCREENING_ESTIMATOR="average"):
                result = harness._realcap_screening_paired(
                    "/capture", "/candidate.co", 100, 10)
            self.assertEqual(result["protocol"], "screening_paired")
            self.assertTrue(result["screening_only"])
            self.assertAlmostEqual(result["speedup_estimate"], 100.0 / 90.0)
            self.assertEqual(len(result["blocks"]), 2)
            self.assertFalse(result["contaminated"])
        finally:
            harness._realcap_timing_once = old_timing

    def test_legacy_screening_marks_catastrophic_tails_contaminated(self):
        old_timing = harness._realcap_timing_once
        harness._realcap_timing_once = (
            lambda _capture, cand, _iters, _timeout, *_args: {
                "avg": 500.0 if cand else 600.0,
                "min": 90.0 if cand else 100.0,
                "max": 2000.0,
            })
        try:
            result = harness._realcap_screening_paired(
                "/capture", "/candidate.co", 100, 10)
        finally:
            harness._realcap_timing_once = old_timing
        self.assertTrue(result["contaminated"])
        self.assertGreater(result["contaminated_observations"], 0)

    def test_platform_split_is_reported_unstable(self):
        old_timing = harness._realcap_timing_once
        values = iter([
            # Three clean A/A calibration blocks (the formal floor), then five
            # ABBA/BAAB A/B blocks whose distributions contain two platforms.
            *([100] * 12),
            100, 90, 90, 100,
            90, 100, 100, 90,
            100, 90, 180, 200,
            180, 200, 100, 90,
            100, 90, 90, 100,
        ])

        def fake_timing(_capture, _cand, _iters, _timeout, *_args):
            value = next(values)
            return {"avg": value, "min": value, "max": value}

        harness._realcap_timing_once = fake_timing
        try:
            with tempfile.TemporaryDirectory() as work, EnvPatch(
                    GEAK_REALCAP_PAIRED_BLOCKS=5,
                    GEAK_REALCAP_AA_BLOCKS=3,
                    GEAK_REALCAP_PAIRED_WARMUP=0,
                    GEAK_REALCAP_BLOCK_HEALTH=0,
                    HIP_VISIBLE_DEVICES=0):
                capture, candidate = self._artifacts(work)
                result = harness._realcap_paired(
                    capture, work, candidate, 300, 10)
            self.assertEqual(result["status"], "unstable")
            self.assertTrue(result["statistics"]["bimodal"])
        finally:
            harness._realcap_timing_once = old_timing

    def test_aa_interval_excluding_one_is_unstable_even_for_clear_gain(self):
        old_block = harness._paired_block

        def fake_block(_capture, cand, _iters, _timeout, order, _estimator,
                       *_args):
            if cand:
                speedup = 1.10
            else:
                # A/A: the first execution slot is consistently 1% slower, which
                # reads as 0.99 in ABBA order and as its reciprocal in BAAB.
                speedup = 0.99 if order == "ABBA" else 1.0 / 0.99
            return {
                "order": order,
                "baseline_us": 100.0,
                "candidate_us": 100.0 / speedup,
                "speedup": speedup,
                "observations": [
                    {"label": "A", "point_us": 100.0, "timing": {}},
                    {"label": "B", "point_us": 100.0 / speedup, "timing": {}},
                ],
            }

        harness._paired_block = fake_block
        try:
            with tempfile.TemporaryDirectory() as work, EnvPatch(
                    GEAK_REALCAP_PAIRED_BLOCKS=5,
                    GEAK_REALCAP_AA_BLOCKS=3,
                    GEAK_REALCAP_PAIRED_WARMUP=0,
                    GEAK_REALCAP_BLOCK_HEALTH=0,
                    HIP_VISIBLE_DEVICES=0):
                capture, candidate = self._artifacts(work)
                result = harness._realcap_paired(
                    capture, work, candidate, 300, 10)
            self.assertEqual(result["status"], "unstable")
            self.assertFalse(
                result["statistics"]["aa_calibration_passed"])
        finally:
            harness._paired_block = old_block

    def test_hip_abi_persistent_json_is_normalized(self):
        old_kerncap = harness._kerncap
        calls = []
        payload = {
            "paired": {
                "warmup_iterations_per_module": 3,
                "blocks": [{
                    "order": "ABBA",
                    "baseline_us": 100.0,
                    "candidate_us": 90.0,
                    "speedup": 100.0 / 90.0,
                    "observations": [
                        {"label": "A", "average_us": 100.0,
                         "trimmed_mean_us": 99.5,
                         "median_us": 99.0, "p95_us": 101.0,
                         "max_to_median": 1.02,
                         "p95_to_median": 1.01,
                         "contaminated": True,
                         "raw_ns": [99000, 101000]},
                        {"label": "B", "average_us": 90.0,
                         "raw_ns": [89000, 91000]},
                    ],
                }],
            },
        }
        def fake_kerncap(args, *_rest, **_kwargs):
            calls.append(args)
            return json.dumps(payload) + "\nStage 0: setup chatter"

        harness._kerncap = fake_kerncap
        try:
            result = harness._hip_abi_persistent_run(
                "/capture", "/baseline.co", 20, 1, 10,
                baseline="/candidate.co")
        finally:
            harness._kerncap = old_kerncap

        block = result["blocks"][0]
        self.assertEqual(block["order"], "ABBA")
        self.assertAlmostEqual(block["speedup"], 99.0 / 90.0)
        self.assertEqual(block["observations"][0]["point_us"], 99.0)
        self.assertEqual(block["observations"][0]["estimator"], "median")
        self.assertEqual(result["timing_scope"], "hip_event_launch_to_complete")
        self.assertTrue(block["observations"][0]["contaminated"])
        self.assertTrue(block["contaminated"])
        self.assertTrue(result["contaminated"])
        self.assertEqual(block["observations"][0]["timing"]["min"], 99.0)
        self.assertIn("--hsaco", calls[0])
        self.assertEqual(
            calls[0][calls[0].index("--hsaco") + 1], "/candidate.co")

    def test_hip_abi_formal_role_swap_cancels_stable_slot_bias(self):
        old_run = harness._hip_abi_persistent_run
        old_health = gpu_lock.formal_health_snapshot
        old_versions = harness._runtime_versions

        def blocks(speedup, count, start=0):
            return {"blocks": [{
                "order": "ABBA" if (start + index) % 2 == 0 else "BAAB",
                "baseline_us": 100.0,
                "candidate_us": 100.0 / speedup,
                "speedup": speedup,
                "observations": [
                    {"label": "A", "point_us": 100.0, "timing": {}},
                    {"label": "B", "point_us": 100.0 / speedup, "timing": {}},
                ],
            } for index in range(count)],
                "estimator": "median"}

        def fake_run(_capture, candidate, _iters, count, _timeout,
                     _deadline=None, formal=False, baseline=None, binary=None,
                     start_index=0):
            self.assertTrue(formal)
            if baseline is None and candidate.endswith("kernel.hsaco"):
                return blocks(0.99, count, start_index)
            if baseline is None:
                return blocks(1.02 * 0.99, count, start_index)
            return blocks(0.99 / 1.02, count, start_index)

        harness._hip_abi_persistent_run = fake_run
        gpu_lock.formal_health_snapshot = lambda reference=None, deadline=None: {
            "status": "healthy"}
        harness._runtime_versions = lambda: {}
        try:
            with tempfile.TemporaryDirectory() as work, EnvPatch(
                GEAK_REALCAP_PAIRED_BLOCKS=5,
                GEAK_REALCAP_AA_BLOCKS=3,
                GEAK_REALCAP_MIN_PAIRED_BLOCKS=5,
                GEAK_REALCAP_MIN_AA_BLOCKS=3,
                GEAK_REALCAP_BOOTSTRAP_SAMPLES=100,
                GEAK_REALCAP_ABS_MARGIN_US=0.0,
            ):
                capture, candidate = self._artifacts(work)
                with open(os.path.join(capture, "kernel.hsaco"), "wb") as f:
                    f.write(b"baseline")
                result = harness._hip_abi_formal_paired(
                    capture, work, candidate, 100, 10)
        finally:
            harness._hip_abi_persistent_run = old_run
            gpu_lock.formal_health_snapshot = old_health
            harness._runtime_versions = old_versions

        self.assertEqual(result["status"], "accepted")
        self.assertEqual(result["protocol"], "paired_abba")
        self.assertAlmostEqual(
            result["statistics"]["speedup_estimate"], 1.02)
        self.assertAlmostEqual(result["statistics"]["aa_slot_bias"], 0.99)
        self.assertAlmostEqual(result["statistics"]["ab_slot_bias"], 0.99)
        self.assertTrue(result["statistics"]["aa_calibration_passed"])
        self.assertTrue(
            result["report_path"].endswith("realcap_paired_result.json"))
        self.assertEqual(
            result["measurement_contract"]["health_scope"], "per batch")
        self.assertEqual(
            result["measurement_contract"]["measurement_batch_size"], 2)
        self.assertEqual(len(result["block_health"]), 5)
        json.dumps(result["block_health"])
        self.assertTrue(all(
            len(entry["before"]["stability_samples"]) == 2
            and len(entry["after"]["stability_samples"]) == 2
            for entry in result["block_health"]))

    def test_formal_infrastructure_failure_writes_report(self):
        old_versions = harness._runtime_versions
        harness._runtime_versions = lambda: {}
        try:
            with tempfile.TemporaryDirectory() as work, EnvPatch(
                GEAK_FORMAL_SESSION_ID="formal-infra-test",
                HIP_VISIBLE_DEVICES=0,
            ):
                capture, candidate = self._artifacts(work)
                with open(os.path.join(capture, "kernel.hsaco"), "wb") as f:
                    f.write(b"baseline")
                report_path = harness._write_formal_infrastructure_failure(
                    capture, work, candidate, "GPU not clean",
                    {"status": "infrastructure_unhealthy"}, 10)
                with open(report_path) as f:
                    report = json.load(f)
        finally:
            harness._runtime_versions = old_versions

        self.assertEqual(report["schema_version"], 2)
        self.assertEqual(report["session_id"], "formal-infra-test")
        self.assertEqual(report["protocol"], "paired_abba")
        self.assertEqual(report["status"], "infrastructure_unhealthy")
        self.assertEqual(report["health"]["status"], "infrastructure_unhealthy")
        self.assertEqual(report["artifact"]["candidate_path"], candidate)
        self.assertTrue(report_path.endswith("realcap_paired_result.json"))

    def test_hip_abi_formal_reads_slot_bias_in_one_orientation(self):
        """Blocks alternate ABBA/BAAB, which inverts the measured slot-bias
        ratio. Read raw, an even A/A count collapses the bias to exactly 1.0
        and the CV reports roughly twice the real bias, so a genuinely stable
        GPU with a small fixed slot bias is permanently marked unstable."""
        old_run = harness._hip_abi_persistent_run
        old_health = gpu_lock.formal_health_snapshot
        old_versions = harness._runtime_versions
        slot_bias = 1.03      # first execution slot is 3% slower
        true_speedup = 1.05

        def block(order, speedup):
            return {"blocks": [{
                "order": order,
                "baseline_us": 100.0,
                "candidate_us": 100.0 / speedup,
                "speedup": speedup,
                "observations": [
                    {"label": "A", "point_us": 100.0, "timing": {}},
                    {"label": "B", "point_us": 100.0 / speedup, "timing": {}},
                ],
            }]}

        def fake_run(_capture, candidate, _iters, count, _timeout,
                     _deadline=None, formal=False, baseline=None, binary=None,
                     start_index=0):
            self.assertEqual(count, 1)
            order = "ABBA" if start_index % 2 == 0 else "BAAB"
            # The position factor flips with the block order.
            position = slot_bias if order == "ABBA" else 1.0 / slot_bias
            if baseline is None and candidate.endswith("kernel.hsaco"):
                return block(order, position)          # A/A calibration
            if baseline is None:
                return block(order, true_speedup * position)   # forward A/B
            return block(order, position / true_speedup)       # reverse B/A

        harness._hip_abi_persistent_run = fake_run
        gpu_lock.formal_health_snapshot = lambda reference=None, deadline=None: {
            "status": "healthy"}
        harness._runtime_versions = lambda: {}
        try:
            with tempfile.TemporaryDirectory() as work, EnvPatch(
                GEAK_REALCAP_PAIRED_BLOCKS=6,
                GEAK_REALCAP_AA_BLOCKS=4,
                GEAK_REALCAP_FORMAL_BATCH_BLOCKS=1,
                GEAK_REALCAP_BOOTSTRAP_SAMPLES=100,
                GEAK_REALCAP_ABS_MARGIN_US=0.0,
            ):
                capture, candidate = self._artifacts(work)
                with open(os.path.join(capture, "kernel.hsaco"), "wb") as f:
                    f.write(b"baseline")
                result = harness._hip_abi_formal_paired(
                    capture, work, candidate, 100, 10)
        finally:
            harness._hip_abi_persistent_run = old_run
            gpu_lock.formal_health_snapshot = old_health
            harness._runtime_versions = old_versions

        stats = result["statistics"]
        # The bias is recovered, not cancelled to 1.0 by the alternation.
        self.assertAlmostEqual(stats["aa_slot_bias"], slot_bias)
        self.assertAlmostEqual(stats["ab_slot_bias"], slot_bias)
        self.assertAlmostEqual(stats["slot_bias_drift"], 0.0)
        # A perfectly consistent bias must not read as A/A instability.
        self.assertAlmostEqual(stats["aa_speedup_cv"], 0.0)
        self.assertTrue(stats["aa_calibration_passed"])
        self.assertAlmostEqual(stats["speedup_estimate"], true_speedup)
        self.assertEqual(result["status"], "accepted")

    def _formal_with_drifting_slot_bias(self, true_speedup, aa_bias, ab_bias):
        """Run a formal session whose positional bias differs between the A/A
        calibration phase and the A/B measurement phase."""
        old_run = harness._hip_abi_persistent_run
        old_health = gpu_lock.formal_health_snapshot
        old_versions = harness._runtime_versions

        def block(order, a_us, b_us, bias):
            """The module occupying the first slot of `order` pays the bias, so
            the raw per-label times carry it the way a real rig would."""
            if order[0] == "A":
                a_us *= bias
            else:
                b_us *= bias
            return {"blocks": [{
                "order": order,
                "baseline_us": a_us,
                "candidate_us": b_us,
                "speedup": a_us / b_us,
                "observations": [
                    {"label": "A", "point_us": a_us, "timing": {}},
                    {"label": "B", "point_us": b_us, "timing": {}},
                ],
            }]}

        def fake_run(_capture, candidate, _iters, count, _timeout,
                     _deadline=None, formal=False, baseline=None, binary=None,
                     start_index=0):
            order = "ABBA" if start_index % 2 == 0 else "BAAB"
            if baseline is None and candidate.endswith("kernel.hsaco"):
                return block(order, 100.0, 100.0, aa_bias)     # A/A calibration
            if baseline is None:
                return block(order, 100.0, 100.0 / true_speedup, ab_bias)
            # Roles are swapped, so the candidate answers to label A.
            return block(order, 100.0 / true_speedup, 100.0, ab_bias)

        harness._hip_abi_persistent_run = fake_run
        gpu_lock.formal_health_snapshot = lambda reference=None, deadline=None: {
            "status": "healthy"}
        harness._runtime_versions = lambda: {}
        try:
            with tempfile.TemporaryDirectory() as work, EnvPatch(
                GEAK_REALCAP_PAIRED_BLOCKS=6,
                GEAK_REALCAP_AA_BLOCKS=4,
                GEAK_REALCAP_FORMAL_BATCH_BLOCKS=1,
                GEAK_REALCAP_BOOTSTRAP_SAMPLES=100,
                GEAK_REALCAP_ABS_MARGIN_US=0.0,
            ):
                capture, candidate = self._artifacts(work)
                with open(os.path.join(capture, "kernel.hsaco"), "wb") as f:
                    f.write(b"baseline")
                return harness._hip_abi_formal_paired(
                    capture, work, candidate, 100, 10)
        finally:
            harness._hip_abi_persistent_run = old_run
            gpu_lock.formal_health_snapshot = old_health
            harness._runtime_versions = old_versions

    def test_slot_bias_drift_is_charged_to_the_margin_not_the_verdict(self):
        """Regression: an fmoe candidate worth 1.31x was rejected twice over a
        0.0072 drift and burned two of three evolve steps, then the clean
        re-run landed 0.07% from the rejected number. Drift is a nuisance the
        reciprocal estimator cancels, so it raises the bar the effect has to
        clear rather than voiding the session."""
        result = self._formal_with_drifting_slot_bias(1.3078, 1.0, 1.0072)
        stats = result["statistics"]
        self.assertAlmostEqual(stats["slot_bias_drift"], 0.0072, places=6)
        # The estimate is untouched by the drift it is being charged for.
        self.assertAlmostEqual(stats["speedup_estimate"], 1.3078)
        self.assertAlmostEqual(
            stats["slot_bias_drift_margin"], 0.0072, places=6)
        self.assertAlmostEqual(stats["calibrated_margin"], 0.0072, places=6)
        self.assertTrue(stats["aa_calibration_passed"])
        self.assertEqual(result["status"], "accepted")

    def test_effect_smaller_than_slot_bias_drift_is_not_significant(self):
        """The margin has to bite: an effect the drift alone could have
        manufactured must not be accepted."""
        result = self._formal_with_drifting_slot_bias(1.002, 1.0, 1.05)
        stats = result["statistics"]
        self.assertAlmostEqual(stats["calibrated_margin"], 0.05, places=6)
        self.assertTrue(stats["aa_calibration_passed"])
        self.assertEqual(result["status"], "no_significant_gain")

    def test_slot_bias_drift_below_tolerance_charges_its_half_leak(self):
        """Sub-tolerance drift still leaks ~d/2 into the estimate; it is charged
        to the margin (an A/A session was once accepted at 1.0014x through
        exactly that leak) without rejecting real gains."""
        result = self._formal_with_drifting_slot_bias(1.05, 1.0, 1.0001)
        stats = result["statistics"]
        self.assertAlmostEqual(
            stats["slot_bias_drift_margin"], stats["slot_bias_drift"] / 2.0)
        self.assertAlmostEqual(stats["calibrated_margin"],
                               stats["slot_bias_drift"] / 2.0, places=6)
        self.assertEqual(result["status"], "accepted")

    def test_slot_bias_drift_of_a_broken_rig_is_still_unstable(self):
        """Past the point where the bias model is credible at all, no margin
        can rescue the session."""
        result = self._formal_with_drifting_slot_bias(1.05, 0.9, 1.0)
        stats = result["statistics"]
        self.assertAlmostEqual(stats["slot_bias_drift"], 1.0 / 0.9 - 1.0)
        # Nothing else objects to this session; the drift ceiling is what fails
        # it, so the ceiling is what this asserts.
        self.assertFalse(stats["bimodal"])
        self.assertFalse(stats["aa_calibration_passed"])
        self.assertEqual(result["status"], "unstable")

    def test_formal_sample_floor_cannot_be_lowered_by_environment(self):
        """The floor guards the evidence, so it must not live in the same env
        namespace as the value it guards."""
        with tempfile.TemporaryDirectory() as work, EnvPatch(
            GEAK_REALCAP_PAIRED_BLOCKS=1,
            GEAK_REALCAP_AA_BLOCKS=1,
            GEAK_REALCAP_MIN_PAIRED_BLOCKS=1,
            GEAK_REALCAP_MIN_AA_BLOCKS=1,
        ):
            capture, candidate = self._artifacts(work)
            with self.assertRaisesRegex(RuntimeError, "sample count too small"):
                harness._hip_abi_formal_paired(
                    capture, work, candidate, 100, 10)
            with self.assertRaisesRegex(RuntimeError, "sample count too small"):
                harness._realcap_paired(capture, work, candidate, 100, 10)

    def test_hip_abi_formal_rejects_contaminated_timed_samples(self):
        old_run = harness._hip_abi_persistent_run
        old_health = gpu_lock.formal_health_snapshot
        old_versions = harness._runtime_versions

        def fake_run(_capture, _candidate, _iters, count, _timeout,
                     _deadline=None, formal=False, baseline=None, binary=None,
                     start_index=0):
            return {
                "contaminated": baseline is not None,
                "contaminated_observations": count if baseline is not None else 0,
                "blocks": [{
                    "order": "ABBA",
                    "baseline_us": 100.0,
                    "candidate_us": 90.0,
                    "speedup": 100.0 / 90.0,
                    "observations": [
                        {"label": "A", "point_us": 100.0, "timing": {}},
                        {"label": "B", "point_us": 90.0, "timing": {}},
                    ],
                } for _ in range(count)],
            }

        harness._hip_abi_persistent_run = fake_run
        gpu_lock.formal_health_snapshot = lambda reference=None, deadline=None: {
            "status": "healthy"}
        harness._runtime_versions = lambda: {}
        try:
            with tempfile.TemporaryDirectory() as work, EnvPatch(
                GEAK_REALCAP_PAIRED_BLOCKS=5,
                GEAK_REALCAP_AA_BLOCKS=3,
                GEAK_REALCAP_MIN_PAIRED_BLOCKS=5,
                GEAK_REALCAP_MIN_AA_BLOCKS=3,
                GEAK_REALCAP_BOOTSTRAP_SAMPLES=100,
                GEAK_REALCAP_ABS_MARGIN_US=0.0,
            ):
                capture, candidate = self._artifacts(work)
                with open(os.path.join(capture, "kernel.hsaco"), "wb") as f:
                    f.write(b"baseline")
                result = harness._hip_abi_formal_paired(
                    capture, work, candidate, 100, 10)
        finally:
            harness._hip_abi_persistent_run = old_run
            gpu_lock.formal_health_snapshot = old_health
            harness._runtime_versions = old_versions

        self.assertEqual(result["status"], "unstable")
        self.assertTrue(result["statistics"]["contaminated"])
        self.assertEqual(result["statistics"]["contaminated_observations"], 5)

    def test_hip_abi_screening_uses_reciprocal_role_swap(self):
        old_run = harness._hip_abi_persistent_run
        calls = []

        def fake_run(*args, **kwargs):
            calls.append((args, kwargs))
            speedup = 1.0098 if len(calls) == 1 else (0.99 / 1.02)
            return {"blocks": [
                {"baseline_us": 100.0, "candidate_us": 90.0,
                 "speedup": speedup, "observations": []},
                {"baseline_us": 101.0, "candidate_us": 91.0,
                 "speedup": speedup, "observations": []},
            ]}

        harness._hip_abi_persistent_run = fake_run
        try:
            with tempfile.TemporaryDirectory() as work:
                capture = os.path.join(work, "capture")
                os.mkdir(capture)
                parent = os.path.join(work, "parent.co")
                with open(parent, "wb") as f:
                    f.write(b"parent")
                with EnvPatch(
                    GEAK_REALCAP_SCREENING_BLOCKS=2,
                    GEAK_SCREENING_BASELINE_HSACO=parent,
                ):
                    result = harness._hip_abi_screening_paired(
                        capture, "/candidate.co", 100, 10)
        finally:
            harness._hip_abi_persistent_run = old_run

        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][1]["baseline"], parent)
        self.assertEqual(calls[1][0][1], parent)
        self.assertEqual(calls[1][1]["baseline"], "/candidate.co")
        self.assertEqual(
            result["protocol"], "hip_abi_persistent_reciprocal_role_swap")
        self.assertAlmostEqual(result["speedup_estimate"], 1.02)
        self.assertTrue(result["screening_only"])
        self.assertGreater(result["candidate_latency_cv"], 0.0)

if __name__ == "__main__":
    unittest.main()
