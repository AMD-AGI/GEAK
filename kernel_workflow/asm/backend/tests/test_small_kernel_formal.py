"""Small-kernel formal measurement: calibrated batch spread, clock gates, warm-up.

Numbers mirror the MI300X measurements in docs/small_kernel_formal_dev_log.md:
a ~14 us kernel has median/min 1.3-1.8 on a quiet GPU (sparse fast tail) but
median/p5 ~1.07; a co-tenant matmul gives median/p5 >= 1.10 (30 % duty) or
~1.35 with a doubled median (100 %). Long kernels: median/min ~1.03.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest

import geak_asm_harness as harness
import gpu_lock
from realcap import telemetry

from test_realcap_paired import EnvPatch


def _obs(label, median, *, mm, p5r, point=None):
    """Observation with median/min = mm and median/p5 = p5r."""
    return {"label": label, "point_us": point if point is not None else median,
            "timing": {"median": median, "min": median / mm,
                       "p5": median / p5r if p5r else None}}


def _block(order, a_us, b_us, *, mm, p5r):
    labels = "ABBA" if order == "ABBA" else "BAAB"
    obs = [_obs(label, a_us if label == "A" else b_us, mm=mm, p5r=p5r)
           for label in labels]
    return {"order": order, "baseline_us": a_us, "candidate_us": b_us,
            "speedup": a_us / b_us, "observations": obs}


SHORT_QUIET = dict(mm=1.65, p5r=1.07)
LONG_QUIET = dict(mm=1.03, p5r=1.01)


class TestSpreadPolicy(unittest.TestCase):
    def test_long_kernel_keeps_legacy_median_to_min_rule(self):
        aa = [_block("ABBA", 390.0, 390.0, **LONG_QUIET)]
        policy = harness._batch_spread_policy(aa, 1.15, 1.12, 0.03)
        self.assertEqual(policy["statistic"], "median_to_min")
        self.assertEqual(policy["ceiling"], 1.15)
        reference = harness._aa_baseline_reference_us(aa)
        # A long-kernel batch with median/min 1.2 is still a shift, exactly
        # as before the change; with or without the policy argument.
        batch = [_block("ABBA", 390.0, 390.0, mm=1.2, p5r=1.01)]
        for kwargs in ({}, {"spread_policy": policy}):
            shift = harness._batch_environment_shift(
                batch, batch, reference, 0.1, 1.15, **kwargs)
            self.assertEqual(shift["reasons"], ["median_to_min"])

    def test_short_kernel_uses_calibrated_median_to_p5(self):
        aa = [_block("ABBA", 14.0, 14.0, mm=1.6, p5r=1.06),
              _block("BAAB", 14.0, 14.0, mm=1.4, p5r=1.08)]
        policy = harness._batch_spread_policy(aa, 1.15, 1.12, 0.03)
        self.assertEqual(policy["statistic"], "median_to_p5")
        self.assertAlmostEqual(policy["ceiling"], 1.11)
        self.assertFalse(policy["aa_violation"])
        reference = harness._aa_baseline_reference_us(aa)
        quiet = [_block("ABBA", 14.0, 14.0, mm=1.8, p5r=1.09)]
        self.assertIsNone(harness._batch_environment_shift(
            quiet, quiet, reference, 0.1, 1.15, spread_policy=policy))
        # Without the policy (legacy call) the same quiet batch is rejected:
        # that was the bug.
        self.assertEqual(harness._batch_environment_shift(
            quiet, quiet, reference, 0.1, 1.15)["reasons"], ["median_to_min"])
        # 30 % duty co-tenant: median unchanged, median/p5 1.12 -> shift.
        loaded = [_block("ABBA", 14.0, 14.0, mm=1.6, p5r=1.12)]
        shift = harness._batch_environment_shift(
            loaded, loaded, reference, 0.1, 1.15, spread_policy=policy)
        self.assertEqual(shift["reasons"], ["median_to_p5"])
        self.assertAlmostEqual(shift["median_to_p5_ceiling"], 1.11)
        # Full co-tenant: doubled median and median/p5 1.35.
        full = [_block("ABBA", 27.6, 27.6, mm=1.7, p5r=1.35)]
        shift = harness._batch_environment_shift(
            full, full, reference, 0.1, 1.15, spread_policy=policy)
        self.assertEqual(shift["reasons"], ["baseline_drift", "median_to_p5"])

    def test_calibrated_ceiling_never_exceeds_absolute(self):
        aa = [_block("ABBA", 14.0, 14.0, mm=1.6, p5r=1.115)]
        policy = harness._batch_spread_policy(aa, 1.15, 1.12, 0.03)
        self.assertEqual(policy["ceiling"], 1.12)
        self.assertFalse(policy["aa_violation"])

    def test_disturbed_calibration_is_flagged(self):
        aa = [_block("ABBA", 27.6, 27.6, mm=1.7, p5r=1.35)]
        policy = harness._batch_spread_policy(aa, 1.15, 1.12, 0.03)
        self.assertTrue(policy["aa_violation"])

    def test_missing_samples_fall_back_to_legacy_rule(self):
        aa = [_block("ABBA", 14.0, 14.0, mm=1.6, p5r=None)]
        policy = harness._batch_spread_policy(aa, 1.15, 1.12, 0.03)
        self.assertEqual(policy["statistic"], "median_to_min")
        # p5 mode, but one batch observation has no per-launch samples:
        # judged by its median/min (fail closed).
        aa = [_block("ABBA", 14.0, 14.0, mm=1.6, p5r=1.07)]
        policy = harness._batch_spread_policy(aa, 1.15, 1.12, 0.03)
        batch = [_block("ABBA", 14.0, 14.0, mm=1.6, p5r=None)]
        shift = harness._batch_environment_shift(
            batch, batch, harness._aa_baseline_reference_us(aa), 0.1, 1.15,
            spread_policy=policy)
        self.assertEqual(shift["reasons"], ["median_to_p5"])

    def test_clock_under_load_must_match_calibration(self):
        aa = [_block("ABBA", 14.0, 14.0, **SHORT_QUIET)]
        reference = harness._aa_baseline_reference_us(aa)
        policy = harness._batch_spread_policy(aa, 1.15, 1.12, 0.03)
        ref = {"fclk": 1800.0, "mclk": 1300.0}
        for clocks, flagged in (({"fclk": 1800.0, "mclk": 1300.0}, False),
                                ({"fclk": 1550.0, "mclk": 1300.0}, True),
                                ({}, True)):
            shift = harness._batch_environment_shift(
                aa, aa, reference, 0.1, 1.15, spread_policy=policy,
                clock_reference=ref, batch_clocks=clocks)
            self.assertEqual(shift is not None, flagged, clocks)
            if flagged:
                self.assertEqual(shift["reasons"], ["clock_under_load"])
        self.assertEqual(harness._telemetry_clocks(
            {"fclk_mhz": {"median": 1800.0}, "mclk_mhz": {"median": 1300.0}}),
            ref)
        self.assertEqual(harness._telemetry_clocks(None), {})


class TestFormalSessionShortKernel(unittest.TestCase):
    """End-to-end _hip_abi_formal_paired with synthetic short-kernel blocks."""

    def setUp(self):
        self.saved = (harness._hip_abi_persistent_run,
                      gpu_lock.formal_health_snapshot,
                      harness._runtime_versions, gpu_lock._device_identity)
        gpu_lock._device_identity = lambda _device=None: {
            "ordinal": "0", "uuid": "uuid0", "bdf": "bdf0", "lock_key": "k"}
        gpu_lock.formal_health_snapshot = (
            lambda reference=None, deadline=None: {"status": "healthy"})
        harness._runtime_versions = lambda: {}

    def tearDown(self):
        (harness._hip_abi_persistent_run, gpu_lock.formal_health_snapshot,
         harness._runtime_versions, gpu_lock._device_identity) = self.saved

    def _session(self, effect=1.0, ab_spread=None, aa_spread=None, us=14.0,
                 loaded_batches=None):
        """effect = candidate speedup (<1: regression)."""
        aa_spread = aa_spread or SHORT_QUIET
        ab_spread = ab_spread or SHORT_QUIET
        loaded_batches = set(loaded_batches or ())
        calls = {"ab": 0}

        def fake_run(_capture, candidate, _iters, count, _timeout,
                     _deadline=None, formal=False, baseline=None, binary=None,
                     start_index=0):
            if baseline is None and candidate.endswith("kernel.hsaco"):
                spread = aa_spread
                a_us = b_us = us
                jitter = [1.0005, 0.9995, 1.0, 1.0003]
            else:
                batch = calls["ab"] // 2
                calls["ab"] += 1
                spread = ab_spread if batch in loaded_batches or (
                    not loaded_batches and ab_spread is not SHORT_QUIET) \
                    else SHORT_QUIET
                if baseline is None:   # forward: A = baseline, B = candidate
                    a_us, b_us = us, us / effect
                else:                  # reverse: A = candidate, B = baseline
                    a_us, b_us = us / effect, us
                jitter = [1.0004, 0.9996, 1.0002, 0.9998]
            return {"estimator": "median", "blocks": [
                _block("ABBA" if (start_index + i) % 2 == 0 else "BAAB",
                       a_us * jitter[(start_index + i) % 4], b_us, **spread)
                for i in range(count)]}

        harness._hip_abi_persistent_run = fake_run
        with tempfile.TemporaryDirectory() as work, EnvPatch(
            GEAK_REALCAP_PAIRED_BLOCKS=5, GEAK_REALCAP_AA_BLOCKS=3,
            GEAK_REALCAP_BOOTSTRAP_SAMPLES=200,
            GEAK_REALCAP_REMEASURE_COOLDOWN_S=0,
            GEAK_REALCAP_BATCH_TELEMETRY=0,
        ):
            capture = os.path.join(work, "capture")
            os.mkdir(capture)
            with open(os.path.join(capture, "kernel.hsaco"), "wb") as f:
                f.write(b"baseline")
            candidate = os.path.join(work, "candidate.co")
            with open(candidate, "wb") as f:
                f.write(b"candidate")
            return harness._hip_abi_formal_paired(
                capture, work, candidate, 300, 10)

    def test_identity_is_not_significant(self):
        result = self._session(effect=1.0)
        self.assertEqual(result["status"], "no_significant_gain")
        policy = result["measurement_contract"]["batch_environment_policy"]
        self.assertEqual(policy["spread_policy"]["statistic"], "median_to_p5")
        self.assertEqual(result["statistics"]["remeasured_blocks"], 0)

    def test_real_gain_is_accepted(self):
        result = self._session(effect=1.10)
        self.assertEqual(result["status"], "accepted")

    def test_regression_is_never_accepted(self):
        result = self._session(effect=0.95)
        self.assertEqual(result["status"], "no_significant_gain")
        self.assertLess(result["statistics"]["speedup_estimate"], 1.0)

    def test_persistent_disturbance_fails_closed(self):
        loaded = dict(mm=1.7, p5r=1.35)
        result = self._session(effect=1.10, ab_spread=loaded)
        self.assertEqual(result["status"], "unstable")
        self.assertEqual(result["statistics"]["unstable_cause"], "environment")
        self.assertTrue(result["discarded_batches"])
        self.assertIn("median_to_p5", result["discarded_batches"][0]["reasons"])

    def test_one_disturbed_batch_is_remeasured(self):
        loaded = dict(mm=1.7, p5r=1.35)
        result = self._session(effect=1.0, ab_spread=loaded,
                               loaded_batches={0})
        self.assertEqual(result["status"], "no_significant_gain")
        self.assertEqual(result["statistics"]["remeasured_blocks"], 2)

    def test_disturbed_calibration_fails_closed(self):
        result = self._session(effect=1.10, aa_spread=dict(mm=1.7, p5r=1.35))
        self.assertEqual(result["status"], "unstable")
        self.assertEqual(result["statistics"]["unstable_cause"], "environment")


class TestPersistentRunWarmupAndQuantile(unittest.TestCase):
    def _run(self, formal, env):
        calls = []
        raw = [14000 + 10 * i for i in range(100)]
        raw[0] = 8600                  # fast-tail outlier
        payload = {"paired": {"blocks": [{
            "order": "ABBA", "baseline_us": 14.0, "candidate_us": 14.0,
            "speedup": 1.0, "observations": [
                {"label": "A", "average_us": 14.5, "raw_ns": raw},
                {"label": "B", "average_us": 14.5, "raw_ns": raw}]}]}}

        def fake_kerncap(args, *_rest, **_kwargs):
            calls.append(args)
            return json.dumps(payload)

        old = harness._kerncap
        harness._kerncap = fake_kerncap
        try:
            with EnvPatch(**env):
                result = harness._hip_abi_persistent_run(
                    "/capture", "/c.co", 100, 1, 10, formal=formal)
        finally:
            harness._kerncap = old
        warmup = int(calls[0][calls[0].index("--paired-warmup") + 1])
        return result, warmup

    def test_formal_warmup_floor_covers_startup_artifact(self):
        os.environ.pop("GEAK_HIP_ABI_WARMUP", None)
        os.environ.pop("GEAK_HIP_ABI_FORMAL_MIN_WARMUP", None)
        _, screening = self._run(False, {})
        _, formal = self._run(True, {})
        self.assertEqual(screening, 20)
        self.assertEqual(formal, 200)
        _, larger = self._run(True, {"GEAK_HIP_ABI_WARMUP": 300})
        self.assertEqual(larger, 300)

    def test_p5_is_robust_to_the_fast_tail(self):
        result, _ = self._run(True, {})
        timing = result["blocks"][0]["observations"][0]["timing"]
        self.assertAlmostEqual(timing["min"], 8.6)
        self.assertAlmostEqual(timing["p5"], 14.04)   # sorted[ceil(0.05*100)-1]
        self.assertEqual(harness._lower_quantile([3.0, 1.0, 2.0], 0.05), 1.0)


class TestFormalHealthClockGate(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.TemporaryDirectory()
        self.saved = (gpu_lock.gpu_snapshot, gpu_lock._SYSFS_PCI)
        gpu_lock._SYSFS_PCI = self.root.name
        self.device = os.path.join(self.root.name, "0000:48:00.0")
        os.mkdir(self.device)
        self._policy("auto")
        self.fclk = 1300

        def snapshot(_device=None):
            return {"device": "2", "gpu_use_pct": 0.0, "processes": [],
                    "identity": {"bdf": "0000:48:00.0"},
                    "telemetry": {
                        "Temperature (Sensor junction) (C)": "40.0",
                        "fclk clock speed:": f"({self.fclk}Mhz)",
                        "mclk clock speed:": "(900Mhz)",
                        "sclk clock speed:": "(132Mhz)",
                        "socclk clock speed:": "(33Mhz)"}}
        gpu_lock.gpu_snapshot = snapshot

    def tearDown(self):
        gpu_lock.gpu_snapshot, gpu_lock._SYSFS_PCI = self.saved
        self.root.cleanup()

    def _policy(self, level, fclk_levels=("1300", "1550", "1800")):
        with open(os.path.join(self.device,
                               "power_dpm_force_performance_level"), "w") as f:
            f.write(level + "\n")
        with open(os.path.join(self.device, "pp_dpm_fclk"), "w") as f:
            f.write("".join(f"{i}: {v}Mhz {'*' if i == 0 else ''}\n"
                            for i, v in enumerate(fclk_levels)))
        with open(os.path.join(self.device, "pp_dpm_mclk"), "w") as f:
            f.write("0: 900Mhz *\n1: 1100Mhz\n2: 1300Mhz\n")

    def test_idle_dpm_level_under_auto_is_not_a_failure(self):
        reference = gpu_lock.formal_health_snapshot()
        self.assertEqual(
            reference["formal_checks"]["clock_policy"]["performance_level"],
            "auto")
        self.fclk = 1550       # transient DPM excursion at the idle sample
        snap = gpu_lock.formal_health_snapshot(reference=reference)
        self.assertEqual(snap["formal_checks"]["clocks_mhz"]["fclk"], 1550)

    def test_policy_change_fails(self):
        reference = gpu_lock.formal_health_snapshot()
        self._policy("auto", fclk_levels=("1800",))
        with self.assertRaisesRegex(gpu_lock.GpuPreflightError,
                                    "clock policy changed"):
            gpu_lock.formal_health_snapshot(reference=reference)
        self._policy("manual")
        with self.assertRaisesRegex(gpu_lock.GpuPreflightError,
                                    "clock policy changed"):
            gpu_lock.formal_health_snapshot(reference=reference)

    def test_fixed_clock_level_keeps_exact_equality(self):
        self._policy("manual")
        reference = gpu_lock.formal_health_snapshot()
        self.fclk = 1550
        with self.assertRaisesRegex(gpu_lock.GpuPreflightError, "fclk drift"):
            gpu_lock.formal_health_snapshot(reference=reference)

    def test_unreadable_policy_and_legacy_mode_keep_exact_equality(self):
        reference = gpu_lock.formal_health_snapshot()
        self.fclk = 1550
        with EnvPatch(GEAK_GPU_FORMAL_CLOCK_GATE="idle_level"):
            with self.assertRaisesRegex(gpu_lock.GpuPreflightError,
                                        "fclk drift"):
                gpu_lock.formal_health_snapshot(reference=reference)
        os.remove(os.path.join(self.device, "pp_dpm_fclk"))
        with self.assertRaisesRegex(gpu_lock.GpuPreflightError, "fclk drift"):
            gpu_lock.formal_health_snapshot(reference=reference)

    def test_invalid_gate_is_rejected(self):
        with EnvPatch(GEAK_GPU_FORMAL_CLOCK_GATE="off"):
            with self.assertRaisesRegex(gpu_lock.GpuPreflightError,
                                        "invalid formal health"):
                gpu_lock.formal_health_snapshot()


class TestTelemetryClocks(unittest.TestCase):
    def test_sysfs_sample_reads_fclk_and_mclk(self):
        with tempfile.TemporaryDirectory() as root:
            device = os.path.join(root, "pci", "0000:48:00.0")
            os.makedirs(device)
            for name, text in (("pp_dpm_sclk", "0: 132Mhz *\n1: 2100Mhz\n"),
                               ("pp_dpm_fclk", "0: 1300Mhz\n2: 1800Mhz *\n"),
                               ("pp_dpm_mclk", "0: 900Mhz\n2: 1300Mhz *\n"),
                               ("gpu_busy_percent", "12\n")):
                with open(os.path.join(device, name), "w") as f:
                    f.write(text)
            sample = telemetry.read_sysfs_sample(
                "0000:48:00.0", pci_root=os.path.join(root, "pci"),
                drm_root=os.path.join(root, "drm"))
        self.assertEqual(sample["fclk_mhz"], 1800.0)
        self.assertEqual(sample["mclk_mhz"], 1300.0)
        summary = telemetry.summarize([sample, dict(sample, fclk_mhz=1300.0),
                                       sample], 1.0)
        self.assertEqual(summary["fclk_mhz"]["median"], 1800.0)


if __name__ == "__main__":
    unittest.main()
