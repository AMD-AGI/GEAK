"""Offline tests: the replay restore mode is part of the measurement contract."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

import geak_asm_harness as harness
import gpu_lock


class EnvPatch:
    def __init__(self, **values):
        self.values = values
        self.old = {}

    def __enter__(self):
        for key, value in self.values.items():
            self.old[key] = os.environ.get(key)
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = str(value)

    def __exit__(self, *_args):
        for key, value in self.old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _payload(execution: dict | None) -> dict:
    payload = {
        "paired": {
            "warmup_iterations_per_module": 0,
            "blocks": [{
                "order": "ABBA",
                "baseline_us": 100.0,
                "candidate_us": 100.0,
                "speedup": 1.0,
                "observations": [
                    {"label": "A", "average_us": 100.0, "median_us": 100.0,
                     "raw_ns": [100000]},
                    {"label": "B", "average_us": 100.0, "median_us": 100.0,
                     "raw_ns": [100000]},
                ],
            }],
        },
    }
    if execution is not None:
        payload["execution"] = execution
    return payload


DEVICE = {
    "launch_backend": "hip-abi-paired",
    "restore_requested_mode": "device",
    "restore_mode": "device",
    "restore_fallback_reason": None,
    "restore_flush_requested_bytes": 0,
    "restore_flush_bytes": 0,
    "restore_flush_fallback_reason": None,
    "restore_idle_us": 2000,
    "restore_idle_ratio": 2.0,
}


class TestRestoreContract(unittest.TestCase):
    def setUp(self):
        self.old_identity = gpu_lock._device_identity
        gpu_lock._device_identity = lambda _device=None: {
            "ordinal": "0", "uuid": "uuid0", "bdf": "bdf0", "lock_key": "key0"}

    def tearDown(self):
        gpu_lock._device_identity = self.old_identity

    def _persistent(self, execution):
        old = harness._kerncap
        harness._kerncap = lambda *_a, **_k: json.dumps(_payload(execution))
        try:
            return harness._hip_abi_persistent_run(
                "/capture", "/candidate.co", 10, 1, 10)
        finally:
            harness._kerncap = old

    def test_device_restore_fields_are_propagated(self):
        result = self._persistent(DEVICE)
        self.assertEqual(result["restore"]["restore_mode"], "device")
        self.assertIsNone(result["restore"]["restore_fallback_reason"])
        self.assertEqual(result["restore"]["restore_flush_bytes"], 0)
        self.assertEqual(result["restore"]["restore_contract_source"], "replay_json")

    def test_fallback_reason_is_preserved(self):
        execution = dict(DEVICE, restore_mode="host",
                         restore_fallback_reason="pristine allocation failed")
        result = self._persistent(execution)
        self.assertEqual(result["restore"]["restore_mode"], "host")
        self.assertEqual(result["restore"]["restore_requested_mode"], "device")
        self.assertEqual(result["restore"]["restore_fallback_reason"],
                         "pristine allocation failed")

    def test_legacy_harness_is_recorded_as_host(self):
        result = self._persistent(None)
        self.assertEqual(result["restore"]["restore_mode"], "host")
        self.assertEqual(result["restore"]["restore_contract_source"],
                         "legacy_harness_without_restore_fields")

    def test_unknown_restore_mode_fails_closed(self):
        with self.assertRaises(RuntimeError):
            self._persistent(dict(DEVICE, restore_mode="magic"))

    def test_merge_flags_mixed_restore_paths(self):
        device = {"restore": dict(DEVICE)}
        host = {"restore": dict(DEVICE, restore_mode="host",
                                restore_fallback_reason="oom")}
        merged = harness._merge_restore_contracts([device, device])
        self.assertTrue(merged["restore_consistent"])
        self.assertEqual(merged["restore_mode"], "device")
        mixed = harness._merge_restore_contracts([device, host])
        self.assertFalse(mixed["restore_consistent"])
        self.assertEqual(mixed["restore_mode"], "mixed")
        self.assertEqual(len(mixed["restore_observed"]), 2)
        partial = harness._merge_restore_contracts([device, {}])
        self.assertFalse(partial["restore_consistent"])

    def test_screening_with_mixed_restore_paths_is_contaminated(self):
        old_run = harness._hip_abi_persistent_run
        calls = []

        def fake_run(*_args, **_kwargs):
            calls.append(1)
            restore = dict(DEVICE) if len(calls) == 1 else dict(
                DEVICE, restore_mode="host", restore_fallback_reason="oom")
            return {"restore": restore, "blocks": [
                {"baseline_us": 100.0, "candidate_us": 100.0,
                 "speedup": 1.0, "observations": []},
                {"baseline_us": 100.0, "candidate_us": 100.0,
                 "speedup": 1.0, "observations": []},
            ]}

        harness._hip_abi_persistent_run = fake_run
        try:
            with tempfile.TemporaryDirectory() as work:
                parent = os.path.join(work, "parent.co")
                with open(parent, "wb") as f:
                    f.write(b"parent")
                with EnvPatch(GEAK_SCREENING_BASELINE_HSACO=parent):
                    result = harness._hip_abi_screening_paired(
                        work, "/candidate.co", 10, 10)
        finally:
            harness._hip_abi_persistent_run = old_run
        self.assertTrue(result["contaminated"])
        self.assertEqual(result["status"], "unstable")
        self.assertEqual(result["restore"]["restore_mode"], "mixed")

    def test_contract_fields_describe_mode_and_flush(self):
        fields = harness._restore_contract_fields(
            dict(DEVICE, restore_flush_bytes=268435456, restore_consistent=True))
        self.assertEqual(fields["restore_mode"], "device")
        self.assertEqual(fields["restore_flush_bytes"], 268435456)
        self.assertIn("device-to-device", fields["memory_restore"])
        self.assertIn("268435456-byte", fields["memory_restore"])
        self.assertIn("max(2000 us, 2 x", fields["memory_restore"])
        self.assertEqual(fields["restore_idle_us"], 2000)
        with EnvPatch(KERNCAP_RESTORE_MODE="host", KERNCAP_RESTORE_FLUSH_BYTES="256M",
                      KERNCAP_RESTORE_IDLE_US="0"):
            self.assertEqual(harness._requested_restore_env(), {
                "restore_mode": "host", "restore_flush_bytes": "256M",
                "restore_idle_us": "0", "restore_idle_ratio": "default",
                "restore_read_flush_bytes": "default"})
        with EnvPatch(KERNCAP_RESTORE_MODE=None, KERNCAP_RESTORE_FLUSH_BYTES=None,
                      KERNCAP_RESTORE_IDLE_US=None, KERNCAP_RESTORE_IDLE_RATIO=None,
                      KERNCAP_RESTORE_READ_FLUSH_BYTES=None):
            self.assertEqual(harness._requested_restore_env(), {
                "restore_mode": "device", "restore_flush_bytes": "default",
                "restore_idle_us": "default", "restore_idle_ratio": "default",
                "restore_read_flush_bytes": "default"})

    def test_read_flush_is_part_of_the_contract(self):
        clean = dict(DEVICE, restore_flush_bytes=536870912,
                     restore_read_flush_requested_bytes=1 << 30,
                     restore_read_flush_bytes=1 << 30)
        result = self._persistent(clean)
        self.assertEqual(result["restore"]["restore_read_flush_bytes"], 1 << 30)
        legacy = self._persistent(DEVICE)
        self.assertEqual(legacy["restore"]["restore_read_flush_bytes"], 0)
        self.assertEqual(legacy["restore"]["restore_read_flush_source"],
                         "not_reported_pre_read_flush_harness")
        mixed = harness._merge_restore_contracts(
            [{"restore": result["restore"]}, {"restore": legacy["restore"]}])
        self.assertFalse(mixed["restore_consistent"])
        self.assertEqual(mixed["restore_mode"], "mixed")
        clean_text = harness._restore_contract_fields(
            dict(result["restore"], restore_consistent=True))["memory_restore"]
        self.assertIn("clean-cold read flush", clean_text)
        dirty_text = harness._restore_contract_fields(dict(
            legacy["restore"], restore_flush_bytes=536870912,
            restore_consistent=True))["memory_restore"]
        self.assertIn("write-only flush: dirty cache", dirty_text)

    def test_baseline_cache_is_keyed_by_restore_settings(self):
        with tempfile.TemporaryDirectory() as work:
            capture = os.path.join(work, "capture")
            os.mkdir(capture)
            import time
            with EnvPatch(KERNCAP_RESTORE_MODE="device",
                          KERNCAP_RESTORE_FLUSH_BYTES=None):
                cached = {
                    "protocol_version": 2, "screening_only": True,
                    "samples": [1.0] * 9, "iters": 300, "repeats": 9,
                    "point_estimator": "min", "capture": capture,
                    "created_at": time.time(), "cov": 0.0, "median_us": 1.0,
                    "restore_env": harness._requested_restore_env(),
                }
                self.assertEqual(harness._realcap_cache_valid(
                    cached, capture, 300, 9), (True, "ok"))
            with EnvPatch(KERNCAP_RESTORE_MODE="host"):
                valid, reason = harness._realcap_cache_valid(
                    cached, capture, 300, 9)
            self.assertFalse(valid)
            self.assertIn("restore", reason)
            with EnvPatch(KERNCAP_RESTORE_MODE="device",
                          KERNCAP_RESTORE_FLUSH_BYTES=None,
                          KERNCAP_RESTORE_READ_FLUSH_BYTES="0"):
                valid, reason = harness._realcap_cache_valid(
                    cached, capture, 300, 9)
            self.assertFalse(valid)
            self.assertIn("restore", reason)


if __name__ == "__main__":
    unittest.main()
