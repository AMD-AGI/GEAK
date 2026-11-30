# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from score import compare


class ScoreTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.started = 0
        self.policy = {"coefficients": {"a": 3, "b": 1}, "required_gates": ["correctness", "timing"]}

    def receipt(self, name, snapshot, a, b, **changes):
        path = self.root / name
        self.started += 1
        data = {
            "ok": True, "exit_code": 0, "verdict": "pass", "target_callable": "example",
            "contract_sha256": "f" * 64, "snapshot_sha256": snapshot * 64, "started": self.started,
            "gates": {"correctness": {"ok": True}, "timing": {"ok": True, "per_case": [
                {"sig": "a", "optimized_ms": a}, {"sig": "b", "optimized_ms": b},
            ]}},
        }
        path.write_text(json.dumps({**data, **changes}))
        return path

    def test_command_aggregates_costs_before_taking_the_ratio(self):
        s1 = self.receipt("s1", "a", 4, 8)
        c1 = self.receipt("c1", "b", 2, 4)
        c2 = self.receipt("c2", "b", 4, 2)
        s2 = self.receipt("s2", "a", 6, 6)
        policy = self.root / "policy.json"
        policy.write_text(json.dumps(self.policy))
        command = [sys.executable, Path(__file__).resolve().parents[1] / "score.py",
                   "--policy", policy, "--original", s1, s2, "--candidate", c1, c2]
        result = json.loads(subprocess.check_output(command, text=True))
        self.assertEqual(result["speedup"], 44 / 24)
        self.assertEqual([r["cost"] for r in result["candidate"]], [10, 14])

    def test_requires_fresh_complete_compatible_native_results(self):
        original = self.receipt("s1", "a", 4, 8)
        for change in (
            {"ok": False}, {"verdict": "partial"}, {"exit_code": 1}, {"reused_gates": ["timing"]},
            {"contract_sha256": "c" * 64}, {"target_callable": "other"},
            {"validation_mode": "correctness"}, {"performance_measured": False},
            {"gates": {"timing": {"ok": True, "per_case": []}}},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare(self.policy, [original], [self.receipt("c1", "b", 2, 4, **change)])

    def test_requires_the_frozen_cases_and_weights(self):
        stock = self.receipt("s1", "a", 4, 8)
        candidate = self.receipt("c1", "b", 2, 4)
        for weights in ({"a": 3}, {"a": 0, "b": 0}, {"a": 1, "b": -1}, {"a": float("nan"), "b": 1}):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                compare({**self.policy, "coefficients": weights}, [stock], [candidate])
        with self.assertRaises(ValueError):
            compare(self.policy, [stock], [self.receipt("slow", "c", 4, float("inf"))])

    def test_repeats_must_have_one_snapshot_per_side_and_distinct_receipts(self):
        stocks = [self.receipt("s1", "a", 4, 8), self.receipt("s2", "a", 4, 8)]
        candidates = [self.receipt("c1", "b", 2, 4), self.receipt("c2", "c", 2, 4)]
        with self.assertRaisesRegex(ValueError, "different native snapshots"):
            compare(self.policy, stocks, candidates)
        candidates[1].write_bytes(candidates[0].read_bytes())
        with self.assertRaisesRegex(ValueError, "duplicate native receipt"):
            compare(self.policy, stocks, candidates)

    def test_returning_the_original_earns_one_and_keeps_the_measured_ratio(self):
        a = self.receipt("first", "a", 4, 8)
        b = self.receipt("second", "a", 2, 4)
        result = compare(self.policy, [a], [b])
        self.assertEqual(result["speedup"], 1)
        self.assertEqual(result["measured_ratio"], 2)


if __name__ == "__main__":
    unittest.main()
