#!/usr/bin/env python3
"""Unit tests for --max-heads, --head-budget-s, and roofline de-weighting CLI controls."""
from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def _load(name: str = "run_e2e_rf"):
    spec = importlib.util.spec_from_file_location(name, _HERE / "run_e2e.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rx = _load()


def _base_handoff(tmp: str, **extra) -> dict:
    h = {
        "model_path": "/models/Qwen2.5-7B-Instruct",
        "exp_root": tmp,
        "framework": "vllm",
        "tp": 1,
        "gpu_ids": "0",
        "workload": {"isl": 1024, "osl": 128, "conc": 4},
        "expected_gfx": "gfx1201",
        "expected_target": "r9700",
        "expected_cu_count": 64,
    }
    h.update(extra)
    return h


class TestRooflineAndHeadControls(unittest.TestCase):
    def test_cli_parsing(self):
        pos, flags, timeout_s, opts = rx._resolve_cli_options([
            "h.json", "r.json", "--timeout-s", "7200",
            "--max-heads", "4", "--head-budget-s=1800",
            "--no-roofline-deweight", "--roofline-sat-threshold", "90", "--dry-run",
        ])
        self.assertEqual(pos, ["h.json", "r.json"])
        self.assertIn("--dry-run", flags)
        self.assertEqual(timeout_s, 7200)
        self.assertEqual(opts["max_heads"], 4)
        self.assertEqual(opts["head_budget_s"], 1800)
        self.assertIs(opts["roofline_deweight"], False)
        self.assertEqual(opts["roofline_sat_threshold_pct"], 90.0)

    def test_map_args_omits_by_default_and_forwards_when_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            ps_default = rx.map_args(_base_handoff(tmp), 3600, dry_run=True)
            for k in ("head_budget", "head_budget_s", "roofline_deweight", "roofline_sat_threshold_pct"):
                self.assertNotIn(k, ps_default)
            ps = rx.map_args(
                _base_handoff(tmp), 14400, dry_run=True,
                cli_opts={"max_heads": 5, "head_budget_s": 2400, "roofline_deweight": True, "roofline_sat_threshold_pct": 88.0},
            )
            self.assertEqual(ps["head_budget"], 5)
            self.assertEqual(ps["head_budget_s"], 2400)
            self.assertEqual(ps["roofline_deweight"], "true")
            self.assertEqual(ps["roofline_sat_threshold_pct"], 88.0)


if __name__ == "__main__":
    unittest.main()
