#!/usr/bin/env python3
"""Unit tests for parity_bisect pass-through in interface/run_e2e.py."""
from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def _load(name: str = "run_e2e_pb"):
    spec = importlib.util.spec_from_file_location(name, _HERE / "run_e2e.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rx = _load()


def _base_handoff(tmp: str, **extra) -> dict:
    h = {
        "model_path": "/models/Qwen2.5-0.5B-Instruct",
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


class TestParityBisectWiring(unittest.TestCase):
    def test_omitted_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            ps = rx.map_args(_base_handoff(tmp), 3600, dry_run=True)
            self.assertNotIn("parity_bisect", ps)
            self.assertNotIn("parity_bisect_max_probes", ps)

    def test_forwards_handoff_knobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            ps = rx.map_args(
                _base_handoff(tmp, parity_bisect=False, parity_bisect_max_probes=6),
                3600, dry_run=True,
            )
            self.assertEqual(ps["parity_bisect"], "false")
            self.assertEqual(ps["parity_bisect_max_probes"], 6)


if __name__ == "__main__":
    unittest.main()
