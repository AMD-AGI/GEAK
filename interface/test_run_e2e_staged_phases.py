#!/usr/bin/env python3
"""Unit tests for --phase extract/integrate, extract_manifest.json, and SHARED_KB prior."""
from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def _load(name: str = "run_e2e_staged"):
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


class TestStagedPhaseAndSharedKbPrior(unittest.TestCase):
    def test_cli_parsing_and_default_omission(self):
        pos, flags, _, opts = rx._resolve_cli_options([
            "h.json", "r.json", "--phase", "extract",
            "--shared-kb-prior=/tmp/p.md", "--candidates-json", "/tmp/c.json", "--dry-run",
        ])
        self.assertEqual(pos, ["h.json", "r.json"])
        self.assertIn("--dry-run", flags)
        self.assertEqual(opts["phase"], "extract")
        self.assertEqual(opts["shared_kb_prior_path"], "/tmp/p.md")
        self.assertEqual(opts["candidates_json"], "/tmp/c.json")
        with tempfile.TemporaryDirectory() as tmp:
            ps = rx.map_args(_base_handoff(tmp), 3600, dry_run=True)
            for k in ("phases", "shared_kb_prior", "external_candidates"):
                self.assertNotIn(k, ps)

    def test_seed_shared_kb_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            kb = Path(tmp) / "SHARED_KB.md"
            kb.write_text("## Local\n- tile 64x64\n", encoding="utf-8")
            rx.seed_shared_kb(kb, prior_text="- prior v1")
            rx.seed_shared_kb(kb, prior_text="- prior v2")
            txt = kb.read_text(encoding="utf-8")
            self.assertEqual(txt.count(rx.SHARED_KB_PRIOR_BEGIN), 1)
            self.assertIn("prior v2", txt)
            self.assertIn("tile 64x64", txt)

    def test_manifest_round_trip_and_integrate_autoload(self):
        with tempfile.TemporaryDirectory() as tmp:
            eval_dir = Path(tmp) / "run_staged"
            eval_dir.mkdir(parents=True, exist_ok=True)
            wf = {
                "model_name": "Qwen2.5-0.5B-Instruct",
                "extracted_heads": [{"short_name": "paged_attn", "task_dir": "/tmp/task"}],
                "shared_kb_prior": "/tmp/prior.md",
                "state": {"eval_dir": str(eval_dir), "baseline_throughput_tok_s": 908.28},
            }
            mpath = rx._write_extract_manifest(eval_dir, wf)
            self.assertTrue(Path(mpath).is_file())
            cands = Path(tmp) / "cands.json"
            cands.write_text(json.dumps([{"short_name": "paged_attn", "isolated_speedup": 1.3}]), encoding="utf-8")
            ps = rx.map_args(
                _base_handoff(tmp, eval_dir=str(eval_dir)),
                3600, dry_run=True,
                cli_opts={"phase": "integrate", "candidates_json": str(cands)},
            )
            self.assertEqual(ps["phases"], "integrate")
            self.assertEqual(ps["state"]["baseline_throughput_tok_s"], 908.28)
            self.assertEqual(len(ps["external_candidates"]), 1)


if __name__ == "__main__":
    unittest.main()
