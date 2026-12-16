"""CPU test (fc_test_v3, T5 prep): a draft that matches no recipe writes draft_report.json (and
native_sources.json) but no stages.json / draft_stages.json / ref_stages.py, so a resumed Contract does not
take an empty draft for a drafted contract (monokernel_workflow.js skips the draft when stages.json exists)."""

import json
import os
import sys
import tempfile
import unittest
from unittest import mock

_SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
sys.path.insert(0, _SCRIPTS)

import contract_draft as CD  # noqa: E402

_FACTS = {"layer_kind": "k", "target": "m.Layer", "tp": 4, "widths": [1], "gfx": "gfx942", "ar_round": None, "attn_backend": None,
          "moe_backend": None, "hidden": 8, "nh": 1, "nkv": 1, "hd": 8, "vhd": 8, "rotary_dim": 0,
          "sliding_window": None, "has_sinks": False}


class NoRecipeDraftTest(unittest.TestCase):
    def test_no_stage_files_without_a_recipe(self):
        report = {"recipes": [], "problems": ["no recipe matched; author stages.json / ref_stages.py from scratch"]}
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(CD, "collect_facts", return_value=dict(_FACTS)), \
                mock.patch.object(CD, "build_stages", return_value=([], [], report)), \
                mock.patch.object(CD, "refine_numerics", side_effect=lambda st, f: st), \
                mock.patch.object(CD, "build_native_sources", return_value={}), \
                mock.patch.object(CD, "emit_ref_stages", return_value="# gqa skeleton\n"):
            r = CD.draft("/nonexistent_task", d)
            self.assertFalse(r["ok"])
            self.assertEqual(r["n_stages"], 0)
            for name in ("stages.json", "draft_stages.json", "ref_stages.py"):
                self.assertFalse(os.path.exists(os.path.join(d, name)), name)
            rep = json.load(open(os.path.join(d, "draft_report.json")))
            self.assertIn("no recipe matched", " ".join(rep["problems"]))


if __name__ == "__main__":
    unittest.main()
