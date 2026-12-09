"""handback support.json for an MTP target_verify task: token widths survive a decode Contract's widths, and the
``spec_decode`` key is an accepted optional extension (only a verify task has it)."""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

_SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
sys.path.insert(0, _SCRIPTS)

import handback as HB  # noqa: E402


def _support(meta, contract_widths):
    with tempfile.TemporaryDirectory() as tmp:
        c = os.path.join(tmp, "contract")
        os.makedirs(c)
        with open(os.path.join(c, "stages.json"), "w") as fh:
            json.dump({"widths": contract_widths}, fh)
        with mock.patch.object(HB, "_phases", lambda task: ["target_verify"] if meta.get("verify") else ["decode"]), \
                mock.patch.object(HB, "desc_framework", lambda ks: None), \
                mock.patch.object(HB, "freeze_refusals", lambda *a, **k: []), \
                mock.patch.object(HB.UM, "excluded_step_types", lambda task: []), \
                mock.patch.object(HB, "dtypes_of", lambda task, meta: ["bf16"]), \
                mock.patch.object(HB.FG, "framework_stamp", lambda meta: {"name": "vllm"}), \
                mock.patch.object(HB, "kv_layout_of", lambda ks: {}):
            return HB.support_of(tmp, meta, c, [])[0]


class VerifySupportTest(unittest.TestCase):
    BASE = {"tp": 4, "context_buckets": [1024, 131072], "layer_indices": [4, 5]}

    def test_decode_task_widths_still_narrowed_by_the_contract(self):
        s = _support(dict(self.BASE, widths=[1, 2]), [1])
        self.assertEqual(s["widths"], [1])
        self.assertNotIn("spec_decode", s)

    def test_verify_token_widths_are_not_filtered_by_decode_contract_widths(self):
        """eval_d3 (GLM-5.3 k=3): meta.widths [4, 8, 16] (requests x q); the Contract is the decode one ([1]). Before
        the fix pack wrote widths [] and check refused it."""
        meta = dict(self.BASE, widths=[4, 8, 16], verify={"k": 3, "q": 4, "reqs": [1, 2, 4], "decode_widths": []})
        s = _support(meta, [1])
        self.assertEqual(s["widths"], [4, 8, 16])
        self.assertEqual(s["spec_decode"]["num_speculative_tokens"], 3)
        self.assertEqual(s["spec_decode"]["reqs"], [1, 2, 4])

    def test_spec_decode_key_accepted_by_the_schema_check(self):
        meta = dict(self.BASE, widths=[4, 8, 16], verify={"k": 3, "reqs": [1, 2, 4]})
        s = _support(meta, [1])
        probs = HB._schema_problems(s)
        self.assertFalse([p for p in probs if "outside the KF template" in p or "widths" in p], probs)
        s["spec_decode"] = [3]
        self.assertIn("support.json: spec_decode is list", HB._schema_problems(s))
        s.pop("spec_decode")
        s["other_key"] = 1
        self.assertTrue([p for p in HB._schema_problems(s) if "outside the KF template" in p])


if __name__ == "__main__":
    unittest.main()
