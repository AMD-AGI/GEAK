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


class VerifyVariantTest(unittest.TestCase):
    """handback check --gpu on a verify task: the fallback is a request count outside support (a uniform q-token
    verify batch the adapter must leave native), the variant cases are well-formed verify cases."""

    SUPPORT = {"widths": [4, 8, 16], "max_context": 131072,
               "spec_decode": {"num_speculative_tokens": 3, "q": 4, "reqs": [1, 2, 4]}}
    META = {"widths": [4, 8, 16], "context_buckets": [1024, 20480, 131072]}

    def test_gpu_cases_in_requests(self):
        (fw, fc), (bws, bcs) = HB.gpu_cases(self.META, self.SUPPORT)
        self.assertEqual(fw, 12)            # 3 requests x 4 tokens: before the fix 17, not a verify batch
        self.assertEqual(fc, [1024, 131072])
        self.assertEqual(bws, [4, 16])

    def test_decode_gpu_cases_unchanged(self):
        (fw, _), (bws, _) = HB.gpu_cases({"widths": [1], "context_buckets": [1024]},
                                         {"widths": [1], "max_context": 1024})
        self.assertEqual((fw, bws), (2, [1]))

    def test_variant_manifest_verify_cases_are_valid(self):
        import ut_manifest as UM
        tmpl = UM.verify_cases([1024], [1], 3, 7, 0)[0]
        man = {"layer_cases": [tmpl], "sequence": {"from": tmpl["sig"]}}
        new = HB.variant_manifest(man, [12], [1024, 131072])
        cases = new["layer_cases"]
        self.assertEqual([c["sig"] for c in cases], ["w12_ctx1024_q4", "w12_ctx131072_q4"])
        for c in cases:
            self.assertEqual((c["reqs"], c["width"], c["q"]), (3, 12, 4))
            self.assertEqual(len(c["accept"]["schedule"]), 7)
            self.assertTrue(all(len(row) == 3 for row in c["accept"]["schedule"]))
            self.assertEqual(UM.verify_problems(c), [])
        with self.assertRaises(ValueError):
            HB.variant_manifest(man, [6], [1024])

    def test_variant_cases_sets_verify_reqs(self):
        text = ('SPEC = {"target": "m:C", "prefix": "p", "contexts": [1024, 20480], "widths": [], '
                '"verify": {"k": 3, "reqs": [1, 2, 4]}}\n')
        out = HB.variant_cases(text, [12], [1024])
        spec = json.loads(out.split("SPEC = ", 1)[1])
        self.assertEqual(spec["widths"], [])
        self.assertEqual(spec["verify"], {"k": 3, "reqs": [3]})
        self.assertEqual(spec["contexts"], [1024])


if __name__ == "__main__":
    unittest.main()
