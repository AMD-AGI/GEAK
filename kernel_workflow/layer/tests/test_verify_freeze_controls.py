"""CPU tests of verify_freeze.check_meta's agent negative controls (meta.numerics.negative_controls).

A control the unittest catches only through cases without a finite error (the exact KV-write comparison of the
fresh sequence, NaN / inf outputs; ``nonfinite_cases``) has no finite ``min_failing_err``: contract_stage's calibrate
records it as caught (``control_at`` counts such cases as failing at every tol) and verify_freeze's own recorder
leaves the error None. check_meta refused every such record ("min_failing_err=None does not clear tol"), so a task
whose Contract re-recorded one (DeepSeek-V4 swa_hashmoe ``scale_attn_norm`` at layer_tol 0.339, caught by the
swa_cache kv_write cases only) could not be resumed with start_from=stageauthor (``verify_freeze
--static-only`` on load). Runs from ``scripts/``: ``python3 -m unittest tests.test_verify_freeze_controls``.
"""

import os
import shutil
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

import verify_freeze as VF  # noqa: E402


def _ctl(e, checks, nonfinite=None):
    return {"min_failing_err": e, "checks": checks, "bug": "x", "case_errors": {}, "nonfinite_cases": nonfinite or {}}


class NegativeControlRecordTest(unittest.TestCase):
    def setUp(self):
        self.task = tempfile.mkdtemp(prefix="vf_ctl_")

    def tearDown(self):
        shutil.rmtree(self.task, ignore_errors=True)

    def errors(self, controls, tol=0.339):
        meta = {"tol": tol, "numerics": {"layer_tol": tol, "negative_controls": controls}}
        rep = VF.Report()
        VF.check_meta(self.task, meta, rep)
        return [e for e in rep.errors if e.startswith("agent negative control")]

    def test_a_finite_error_must_clear_the_tol(self):
        self.assertEqual(self.errors({"a": _ctl(0.5, ["eager"])}), [])
        self.assertEqual(len(self.errors({"a": _ctl(0.2, ["eager"])})), 1)
        self.assertEqual(len(self.errors({"a": _ctl(float("nan"), ["eager"])})), 1)

    def test_a_control_caught_only_by_nonfinite_cases_of_a_failing_check(self):
        kvw = {"sequence": ["kv_write:model.layers.1.attn.swa_cache[0]:fresh1"]}
        self.assertEqual(self.errors({"scale_attn_norm": _ctl(None, ["sequence"], kvw)}), [])

    def test_no_finite_error_and_no_nonfinite_case_in_its_checks_is_refused(self):
        self.assertEqual(len(self.errors({"a": _ctl(None, ["sequence"])})), 1)
        self.assertEqual(len(self.errors({"a": _ctl(None, [], {"sequence": ["c"]})})), 1)
        self.assertEqual(len(self.errors({"a": _ctl(None, ["eager"], {"sequence": ["c"]})})), 1)
        self.assertEqual(len(self.errors({"a": None})), 1)


if __name__ == "__main__":
    unittest.main()
