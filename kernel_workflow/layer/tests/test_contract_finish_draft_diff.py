"""CPU tests of the O2 draft record: ``contract_draft.draft`` keeps the untouched ref draft
(``draft_ref_stages.py``), and ``contract_stage.py finish`` records in finish.json ``draft_diff`` -- per stage the
lines added / removed in its ``def <stage id>`` against the draft, whether the draft's was a stub, whether its
stages.json numerics changed -- without changing the verdict (same ``ok`` / ``problems`` with or without the
draft files, and when the record itself fails)."""

import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

import contract_draft as CD  # noqa: E402
import contract_stage as CS  # noqa: E402

DRAFT = '''"""draft"""
import ref_stage_lib as L


def a(x, W):
    """stage a"""
    raise NotImplementedError("a: write it")


def b(x, W):
    return L.f64(x) * 2


def _helper():
    return 1


CHECKS = {}
'''

FINAL = '''"""final"""
import ref_stage_lib as L


def a(x, W):
    """stage a"""
    y = L.f64(x)
    y = y + 1
    return y


def b(x, W):
    return L.f64(x) * 2


def c(x, W):
    return x


CHECKS = {}
'''


def _stages(num_b=0.1, extra=False):
    st = [{"id": "a", "numerics": {"tol": 0.5}}, {"id": "b", "numerics": {"tol": num_b}}]
    if extra:
        st.append({"id": "c", "numerics": {"tol": 0.2}})
    return {"stages": st, "numerics": {"layer_derived": 1.0}}


class DraftDiffTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="draft_diff_")
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)

    def _write(self, name, text):
        with open(os.path.join(self.d, name), "w") as fh:
            fh.write(text if isinstance(text, str) else json.dumps(text))

    def test_per_stage_lines_stub_and_numerics(self):
        self._write(CS.DRAFT_REF, DRAFT)
        self._write("ref_stages.py", FINAL)
        self._write(CS.DRAFT_STAGES, _stages())
        self._write("stages.json", _stages(num_b=0.05, extra=True))
        r = CS.draft_diff(self.d)
        self.assertTrue(r["available"])
        a, b, c = (r["stages"][k] for k in "abc")
        self.assertEqual((a["ref"], a["added"], a["removed"], a["draft_stub"]), ("changed", 3, 1, True))
        self.assertFalse(a["numerics_changed"])
        self.assertEqual((b["ref"], b["added"], b["removed"], b["draft_stub"]), ("unchanged", 0, 0, False))
        self.assertTrue(b["numerics_changed"])
        self.assertEqual((c["ref"], c["added"], c["removed"]), ("new", 2, 0))
        self.assertIsNone(c["numerics_changed"])
        self.assertEqual(r["changed_stages"], ["a", "c"])
        self.assertFalse(r["numerics_changed"])
        self.assertGreater(r["file"]["added"], 0)
        self.assertGreater(r["file"]["removed"], 0)

    def test_identical_files_report_nothing_changed(self):
        for n in (CS.DRAFT_REF, "ref_stages.py"):
            self._write(n, DRAFT)
        for n in (CS.DRAFT_STAGES, "stages.json"):
            self._write(n, _stages())
        r = CS.draft_diff(self.d)
        self.assertEqual(r["changed_stages"], [])
        self.assertEqual(r["file"], {"added": 0, "removed": 0})
        self.assertTrue(r["stages"]["a"]["draft_stub"])

    def test_a_contract_without_the_draft_ref_is_not_available(self):
        self._write("ref_stages.py", FINAL)
        r = CS.draft_diff(self.d)
        self.assertFalse(r["available"])
        self.assertIn(CS.DRAFT_REF, r["reason"])

    def test_a_removed_function_and_an_unparsable_file(self):
        self._write(CS.DRAFT_REF, DRAFT)
        self._write("ref_stages.py", FINAL.replace("def b(x, W):\n    return L.f64(x) * 2\n", ""))
        self._write(CS.DRAFT_STAGES, _stages())
        self._write("stages.json", _stages())
        self.assertEqual(CS.draft_diff(self.d)["stages"]["b"]["ref"], "absent")
        self._write("ref_stages.py", "def a(:\n")
        self.assertEqual(CS.draft_diff(self.d)["stages"]["a"]["ref"], "unparsed")


class FinishVerdictUnchangedTest(unittest.TestCase):
    """finish's ok / problems do not depend on the draft record."""

    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="finish_rec_")
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)
        self.task = os.path.join(self.d, "task")
        self.c = os.path.join(self.d, "contract")
        self.root = os.path.join(self.d, "stages")
        for p in (self.task, self.c, os.path.join(self.root, "a")):
            os.makedirs(p)
        json.dump({"tol": 0.02, "numerics": {"layer_tol": 0.02}}, open(os.path.join(self.task, "meta.json"), "w"))
        with open(os.path.join(self.c, "ref_stages.py"), "w") as fh:
            fh.write(FINAL)
        json.dump(_stages(), open(os.path.join(self.c, "stages.json"), "w"))
        now = CS.refs_sha(self.c)
        json.dump({"ok": True, "all_steps": True, "refs_sha": now, "problems": []},
                  open(os.path.join(self.c, "ref_check.json"), "w"))
        json.dump({"ok": True, "written": True, "all_steps": True, "refs_sha": now, "layer_tol": 0.02},
                  open(os.path.join(self.c, "calibration.json"), "w"))

    def _verdict(self):
        r = CS.cmd_finish(self.task, self.c, self.root)
        return r["ok"], r["problems"], r

    def test_same_verdict_with_and_without_the_draft_files(self):
        ok0, p0, r0 = self._verdict()
        self.assertFalse(r0["draft_diff"]["available"])
        with open(os.path.join(self.c, CS.DRAFT_REF), "w") as fh:
            fh.write(DRAFT)
        json.dump(_stages(num_b=0.3), open(os.path.join(self.c, CS.DRAFT_STAGES), "w"))
        ok1, p1, r1 = self._verdict()
        self.assertEqual((ok0, p0), (ok1, p1))
        self.assertTrue(r1["draft_diff"]["available"])
        self.assertEqual(r1["draft_diff"]["changed_stages"], ["a"])
        on_disk = json.load(open(os.path.join(self.c, "finish.json")))
        self.assertEqual(on_disk["draft_diff"]["stages"]["b"]["numerics_changed"], True)
        self.assertIn("draft_diff", CS.finish_brief(r1))

    def test_a_failing_record_does_not_change_the_verdict(self):
        ok0, p0, _ = self._verdict()
        with mock.patch.object(CS, "draft_diff", side_effect=RuntimeError("boom")):
            ok1, p1, r1 = self._verdict()
        self.assertEqual((ok0, p0), (ok1, p1))
        self.assertEqual(r1["draft_diff"], {"available": False, "reason": "RuntimeError: boom"})


class DraftKeepsItsRefTest(unittest.TestCase):
    def test_draft_writes_the_pristine_ref_next_to_ref_stages(self):
        facts = {"layer_kind": "k", "target": "m:L.forward", "tp": 1, "widths": [1], "gfx": "gfx942",
                 "ar_round": "rne", "attn_backend": None, "moe_backend": "", "hidden": 8, "nh": 1, "nkv": 1,
                 "hd": 8, "vhd": 8, "rotary_dim": 0, "sliding_window": None, "has_sinks": False}
        stage = {"id": "a", "inputs": [], "outputs": [], "numerics": {"tol": 0.5}}
        report = {"recipes": ["r"], "problems": [], "skipped": []}
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(CD, "collect_facts", return_value=facts), \
                mock.patch.object(CD, "build_stages", return_value=([stage], [], report)), \
                mock.patch.object(CD, "build_native_sources", return_value={}), \
                mock.patch.object(CD, "emit_ref_stages", return_value="TEXT = 1\n"):
            CD.draft("task", d)
            self.assertEqual(open(os.path.join(d, CD.DRAFT_REF)).read(), "TEXT = 1\n")
            self.assertEqual(open(os.path.join(d, "ref_stages.py")).read(), "TEXT = 1\n")
        self.assertEqual(CD.DRAFT_REF, CS.DRAFT_REF)


if __name__ == "__main__":
    unittest.main()
