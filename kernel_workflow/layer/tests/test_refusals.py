"""CPU tests: C/refusals.json (design v3 §7.3 #1) and contract_stage.py finish's check of it."""

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest

_SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
sys.path.insert(0, _SCRIPTS)

import contract_stage as CS  # noqa: E402

def _w(path, obj):
    with open(path, "w") as fh:
        json.dump(obj, fh)


def _r(path):
    with open(path) as fh:
        return json.load(fh)


REF = "def a(S, i):\n    return []\n\nCHECKS = {}\nLAYER = None\n"


class LoadRefusalsTest(unittest.TestCase):
    def setUp(self):
        self.c = tempfile.mkdtemp(prefix="refusals_")
        self.addCleanup(shutil.rmtree, self.c, ignore_errors=True)

    def put(self, doc):
        with open(os.path.join(self.c, CS.REFUSALS_FILE), "w") as fh:
            fh.write(doc if isinstance(doc, str) else json.dumps(doc))

    def test_missing_is_a_problem(self):
        r, p = CS.load_refusals(self.c)
        self.assertEqual(r, [])
        self.assertIn("no refusals.json", " ".join(p))

    def test_empty_list_is_valid(self):
        self.put({"schema": "mk_refusals/1", "refusals": []})
        self.assertEqual(CS.load_refusals(self.c), ([], []))

    def test_entries_are_returned(self):
        self.put({"schema": "mk_refusals/1", "refusals": [
            {"what": "expert parallel", "reason": "the contract has no EP all-to-all", "fallback": "native"}]})
        r, p = CS.load_refusals(self.c)
        self.assertEqual(p, [])
        self.assertEqual(r, [{"what": "expert parallel", "reason": "the contract has no EP all-to-all",
                              "fallback": "native"}])

    def test_malformed(self):
        for doc, needle in (("{not json", "is not"),
                            ({"refusals": []}, "is not"),
                            ({"schema": "mk_refusals/1", "refusals": {}}, "is not"),
                            ({"schema": "mk_refusals/1", "refusals": ["ep"]}, "not an object"),
                            ({"schema": "mk_refusals/1", "refusals": [{"what": "ep", "fallback": "native"}]}, "no reason"),
                            ({"schema": "mk_refusals/1", "refusals": [{"what": " ", "reason": "r", "fallback": "native"}]},
                             "no what"),
                            ({"schema": "mk_refusals/1", "refusals": [{"what": "ep", "reason": "r"}]}, "fallback None"),
                            ({"schema": "mk_refusals/1", "refusals": [{"what": "ep", "reason": "r", "fallback": "skip"}]},
                             "fallback 'skip'")):
            with self.subTest(doc=doc):
                self.put(doc)
                r, p = CS.load_refusals(self.c)
                self.assertEqual(r, [])
                self.assertIn(needle, " ".join(p))


class FinishRefusalsTest(unittest.TestCase):
    """finish fails without a well-formed refusals.json and returns the list (also in --brief)."""

    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="finish_refusals_")
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)
        self.task = os.path.join(self.d, "layers", "k")
        self.c = os.path.join(self.d, "contracts", "k")
        self.root = os.path.join(self.d, "stage_tasks", "k")
        for p in (self.task, self.c, os.path.join(self.root, "a")):
            os.makedirs(p)
        _w(os.path.join(self.task, "meta.json"), {"tol": 0.02, "numerics": {"layer_tol": 0.02}})
        with open(os.path.join(self.c, "ref_stages.py"), "w") as fh:
            fh.write(REF)
        _w(os.path.join(self.c, "stages.json"), {"stages": [{"id": "a"}]})
        now = CS.refs_sha(self.c)
        _w(os.path.join(self.c, "ref_check.json"), {"ok": True, "all_steps": True, "refs_sha": now, "problems": []})
        _w(os.path.join(self.c, "calibration.json"), {"ok": True, "written": True, "all_steps": True, "refs_sha": now, "layer_tol": 0.02})

    def refusal_problems(self, r):
        return [p for p in r["problems"] if "refusals.json" in p]

    def test_missing_fails_finish(self):
        r = CS.cmd_finish(self.task, self.c, self.root)
        self.assertFalse(r["ok"])
        self.assertTrue(self.refusal_problems(r))
        self.assertEqual(r["refusals"], [])
        self.assertIn("refusals", _r(os.path.join(self.c, "finish.json")))

    def test_malformed_fails_finish(self):
        _w(os.path.join(self.c, CS.REFUSALS_FILE), {"schema": "mk_refusals/1", "refusals": [{"what": "ep"}]})
        r = CS.cmd_finish(self.task, self.c, self.root)
        self.assertFalse(r["ok"])
        self.assertTrue(self.refusal_problems(r))

    def test_present_is_returned_and_not_a_problem(self):
        rs = [{"what": "width > 4", "reason": "the LDS plan holds 4 rows", "fallback": "native"}]
        _w(os.path.join(self.c, CS.REFUSALS_FILE), {"schema": "mk_refusals/1", "refusals": rs})
        r = CS.cmd_finish(self.task, self.c, self.root)
        self.assertEqual(self.refusal_problems(r), [])
        self.assertEqual(r["refusals"], rs)
        self.assertEqual(CS.finish_brief(r)["refusals"], rs)
        self.assertEqual(_r(os.path.join(self.c, "finish.json"))["refusals"], rs)

    def test_refusals_alone_decide_nothing_else(self):
        """The same verdict as before apart from the refusals problem."""
        r0 = CS.cmd_finish(self.task, self.c, self.root)
        _w(os.path.join(self.c, CS.REFUSALS_FILE), {"schema": "mk_refusals/1", "refusals": []})
        r1 = CS.cmd_finish(self.task, self.c, self.root)
        self.assertEqual([p for p in r0["problems"] if "refusals.json" not in p], r1["problems"])

    def test_cli_prints_the_refusals(self):
        rs = [{"what": "tp != 4", "reason": "one TP group size", "fallback": "native"}]
        _w(os.path.join(self.c, CS.REFUSALS_FILE), {"schema": "mk_refusals/1", "refusals": rs})
        buf, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
            CS.main(["finish", "--task", self.task, "--contract", self.c, "--stage-root", self.root, "--brief"])
        self.assertEqual(json.loads(buf.getvalue())["refusals"], rs)


class BriefOpSpecTest(unittest.TestCase):
    def test_brief_keeps_the_efficiency_requirement_and_the_allreduce(self):
        """finish --brief hands the stage lane what stage_scaffold writes into op_spec.json (design v3 §6.2)."""
        import stage_scaffold as SS
        spec = {"op_kind": "attn", "stage": "attn", "description": SS.EFFICIENCY_DESCRIPTION,
                "allreduce": {"op": "sum", "rounding": "bf16"}, "not_in_brief": {"big": list(range(50))}}
        b = CS.finish_brief({"ok": True, "problems": [], "warnings": [], "refusals": [],
                             "stages": [{"id": "attn", "task_dir": "/t", "tp": 2, "native_op": "attention",
                                         "op_spec": spec}]})
        out = b["stages"][0]["op_spec"]
        self.assertEqual(out["description"], SS.EFFICIENCY_DESCRIPTION)
        self.assertEqual(out["allreduce"], {"op": "sum", "rounding": "bf16"})
        self.assertNotIn("not_in_brief", out)


if __name__ == "__main__":
    unittest.main()
