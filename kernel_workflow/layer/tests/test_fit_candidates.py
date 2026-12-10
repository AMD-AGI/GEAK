"""fit-params (V2), stdlib: the op templates' CANDIDATES declarations, the ``fit fails:`` template_skip re-check and
finish's fit_params record."""

import importlib.util
import json
import os
import shutil
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))
sys.dont_write_bytecode = True

import contract_stage as CS  # noqa: E402
import stage_templates as ST  # noqa: E402


def _load(op, name):
    spec = importlib.util.spec_from_file_location(f"_fit_cand_{op}_{name}", os.path.join(ST.TEMPLATES, op, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class CandidatesTest(unittest.TestCase):
    def test_every_template_declares_well_formed_candidates(self):
        ops = ST.available()
        self.assertGreaterEqual(len(ops), 10)
        for op in ops:
            with self.subTest(op=op):
                P = _load(op, "params")
                c = getattr(P, "CANDIDATES", None)
                self.assertIsInstance(c, dict)
                self.assertTrue(c)
                src = open(os.path.join(ST.TEMPLATES, op, "params.py")).read()
                head = src[:src.index("\nCANDIDATES = {")]
                for k, v in c.items():
                    self.assertIsInstance(v, tuple, k)
                    self.assertTrue(v, k)
                    self.assertEqual(len(set(map(repr, v))), len(v), f"{op} {k}: duplicate values")
                    if k == CS.AR_KEY:
                        self.assertIn("AR_ROUNDS", head)
                    else:
                        self.assertIn(f'"{k}"', head, f"{op}: {k} is not an op_params key its derive reads")
                self.assertEqual(CS.template_candidates(op), c)

    def test_candidates_cover_every_bench_shape_value(self):
        """Every value a validated bench shape gives a CANDIDATES key is in the domain ("" / 0 = the switch is
        off for that shape, e.g. no activation quant, a sparse indexer's plain cast)."""
        for op in ST.available():
            P, M = _load(op, "params"), _load(op, "op_model")
            for name in M.shape_names():
                for k, v in M.op_params(name).items():
                    off = v in ("", None) or (isinstance(v, (int, float)) and not isinstance(v, bool) and v == 0)
                    if k in P.CANDIDATES and not off:
                        with self.subTest(op=op, shape=name, key=k):
                            self.assertTrue(any(v == x for x in P.CANDIDATES[k]), f"{v!r} not in {P.CANDIDATES[k]}")

    def test_switch_keys_of_a_stage(self):
        cands = {"tile": (16, 32), "segments": (1, 2), CS.AR_KEY: ("rne", "trunc")}
        st = {"template": {"op_params": {"tile": 32}}, "allreduce": {"round": "trunc"}}
        self.assertEqual(CS.stage_switch_keys(st, cands), ["tile", CS.AR_KEY])
        self.assertEqual(CS.stage_switch_keys({"template": {}}, cands), [])


class FitFailsSkipTest(unittest.TestCase):
    def setUp(self):
        self.c = tempfile.mkdtemp()
        self.draft = {"stages": [{"id": "norm", "template": {"op": "rmsnorm"}}]}
        CS._write_json(os.path.join(self.c, CS.DRAFT_STAGES), self.draft)
        CS._write_json(os.path.join(self.c, "stages.json"),
                       {"stages": [{"id": "norm", "template_skip": "fit fails: no switch for the new rounding"}]})
        with open(os.path.join(self.c, "ref_stages.py"), "w") as fh:
            fh.write("CHECKS = {}\n")

    def tearDown(self):
        shutil.rmtree(self.c)

    def fit(self, status="uncovered", op="rmsnorm", sha=None):
        CS._write_json(os.path.join(self.c, CS.FIT_FILE), {
            "stages": {"norm": {"status": status, "op": op}},
            "refs_sha_after": sha if sha is not None else CS.refs_sha(self.c)})

    def problems(self):
        return CS.template_keep_problems(self.c)[0]

    def test_prefix_is_accepted_only_with_a_matching_record(self):
        self.assertIn("fit fails:", CS.SKIP_PREFIXES)
        self.assertIn("no fit_params.json", " ".join(self.problems()))
        self.fit()
        self.assertEqual(self.problems(), [])
        self.fit(status="changed")
        self.assertIn("not 'uncovered'", " ".join(self.problems()))
        self.fit(op="linear")
        self.assertIn("not the draft's 'rmsnorm'", " ".join(self.problems()))
        self.fit(sha={"ref_stages.py": "x", "stages.json": "y"})
        self.assertIn("written for another", " ".join(self.problems()))

    def test_no_reason_after_the_prefix(self):
        CS._write_json(os.path.join(self.c, "stages.json"), {"stages": [{"id": "norm", "template_skip": "fit fails:"}]})
        self.fit()
        self.assertIn("gives no reason", " ".join(self.problems()))


class FitSummaryTest(unittest.TestCase):
    def setUp(self):
        self.c = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.c)

    def test_not_run(self):
        s = CS.fit_summary(self.c)
        self.assertEqual((s["ran"], s["warnings"]), (False, []))
        CS._write_json(os.path.join(self.c, "draft_report.json"), {"version_mismatch": [{"table": "sglang/x"}]})
        s = CS.fit_summary(self.c)
        self.assertFalse(s["ran"])
        self.assertTrue(s["warnings"] and "sglang/x" in s["warnings"][0] and "never ran" in s["warnings"][0])

    def test_ran(self):
        CS._write_json(os.path.join(self.c, "stages.json"), {"stages": [
            {"id": "attn", "template": {"op": "decode_attention", "op_params": {"segments": 8}},
             "allreduce": {"round": "trunc"}}]})
        with open(os.path.join(self.c, "ref_stages.py"), "w") as fh:
            fh.write("\n")
        CS._write_json(os.path.join(self.c, CS.FIT_FILE), {
            "verdict": "PASS", "refs_sha_after": CS.refs_sha(self.c), "stages": {
                "attn": {"status": "changed", "selected": {"segments": 8, CS.AR_KEY: "trunc"},
                         "changed": {"segments": {"from": 16, "to": 8}}}}})
        s = CS.fit_summary(self.c)
        self.assertEqual((s["ran"], s["consistent"], s["warnings"]), (True, True, []))
        self.assertEqual(s["stages"], {"attn": {"status": "changed", "changed": {"segments": [16, 8]}}})
        doc = json.load(open(os.path.join(self.c, CS.FIT_FILE)))
        doc["stages"]["attn"]["selected"]["segments"] = 4
        CS._write_json(os.path.join(self.c, CS.FIT_FILE), doc)
        s = CS.fit_summary(self.c)
        self.assertFalse(s["consistent"])


if __name__ == "__main__":
    unittest.main()
