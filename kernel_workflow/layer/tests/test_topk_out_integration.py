"""U3 integration on the CPU: where the returned-top-k harness plugs into vendoring / pins / manifest / facts /
verify_freeze / contract_draft / stage_scaffold -- and that a task without it (every task frozen before U3, e.g. the
GLM-5.3 dense and moe_shared tasks) sees exactly what it saw before."""

import copy
import importlib
import json
import os
import shutil
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.join(os.path.dirname(_HERE), "scripts")
sys.path.insert(0, _SCRIPTS)

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

FROZEN = os.environ.get("MK_FROZEN_LAYERS") or \
    "/nfs/data/dev_ji/avo/monokernel_dev/_scratch/w300_eval/mk/glm53/layers"


def _imp(name):
    if _SCRIPTS not in sys.path:
        sys.path.insert(0, _SCRIPTS)
    return importlib.import_module(name)


def _frozen_metas():
    out = {}
    for k in ("dense", "moe_shared"):
        p = os.path.join(FROZEN, f"glm53_{k}_tp8_task", "meta.json")
        if os.path.isfile(p):
            with open(p) as fh:
                out[k] = (os.path.dirname(p), json.load(fh))
    return out


def _write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        if isinstance(obj, str):
            fh.write(obj)
        else:
            json.dump(obj, fh)


SGL = {"framework": {"name": "sglang"}, "ut_mode": "lite", "input_source": "prefix"}
DECL = {"form": "sequence_positions", "rule": "sorted_rows_negative_last", "width": 4,
        "consumer": {"arg": "prev_topk_indices", "layers": [7, 8, 9]}}


class ConstantsTest(unittest.TestCase):
    def test_file_lists_agree(self):
        T = _imp("topk_out")
        self.assertEqual(_imp("task_scaffold").TOPK_FILES, T.FILES)
        self.assertEqual(_imp("ut_manifest").TOPK_FILES, T.FILES)
        self.assertEqual(T.HARNESS + ".py", T.FILES[1])


class VerifyFreezeTest(unittest.TestCase):
    def setUp(self):
        self.VF = _imp("verify_freeze")
        self.F = _imp("frameworks")

    def _old_canonical(self, meta):
        out = dict(self.VF.CANONICAL)
        for name in tuple(self.F.of(meta).own_files) + tuple(self.F.lite_files(meta)):
            out.setdefault(name, os.path.join(_SCRIPTS, name))
        return out

    def test_canonical_of_old_metas_is_unchanged(self):
        metas = {k: m for k, (_, m) in _frozen_metas().items()} or {"synthetic": dict(SGL, compare={"form": "x"})}
        for k, meta in metas.items():
            self.assertEqual(self.VF.canonical(meta), self._old_canonical(meta), k)
            self.assertNotIn("topk_out.py", self.VF.required_pins(meta))

    def test_canonical_of_a_topk_task(self):
        for meta in (dict(SGL, layer_harness="cases_sglang_topk"), dict(SGL, compare={"topk_out": DECL})):
            c = self.VF.canonical(meta)
            self.assertIn("topk_out.py", c)
            self.assertIn("cases_sglang_topk.py", self.VF.required_pins(meta))

    def test_static_checks_are_gated(self):
        task = tempfile.mkdtemp()
        try:
            rep = self.VF.Report()
            self.VF.check_topk_out(task, dict(SGL, compare={"form": "decoder_residual"}), rep)
            self.assertEqual((rep.errors, rep.warnings), ([], []))
            rep = self.VF.Report()
            self.VF.check_topk_out(task, dict(SGL, compare={"form": "decoder_residual", "topk_out": DECL}), rep)
            text = " | ".join(rep.errors)
            self.assertIn("cases.py does not load cases_sglang_topk", text)
            self.assertIn("corrupt_topk_out", text)
            _write(os.path.join(task, "cases.py"), '_S = "cases_sglang_topk"\n')
            _write(os.path.join(task, "controls", "controls.json"), {"corrupt_topk_out": {"checks": ["eager"]}})
            for f in ("topk_out.py", "cases_sglang_topk.py"):
                shutil.copy2(os.path.join(_SCRIPTS, f), os.path.join(task, f))
            _write(os.path.join(task, "ut_manifest.json"),
                   {"generator": {"sglang_topk": _imp("ut_manifest").topk_files(task)}})
            rep = self.VF.Report()
            self.VF.check_topk_out(task, dict(SGL, compare={"form": "decoder_residual", "topk_out": DECL}), rep)
            self.assertEqual(rep.errors, [])
            rep = self.VF.Report()
            self.VF.check_topk_out(task, dict(SGL, compare={"topk_out": dict(DECL, rule="any")}), rep)
            self.assertTrue(any("form/rule" in e for e in rep.errors))
        finally:
            shutil.rmtree(task)

    def test_vendored_topk_files_are_byte_checked_and_named_by_the_manifest(self):
        task = tempfile.mkdtemp()
        try:
            for f in ("topk_out.py", "cases_sglang_topk.py"):
                shutil.copy2(os.path.join(_SCRIPTS, f), os.path.join(task, f))
            _write(os.path.join(task, "cases.py"), "cases_sglang_topk\n")
            rep = self.VF.Report()
            self.VF.check_topk_out(task, dict(SGL), rep)
            self.assertTrue(any("generator.sglang_topk" in e for e in rep.errors), rep.errors)
            _write(os.path.join(task, "ut_manifest.json"), {"generator": {"sglang_topk": _imp("ut_manifest").topk_files(task)}})
            rep = self.VF.Report()
            self.VF.check_topk_out(task, dict(SGL), rep)
            self.assertEqual(rep.errors, [])
            with open(os.path.join(task, "topk_out.py"), "a") as fh:
                fh.write("# edited\n")
            rep = self.VF.Report()
            self.VF.check_topk_out(task, dict(SGL), rep)
            self.assertTrue(any("does not match the vendored topk_out.py" in e for e in rep.errors))
            rep = self.VF.Report()
            self.VF.check_harness(task, rep, dict(SGL))
            self.assertTrue(any("vendored topk_out.py differs" in e for e in rep.errors), rep.errors)
        finally:
            shutil.rmtree(task)


class ScaffoldManifestTest(unittest.TestCase):
    def test_vendor_with_and_without_the_topk_harness(self):
        TS = _imp("task_scaffold")
        for topk in (False, True):
            d = tempfile.mkdtemp()
            try:
                TS.vendor(d, runtime=False, framework="sglang", ut_mode="lite", topk=topk)
                have = {f for f in TS.TOPK_FILES if os.path.isfile(os.path.join(d, f))}
                self.assertEqual(have, set(TS.TOPK_FILES) if topk else set())
                self.assertEqual(_imp("ut_manifest").topk_files(d) != {}, topk)
            finally:
                shutil.rmtree(d)
        with self.assertRaises(ValueError):
            TS.vendor(tempfile.mkdtemp(), runtime=False, framework="vllm", topk=True)

    def test_old_tasks_pin_exactly_what_they_pinned(self):
        TS = _imp("task_scaffold")
        for k, (task, meta) in _frozen_metas().items():
            have = {r for r in TS.PINNED if os.path.exists(os.path.join(task, r))}
            pinned = set(meta.get("integrity") or {})
            self.assertFalse(have - pinned, k)
            self.assertFalse(any(f in pinned for f in TS.TOPK_FILES), k)

    def test_frozen_manifests_have_no_topk_identity(self):
        for k, (task, _) in _frozen_metas().items():
            with open(os.path.join(task, "ut_manifest.json")) as fh:
                man = json.load(fh)
            self.assertNotIn("sglang_topk", man.get("generator") or {}, k)
            self.assertEqual(_imp("ut_manifest").topk_files(task), {}, k)


@unittest.skipIf(torch is None, "needs torch")
class FactsTest(unittest.TestCase):
    def _refs(self):
        pos = torch.tensor([[0, 1, 3, -1], [0, 2, -1, -1]], dtype=torch.int32)
        step = {"extra": {"kv_window": [{"seq_len": 6}, {"seq_len": 3}],
                          "topk_out": {"kind": "own", "positions": pos, "shape": [2, 4], "dtype": "int32",
                                       "n_valid": [3, 2]}}}
        return [{"steps": [copy.deepcopy(step), copy.deepcopy(step)]} for _ in range(2)]

    def test_facts_of_refs_and_check(self):
        T, F = _imp("topk_out"), _imp("facts")
        fact = T.facts_of_refs(self._refs(), DECL)
        self.assertEqual(fact["problems"], {"0": [], "1": []})
        self.assertTrue(fact["cross_rank_equal"])
        self.assertEqual(T.facts_problems(fact, DECL), ([], []))
        self.assertTrue(T.facts_problems(fact, dict(DECL, width=8))[0])
        self.assertTrue(T.facts_problems(None, DECL)[0])
        bad = self._refs()
        bad[1]["steps"][0]["extra"]["topk_out"]["positions"] = torch.tensor([[0, 7, 3, -1], [0, 2, -1, -1]],
                                                                            dtype=torch.int32)
        f2 = T.facts_of_refs(bad, DECL)
        self.assertFalse(f2["cross_rank_equal"])
        self.assertTrue(any("outside [0, seq_len)" in p for p in f2["problems"]["1"]) or
                        any("canonical" in p for p in f2["problems"]["1"]), f2["problems"])
        task = tempfile.mkdtemp()
        try:
            os.makedirs(os.path.join(task, "facts"))
            meta = dict(SGL, compare={"topk_out": DECL})
            self.assertTrue(any("topk_out.json missing" in p for p in F.check(task, meta)))
            _write(os.path.join(task, "facts", "topk_out.json"), fact)
            self.assertFalse(any("topk_out" in p for p in F.check(task, meta)))
            self.assertFalse(any("topk_out" in p for p in F.check(task, dict(SGL))))
        finally:
            shutil.rmtree(task)
        self.assertIn("topk_out", F.OPTIONAL_FILES)


class ContractDraftTest(unittest.TestCase):
    def test_topk_handoff_only_with_the_facts(self):
        CD = _imp("contract_draft")
        task = tempfile.mkdtemp()
        try:
            self.assertEqual(CD.topk_handoff(task), (None, None))
            _write(os.path.join(task, "facts", "layer.json"),
                   {"call_names": ["positions", "hidden_states", "residual", "prev_topk_indices"]})
            p, c = CD.topk_handoff(task)
            self.assertIsNone(p)
            self.assertIn("producer layer's topk_out", c)
            _write(os.path.join(task, "facts", "topk_out.json"), {"declaration": DECL})
            p, _ = CD.topk_handoff(task)
            self.assertEqual(p, DECL)
        finally:
            shutil.rmtree(task)

    def test_layer_wrapper_text_appends_the_topk_item(self):
        CD = _imp("contract_draft")
        text = "def LAYER(S, i):\n    return [(0, 'branch', 1, 1), (0, 'residual', 2, 2)]\n" + CD.TOPK_OUT_LAYER.format(
            layers=[7, 8, 9], rule="sorted_rows_negative_last", decl=DECL)
        ns = {}
        exec(compile(text, "ref_stages.py", "exec"), ns)

        class S:
            @staticmethod
            def step(r, i):
                return {"extra": {"topk_out": {"positions": "P"}}}
        out = ns["LAYER"](S, 0)
        self.assertEqual(out[:2], [(0, "branch", 1, 1), (0, "residual", 2, 2)])
        self.assertEqual(out[2], (0, "topk_out", None, "P"))
        self.assertEqual(ns["TOPK_OUT"], DECL)


class StageScaffoldTest(unittest.TestCase):
    def test_stale_pins_only_by_present_topk_files(self):
        SS, TS = _imp("stage_scaffold"), _imp("task_scaffold")
        root = tempfile.mkdtemp()
        try:
            nd, sd = os.path.join(root, "_native"), os.path.join(root, "s0")
            os.makedirs(nd)
            for f in SS.NATIVE_LIBS:
                shutil.copy2(os.path.join(_SCRIPTS, f), os.path.join(nd, f))
            TS.vendor(sd, runtime=False, framework="sglang")
            for f in SS.STAGE_HARNESS:
                shutil.copy2(os.path.join(_SCRIPTS, f), os.path.join(sd, f))
            _write(os.path.join(sd, "meta.json"), dict(SGL))
            b = {"stages": [{"id": "s0", "native_dir": nd, "task_dir": sd}]}
            self.assertEqual(SS.stale_pins(b), [])
            _write(os.path.join(sd, "topk_out.py"), "# old\n")
            self.assertEqual(SS.stale_pins(b), ["s0: topk_out.py"])
            self.assertEqual(SS._topk_files(dict(SGL), None), ())
            self.assertEqual(SS._topk_files(dict(SGL, layer_harness="cases_sglang_topk")), TS.TOPK_FILES)
        finally:
            shutil.rmtree(root)

    def test_existing_glm53_builds_are_not_stale(self):
        SS = _imp("stage_scaffold")
        root = os.path.join(os.path.dirname(FROZEN), "stage_tasks")
        builds = [os.path.join(root, k, "build.json") for k in ("dense", "moe_shared")]
        builds = [b for b in builds if os.path.isfile(b)]
        if not builds:
            self.skipTest("no GLM-5.3 stage builds on this host")
        for b in builds:
            with open(b) as fh:
                build = json.load(fh)
            # stale by contract_stage.py only (run_layer judges LAYER's topk_out item, U3 review): the workflow's
            # stage_refresh rebuilds and smokes such a build; every other pinned file is unchanged
            allowed = {f"{s['id']}: contract_stage.py" for s in build.get("stages") or []}
            self.assertLessEqual(set(SS.stale_pins(build)), allowed, b)


if __name__ == "__main__":
    unittest.main()
