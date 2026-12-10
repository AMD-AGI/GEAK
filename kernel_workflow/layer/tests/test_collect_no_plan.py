"""CPU tests of ``freeze_layer.collect`` on an EVAL_DIR without ``plan_draft.json`` (tasks frozen with
``freeze_layer.py init`` directly): the device identity comes from the task metas, and it is still a failure
when no meta records a gfx."""

import os
import shutil
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

import freeze_layer as FL  # noqa: E402

LITE = {"ut_mode": "lite", "input_source": "prefix"}


class CollectWithoutPlanTest(unittest.TestCase):
    def setUp(self):
        self.ev = tempfile.mkdtemp()
        self.task = os.path.join(self.ev, "layers", "dense_task")
        os.makedirs(self.task)
        FL._write_json(os.path.join(self.task, "freeze_status.json"), {s: {"ok": True} for s in FL.STEPS})
        # freeze_result.json without device_gfx: only the metas can say which device it was frozen on
        FL._write_json(os.path.join(self.task, "freeze_result.json"), {
            "eval_dir": self.ev, "framework": {"name": "vllm"}, "smoke": "pass",
            "layers": [{"layer_kind": "dense", "task_dir": self.task, "smoke": "pass"}]})

    def tearDown(self):
        shutil.rmtree(self.ev)

    def _meta(self, **kw):
        FL._write_json(os.path.join(self.task, "meta.json"), dict(LITE, **kw))

    def test_gfx_and_cu_count_from_meta(self):
        self._meta(gfx="gfx950", cu_count=256)
        r = FL.collect(self.ev, ["dense"])
        self.assertEqual(r["smoke"], "pass", r["notes"])
        self.assertEqual((r["device_gfx"], r["physical_cu_count"]), ("gfx950", 256))
        self.assertEqual([l["layer_kind"] for l in r["layers"]], ["dense"])
        self.assertIn("gfx gfx950 from the task metas", r["notes"])

    def test_gfx_from_freeze_spec(self):
        self._meta()
        FL._write_json(os.path.join(self.task, "freeze_spec.json"), dict(LITE, gfx="gfx942"))
        r = FL.collect(self.ev, ["dense"])
        self.assertEqual((r["smoke"], r["device_gfx"], r["physical_cu_count"]), ("pass", "gfx942", 0), r["notes"])

    def test_freeze_result_gfx_alone_is_not_an_identity(self):
        # freeze_result.json's device_gfx is a copy of meta.gfx; on its own (no meta / freeze_spec gfx) it stays
        # a failure, as test_freeze_layer.CollectTest.test_no_device_identity requires.
        self._meta()
        FL._write_json(os.path.join(self.task, "freeze_result.json"), {
            "eval_dir": self.ev, "device_gfx": "gfx942", "framework": {"name": "vllm"}, "smoke": "pass",
            "layers": [{"layer_kind": "dense", "task_dir": self.task, "smoke": "pass"}]})
        r = FL.collect(self.ev, ["dense"])
        self.assertEqual(r["smoke"], "fail")
        self.assertIn("no device identity", r["notes"])

    def test_no_identity_anywhere_still_fails(self):
        self._meta()
        r = FL.collect(self.ev, ["dense"])
        self.assertEqual(r["smoke"], "fail")
        self.assertEqual(r["device_gfx"], "")
        self.assertIn("plan_draft.json has no device identity", r["notes"])

    def test_plan_draft_wins_when_present(self):
        self._meta(gfx="gfx950", cu_count=256)
        FL._write_json(os.path.join(self.ev, "plan_draft.json"),
                       {"device": {"gfx": "gfx942", "marketing_name": "MI300X", "physical_cu_count": 304, "target": "t"}})
        r = FL.collect(self.ev, ["dense"])
        self.assertEqual((r["smoke"], r["device_gfx"], r["physical_cu_count"], r["device_name"], r["device_target"]),
                         ("pass", "gfx942", 304, "MI300X", "t"))
        self.assertNotIn("from the task metas", r["notes"])


if __name__ == "__main__":
    unittest.main()
