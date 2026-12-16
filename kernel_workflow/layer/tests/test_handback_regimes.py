"""CPU tests of A3 in the handback: handback.json records the freeze regime and the deployment regime (the land /
serving A/B runs the latter), notes.md says so when they differ; a task frozen before A3 deploys its freeze regime."""

import json
import os
import unittest

import test_handback as base  # noqa: E402  (module import: its tests are not re-collected)

HB = base.HB

DEPLOY = {"serve_flags": ["--tensor-parallel-size", "2", "--enable-prefix-caching"], "env": {"VLLM_ROCM_USE_AITER": "1"}}


class HandbackRegimeTest(base.HandbackBase):
    def test_pre_a3_task_deploys_its_freeze_regime(self):
        r = self.pack()
        self.assertTrue(r["ok"], r["problems"])
        man = base._r(os.path.join(self.out, "handback.json"))
        freeze = {"serve_flags": ["--tensor-parallel-size", "2"], "env": {}}
        self.assertEqual((man["freeze_regime"], man["deploy_regime"]), (freeze, freeze))
        self.assertEqual(man["deploy_regime_source"], "meta.regime (no deploy_regime)")
        self.assertEqual(man["deploy_regime_check"], {"status": "same_regime"})
        self.assertEqual(r["deploy_regime"], freeze)
        with open(os.path.join(self.out, "notes.md")) as fh:
            self.assertNotIn("deployment regime", fh.read())
        self.assertTrue(self.check()["ok"])

    def test_meta_deploy_regime_is_recorded_and_noted(self):
        base._w(os.path.join(self.task, "meta.json"), dict(self.meta, deploy_regime=DEPLOY))
        r = self.pack()
        self.assertTrue(r["ok"], r["problems"])
        man = base._r(os.path.join(self.out, "handback.json"))
        self.assertEqual(man["deploy_regime"], DEPLOY)
        self.assertEqual(man["deploy_regime_source"], "meta.deploy_regime")
        # review A3 #3: nothing ran the kernel under the deployment regime; the handback says so
        self.assertEqual((man["deploy_regime_check"]["status"], man["deploy_regime_check"]["required"]),
                         ("not_run", True))
        self.assertEqual(r["deploy_regime_check"]["status"], "not_run")
        with open(os.path.join(self.out, "notes.md")) as fh:
            notes = fh.read()
        self.assertIn("deployment regime", notes)
        self.assertIn("NOT yet checked under the deployment regime", notes)
        c = self.check()
        self.assertTrue(c["ok"], c["problems"])

    def test_spec_fallbacks(self):
        meta = json.loads(json.dumps(self.meta))
        base._w(os.path.join(self.task, "freeze_spec.json"), {"kf": {"deploy_regime": DEPLOY}})
        self.assertEqual(HB.regimes_of(self.task, meta)["deploy_regime_source"], "freeze_spec.kf.deploy_regime")
        base._w(os.path.join(self.task, "freeze_spec.json"), {"deploy_regime": DEPLOY, "kf": {}})
        rg = HB.regimes_of(self.task, meta)
        self.assertEqual((rg["deploy_regime"], rg["deploy_regime_source"]), (DEPLOY, "freeze_spec.deploy_regime"))


if __name__ == "__main__":
    unittest.main()
