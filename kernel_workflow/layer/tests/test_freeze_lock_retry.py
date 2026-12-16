"""F-T5b-1: a Freeze GPU step whose GPU lock wait timed out is run again (it ran nothing: no verdict).

Seen on GPU (fc_test_v3 T5b, DeepSeek-V4-Flash, 4 kinds frozen in parallel on one TP4 group): the controls step
of csa_hashmoe and swa_hashmoe failed with "ERROR: Failed to acquire GPU 4 lock after 1200s" (gpu_lock.sh's fixed
single-GPU wait; one DSv4 controls run takes ~20 min) and the steps were recorded as failed.
"""
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

import freeze_layer as FL  # noqa: E402

LOCK_ERR = "ERROR: Failed to acquire GPU 4 lock after 1200s"


class _Driver(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="freeze_lock_")
        self.task = os.path.join(self.root, "layers", "m_attn_task")
        os.makedirs(self.task)
        FL._write_json(os.path.join(self.task, "freeze_spec.json"),
                       {"kind": "attn", "tp": 4, "tp_groups": "4+5+6+7", "gpu_pool": "4", "gpu_lock": "/bin/true",
                        "env": {}, "ut_mode": "lite", "input_source": "prefix"})
        self.d = FL.Driver(self.task)
        self.counter = os.path.join(self.root, "n")

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def script(self, fails, then):
        """A command that prints the lock timeout ``fails`` times (exit 1), then ``then`` (exit 0)."""
        body = (f'n=$(cat {self.counter} 2>/dev/null || echo 0); echo $((n+1)) > {self.counter}; '
                f'if [ "$n" -lt {fails} ]; then echo "{LOCK_ERR}"; exit 1; fi; echo "{then}"')
        return ["bash", "-c", body]

    def runs(self):
        with open(self.counter) as f:
            return int(f.read())


class LockRetryTest(_Driver):
    def test_controls_step_runs_again_after_a_lock_timeout(self):
        with mock.patch.object(FL.Driver, "_locked", lambda self, cmd, group: self_cmd[0]):
            self_cmd = [self.script(2, "FREEZE_VERIFY: PASS report=x")]
            ok, why = self.d.step_controls()
        self.assertTrue(ok, why)
        self.assertEqual(self.runs(), 3)
        text = open(os.path.join(self.root, "controls_attn.out")).read()
        self.assertEqual(text.splitlines().count(LOCK_ERR), 2)
        self.assertIn("attempt 3/", text)

    def test_gives_up_after_the_tries(self):
        with mock.patch.object(FL.Driver, "_locked", lambda self, cmd, group: self_cmd[0]):
            self_cmd = [self.script(99, "FREEZE_VERIFY: PASS")]
            ok, why = self.d.step_controls()
        self.assertFalse(ok)
        self.assertEqual(self.runs(), FL.LOCK_TRIES)

    def test_a_verdict_is_never_rerun(self):
        """A run that printed its own output failed for real (here: verify_freeze ran and failed)."""
        cmd = ["bash", "-c", f'echo 1 >> {self.counter}; echo "[verify_freeze] ERROR x"; echo "{LOCK_ERR}"; '
                             'echo "FREEZE_VERIFY: FAIL (1 errors)"; exit 1']
        rc, text, out = self.d._run(cmd, "controls", lock_tries=4)
        self.assertEqual((rc, open(self.counter).read().count("1")), (1, 1))
        self.assertFalse(FL.lock_timed_out(1, "$ x\n[prefix_live] rank 0: live reference 7 steps\n" + LOCK_ERR))
        self.assertFalse(FL.lock_timed_out(1, "$ x\nSYNTH_REF_BUILD: FAIL\n" + LOCK_ERR))
        self.assertTrue(FL.lock_timed_out(1, "$ x\n" + LOCK_ERR + "\n"))
        self.assertTrue(FL.lock_timed_out(1, "$ x\nGPU_GROUP: FAIL GPU 5 of TP group 4+5+6+7 still locked after 1200s"))
        self.assertFalse(FL.lock_timed_out(0, LOCK_ERR))

    def test_unlocked_commands_are_not_retried(self):
        rc, text, out = self.d._run(self.script(1, "done"), "static")
        self.assertEqual((rc, self.runs()), (1, 1))


if __name__ == "__main__":
    unittest.main()
