import os
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock
from pathlib import Path

sys.path.insert(0, str((Path(__file__).resolve().parents[1] / "scripts")))

import tp_group_lock as t  # noqa: E402


class ParseTest(unittest.TestCase):
    def test_string_and_list_forms(self):
        self.assertEqual(t.parse_groups("0+1+2+3,4+5+6+7"), [[0, 1, 2, 3], [4, 5, 6, 7]])
        self.assertEqual(t.parse_groups([[2, 3], [6, 7]]), [[2, 3], [6, 7]])
        self.assertEqual(t.parse_groups(""), [])
        self.assertEqual(t.format_groups([[0, 1], [2, 3]]), "0+1,2+3")
        self.assertEqual(t.leaders([[2, 3, 4, 5], [6, 7, 0, 1]]), "2,6")

    def test_overlap_and_duplicates_refused(self):
        for bad in ("0+1,1+2", "0+0", [[1], []]):
            with self.assertRaises(ValueError):
                t.parse_groups(bad)


class GroupForTest(unittest.TestCase):
    G = [[2, 3, 4, 5], [6, 7, 0, 1]]

    def test_leader_selects_its_group_in_declared_order(self):
        self.assertEqual(t.group_for(self.G, [6], 4), [6, 7, 0, 1])

    def test_full_group_already_visible_needs_no_lease(self):
        self.assertIsNone(t.group_for(self.G, [5, 4, 3, 2], 4))
        self.assertIsNone(t.group_for([], [0, 1], 2))

    def test_tp1_needs_nothing(self):
        self.assertIsNone(t.group_for(self.G, [3], 1))

    def test_non_leader_and_wrong_size_refused(self):
        with self.assertRaisesRegex(RuntimeError, "not the leader"):
            t.group_for(self.G, [3], 4)
        with self.assertRaisesRegex(RuntimeError, "has 4 GPUs"):
            t.group_for(self.G, [2], 2)
        with self.assertRaisesRegex(RuntimeError, "expected one leased leader"):
            t.group_for(self.G, [2, 3], 4)


class LeaseTest(unittest.TestCase):
    """Real flocks in a private lock dir with synthetic GPU ids."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.env = dict(os.environ, KERNEL_EXTRACT_LOCK_DIR=self.tmp.name, GEAK_GPU_REQUIRE_IDLE="0")
        base = 1_000_000 + os.getpid() * 4
        self.ids = [base, base + 1, base + 2, base + 3]
        # Scoped: restores the caller's KERNEL_EXTRACT_LOCK_DIR and does not leak the idle bypass.
        env = mock.patch.dict(os.environ, KERNEL_EXTRACT_LOCK_DIR=self.tmp.name, GEAK_GPU_REQUIRE_IDLE="0")
        env.start()
        self.addCleanup(env.stop)

    def _hold(self, gpu):
        """A foreign single-GPU holder of `gpu` (same file naming as gpu_lock.sh)."""
        code = ("import fcntl,os,sys,time;fd=os.open(sys.argv[1],os.O_WRONLY|os.O_CREAT);"
                "fcntl.flock(fd,fcntl.LOCK_EX);print('held',flush=True);time.sleep(30)")
        p = subprocess.Popen([sys.executable, "-c", code, os.path.join(self.tmp.name, f"gpu_{gpu}.lock")],
                             stdout=subprocess.PIPE, text=True)
        self.assertEqual(p.stdout.readline().strip(), "held")
        self.addCleanup(p.kill)
        return p

    def test_members_are_exclusive_and_released(self):
        lease = t.GroupLease(self.ids[1:], wait_s=2).acquire()
        with self.assertRaises(TimeoutError):
            t.GroupLease([self.ids[2]], wait_s=0.5).acquire()
        lease.release()
        t.GroupLease([self.ids[2]], wait_s=0.5).acquire().release()

    def test_waits_for_a_busy_member_then_times_out_cleanly(self):
        holder = self._hold(self.ids[3])
        t0 = time.monotonic()
        with self.assertRaises(TimeoutError):
            t.GroupLease(self.ids[1:], wait_s=0.6).acquire()
        self.assertGreaterEqual(time.monotonic() - t0, 0.5)
        # The members taken before the busy one were given back.
        t.GroupLease(self.ids[1:3], wait_s=0.5).acquire().release()
        holder.kill()

    def test_cli_widens_visible_devices(self):
        task = Path(self.tmp.name) / "task"
        task.mkdir()
        groups = f"{self.ids[0]}+{self.ids[1]}"
        (task / "meta.json").write_text(f'{{"tp": 2, "tp_groups": "{groups}"}}')
        env = dict(self.env, HIP_VISIBLE_DEVICES=str(self.ids[0]))
        out = subprocess.run([sys.executable, str(Path(t.__file__)), "--task", str(task), "--",
                              sys.executable, "-c", "import os;print(os.environ['HIP_VISIBLE_DEVICES'])"],
                             env=env, capture_output=True, text=True, check=True).stdout.strip()
        self.assertEqual(out, f"{self.ids[0]},{self.ids[1]}")


if __name__ == "__main__":
    unittest.main()
