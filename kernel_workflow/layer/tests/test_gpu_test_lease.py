"""gpu_test_lease: GPU selection for the multi-GPU tests (CPU only: temp lock dir, fake idle checker)."""

import fcntl
import io
import os
import re
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gpu_test_lease as L  # noqa: E402

_GPU_LOCK_SH = Path(__file__).resolve().parents[2] / "scripts" / "gpu_lock.sh"


def _locked(path):
    """True if another open file description holds an exclusive flock on ``path``."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)
    return False


class SelectionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.locks = os.path.join(self.tmp.name, "locks")

    def env(self, **kw):
        return dict({"KERNEL_EXTRACT_LOCK_DIR": self.locks, "MK_TEST_GPU_WAIT": "0.3"}, **kw)

    def lease(self, n=2, *, env, count=8, idle=lambda g: True):
        lease = L.GpuTestLease(n, env=env, visible_count=lambda: count, idle_checker=idle, poll_s=0.02)
        self.addCleanup(lease.release)
        return lease

    def test_defaults_match_gpu_lock_sh(self):
        src = _GPU_LOCK_SH.read_text()
        self.assertIn('LOCK_DIR="${KERNEL_EXTRACT_LOCK_DIR:-%s}"' % L.DEFAULT_LOCK_DIR, src)
        self.assertIn("${GEAK_GPU_MAX_BUSY_PCT:-%d}" % L.DEFAULT_MAX_BUSY_PCT, src)
        self.assertIn("${GEAK_GPU_MAX_VRAM_MB:-%d}" % L.DEFAULT_MAX_VRAM_MB, src)
        self.assertTrue(re.search(r'GEAK_GPU_REQUIRE_IDLE:-1\}" = "1"', src))

    def test_explicit_ids_are_used_without_locking(self):
        lease = self.lease(env=self.env(MK_TEST_GPUS=" 6, 7 ,5"))
        self.assertEqual(lease.acquire(), ["6", "7"])
        self.assertEqual(lease.source, "MK_TEST_GPUS")
        self.assertFalse(os.path.exists(self.locks))       # the caller holds them

    def test_explicit_too_few_skips(self):
        with self.assertRaisesRegex(unittest.SkipTest, "needs 2 GPUs; MK_TEST_GPUS gives 1"):
            self.lease(env=self.env(MK_TEST_GPUS="6")).acquire()

    def test_empty_mk_test_gpus_is_unset(self):
        for env in (self.env(MK_TEST_GPUS=""), self.env(MK_TEST_GPUS=" , "), self.env()):
            lease = self.lease(env=env, count=4)
            self.assertEqual(lease.acquire(), ["0", "1"], env)
            self.assertEqual(lease.source, "self-lease")
            lease.release()

    def test_outer_lease_ids(self):
        lease = self.lease(env=self.env(GEAK_GPU_LEASE_ACTIVE="1", GEAK_GPU_LEASE_IDS="4,5,6,7",
                                        HIP_VISIBLE_DEVICES="4,5,6,7", MK_TEST_GPUS=""))
        self.assertEqual(lease.acquire(), ["4", "5"])
        self.assertEqual(lease.source, "outer lease")
        self.assertFalse(os.path.exists(self.locks))       # no nested lease
        lease = self.lease(env=self.env(GEAK_GPU_LEASE_ACTIVE="1", HIP_VISIBLE_DEVICES="2,3"))
        self.assertEqual(lease.acquire(), ["2", "3"])
        with self.assertRaisesRegex(unittest.SkipTest, "outer gpu_lock.sh lease gives 1"):
            self.lease(env=self.env(GEAK_GPU_LEASE_ACTIVE="1", GEAK_GPU_LEASE_IDS="4")).acquire()

    def _hold(self, *gpus):
        os.makedirs(self.locks, exist_ok=True)
        for g in gpus:
            fd = os.open(os.path.join(self.locks, f"gpu_{g}.lock"), os.O_WRONLY | os.O_CREAT)
            self.addCleanup(os.close, fd)
            fcntl.flock(fd, fcntl.LOCK_EX)

    def test_gpu_lock_set_marker_is_an_outer_lease(self):
        """gpu_lock_set.py 2,3 holds gpu_2/gpu_3 in its nested gpu_lock.sh wrappers and exports
        HIP_VISIBLE_DEVICES=2,3 GEAK_GPU_LOCKED_SET=2,3: use them directly, never wait on the parent's flocks."""
        self._hold(2, 3)
        env = self.env(GEAK_GPU_LOCKED_SET="2,3", HIP_VISIBLE_DEVICES="2,3", MK_TEST_GPU_WAIT="30")
        lease = self.lease(env=env, idle=lambda g: False)    # a self-lease would wait and skip
        t0 = time.monotonic()
        self.assertEqual(lease.acquire(), ["2", "3"])
        self.assertLess(time.monotonic() - t0, 5)
        self.assertEqual(lease.source, "outer lease")
        self.assertIsNone(lease.lease)
        lease.release()
        self.assertTrue(_locked(os.path.join(self.locks, "gpu_2.lock")))   # still the parent's
        with self.assertRaisesRegex(unittest.SkipTest, "GEAK_GPU_LOCKED_SET\\) gives 1"):
            self.lease(env=self.env(GEAK_GPU_LOCKED_SET="2", HIP_VISIBLE_DEVICES="2")).acquire()
        # MK_TEST_GPUS still wins; an empty marker is no lease
        self.assertEqual(self.lease(env=self.env(GEAK_GPU_LOCKED_SET="2,3", MK_TEST_GPUS="6,7")).acquire(),
                         ["6", "7"])
        lease = self.lease(env=self.env(GEAK_GPU_LOCKED_SET=""), count=6)
        self.assertEqual(lease.acquire(), ["0", "1"])
        self.assertEqual(lease.source, "self-lease")

    def test_rocr_visible_devices_skips_the_self_lease(self):
        for extra in ({}, {"HIP_VISIBLE_DEVICES": "0,1"}):
            with self.assertRaisesRegex(unittest.SkipTest, "ROCR_VISIBLE_DEVICES.*set MK_TEST_GPUS"):
                self.lease(env=self.env(ROCR_VISIBLE_DEVICES="4,5", **extra), count=4).acquire()
        self.assertFalse(os.path.exists(self.locks))
        # higher-priority rules are unaffected; an empty ROCR mask is no mask
        self.assertEqual(self.lease(env=self.env(ROCR_VISIBLE_DEVICES="4,5", MK_TEST_GPUS="4,5")).acquire(),
                         ["4", "5"])
        self.assertEqual(self.lease(env=self.env(ROCR_VISIBLE_DEVICES="4,5", GEAK_GPU_LOCKED_SET="0,1")).acquire(),
                         ["0", "1"])
        self.assertEqual(self.lease(env=self.env(ROCR_VISIBLE_DEVICES="4,5", GEAK_GPU_LEASE_ACTIVE="1",
                                                 GEAK_GPU_LEASE_IDS="0,1")).acquire(), ["0", "1"])
        self.assertEqual(self.lease(env=self.env(ROCR_VISIBLE_DEVICES=""), count=4).acquire(), ["0", "1"])

    def test_every_acquire_prints_a_lease_note(self):
        cases = ((self.env(MK_TEST_GPUS="6,7"), "using GPUs 6,7 (source: MK_TEST_GPUS, waited "),
                 (self.env(GEAK_GPU_LOCKED_SET="2,3"), "using GPUs 2,3 (source: outer lease, waited "),
                 (self.env(), "using GPUs 0,1 (source: self-lease, waited "))
        for env, want in cases:
            err = io.StringIO()
            with mock.patch.object(sys, "stderr", err):
                lease = self.lease(env=env, count=4)
                lease.acquire()
            lease.release()
            self.assertIn("[gpu_test_lease] " + want, err.getvalue())
        err = io.StringIO()
        with mock.patch.object(sys, "stderr", err), self.assertRaises(unittest.SkipTest):
            self.lease(env=self.env(MK_TEST_GPUS="6")).acquire()
        self.assertIn("[gpu_test_lease] no 2 GPUs (source: MK_TEST_GPUS, waited ", err.getvalue())

    def test_amd_smi_device_map_is_cached_per_process(self):
        calls = []

        class FakeGl:
            @staticmethod
            def discover_amd_smi_device_map():
                calls.append(1)
                return {0: Path("/x/0"), 1: Path("/x/1")}

        self.addCleanup(setattr, L, "_DEVICE_MAP", L._DEVICE_MAP)
        L._DEVICE_MAP = None
        first = L._cached_device_map(FakeGl)
        self.assertEqual(L._cached_device_map(FakeGl), first)
        self.assertEqual(len(calls), 1)

    def test_self_lease_holds_team_locks_until_release(self):
        lease = self.lease(env=self.env(), count=4, idle=lambda g: g != 0)   # GPU 0 busy
        self.assertEqual(lease.acquire(), ["1", "2"])
        for g, held in ((0, False), (1, True), (2, True), (3, False)):
            self.assertEqual(_locked(os.path.join(self.locks, f"gpu_{g}.lock")), held, g)
        lease.release()
        lease.release()                                     # idempotent
        self.assertFalse(_locked(os.path.join(self.locks, "gpu_1.lock")))

    def test_self_lease_skips_locked_gpus(self):
        os.makedirs(self.locks)
        fd = os.open(os.path.join(self.locks, "gpu_0.lock"), os.O_WRONLY | os.O_CREAT)
        self.addCleanup(os.close, fd)
        fcntl.flock(fd, fcntl.LOCK_EX)
        self.assertEqual(self.lease(env=self.env(), count=3).acquire(), ["1", "2"])

    def test_visible_list_gives_physical_ids(self):
        lease = self.lease(env=self.env(HIP_VISIBLE_DEVICES="4,5,6"), count=99)
        self.assertEqual(lease.acquire(), ["4", "5"])
        self.assertTrue(_locked(os.path.join(self.locks, "gpu_4.lock")))

    def test_cuda_visible_devices_is_the_fallback_visible_set(self):
        lease = self.lease(env=self.env(CUDA_VISIBLE_DEVICES="5,6"), count=99)
        self.assertEqual(lease.acquire(), ["5", "6"])
        lease.release()
        lease = self.lease(env=self.env(HIP_VISIBLE_DEVICES="1,2", CUDA_VISIBLE_DEVICES="5,6"), count=99)
        self.assertEqual(lease.acquire(), ["1", "2"])          # HIP wins
        with self.assertRaisesRegex(unittest.SkipTest, "CUDA_VISIBLE_DEVICES is empty"):
            self.lease(env=self.env(CUDA_VISIBLE_DEVICES=""), count=8).acquire()

    def test_visible_env_sets_hip_and_drops_cuda(self):
        env = {"HIP_VISIBLE_DEVICES": "0,1,2,3", "CUDA_VISIBLE_DEVICES": "0,1,2,3", "X": "1"}
        self.assertIs(L.visible_env(env, ["2", "3"]), env)
        self.assertEqual(env, {"HIP_VISIBLE_DEVICES": "2,3", "X": "1"})

    def test_allowed_fence(self):
        lease = self.lease(env=self.env(GEAK_GPU_ALLOWED="2,5,7"), count=8)
        self.assertEqual(lease.acquire(), ["2", "5"])
        with self.assertRaisesRegex(unittest.SkipTest, "GEAK_GPU_ALLOWED"):
            self.lease(env=self.env(GEAK_GPU_ALLOWED="1,9"), count=4).acquire()

    def test_timeout_skips(self):
        os.makedirs(self.locks)
        for g in (0, 1):
            fd = os.open(os.path.join(self.locks, f"gpu_{g}.lock"), os.O_WRONLY | os.O_CREAT)
            self.addCleanup(os.close, fd)
            fcntl.flock(fd, fcntl.LOCK_EX)
        lease = self.lease(env=self.env(), count=3)          # only GPU 2 is free
        with self.assertRaisesRegex(unittest.SkipTest, "GPUs busy"):
            lease.acquire()
        self.assertFalse(_locked(os.path.join(self.locks, "gpu_2.lock")))   # nothing kept on timeout

    def test_busy_gpus_time_out_to_skip(self):
        with self.assertRaisesRegex(unittest.SkipTest, "GPUs busy"):
            self.lease(env=self.env(), count=4, idle=lambda g: False).acquire()

    def test_fewer_visible_than_needed_skips(self):
        with self.assertRaisesRegex(unittest.SkipTest, "needs 2 GPUs; the visible set gives 1"):
            self.lease(env=self.env(), count=1).acquire()
        with self.assertRaisesRegex(unittest.SkipTest, "needs 2 GPUs"):
            self.lease(env=self.env(), count=0).acquire()
        with self.assertRaisesRegex(unittest.SkipTest, "HIP_VISIBLE_DEVICES is empty"):
            self.lease(env=self.env(HIP_VISIBLE_DEVICES=""), count=8).acquire()
        with self.assertRaisesRegex(unittest.SkipTest, "needs 2 GPUs; HIP_VISIBLE_DEVICES gives 1"):
            self.lease(env=self.env(HIP_VISIBLE_DEVICES="3"), count=8).acquire()
        with self.assertRaisesRegex(unittest.SkipTest, "not physical GPU ids"):
            self.lease(env=self.env(HIP_VISIBLE_DEVICES="GPU-abc,GPU-def"), count=8).acquire()

    def test_idle_check_needs_resolvable_devices(self):
        lease = L.GpuTestLease(2, env=self.env(), visible_count=lambda: 4, device_map={}, poll_s=0.02)
        with self.assertRaisesRegex(unittest.SkipTest, "cannot resolve sysfs devices"):
            lease.acquire()
        lease = L.GpuTestLease(2, env=self.env(GEAK_GPU_REQUIRE_IDLE="0"), visible_count=lambda: 4,
                               device_map={}, poll_s=0.02)
        self.addCleanup(lease.release)
        self.assertEqual(lease.acquire(), ["0", "1"])        # idle check off, as gpu_lock.sh

    def test_sysfs_idle_check_uses_gpu_lock_thresholds(self):
        devs = {}
        for g, (busy, vram_mb) in enumerate(((0, 300), (6, 0), (0, 1025), (5, 1024), (0, 0))):
            d = Path(self.tmp.name, f"dev{g}")
            d.mkdir()
            (d / "gpu_busy_percent").write_text(str(busy))
            (d / "mem_info_vram_used").write_text(str(vram_mb * 1048576))
            devs[g] = d
        lease = L.GpuTestLease(2, env=self.env(), visible_count=lambda: 5, device_map=devs, poll_s=0.02)
        self.addCleanup(lease.release)
        self.assertEqual(lease.acquire(), ["0", "3"])        # 1: busy 6% > 5, 2: 1025 MB > 1024

    def test_lease_for_class_releases_in_class_cleanup(self):
        env = self.env()

        class Holder(unittest.TestCase):
            pass

        ids = L.lease_for_class(Holder, 2, env=env, visible_count=lambda: 2, idle_checker=None)
        self.assertEqual(ids, ["0", "1"])
        self.assertTrue(_locked(os.path.join(self.locks, "gpu_0.lock")))
        Holder.doClassCleanups()
        self.assertFalse(_locked(os.path.join(self.locks, "gpu_0.lock")))


if __name__ == "__main__":
    unittest.main()
