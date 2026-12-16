"""CPU tests: the upstream GEAK files a layer task vendors / is byte-checked against are found in this checkout.

The workflow lives at ``<GEAK>/kernel_workflow/layer``; the upstream harness (``harness_lib.py``, ``leg_runner.py``,
``overlay_setup.py``) is ``<GEAK>/e2e_workflow/scripts`` and the GPU lock ``<GEAK>/kernel_workflow/scripts``.
task_scaffold copies the former into every task; verify_freeze checks a task's copies are byte-identical to them.
"""

import os
import shutil
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_LAYER = os.path.dirname(_HERE)                                   # <GEAK>/kernel_workflow/layer
_GEAK = os.path.dirname(os.path.dirname(_LAYER))
sys.path.insert(0, os.path.join(_LAYER, "scripts"))

import task_scaffold as TS  # noqa: E402
import verify_freeze as VF  # noqa: E402

E2E = os.path.join(_GEAK, "e2e_workflow", "scripts")


def _same(a, b):
    return os.path.realpath(a) == os.path.realpath(b)


class GeakRootTest(unittest.TestCase):
    def test_root_is_the_geak_checkout(self):
        for rel in ("e2e_workflow/scripts", "kernel_workflow/scripts/gpu_lock.sh", "kernel_workflow/layer/scripts"):
            self.assertTrue(os.path.exists(os.path.join(_GEAK, rel)), rel)


class TaskScaffoldPathsTest(unittest.TestCase):
    def test_upstream_harness_files(self):
        self.assertTrue(_same(TS._E2E, E2E), TS._E2E)
        src = TS.e2e_sources()
        self.assertEqual(sorted(src), sorted(TS.E2E_FILES))
        for name, path in src.items():
            self.assertTrue(os.path.isfile(path), path)
            self.assertTrue(_same(path, os.path.join(E2E, name)), path)

    def test_runtime_package(self):
        self.assertTrue(_same(TS._RUNTIME, os.path.join(_LAYER, "runtime", "mk_runtime")))
        self.assertTrue(os.path.isdir(TS._RUNTIME))

    def test_missing_upstream_file_fails_loudly(self):
        d = tempfile.mkdtemp()
        saved = TS._E2E
        try:
            TS._E2E = d
            with self.assertRaises(SystemExit) as cm:
                TS.vendor(os.path.join(d, "t"), runtime=False)
            self.assertIn("harness_lib.py", str(cm.exception))
            self.assertFalse(os.path.exists(os.path.join(d, "t")))
        finally:
            TS._E2E = saved
            shutil.rmtree(d)

    def test_vendored_copies_are_the_upstream_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            t = TS.vendor(os.path.join(d, "t"), runtime=False)
            for name in TS.E2E_FILES:
                with open(os.path.join(t, name), "rb") as a, open(os.path.join(E2E, name), "rb") as b:
                    self.assertEqual(a.read(), b.read(), name)


class VerifyFreezePathsTest(unittest.TestCase):
    def test_canonical_upstream_files(self):
        for name in TS.E2E_FILES:
            self.assertTrue(_same(VF.CANONICAL[name], os.path.join(E2E, name)), VF.CANONICAL[name])
            self.assertTrue(os.path.isfile(VF.CANONICAL[name]), name)
        for name, path in VF.CANONICAL.items():
            self.assertTrue(os.path.isfile(path), path)

    def test_check_harness_compares_against_upstream(self):
        with tempfile.TemporaryDirectory() as d:
            t = TS.vendor(os.path.join(d, "t"), runtime=False, ut_mode="lite")
            rep = VF.Report()
            VF.check_harness(t, rep, {})
            self.assertEqual(rep.errors, [])
            with open(os.path.join(t, "leg_runner.py"), "a") as fh:
                fh.write("\n# edited\n")
            rep = VF.Report()
            VF.check_harness(t, rep, {})
            self.assertEqual(rep.errors, [f"vendored leg_runner.py differs from {VF.CANONICAL['leg_runner.py']} "
                                          "(edited, or vendored from another version)"])


class TestHelperPathsTest(unittest.TestCase):
    def test_multicache_replay_harness_lib(self):
        import test_multicache_replay as T
        self.assertTrue(any(os.path.isfile(p) and _same(p, os.path.join(E2E, "harness_lib.py"))
                            for p in T._HARNESS_LIB), T._HARNESS_LIB)


if __name__ == "__main__":
    unittest.main()
