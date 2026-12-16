"""The framework-import test classes scope their ``HIP_VISIBLE_DEVICES=""`` to the test (CPU only).

``VllmSparseNamesTest`` / ``VllmReadsTest`` (setUp) and ``SglangReadsTest`` (test body, under the
setUp's ``patch.dict``) hide the GPUs from the framework importers. Their classes skip without vllm /
sglang, so this runs just their ``setUp`` (it imports nothing heavy) and checks ``doCleanups()`` puts
``HIP_VISIBLE_DEVICES`` back. Within a module only this guards it; the conftest net works per module.
"""

import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_frameworks_sglang_image as SGI  # noqa: E402
import test_frameworks_sparse_names as FSN  # noqa: E402
import test_vllm_reads as VR  # noqa: E402

_CLASSES = ((FSN.VllmSparseNamesTest, "test_reads_exist"),
            (VR.VllmReadsTest, "test_every_declared_name_resolves"),
            (SGI.SglangReadsTest, "test_every_name_exists"))


class LeakAScopedTest(unittest.TestCase):
    def _run_setup(self, cls, name):
        case = cls(name)
        case.setUp()
        os.environ.setdefault("HIP_VISIBLE_DEVICES", "")    # what the class's setUp / test body does
        self.assertIn("HIP_VISIBLE_DEVICES", os.environ)
        case.doCleanups()

    def test_unset_stays_unset(self):
        for cls, name in _CLASSES:
            with self.subTest(cls=cls.__name__), mock.patch.dict(os.environ):
                os.environ.pop("HIP_VISIBLE_DEVICES", None)
                self._run_setup(cls, name)
                self.assertNotIn("HIP_VISIBLE_DEVICES", os.environ)

    def test_set_value_is_restored(self):
        for cls, name in _CLASSES:
            with self.subTest(cls=cls.__name__), mock.patch.dict(os.environ, {"HIP_VISIBLE_DEVICES": "2,3"}):
                case = cls(name)
                case.setUp()
                os.environ["HIP_VISIBLE_DEVICES"] = ""
                case.doCleanups()
                self.assertEqual(os.environ.get("HIP_VISIBLE_DEVICES"), "2,3")


if __name__ == "__main__":
    unittest.main()
