"""A-T6c-1: ``contract_stage.py inspect`` names where native sources live (``source_roots``).

Seen twice on GPU (fc_test_v3 T1 04:07 and T6c 2026-11-17): contract agents looking for C++/HIP
sources (custom_all_reduce.cuh, pos_encoding_kernels.cu, ...) ran ``find / -name ...``, which walks the
NFS mounts; one T6c architect lost ~30 min to it. inspect now lists the installed packages (and their
shipped csrc/) and the framework checkout (FRAMEWORK_SRC, whose csrc/ holds the kernels a wheel does not
ship), and the roles say to search only there.
"""
import os
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

import contract_stage as CS  # noqa: E402


class SourceRootsTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="source_roots_")
        self.pkgs = {}
        for name, csrc in (("fw", False), ("kernlib", True)):
            d = os.path.join(self.root, "site", name)
            os.makedirs(os.path.join(d, "csrc") if csrc else d)
            self.pkgs[name] = d
        self.src = os.path.join(self.root, "fw_checkout")
        os.makedirs(os.path.join(self.src, "csrc"))

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def fake_find_spec(self, name):
        d = self.pkgs.get(name)
        return types.SimpleNamespace(submodule_search_locations=[d]) if d else None

    def test_installed_packages_their_csrc_and_the_framework_checkout(self):
        with mock.patch.object(CS, "SOURCE_PACKAGES", ("kernlib", "absent")), \
                mock.patch.object(CS.importlib.util, "find_spec", side_effect=self.fake_find_spec):
            r = CS._source_roots("fw.models.m:Layer.forward", self.src)
        self.assertEqual(list(r["packages"]), ["fw", "kernlib"])
        self.assertEqual(r["packages"]["fw"], {"dir": self.pkgs["fw"], "csrc": None})
        self.assertEqual(r["packages"]["kernlib"]["csrc"], os.path.join(self.pkgs["kernlib"], "csrc"))
        self.assertEqual(r["framework_src"], {"dir": self.src, "csrc": os.path.join(self.src, "csrc")})

    def test_no_checkout_no_entry(self):
        with mock.patch.object(CS.importlib.util, "find_spec", return_value=None):
            r = CS._source_roots(None, "")
            self.assertEqual(r, {"packages": {}})
            self.assertNotIn("framework_src", CS._source_roots(None, os.path.join(self.root, "missing")))

    def test_inspect_reports_them_with_framework_src_from_the_environment(self):
        class FakeSession:
            def __init__(self, task):
                self.task, self.tp, self.n_steps = task, 1, 1
                self.meta = {"target_callable": "fw.models.m:Layer.forward", "numerics": {}}

            def io(self, rank):
                return {"steps": [{}], "layer": "l"}
        with mock.patch.object(CS, "Session", FakeSession), \
                mock.patch.object(CS, "SOURCE_PACKAGES", ()), \
                mock.patch.object(CS.importlib.util, "find_spec", side_effect=self.fake_find_spec), \
                mock.patch.dict(os.environ, {"FRAMEWORK_SRC": self.src}):
            r = CS.cmd_inspect(self.root)
        self.assertEqual(r["source_roots"]["packages"]["fw"]["dir"], self.pkgs["fw"])
        self.assertEqual(r["source_roots"]["framework_src"]["dir"], self.src)


if __name__ == "__main__":
    unittest.main()
