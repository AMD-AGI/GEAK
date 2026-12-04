"""CPU tests of frameworks.installed_packages / hip_version (V1: what a Freeze records in meta.framework.packages)."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

import frameworks as FW  # noqa: E402


class InstalledPackagesTest(unittest.TestCase):
    def test_shape_and_dist_fallback(self):
        vers = {"amd-aiter": "0.1.26.dev144+g285579b62.d20261126", "triton": "3.7.0+amd.rocm7.2.0.git89002410",
                "torch": "2.9.1+rocm7.2.0.lw.git7e1940d4"}
        with mock.patch.object(FW, "_dist_version", vers.get), \
                mock.patch.object(FW, "_package_checkout", lambda m: "/sgl-workspace/aiter" if m == "aiter" else None), \
                mock.patch.object(FW, "_git_head", lambda p: "285579b6211b0da30f35b91a890c29c823597cd1"):
            got = FW.installed_packages()
        self.assertEqual(got, {
            "aiter": {"dist": "amd-aiter", "version": vers["amd-aiter"],
                      "commit": "285579b6211b0da30f35b91a890c29c823597cd1"},
            "triton": {"dist": "triton", "version": vers["triton"], "commit": ""},
            "torch": {"dist": "torch", "version": vers["torch"], "commit": ""}})

    def test_absent_packages_are_left_out(self):
        with mock.patch.object(FW, "_dist_version", {"aiter": "0.1.0"}.get), \
                mock.patch.object(FW, "_package_checkout", lambda m: None):
            self.assertEqual(FW.installed_packages(), {"aiter": {"dist": "aiter", "version": "0.1.0", "commit": ""}})

    def test_git_head_uses_safe_directory(self):
        seen = []

        def run(cmd, **kw):
            seen.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, "285579b6211b0da30f35b91a890c29c823597cd1\n", "")
        with mock.patch.object(subprocess, "run", run):
            self.assertEqual(FW._git_head("/x"), "285579b6211b0da30f35b91a890c29c823597cd1")
        self.assertEqual(seen[0][:3], ["git", "-c", "safe.directory=*"])

    def test_hip_version_from_the_header(self):
        d = tempfile.mkdtemp()
        try:
            os.makedirs(os.path.join(d, "include", "hip"))
            with open(os.path.join(d, "include", "hip", "hip_version.h"), "w") as fh:
                fh.write("#define HIP_VERSION_MAJOR 7\n#define HIP_VERSION_MINOR 15\n#define HIP_VERSION_PATCH 26333\n")
            import importlib.util as U
            with mock.patch.object(U, "find_spec", lambda name: None), mock.patch.dict(os.environ, {"ROCM_PATH": d}):
                self.assertEqual(FW.hip_version(), "7.15.26333")
        finally:
            shutil.rmtree(d)


if __name__ == "__main__":
    unittest.main()
