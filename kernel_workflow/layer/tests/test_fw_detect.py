"""CPU tests of fw_detect.py (fw_port A, DESIGN.md §1.1) and its wiring into freeze_layer init / freeze_plan."""

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.join(os.path.dirname(_HERE), "scripts")
sys.path.insert(0, _SCRIPTS)

import freeze_layer as FL  # noqa: E402
import fw_detect as FD  # noqa: E402


def _dists(**have):
    return lambda dist: have.get(dist)


class DetectTest(unittest.TestCase):
    def test_nothing_installed(self):
        rec = FD.detect(dist_version=_dists(), packages=False)
        self.assertIsNone(rec["name"])
        self.assertEqual(rec["installed"], [])
        self.assertFalse(rec["ambiguous"])
        self.assertEqual(rec["schema"], "mk.detect/1")

    def test_vllm_identity_from_the_wheel(self):
        with mock.patch.object(FD, "_package_dir", return_value=None), \
                mock.patch.dict(os.environ, {"IMAGE_DIGEST": "sha256:abc"}):
            rec = FD.detect(dist_version=_dists(vllm="0.34.1rc1.dev173+g5aea30579.rocm100"), packages=False)
        self.assertEqual(rec["name"], "vllm")
        self.assertEqual(rec["commit"], "5aea30579")
        self.assertEqual(rec["src_commit"], "5aea30579")
        self.assertIn("+g hash", rec["src_commit_source"])
        self.assertEqual(rec["image_digest"], "sha256:abc")
        self.assertEqual(rec["eager_flags"], ["--enforce-eager"])
        self.assertIn(rec["launcher"][0], ("vllm", "python3"))

    def test_src_commit_precedence(self):
        heads = {"/src": "f" * 40, "/pkg": "e" * 40}
        gh = heads.get
        self.assertEqual(FD.source_commit("x", "1+gabcdef1", "c" * 40, "/src", gh, lambda m: "/pkg")[1], "--src-commit")
        self.assertEqual(FD.source_commit("x", "1+gabcdef1", None, "/src", gh, lambda m: "/pkg")[0], "f" * 40)
        self.assertEqual(FD.source_commit("x", "1+gabcdef1", None, None, gh, lambda m: "/pkg")[0], "e" * 40)
        self.assertEqual(FD.source_commit("x", "1+gabcdef1", None, None, gh, lambda m: None)[0], "abcdef1")
        self.assertEqual(FD.source_commit("x", "1.0", None, None, gh, lambda m: None), ("", "unknown"))

    def test_same_strings_as_framework_compat(self):
        import framework_compat as FC
        self.assertEqual(FD.source_commit("zz_none", "0.5+g1234567", None, None),
                         FC.source_commit("zz_none", "0.5+g1234567", None, None))

    def test_both_installed_is_ambiguous(self):
        with mock.patch.object(FD, "eager_flags", return_value=([], "")):
            rec = FD.detect(dist_version=_dists(vllm="1.0", sglang="0.5"), packages=False)
        self.assertTrue(rec["ambiguous"])
        self.assertEqual(rec["installed"], ["vllm", "sglang"])
        with self.assertRaises(SystemExit):
            FD.resolve_name("", det=rec)
        self.assertEqual(FD.resolve_name("sglang", det=rec), "sglang")

    def test_enabled(self):
        self.assertTrue(FD.enabled({}))
        for v in ("off", "0", "false", "OFF"):
            self.assertFalse(FD.enabled({"MK_FW_DETECT": v}))


class ResolveNameTest(unittest.TestCase):
    DET = {"name": "vllm", "version": "0.32", "installed": ["vllm"], "ambiguous": False}

    def test_explicit_wins_when_it_agrees(self):
        self.assertEqual(FD.resolve_name("vllm", det=self.DET), "vllm")
        self.assertEqual(FD.resolve_name("", "vllm", det=self.DET), "vllm")

    def test_disagreement_is_exit_2(self):
        with self.assertRaises(SystemExit) as cm:
            FD.resolve_name("sglang", det=self.DET)
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("this image runs vllm", str(cm.exception))
        with self.assertRaises(SystemExit):
            FD.resolve_name("", "sglang", det=self.DET)     # --framework-info name counts as explicit

    def test_detected_when_nothing_given(self):
        self.assertEqual(FD.resolve_name("", det={"name": "sglang", "installed": ["sglang"]}), "sglang")
        self.assertEqual(FD.resolve_name("", det={"name": None}), "vllm")
        self.assertEqual(FD.resolve_name("", det=None, default=""), "")
        self.assertEqual(FD.resolve_name("sglang", det=None), "sglang")      # detection off: no check


class InitWiringTest(unittest.TestCase):
    INIT = ["init", "--kind", "k", "--target", "m:C", "--index", "1", "--layer-indices", "1", "--model", "/m",
            "--tp", "1", "--tp-groups", "0", "--gpu-pool", "0", "--contexts", "1024", "--gpu-lock", "/bin/true"]

    def setUp(self):
        self.task = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.task)

    def _init(self, det, *extra, env=None):
        err = io.StringIO()
        with mock.patch.object(FD, "detect", return_value=det), mock.patch.dict(os.environ, env or {}), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            try:
                rc = FL.main(self.INIT + ["--task", self.task] + list(extra) + ["--", "--enforce-eager"])
            except SystemExit as exc:
                rc = exc.code
        return rc, err.getvalue()

    def _spec(self):
        return json.load(open(os.path.join(self.task, "freeze_spec.json")))

    def test_detection_is_recorded_and_meta_framework_untouched(self):
        det = {"schema": "mk.detect/1", "name": "vllm", "version": "9.9", "installed": ["vllm"], "ambiguous": False}
        fw = {"name": "vllm", "commit": "abc", "image_digest": "sha256:x", "version": "9.9", "packages": {}}
        rc, err = self._init(det, "--framework-info", json.dumps(fw))
        self.assertEqual(rc, 0, err)
        self.assertEqual(json.load(open(os.path.join(self.task, "probe", "detect.json")))["name"], "vllm")
        self.assertEqual(self._spec()["framework"], fw)

    def test_explicit_framework_the_image_does_not_run_is_refused(self):
        det = {"name": "vllm", "version": "9.9", "installed": ["vllm"], "ambiguous": False}
        rc, err = self._init(det, "--framework", "sglang")
        self.assertEqual(rc, 2)
        self.assertFalse(os.path.exists(os.path.join(self.task, "freeze_spec.json")))

    def test_no_framework_given_takes_the_detected_one(self):
        det = {"name": "sglang", "version": "0.5", "installed": ["sglang"], "ambiguous": False}
        rc, err = self._init(det)
        self.assertEqual(rc, 0, err)
        self.assertEqual(self._spec()["framework"]["name"], "sglang")

    def test_detection_off_is_the_old_behaviour(self):
        det = {"name": "vllm", "version": "9.9", "installed": ["vllm"], "ambiguous": False}
        rc, err = self._init(det, "--framework", "sglang", env={"MK_FW_DETECT": "off"})
        self.assertEqual(rc, 0, err)
        self.assertEqual(self._spec()["framework"], {"name": "sglang"})
        self.assertFalse(os.path.exists(os.path.join(self.task, "probe", "detect.json")))


if __name__ == "__main__":
    unittest.main()
