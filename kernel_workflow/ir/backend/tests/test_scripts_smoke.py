"""No-GPU smoke for the IR COMMANDMENT wrappers + the IR harness CLI contract.

Every wrapper parses, and every entry point fails closed (a contract token / exit code,
never a traceback): no work dir, no bound capture, a non generated-persistent backend,
direct paired-abba, or the disabled triton_source / diff oracles.
"""
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

_BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_IR = os.path.dirname(_BACKEND)
_SCRIPTS = os.path.join(_IR, "scripts")
_ASM_BACKEND = os.path.join(os.path.dirname(_IR), "asm", "backend")
sys.path.insert(0, _BACKEND)
sys.path.insert(1, _ASM_BACKEND)

import geak_ir_harness as H  # noqa: E402

_BASH = shutil.which("bash")
_ALL_SCRIPTS = ["ir_preprocess.sh", "ir_prepare_capture.sh", "ir_verify.sh"]


def _work(td, capture=None):
    meta = {"lang": "triton", "ir_tier": "ttgir", "kernel": "k", "arch": "gfx942"}
    if capture:
        meta["capture"] = capture
    with open(os.path.join(td, "meta.json"), "w") as f:
        json.dump(meta, f)
    for name in ("ref.co", "kernel.ir"):
        with open(os.path.join(td, name), "w") as f:
            f.write("x")


def _capture(td):
    capture = os.path.join(td, "capture")
    os.mkdir(capture)
    for name in ("capture_complete", "kernel.hsaco"):
        with open(os.path.join(capture, name), "w") as f:
            f.write("x")
    return capture


@unittest.skipUnless(_BASH, "bash not available")
class TestWrappers(unittest.TestCase):
    def _run(self, *args, env=None):
        return subprocess.run([_BASH, os.path.join(_SCRIPTS, args[0]), *args[1:]],
                              capture_output=True, text=True,
                              env={**os.environ, **(env or {})})

    def test_all_scripts_parse(self):
        for s in _ALL_SCRIPTS:
            p = subprocess.run([_BASH, "-n", os.path.join(_SCRIPTS, s)],
                               capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, f"{s} syntax error: {p.stderr}")

    def test_verify_missing_workdir(self):
        p = self._run("ir_verify.sh", "/nonexistent_ws", "--correctness")
        self.assertEqual(p.returncode, 2)
        self.assertIn("FAIL", p.stdout)
        self.assertNotIn("Traceback", p.stdout + p.stderr)

    def test_verify_without_capture_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            _work(td)
            for mode in ("--correctness", "--benchmark", "--full-benchmark", "--formal",
                         "--build-only"):
                p = self._run("ir_verify.sh", td, mode, os.path.join(td, "c.co"),
                              env={"GEAK_CAPTURE_DIR": ""})
                self.assertEqual(p.returncode, 2, mode)
                self.assertIn("synthetic verification is disabled", p.stderr)

    def test_verify_refuses_other_backends_and_oracles(self):
        with tempfile.TemporaryDirectory() as td:
            _work(td, _capture(td))
            p = self._run("ir_verify.sh", td, "--correctness",
                          env={"GEAK_PERF_BACKEND": "kerncap-replay"})
            self.assertEqual(p.returncode, 2)
            self.assertIn("only generated-persistent", p.stderr)
            for args in (("--correctness", "--exploratory"),
                         ("--full-benchmark", "--benchmark-protocol", "paired-abba"),
                         ("--correctness", "--perf-backend", "hip-abi")):
                p = self._run("ir_verify.sh", td, *args)
                self.assertEqual(p.returncode, 2, args)
                self.assertIn("FAIL", p.stdout)

    def test_preprocess_without_capture_aborts(self):
        with tempfile.TemporaryDirectory() as td:
            task = os.path.join(td, "task")
            os.mkdir(task)
            with open(os.path.join(task, "kernel.py"), "w") as f:
                f.write("def warmup():\n    raise SystemExit('must not run')\n")
            p = self._run("ir_preprocess.sh", task, os.path.join(td, "ws"),
                          env={"GEAK_CAPTURE_DIR": ""})
            self.assertEqual(p.returncode, 1)
            self.assertIn("GEAK_IR_BASELINE_FROZEN=0", p.stdout)
            self.assertIn("synthetic inputs are not allowed", p.stderr)
            self.assertFalse(os.path.exists(os.path.join(td, "ws", "meta.json")))

    def test_multilang_task_without_capture_source_aborts_before_lowering(self):
        with tempfile.TemporaryDirectory() as td:
            task = os.path.join(td, "task")
            os.makedirs(os.path.join(task, "src"))
            with open(os.path.join(task, "config.yaml"), "w") as f:
                f.write("source_file_path:\n- src/k.cu\ntask_type: hip2hip\n")
            with open(os.path.join(task, "src", "k.cu"), "w") as f:
                f.write("__global__ void k() {}\n")
            p = self._run("ir_preprocess.sh", task, os.path.join(td, "ws"),
                          env={"GEAK_CAPTURE_DIR": ""})
            self.assertEqual(p.returncode, 1)
            self.assertIn("GEAK_IR_BASELINE_FROZEN=0", p.stdout)
            self.assertIn("lang=hip", p.stderr)
            self.assertIn("synthetic inputs are not allowed", p.stderr)
            self.assertFalse(os.path.exists(os.path.join(td, "ws", "meta.json")))

    def test_invalid_capture_spec_aborts(self):
        with tempfile.TemporaryDirectory() as td:
            task = os.path.join(td, "task")
            os.mkdir(task)
            with open(os.path.join(task, "kernel.py"), "w") as f:
                f.write("def warmup():\n    raise SystemExit('must not run')\n")
            with open(os.path.join(task, "ir_capture.json"), "w") as f:
                json.dump({"application_command": ["python3", "{bogus}"], "kernel_name": "k"}, f)
            p = self._run("ir_preprocess.sh", task, os.path.join(td, "ws"),
                          env={"GEAK_CAPTURE_DIR": ""})
            self.assertEqual(p.returncode, 1)
            self.assertIn("GEAK_IR_BASELINE_FROZEN=0", p.stdout)
            self.assertIn("unknown placeholder", p.stderr)


class TestHarnessCliContract(unittest.TestCase):
    def test_missing_workdir_returns_2(self):
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(io.StringIO()):
            self.assertEqual(H.main(["--correctness", "--work", "/nonexistent_ws"]), 2)
        self.assertIn("FAIL", out.getvalue())

    def test_without_capture_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            _work(td)
            out = io.StringIO()
            with mock.patch.dict(os.environ, {"GEAK_CAPTURE_DIR": ""}), \
                    redirect_stdout(out), redirect_stderr(io.StringIO()):
                rc = H.main(["--correctness", "--work", td])
            self.assertEqual(rc, 2)
            self.assertIn("GEAK_RESULT_INFRA_STATUS=infrastructure_unhealthy", out.getvalue())

    def test_capture_routes_to_shared_generated_session(self):
        with tempfile.TemporaryDirectory() as td:
            capture = os.path.join(td, "capture")
            os.mkdir(capture)
            with open(os.path.join(td, "meta.json"), "w") as f:
                json.dump({"lang": "triton", "kernel": "k", "arch": "gfx942",
                           "capture": capture,
                           "capture_identity_sha256": H.capture_identity(capture)}, f)
            candidate = os.path.join(td, "candidate.co")
            with open(candidate, "wb") as f:
                f.write(b"candidate")
            with mock.patch.object(H, "build_candidate", return_value=(candidate, "triton")), \
                    mock.patch.object(H.A, "run_realcap_session", return_value=0) as session:
                rc = H.main(["--correctness", "--work", td])
            self.assertEqual(rc, 0)
            self.assertEqual(session.call_args.args[0].perf_backend, "generated-persistent")

    def test_unbound_capture_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            capture = os.path.join(td, "capture")
            os.mkdir(capture)
            with open(os.path.join(td, "meta.json"), "w") as f:
                json.dump({"lang": "triton", "kernel": "k", "arch": "gfx942",
                           "capture": capture}, f)
            out, err = io.StringIO(), io.StringIO()
            with mock.patch.object(H.A, "run_realcap_session", return_value=0) as session, \
                    redirect_stdout(out), redirect_stderr(err):
                rc = H.main(["--correctness", "--work", td])
            self.assertEqual(rc, 2)
            self.assertIn("not bound to this workspace", err.getvalue())
            session.assert_not_called()

    def test_ref_capture_mismatch_is_oracle_capture_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            capture = os.path.join(td, "capture")
            os.mkdir(capture)
            with open(os.path.join(capture, "kernel.hsaco"), "wb") as f:
                f.write(b"captured")
            with open(os.path.join(td, "ref.co"), "wb") as f:
                f.write(b"warmup")
            with open(os.path.join(td, "meta.json"), "w") as f:
                json.dump({"lang": "triton", "kernel": "k", "arch": "gfx942",
                           "capture": capture,
                           "capture_identity_sha256": H.capture_identity(capture)}, f)
            out = io.StringIO()
            with mock.patch.object(H.A, "run_realcap_session", return_value=0) as session, \
                    redirect_stdout(out), redirect_stderr(io.StringIO()):
                rc = H.main(["--correctness", "--work", td])
            self.assertEqual(rc, 2)
            self.assertIn("GEAK_RESULT_INFRA_STATUS=oracle_capture_mismatch", out.getvalue())
            session.assert_not_called()

    def test_abi_mismatch_is_rejected_before_the_gpu(self):
        with tempfile.TemporaryDirectory() as td:
            capture = os.path.join(td, "capture")
            os.mkdir(capture)
            for path in (os.path.join(capture, "kernel.hsaco"), os.path.join(td, "ref.co")):
                with open(path, "wb") as f:
                    f.write(b"k0")
            with open(os.path.join(td, "meta.json"), "w") as f:
                json.dump({"lang": "triton", "kernel": "k", "arch": "gfx942",
                           "capture": capture,
                           "capture_identity_sha256": H.capture_identity(capture)}, f)
            candidate = os.path.join(td, "candidate.co")
            out = io.StringIO()
            abi = {"ref": {"k": (80, ())}, "cand": {"k": (88, ())}}
            with mock.patch.object(H, "build_candidate", return_value=(candidate, "triton")), \
                    mock.patch.object(H, "kernarg_abi",
                                      side_effect=lambda p: abi["ref" if p.endswith("ref.co")
                                                                else "cand"]), \
                    mock.patch.object(H.A, "run_realcap_session", return_value=0) as session, \
                    redirect_stdout(out), redirect_stderr(io.StringIO()):
                rc = H.main(["--correctness", "--work", td])
            self.assertEqual(rc, 1)
            self.assertIn("GEAK_RESULT_INFRA_STATUS=abi_mismatch", out.getvalue())
            session.assert_not_called()


if __name__ == "__main__":
    unittest.main()
