"""End-to-end layer task on a real TP2 group: vendor, pin, run unittest.py.

Needs 2 GPUs, torch (ROCm), FlyDSL. The GPUs come from ``gpu_test_lease``: ``MK_TEST_GPUS`` if non-empty
(the caller holds them, e.g. with gpu_lock.sh), else the ids of an outer ``gpu_lock.sh group:`` /
``gpu_lock_set.py`` lease, else each class leases 2 idle GPUs through the team lock dir itself (skipped if
none free up within ``MK_TEST_GPU_WAIT`` seconds, default 600 per lease; lower it to skip sooner on a busy
node). Each lease prints a ``[gpu_test_lease]`` line to stderr (GPUs, source, wait; ``pytest -s`` shows it).

    MK_TEST_GPUS=6,7 python3 -m unittest test_mp_harness_gpu   # from layer/tests, 6,7 held by the caller
    bash ../../scripts/gpu_lock.sh group:6,7 -- python3 -m unittest test_mp_harness_gpu
"""

import fcntl
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.join(os.path.dirname(_HERE), "scripts")
_FIXTURE = os.path.join(_HERE, "fixtures", "toy_layer")
sys.path.insert(0, _SCRIPTS)
sys.path.insert(0, _HERE)

import gpu_test_lease  # noqa: E402
import task_scaffold  # noqa: E402

try:
    import torch
    import flydsl  # noqa: F401
    HAVE_GPU = torch.cuda.is_available() and torch.cuda.device_count() >= 2
except Exception:
    HAVE_GPU = False

BROKEN_ADAPTER = '''
from toyfw.layer import ToyLayer as _Base


class MkToyLayer(_Base):
    def forward(self, x, residual):
        return self.partial(x, residual)      # forgets the all-reduce
'''


# The port's harness runs UT-lite tasks only (design v3 5.3): main() builds the live reference through the
# task's synth_ref before any leg. The toy layer computes its reference in cases.py, so its stand-in synth_ref
# reports the reference as present without building anything; every leg and check after that is the real one.
TOY_SYNTH_REF = '''
def build(task, widen=False):
    return {"ok": True, "built": False, "key": "toy", "seconds": 0.0}
'''


@unittest.skipUnless(HAVE_GPU, "needs torch + FlyDSL + 2 GPUs")
class ToyLayerTask(unittest.TestCase):
    SELF_REF = False

    @classmethod
    def setUpClass(cls):
        cls.gpus = gpu_test_lease.lease_for_class(cls, 2)   # physical ids, held until the class is done

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="mk_toy_")
        self.site = os.path.join(self.root, "site")
        self.task = os.path.join(self.root, "task")
        shutil.copytree(os.path.join(_FIXTURE, "toyfw"), os.path.join(self.site, "toyfw"))
        shutil.copytree(os.path.join(_FIXTURE, "task"), self.task)
        if self.SELF_REF:
            path = os.path.join(self.task, "cases.py")
            with open(path) as fh:
                src = fh.read()
            with open(path, "w") as fh:
                fh.write(src.replace('"ref": _ref(args, meta)', '"ref": call(args)'))
        task_scaffold.vendor(self.task)
        meta_path = os.path.join(self.task, "meta.json")
        with open(meta_path) as fh:
            meta = json.load(fh)
        meta.update(ut_mode="lite", input_source="prefix")
        with open(meta_path, "w") as fh:
            json.dump(meta, fh, indent=1)
        with open(os.path.join(self.task, "synth_ref.py"), "w") as fh:
            fh.write(TOY_SYNTH_REF)
        task_scaffold.pin(self.task)
        self.lock_dir = os.path.join(self.root, "locks")
        os.makedirs(self.lock_dir)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def _run(self, *flags, visible=None, extra_env=None, timeout=900):
        env = gpu_test_lease.visible_env(dict(os.environ, PYTHONPATH=self.site, KERNEL_EXTRACT_LOCK_DIR=self.lock_dir),
                                         visible or self.gpus)
        env.pop("MK_TP_GROUPS", None)
        env.update(extra_env or {})
        p = subprocess.run([sys.executable, os.path.join(self.task, "unittest.py"), *flags],
                           env=env, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout + p.stderr

    @staticmethod
    def _line(out, key):
        for ln in out.splitlines():
            if ln.startswith(key):
                return ln[len(key):].strip()
        return None

    def test_candidate_passes_and_is_timed(self):
        code, out = self._run()
        self.assertEqual(code, 0, out[-4000:])
        self.assertIn("CORRECTNESS: PASS", out)
        report = json.loads(self._line(out, "CORRECTNESS_REPORT:"))
        self.assertEqual(set(report), {"rank0", "rank1"})
        for rep in report.values():
            self.assertEqual(rep["independence"], "ok")
            self.assertTrue(rep["sequence"])
        cases = [ln for ln in out.splitlines() if ln.startswith("case m")]
        self.assertEqual(len(cases), 3, out[-2000:])
        gm = self._line(out, "GEAK_GEOMEAN_SPEEDUP:")
        self.assertGreater(float(gm), 0.0)
        receipt = json.loads(self._line(out, "GEAK_TIMING_RECEIPT:"))
        self.assertEqual(set(receipt["cases"]), {"m1", "m7", "m32"})
        self.assertEqual((receipt["version"], receipt["world_size"]), ("geak_timing_receipt/v2", 2))
        for legs in receipt["cases"].values():
            self.assertEqual(len(legs["baseline"]["rank_ms"]), 2)
        noise = json.loads(self._line(out, "BASELINE_NOISE:"))
        self.assertIsNotNone(noise["max_rel_err"])
        self.assertLess(noise["max_rel_err"], noise["tol"])

    def test_missing_allreduce_fails_correctness(self):
        with open(os.path.join(self.task, "kernel_src", "mk_adapter.py"), "w") as fh:
            fh.write(BROKEN_ADAPTER)
        code, out = self._run("--correctness")
        self.assertEqual(code, 1, out[-4000:])
        self.assertIn("CORRECTNESS: FAIL", out)
        # Every native-referenced check catches it, not only the random draws.
        report = json.loads(self._line(out, "CORRECTNESS_REPORT:"))
        for rep in report.values():
            for kind in ("eager", "graph_replay", "sequence"):
                verdicts = [c["correct"] for c in rep[kind] if c.get("case") != "output_independence"]
                self.assertTrue(verdicts and not any(verdicts), (kind, rep[kind]))

    def test_tampered_cases_rejected_before_any_leg(self):
        with open(os.path.join(self.task, "cases.py"), "a") as fh:
            fh.write("\n# edited\n")
        code, out = self._run("--correctness", timeout=120)
        self.assertEqual(code, 1, out[-2000:])
        self.assertIn("INTEGRITY: FAIL cases.py", out)

    def test_leader_only_lease_widens_to_group(self):
        a, b = self.gpus
        code, out = self._run("--correctness", visible=[a],
                              extra_env={"MK_TP_GROUPS": f"{a}+{b}"})
        self.assertEqual(code, 0, out[-4000:])
        self.assertIn("CORRECTNESS: PASS", out)
        path = os.path.join(self.lock_dir, f"gpu_{b}.lock")
        self.assertTrue(os.path.exists(path), "member GPU was never leased")
        fd = os.open(path, os.O_WRONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)   # raises if the lease leaked
        finally:
            os.close(fd)


class SelfRefToyLayerTask(ToyLayerTask):
    """Same task with the refs computed by calling the layer (``"ref": call(args)``).

    In the candidate's own leg such a ref is the candidate's output, so only the native
    recordings of the refs leg can make the checks above fail on a broken adapter.
    """

    SELF_REF = True


if __name__ == "__main__":
    unittest.main()
