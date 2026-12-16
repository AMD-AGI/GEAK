"""End-to-end ``meta.perf_baseline`` (design §6.3, D6) on a real TP2 group, with the toy layer.

A lite toy layer task is synthesized from ``fixtures/toy_layer`` (vendored + pinned; ``synth_ref.py`` is a stub
because the toy's references come from its cases.py). Its installed kernel_src/ is a deliberately slow but correct
seed (the toy layer's math repeated); ``fuse_gate.py optimize-task`` turns it into an Optimize task dir whose
kernel_src/ then gets a fast candidate. Pure torch adapters: no FlyDSL needed.

  * native baseline (no marker): output as before, the receipt has no perf_baseline;
  * seed baseline: correctness still PASSES against native, speedup = seed_ms / candidate_ms is clearly > 1,
    the PERF_BASELINE line and the receipt carry the seed's sha256, the frozen task is never written;
  * seed vs itself (the lane's starting point) is ~1;
  * an edited seed_src/ is refused before any leg.

Needs torch (ROCm/CUDA) and 2 GPUs. ``MK_TEST_GPUS`` picks them (default "0,1"; the first two are used):

    MK_TEST_GPUS=0,1 python3 -m unittest -v test_perf_baseline_gpu     # from layer/tests
"""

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

import task_scaffold  # noqa: E402
from test_optimize_task import snapshot  # noqa: E402

try:
    import torch
    HAVE_GPU = torch.cuda.is_available() and torch.cuda.device_count() >= 2
except Exception:
    HAVE_GPU = False

GPUS = [g.strip() for g in os.environ.get("MK_TEST_GPUS", "0,1").split(",") if g.strip()]

STUB_SYNTH_REF = '''"""Toy stand-in for the lite reference generator: the toy task's references come from its cases.py."""


def build(task, widen=False):
    return {"ok": True, "built": False, "key": "toy", "seconds": 0.0}
'''

# The fused seed: correct (the toy layer's own math) but REPEAT times the work, all inside the captured graph.
SLOW_SEED = '''import torch.distributed as dist

from toyfw.layer import ToyLayer as _Base

REPEAT = 16


class MkToyLayer(_Base):
    def forward(self, x, residual):
        for _ in range(REPEAT):
            part, res = self.partial(x, residual)
        dist.all_reduce(part)
        return part, res
'''

FAST_CANDIDATE = '''from toyfw.layer import ToyLayer as _Base


class MkToyLayer(_Base):
    def forward(self, x, residual):
        return super().forward(x, residual)
'''


@unittest.skipUnless(HAVE_GPU and len(GPUS) >= 2, "needs torch + 2 GPUs (MK_TEST_GPUS)")
class PerfBaselineGpuTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="mk_pb_gpu_")
        self.site = os.path.join(self.root, "site")
        self.task = os.path.join(self.root, "frozen", "toy")
        self.out = os.path.join(self.root, "eval", "optimize", "toy", "task")
        shutil.copytree(os.path.join(_FIXTURE, "toyfw"), os.path.join(self.site, "toyfw"))
        os.makedirs(os.path.join(self.task, "kernel_src"))
        shutil.copy2(os.path.join(_FIXTURE, "task", "cases.py"), self.task)
        with open(os.path.join(_FIXTURE, "task", "meta.json")) as fh:
            meta = json.load(fh)
        meta.update(ut_mode="lite", input_source="prefix", layer_kind="toy")
        with open(os.path.join(self.task, "meta.json"), "w") as fh:
            json.dump(meta, fh, indent=2)
        task_scaffold.vendor(self.task, runtime=False)
        with open(os.path.join(self.task, "synth_ref.py"), "w") as fh:
            fh.write(STUB_SYNTH_REF)
        self._adapter(self.task, SLOW_SEED)
        task_scaffold.pin(self.task)
        self.lock_dir = os.path.join(self.root, "locks")
        os.makedirs(self.lock_dir)

    def tearDown(self):
        for d, _dirs, fs in os.walk(self.root):     # seed_src files are read-only
            for f in fs:
                p = os.path.join(d, f)
                if not os.path.islink(p):
                    os.chmod(p, 0o644)
        shutil.rmtree(self.root, ignore_errors=True)

    @staticmethod
    def _adapter(task, src):
        path = os.path.join(task, "kernel_src", "mk_adapter.py")
        with open(path, "w") as fh:
            fh.write(src)

    def _env(self):
        env = dict(os.environ, PYTHONPATH=self.site, KERNEL_EXTRACT_LOCK_DIR=self.lock_dir,
                   HIP_VISIBLE_DEVICES=",".join(GPUS[:2]), MK_HASH_CACHE=os.path.join(self.root, "hash_cache"))
        env.pop("MK_TP_GROUPS", None)
        return env

    def _run(self, task, *flags, timeout=900):
        p = subprocess.run([sys.executable, os.path.join(task, "unittest.py"), *flags], env=self._env(),
                           capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout + p.stderr

    def _optimize_task(self):
        p = subprocess.run([sys.executable, os.path.join(_SCRIPTS, "fuse_gate.py"), "optimize-task",
                            "--task", self.task, "--out", self.out], env=self._env(), capture_output=True,
                           text=True, timeout=300)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        return json.loads(p.stdout.strip().splitlines()[-1])

    @staticmethod
    def _line(out, key):
        for ln in out.splitlines():
            if ln.startswith(key):
                return ln[len(key):].strip()
        return None

    def _timing(self, out):
        cases = [ln for ln in out.splitlines() if ln.startswith("case m")]
        self.assertEqual(len(cases), 3, out[-3000:])
        receipt = json.loads(self._line(out, "GEAK_TIMING_RECEIPT:"))
        self.assertEqual(set(receipt["cases"]), {"m1", "m7", "m32"})
        return float(self._line(out, "GEAK_GEOMEAN_SPEEDUP:")), receipt

    def test_native_baseline_unchanged(self):
        """No marker: the frozen task's own UT, native vs the installed kernel_src, as before."""
        self._adapter(self.task, FAST_CANDIDATE)
        code, out = self._run(self.task, "--benchmark")
        self.assertEqual(code, 0, out[-4000:])
        self.assertIsNone(self._line(out, "PERF_BASELINE:"))
        gm, receipt = self._timing(out)
        self.assertNotIn("perf_baseline", receipt)
        self.assertGreater(gm, 0.5)       # the candidate is the native math: ~1
        self.assertLess(gm, 2.0)

    def test_seed_baseline(self):
        """Marker: correctness vs native unchanged, timing vs the slow seed."""
        r = self._optimize_task()
        before = snapshot(self.task)
        self._adapter(self.out, FAST_CANDIDATE)
        code, out = self._run(self.out)
        self.assertEqual(code, 0, out[-4000:])
        self.assertIn("CORRECTNESS: PASS", out)
        noise = json.loads(self._line(out, "BASELINE_NOISE:"))
        self.assertIsNotNone(noise["max_rel_err"])
        want = {"kind": "kernel_src", "dir": "seed_src", "sha256": r["seed_sha256"]}
        self.assertEqual(json.loads(self._line(out, "PERF_BASELINE:")), want)
        gm, receipt = self._timing(out)
        self.assertEqual(receipt["perf_baseline"], want)
        self.assertGreater(gm, 1.3, out[-3000:])      # seed_ms / candidate_ms with a 16x-work seed
        self.assertEqual(snapshot(self.task), before)
        self.assertFalse(os.path.exists(os.path.join(self.task, "_cand_overlay")))

    def test_seed_against_itself_is_unity(self):
        """The lane's starting point: kernel_src == seed_src, so the speedup is ~1 (an A/A run of two pools)."""
        self._optimize_task()
        code, out = self._run(self.out, "--benchmark")
        self.assertEqual(code, 0, out[-4000:])
        gm, receipt = self._timing(out)
        self.assertIn("perf_baseline", receipt)
        self.assertGreater(gm, 0.7, out[-3000:])
        self.assertLess(gm, 1.4, out[-3000:])

    def test_edited_seed_refused(self):
        self._optimize_task()
        path = os.path.join(self.out, "seed_src", "mk_adapter.py")
        os.chmod(path, 0o644)
        self._adapter(self.out, FAST_CANDIDATE)
        with open(path, "w") as fh:
            fh.write(SLOW_SEED.replace("REPEAT = 16", "REPEAT = 64"))
        code, out = self._run(self.out, "--benchmark", timeout=120)
        self.assertEqual(code, 1, out[-2000:])
        self.assertIn("PERF_BASELINE: FAIL", out)
        self.assertIsNone(self._line(out, "GEAK_TIMING_RECEIPT:"))


if __name__ == "__main__":
    unittest.main()
