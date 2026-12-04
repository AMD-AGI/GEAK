"""verify_freeze GPU path on the toy TP2 layer: stub correctness and the injected controls.

The toy layer has no KV cache and no live reference (its cases.py draws its own inputs; the meta is
marked lite/prefix and ``check_lite_gpu`` is stubbed), so this covers ``run_gpu`` (stub vs native,
noise, controls noop / within_tol / scale_out / rank_skew / stale_output), not the static
checks. Needs 2 GPUs + torch. The GPUs come from ``gpu_test_lease``: ``MK_TEST_GPUS`` if non-empty (the
caller holds them), else the ids of an outer ``gpu_lock.sh group:`` / ``gpu_lock_set.py`` lease, else a
self-lease of 2 idle GPUs through the team lock dir (skipped if none free up within ``MK_TEST_GPU_WAIT``
seconds, default 600; lower it to skip sooner on a busy node). The lease prints a ``[gpu_test_lease]``
line to stderr (GPUs, source, wait; ``pytest -s`` shows it).

    MK_TEST_GPUS=2,3 python3 -m unittest test_verify_freeze_gpu   # from layer/tests, 2,3 held by the caller
    bash ../../scripts/gpu_lock.sh group:2,3 -- python3 -m unittest test_verify_freeze_gpu
"""

import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.join(os.path.dirname(_HERE), "scripts")
_FIXTURE = os.path.join(_HERE, "fixtures", "toy_layer")
sys.path.insert(0, _SCRIPTS)
sys.path.insert(0, _HERE)

import gpu_test_lease  # noqa: E402
import task_scaffold  # noqa: E402
import verify_freeze as VF  # noqa: E402

try:
    import torch
    HAVE_GPU = torch.cuda.is_available() and torch.cuda.device_count() >= 2
except Exception:
    HAVE_GPU = False

STUB = '''
from toyfw.layer import ToyLayer as _Base


class MkToyLayer(_Base):
    def forward(self, x, residual):
        return super().forward(x, residual)
'''

NO_ALLREDUCE = '''
import os

from toyfw.layer import ToyLayer as _Base


class MkToyLayer(_Base):
    def forward(self, x, residual):
        # Runs from an overlay copy, not from controls/<name>/: the task comes from the env.
        assert os.path.isfile(os.path.join(os.environ["MK_TASK_DIR"], "cases.py"))
        return self.partial(x, residual)      # forgets the all-reduce
'''


def _task_control(task, name, src, checks):
    d = os.path.join(task, VF.TASK_CONTROLS_DIR, name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "mk_adapter.py"), "w") as fh:
        fh.write(src)
    path = os.path.join(task, VF.TASK_CONTROLS_DIR, "controls.json")
    spec = json.load(open(path)) if os.path.exists(path) else {}
    spec[name] = {"checks": checks, "bug": name}
    with open(path, "w") as fh:
        json.dump(spec, fh)

@unittest.skipUnless(HAVE_GPU, "needs torch + 2 GPUs")
class ToyVerifyGpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Class cleanups run even when setUpClass raises (pytest then skips tearDownClass), so every
        # undo is registered before the state it undoes is created.
        gpus = gpu_test_lease.lease_for_class(cls, 2)
        cls.root = tempfile.mkdtemp(prefix="mk_vf_")
        cls.addClassCleanup(shutil.rmtree, cls.root, True)
        site = os.path.join(cls.root, "site")
        cls.task = os.path.join(cls.root, "task")
        shutil.copytree(os.path.join(_FIXTURE, "toyfw"), os.path.join(site, "toyfw"))
        shutil.copytree(os.path.join(_FIXTURE, "task"), cls.task)
        with open(os.path.join(cls.task, "kernel_src", "mk_adapter.py"), "w") as fh:
            fh.write(STUB)
        meta_path = os.path.join(cls.task, "meta.json")
        with open(meta_path) as fh:
            meta = json.load(fh)
        meta.update(ut_mode="lite", input_source="prefix")    # the only kind of task verify_freeze / pin accept
        with open(meta_path, "w") as fh:
            json.dump(meta, fh, indent=2)
        task_scaffold.vendor(cls.task, runtime=False)
        task_scaffold.pin(cls.task)
        # The extractor's own controls: a real bug, and one that is not a bug at all.
        _task_control(cls.task, "forgets_allreduce", NO_ALLREDUCE, ["eager", "random", "sequence"])
        _task_control(cls.task, "harmless", STUB, ["eager"])
        lock_dir = os.path.join(cls.root, "locks")
        os.makedirs(lock_dir)
        cls._env = {k: os.environ.get(k) for k in ("PYTHONPATH", "KERNEL_EXTRACT_LOCK_DIR",
                                                   "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "MK_TP_GROUPS")}
        cls.addClassCleanup(cls._restore_env)
        os.environ.update(PYTHONPATH=site + os.pathsep + os.environ.get("PYTHONPATH", ""),
                          KERNEL_EXTRACT_LOCK_DIR=lock_dir)
        gpu_test_lease.visible_env(os.environ, gpus)
        os.environ.pop("MK_TP_GROUPS", None)
        with open(os.path.join(cls.task, "meta.json")) as fh:
            meta = json.load(fh)
        cls.rep = VF.Report()
        with mock.patch.object(VF, "check_lite_gpu", return_value=True):   # no live reference to generate
            VF.run_gpu(cls.task, meta, cls.rep, graph=VF._graph_regime(cls.task, meta),
                       controls=[c for c in VF.CONTROLS if c != "skip_kv_write"], timing=True,
                       stub_ratio=0.1, noise_ratio=0.1)
        cls.recorded = VF.record_task_controls(cls.task, cls.rep)
        print(json.dumps(cls.rep.as_dict(), indent=1, default=str)[:6000])

    @classmethod
    def _restore_env(cls):
        for k, v in cls._env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_stub_and_controls(self):
        # Only the extractor control that is not a bug may be reported.
        self.assertEqual(self.rep.errors, [f"task control harmless: {VF.NO_EFFECT}"])
        ctl = self.rep.info["controls"]
        for name in ("noop", "within_tol", "scale_out", "rank_skew", "stale_output"):
            self.assertEqual(ctl[name]["verdict"], "ok", (name, ctl[name]))
        self.assertTrue(ctl["noop"]["ok"])
        self.assertFalse(ctl["scale_out"]["ok"])
        self.assertTrue(ctl["rank_skew"]["failing_cases"]["rank1"]["eager"])
        self.assertFalse(any(ctl["rank_skew"]["failing_cases"]["rank0"].values()))

    def test_task_controls_recorded(self):
        tc = self.rep.info["task_controls"]
        self.assertEqual(tc["forgets_allreduce"]["verdict"], "ok", tc["forgets_allreduce"])
        self.assertEqual(tc["harmless"]["verdict"], "FAIL")
        self.assertEqual(set(self.recorded), {"forgets_allreduce"})
        self.assertGreater(self.recorded["forgets_allreduce"]["min_failing_err"], 0.0)
        with open(os.path.join(self.task, "meta.json")) as fh:
            meta = json.load(fh)
        self.assertEqual(meta["numerics"]["negative_controls"], self.recorded)

    def test_pools_overlap_and_time(self):
        info = self.rep.info
        self.assertTrue(info["timing"], info.get("timing"))
        labels = [p["label"] for p in info["pools"]]
        # 3 correctness pools + 5 generic + 2 task controls, each set up exactly once.
        self.assertEqual(len(labels), 10, labels)
        self.assertEqual(len(set(labels)), 10, labels)

    def test_overlays_cleaned_up(self):
        left = [d for d in os.listdir(self.task) if d.startswith("_verify")]
        self.assertEqual(left, [])


if __name__ == "__main__":
    unittest.main()
