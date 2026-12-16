"""GPU selection for the multi-GPU tests: which physical GPUs a test may use, and holding them.

The selection rule, in order:

1. ``MK_TEST_GPUS`` non-empty (comma list of physical ids): use its first N. The caller holds them
   (e.g. ``gpu_lock.sh group:6,7 -- env MK_TEST_GPUS=6,7 python3 -m pytest ...``); nothing is locked here.
   An empty value counts as unset (mk-vllm-001 exports ``MK_TEST_GPUS=``).
2. Inside an outer lease, use the first N of its ids without locking anything (the outer lease holds
   them; a nested lease would wait on its own parent's lock files):

   a. ``gpu_lock.sh group:`` / ``pool:`` (``gpu_lease.py run``, marker ``GEAK_GPU_LEASE_ACTIVE=1``): the
      ids are ``GEAK_GPU_LEASE_IDS``, else ``HIP_VISIBLE_DEVICES``.
   b. ``e2e_workflow/scripts/gpu_lock_set.py <ids>`` (nested single-GPU gpu_lock.sh calls, marker
      ``GEAK_GPU_LOCKED_SET=<ids>``, the same comma list it exports as ``HIP_VISIBLE_DEVICES``): the ids are
      ``GEAK_GPU_LOCKED_SET``.

   A plain single-GPU ``gpu_lock.sh <id>`` (pin or pool lane, ``POOL_FD``) exports only
   ``HIP_VISIBLE_DEVICES=<id>`` and no marker, so it cannot be told apart from a bare visible set. It
   holds one GPU, fewer than any multi-GPU test needs, so those tests skip ("needs N GPUs"); to run
   them under such a lease, set ``MK_TEST_GPUS`` to GPUs the caller holds.
3. ``ROCR_VISIBLE_DEVICES`` non-empty (and none of the above): skip ("set MK_TEST_GPUS"). HIP and torch
   indices are then relative to the ROCR mask, so the physical ids for the lock files and the idle check
   are unknown.
4. Otherwise lease N GPUs from the visible set through the team lock dir, exactly as
   ``gpu_lock.sh pool:`` does: ``KERNEL_EXTRACT_LOCK_DIR`` (default ``/tmp/team_gpu_locks``), the same
   per-GPU flock files, all-or-nothing via ``gpu_lease.GpuLease``, the same idle check
   (``GEAK_GPU_REQUIRE_IDLE`` default 1, ``GEAK_GPU_MAX_BUSY_PCT`` default 5, ``GEAK_GPU_MAX_VRAM_MB``
   default 1024) and the ``GEAK_GPU_ALLOWED`` fence. The wait is bounded by ``MK_TEST_GPU_WAIT``
   (seconds, default 600; each lease waits up to that long, so a busy node can add several waits to a
   run -- lower it, e.g. ``MK_TEST_GPU_WAIT=60``, to skip sooner); on timeout the test is SKIPPED
   ("GPUs busy"), never failed. The ``amd-smi`` device map for the idle check is looked up once per
   process and cached.

   The visible set is ``HIP_VISIBLE_DEVICES`` when set (its entries ARE the physical ids; the empty
   string means no GPU is visible -> skip), else ``CUDA_VISIBLE_DEVICES`` likewise (HIP honours it too),
   else ``range(torch.cuda.device_count())`` (with neither set, the torch index is the physical id).

Fewer than N GPUs available by the rule that applies -> ``unittest.SkipTest``. The returned ids are
physical ids (strings) meant for a child process's ``HIP_VISIBLE_DEVICES``; build the child's env with
``visible_env(env, ids)``, which also drops ``CUDA_VISIBLE_DEVICES`` (gpu_lock.sh exports both; ROCm aborts
a process whose two lists disagree, and the harness widens only HIP_VISIBLE_DEVICES).

Every acquire writes one line to stderr (shown by ``pytest -s`` or in the report of a failed test):
``[gpu_test_lease] using GPUs 2,3 (source: self-lease, waited 0.4s)``, or the skip reason.

Usage::

    @classmethod
    def setUpClass(cls):
        cls.gpus = gpu_test_lease.lease_for_class(cls, 2)   # released by a class cleanup

    with gpu_test_lease.GpuTestLease(2) as gpus:              # one test
        ...
"""

import importlib.util
import os
import sys
import time
import unittest
from pathlib import Path

DEFAULT_LOCK_DIR = "/tmp/team_gpu_locks"      # gpu_lock.sh: LOCK_DIR="${KERNEL_EXTRACT_LOCK_DIR:-/tmp/team_gpu_locks}"
DEFAULT_WAIT_S = 600.0
DEFAULT_MAX_BUSY_PCT = 5                      # gpu_lock.sh: ${GEAK_GPU_MAX_BUSY_PCT:-5}
DEFAULT_MAX_VRAM_MB = 1024                    # gpu_lock.sh: ${GEAK_GPU_MAX_VRAM_MB:-1024}

_GPU_LEASE_PY = Path(__file__).resolve().parents[2] / "scripts" / "gpu_lease.py"


def _gpu_lease_module():
    """kernel_workflow/scripts/gpu_lease.py, loaded by path (layer/scripts is the usual sys.path entry)."""
    name = "_mk_test_gpu_lease"
    mod = sys.modules.get(name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(name, _GPU_LEASE_PY)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        try:
            spec.loader.exec_module(mod)
        except BaseException:
            sys.modules.pop(name, None)
            raise
    return mod


def _ids(value):
    return [p.strip() for p in (value or "").split(",") if p.strip()]


def _env_or(env, key, default):
    """``${KEY:-default}``: an empty value counts as unset."""
    value = env.get(key)
    return value if value else default


_DEVICE_MAP = None


def _cached_device_map(gl):
    """``gl.discover_amd_smi_device_map()``, run once per process (it takes seconds on a large node)."""
    global _DEVICE_MAP
    if _DEVICE_MAP is None:
        _DEVICE_MAP = dict(gl.discover_amd_smi_device_map())
    return _DEVICE_MAP


def _note(msg):
    sys.stderr.write(f"[gpu_test_lease] {msg}\n")
    sys.stderr.flush()


def _torch_device_count():
    try:
        import torch
        return int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    except Exception:
        return 0


class GpuTestLease:
    """Selects ``n`` physical GPUs by the module rule; holds a team-lock lease when it took one itself.

    ``acquire()`` returns the ids (list of str) or raises ``unittest.SkipTest``; ``release()`` is
    idempotent. The keyword arguments exist for the unit tests: ``env`` (default ``os.environ``),
    ``visible_count`` (default torch's device count), ``idle_checker`` (default the sysfs checker that
    gpu_lock.sh uses; ``None`` disables the check), ``device_map`` (default from ``amd-smi``),
    ``poll_s``.
    """

    _DEFAULT = object()

    def __init__(self, n, *, env=None, visible_count=None, idle_checker=_DEFAULT, device_map=None,
                 poll_s=1.0):
        self.n = int(n)
        self.env = os.environ if env is None else env
        self.visible_count = visible_count or _torch_device_count
        self.idle_checker = idle_checker
        self.device_map = device_map
        self.poll_s = poll_s
        self.ids = None
        self.source = None
        self.lease = None

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *exc):
        self.release()

    def _need(self, ids, where):
        if len(ids) < self.n:
            raise unittest.SkipTest(f"needs {self.n} GPUs; {where} gives {len(ids)} ({','.join(ids) or 'none'})")
        return ids[:self.n]

    def acquire(self):
        if self.ids is not None:
            raise RuntimeError("GPU test lease already acquired")
        t0 = time.monotonic()
        try:
            ids = self._select()
        except unittest.SkipTest as e:
            _note(f"no {self.n} GPUs (source: {self.source}, waited {time.monotonic() - t0:.1f}s): {e}")
            raise
        self.ids = ids
        _note(f"using GPUs {','.join(ids)} (source: {self.source}, waited {time.monotonic() - t0:.1f}s)")
        return list(ids)

    def _select(self):
        env = self.env
        explicit = _ids(env.get("MK_TEST_GPUS"))
        if explicit:
            self.source = "MK_TEST_GPUS"
            return self._need(explicit, "MK_TEST_GPUS")
        if env.get("GEAK_GPU_LEASE_ACTIVE") == "1":
            self.source = "outer lease"
            outer = _ids(env.get("GEAK_GPU_LEASE_IDS") or env.get("HIP_VISIBLE_DEVICES"))
            return self._need(outer, "the outer gpu_lock.sh lease")
        locked_set = _ids(env.get("GEAK_GPU_LOCKED_SET"))
        if locked_set:
            self.source = "outer lease"
            return self._need(locked_set, "the outer gpu_lock_set.py lease (GEAK_GPU_LOCKED_SET)")
        self.source = "self-lease"
        if (env.get("ROCR_VISIBLE_DEVICES") or "").strip():
            raise unittest.SkipTest("ROCR_VISIBLE_DEVICES is set, so the physical GPU ids are unknown; "
                                    "set MK_TEST_GPUS")
        return self._self_lease()

    def _visible(self):
        var = next((v for v in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES") if self.env.get(v) is not None), None)
        if var is not None:
            ids = _ids(self.env[var])
            if not ids:
                raise unittest.SkipTest(f"{var} is empty: no GPU visible")
            where = var
        else:
            ids = [str(i) for i in range(self.visible_count())]
            where = "the visible set"
        bad = [i for i in ids if not i.isdigit()]
        if bad:
            raise unittest.SkipTest(f"{where} entries {bad} are not physical GPU ids; set MK_TEST_GPUS")
        allowed = _ids(self.env.get("GEAK_GPU_ALLOWED"))
        if allowed:
            ids = [i for i in ids if i in allowed]
            where += f" within GEAK_GPU_ALLOWED [{','.join(allowed)}]"
        return ids, where

    def _checkers(self, gl, pool):
        if _env_or(self.env, "GEAK_GPU_REQUIRE_IDLE", "1") != "1":
            return None, None
        if self.idle_checker is not self._DEFAULT:
            return self.idle_checker, self.idle_checker
        busy = int(_env_or(self.env, "GEAK_GPU_MAX_BUSY_PCT", DEFAULT_MAX_BUSY_PCT))
        vram = int(_env_or(self.env, "GEAK_GPU_MAX_VRAM_MB", DEFAULT_MAX_VRAM_MB))
        device_map = self.device_map if self.device_map is not None else _cached_device_map(gl)
        if len({int(i) for i in pool} & set(device_map)) < self.n:      # gpu_lease.py main(): same refusal
            raise unittest.SkipTest("cannot resolve sysfs devices for the GPU idle check (amd-smi); "
                                    "set GEAK_GPU_REQUIRE_IDLE=0 or MK_TEST_GPUS to bypass")
        idle = gl.SysfsIdleChecker(max_busy_pct=busy, max_vram_mb=vram, device_map=device_map, fail_open=False)
        stale = gl.SysfsIdleChecker(max_busy_pct=busy, max_vram_mb=vram if vram >= 0 else DEFAULT_MAX_VRAM_MB,
                                    device_map=device_map, fail_open=False)
        return idle, stale

    def _self_lease(self):
        pool, where = self._visible()
        self._need(pool, where)
        gl = _gpu_lease_module()
        lock_dir = _env_or(self.env, "KERNEL_EXTRACT_LOCK_DIR", DEFAULT_LOCK_DIR)
        wait_s = float(_env_or(self.env, "MK_TEST_GPU_WAIT", DEFAULT_WAIT_S))
        idle, stale = self._checkers(gl, pool)
        lease = gl.GpuLease(gl.GpuRequest.from_pool(",".join(pool), count=self.n), lock_dir=Path(lock_dir),
                            wait_timeout_s=wait_s, poll_interval_s=self.poll_s, idle_checker=idle,
                            stale_idle_checker=stale)
        _note(f"leasing {self.n} of [{','.join(pool)}] in {lock_dir} "
              f"(idle check {'on' if idle else 'off'}, wait <= {wait_s:g}s)")
        try:
            lease.acquire()
        except gl.LeaseTimeout as e:
            raise unittest.SkipTest(f"GPUs busy: {e} (MK_TEST_GPU_WAIT={wait_s:g})") from None
        self.lease = lease
        return [str(i) for i in lease.selected_ids]

    def release(self):
        lease, self.lease, self.ids = self.lease, None, None
        if lease is not None:
            lease.release()


def visible_env(env, ids):
    """``env`` (a mutable mapping) set up so a child process sees exactly the physical GPUs ``ids``."""
    env["HIP_VISIBLE_DEVICES"] = ",".join(ids)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    return env


def lease_for_class(cls, n, **kwargs):
    """Lease ``n`` GPUs for a test class (call from ``setUpClass``); returns the physical ids.

    The release is registered with ``addClassCleanup``, which runs even when ``setUpClass`` raises
    afterwards (pytest does not call ``tearDownClass`` then).
    """
    lease = GpuTestLease(n, **kwargs)
    ids = lease.acquire()
    cls.addClassCleanup(lease.release)
    return ids
