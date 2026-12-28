#!/usr/bin/env python3
"""Multi-rank legs of a layer UT task (vendored into ``<task>/mk_ut/rank_exec.py``; OLD ``mp_harness.py`` moved).

The task's ``unittest.py`` runs ``main(task, argv)``. Both legs run THIS file and the task's hook module
``<task>/layer_hooks.py`` (OLD: ``cases.py``, same protocol -- INTERFACE.md §3); the overlay on PYTHONPATH alone
decides which code ``meta.target_callable`` lands on. Every leg is ``tp`` processes, one per GPU of the leased group:

  driver   ``measure_legs`` / ``run_correctness`` / ``main``
           -> ``RankPool`` / ``run_leg`` spawn ``tp`` rank processes, wait, merge
  rank     ``python3 <task>/mk_ut/rank_exec.py rank|serve --task T ...`` (env: RANK, WORLD_SIZE, LOCAL_RANK,
           MASTER_ADDR, MASTER_PORT) -> ``layer_hooks.setup`` then the mode's work with ``mk_ut/harness_lib.py``

Merging: a case's time is the MAX over ranks; correctness holds only if it holds on EVERY rank.
Correctness runs three legs: ``oracle`` (native random draws), ``refs`` (native: the full check sequence, recording
every compared output) and ``correct`` (candidate: the same sequence against those recordings, ``RefBook``); a native
layer failing its own checks makes the task incomplete. Compare forms come from ``mk_ut/compare.py``.

Changes against OLD (every one on a ``cut:`` tag): paths ``<task>/mk_ut/<file>``; hook module ``layer_hooks.py``;
``lease_group`` (the outer ``gpu_lock.sh group:`` lease, D-9) instead of ``tp_group_lock.widen``; criteria numbers
from ``CONSTANTS.json``; integrity helpers in ``integrity.py`` (re-exported); integrity mismatch exits EXIT_ENV;
speed lines in space form ``GEAK_GEOMEAN_SPEEDUP <x>`` (U-R1); S-6 / S-7 / topk_out judges installed in ``_Rank``;
``run_ranks`` exposed (Module B I-5); ``--margin-controls`` a refusing stub (S3).

Output lines (stdout of ``main``): ``UT_LITE_REF:``, ``BASELINE_NOISE:``, ``CORRECTNESS_REPORT:``,
``UT_HARNESS_INCOMPLETE:``, ``CORRECTNESS: PASS|FAIL``, ``case <sig>: ... rank_ms=[..]``, ``GEAK_GEOMEAN_SPEEDUP <x>``,
``GEAK_WEIGHTED_SPEEDUP <x>`` (+ ``GEAK_WEIGHTED_NOTE <why>``), ``GEAK_TIMING_RECEIPT: {json}``, ``POOL_PROFILE:``,
``UT_PHASES:``. Exit: 0 PASS, 1 FAIL, 2 env (integrity, lease, reference), 3 incomplete.

``meta.perf_baseline`` ``{"kind": "kernel_src", "dir": D}``: correctness unchanged; the timing baseline leg is the
seed ``<task>/D`` (``seed_task``), opened only after CORRECTNESS: PASS.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import math
import os
import random
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types

_EXEC_T, _EXEC_WALL = time.monotonic(), time.time()


# from: kernel_workflow/layer/scripts/mp_harness.py:_proc_start_wall:78 @044c6464
def _proc_start_wall():
    """Wall time this process was exec'd (Linux), so the profile can show the interpreter +
    overlay ``sitecustomize`` cost before this file even runs."""
    try:
        with open("/proc/self/stat") as fh:
            ticks = int(fh.read().rsplit(")", 1)[1].split()[19])
        with open("/proc/stat") as fh:
            btime = next(int(ln.split()[1]) for ln in fh if ln.startswith("btime"))
        return btime + ticks / os.sysconf("SC_CLK_TCK")
    except Exception:
        return None
_HERE = os.path.dirname(os.path.abspath(__file__))
# Same guard as leg_runner.py: a task dir holds a file named unittest.py.
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != _HERE]

C = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "CONSTANTS.json")))
# from: kernel_workflow/layer/scripts/mp_harness.py:EXIT_FAIL:93 @044c6464 cut: values bound from CONSTANTS.json
EXIT_FAIL, EXIT_ENV, EXIT_INCOMPLETE = C["EXIT_FAIL"], C["EXIT_ENV"], C["EXIT_INCOMPLETE"]


# from: kernel_workflow/layer/scripts/mp_harness.py:_load:96 @044c6464
def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# OLD mp_harness.py:1930-2014 (sha256_file, _tree_files, sha256_tree, _stat_sig, _hash_cache_dir, HASH_CACHE_MIN_BYTES, _RACY_NS, sha256_path, verify_integrity) moved to integrity.py; re-exported here under the OLD names
_integrity = _load("mk_ut_integrity", os.path.join(_HERE, "integrity.py"))
(sha256_file, _tree_files, sha256_tree, _stat_sig, _hash_cache_dir, HASH_CACHE_MIN_BYTES, _RACY_NS, sha256_path,
 verify_integrity) = (getattr(_integrity, n) for n in (
    "sha256_file", "_tree_files", "sha256_tree", "_stat_sig", "_hash_cache_dir", "HASH_CACHE_MIN_BYTES", "_RACY_NS",
    "sha256_path", "verify_integrity"))
# compare.py next to this file (the task's mk_ut/compare.py): compare.fresh_tol is the only reader of meta.numerics.fresh_tol
_compare = _load("mk_ut_compare", os.path.join(_HERE, "compare.py"))


# from: kernel_workflow/layer/scripts/mp_harness.py:_meta:104 @044c6464
def _meta(task):
    with open(os.path.join(task, "meta.json")) as fh:
        return json.load(fh)


_PORTS_LOCK = threading.Lock()
_PORTS_GIVEN = set()
_PORT_RNG = random.SystemRandom()  # independent of any seeding the harness does


# from: kernel_workflow/layer/scripts/mp_harness.py:_port_floor:114 @044c6464
def _port_floor():
    try:
        with open("/proc/sys/net/ipv4/ip_local_port_range") as fh:
            return int(fh.read().split()[0])
    except (OSError, ValueError, IndexError):
        return 32768


PORT_RANGE_ENV = "MK_PORT_RANGE"


# from: kernel_workflow/layer/scripts/mp_harness.py:port_range:125 @044c6464
def port_range(environ=None):
    """(lo, hi) of the rendezvous ports: ``MK_PORT_RANGE`` "lo-hi" (a parallel stage smoke gives each concurrent
    leg its own disjoint slice, stage_scaffold.py smoke --parallel), else the 12000 ports below the kernel's
    ephemeral range. An unparsable or empty range is ignored (the default range)."""
    raw = str((os.environ if environ is None else environ).get(PORT_RANGE_ENV) or "").strip()
    if raw:
        try:
            lo, hi = (int(x) for x in raw.split("-", 1))
            if 1024 <= lo < hi <= 65536:
                return lo, hi
        except ValueError:
            pass
    hi = _port_floor()
    return max(1024, hi - 12000), hi


# from: kernel_workflow/layer/scripts/mp_harness.py:_free_port:141 @044c6464
def _free_port():
    """A rendezvous port below the kernel's ephemeral range (the sockets of concurrently starting
    pools cannot be handed it between this probe and rank 0's bind), never given out twice."""
    lo, hi = port_range()
    with _PORTS_LOCK:
        for _ in range(500):
            port = _PORT_RNG.randrange(lo, hi)
            if port in _PORTS_GIVEN:
                continue
            with socket.socket() as s:
                try:
                    s.bind(("", port))
                except OSError:
                    continue
            _PORTS_GIVEN.add(port)
            return port
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


_PORT_ERRORS = ("failed to listen", "address already in use", "eaddrinuse")


# ---------------------------------------------------------------------------
# Driver: spawn one leg on tp ranks and merge
# ---------------------------------------------------------------------------

# from: kernel_workflow/layer/scripts/mp_harness.py:_kill_all:169 @044c6464
def _kill_all(procs, grace=5.0):
    """Kill every rank's whole process group, including the groups of ranks that already exited.

    Ranks are spawned with ``start_new_session``, so a rank's pgid is its pid. A rank that dies
    first (a crash under rocprofv3, say) leaves its children -- multiprocessing's resource_tracker --
    in that group, orphaned; under rocprofv3 such an orphan has been seen looping on signal 6 and
    writing the inherited rank log at ~33 MB/s until the disk was full.
    """
    def signal_groups(sig):
        for p in procs:
            try:
                os.killpg(p.pid, sig)
            except (ProcessLookupError, PermissionError, OSError):
                pass

    signal_groups(signal.SIGTERM)
    t0 = time.monotonic()
    for p in procs:
        try:
            p.wait(timeout=max(0.1, grace - (time.monotonic() - t0)))
        except subprocess.TimeoutExpired:
            pass
    signal_groups(signal.SIGKILL)
    for p in procs:
        p.wait()


RANK_MAX_FILE_ENV = "MK_RANK_MAX_FILE_MB"
RANK_MAX_FILE_MB = 8192


# from: kernel_workflow/layer/scripts/mp_harness.py:_cap_file_size:200 @044c6464
def _cap_file_size():
    """RLIMIT_FSIZE for this rank and everything it spawns (``MK_RANK_MAX_FILE_MB``; 0 = no cap).

    Inherited by the rank's children, so even an orphan that outlives every kill cannot grow a file
    -- its rank log above all -- past the cap: beyond it a write fails with EFBIG (Python ignores
    SIGXFSZ) instead of filling the disk.
    """
    import resource
    mb = int(os.environ.get(RANK_MAX_FILE_ENV) or RANK_MAX_FILE_MB)
    if mb <= 0:
        return
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    cap = mb * 1024 * 1024
    if hard != resource.RLIM_INFINITY:
        cap = min(cap, hard)
    if soft == resource.RLIM_INFINITY or soft > cap:
        resource.setrlimit(resource.RLIMIT_FSIZE, (cap, cap))


# from: kernel_workflow/layer/scripts/mp_harness.py:_log_tail:219 @044c6464
def _log_tail(path, n=1500):
    """The last ``n`` characters of a rank log, without reading a runaway log whole."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - 4 * n))
            tail = fh.read().decode("utf-8", "replace")[-n:]
    except OSError:
        return ""
    mb = int(os.environ.get(RANK_MAX_FILE_ENV) or RANK_MAX_FILE_MB)
    if mb > 0 and size >= mb * 1024 * 1024:
        tail = f"[rank log reached the {RANK_MAX_FILE_ENV} cap of {mb} MB]\n" + tail
    return tail


# Rank-log retention (fw_port, critic G-C1): a pool / leg removes its temp dir (rank logs included) when it closes, and a
# failure message carries only ``_log_tail``. With ``MK_KEEP_RANK_LOGS=<dir>`` every RankPool / run_leg first copies its
# rank logs (and any other ``*.log`` / ``*.err`` / ``*.stderr`` / ``*.out`` file a rank or its children left in the temp
# dir) to ``<dir>/<pool label | leg_<mode>>[.<k>]/``, on failure and on success. Unset: nothing is copied (no file,
# no message changes). A file above ``MK_KEEP_RANK_LOGS_MAX_MB`` (default 512) keeps its first and last halves of
# the cap with a marker between them. Copy errors are swallowed: retention never fails a leg.
KEEP_RANK_LOGS_ENV = "MK_KEEP_RANK_LOGS"
KEEP_RANK_LOGS_MAX_ENV = "MK_KEEP_RANK_LOGS_MAX_MB"
KEEP_RANK_LOGS_MAX_MB = 512
KEPT_LOG_SUFFIXES = (".log", ".err", ".stderr", ".out")


# from: kernel_workflow/layer/scripts/mp_harness.py:_keep_label:247 @044c6464
def _keep_label(label):
    s = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(label or "")).strip("._")
    return s[:120] or "pool"


# from: kernel_workflow/layer/scripts/mp_harness.py:_copy_capped:252 @044c6464
def _copy_capped(src, dst, cap):
    size = os.path.getsize(src)
    if cap <= 0 or size <= cap:
        shutil.copyfile(src, dst)
        return
    half = cap // 2
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        fo.write(fi.read(half))
        fo.write(f"\n[... {size - 2 * half} bytes cut by {KEEP_RANK_LOGS_MAX_ENV} ...]\n".encode())
        fi.seek(size - half)
        fo.write(fi.read(half))


# from: kernel_workflow/layer/scripts/mp_harness.py:keep_rank_logs:265 @044c6464
def keep_rank_logs(src_dir, label, environ=None):
    """Copy the logs of a pool / leg temp dir to ``$MK_KEEP_RANK_LOGS/<label>[.<k>]`` (a new dir per call); the dir,
    or None when the variable is unset, there is nothing to copy, or copying failed."""
    env = os.environ if environ is None else environ
    root = env.get(KEEP_RANK_LOGS_ENV) or ""
    if not root or not src_dir or not os.path.isdir(src_dir):
        return None
    try:
        names = sorted(n for n in os.listdir(src_dir)
                       if n.endswith(KEPT_LOG_SUFFIXES) and os.path.isfile(os.path.join(src_dir, n)))
        if not names:
            return None
        cap = int(float(env.get(KEEP_RANK_LOGS_MAX_ENV) or KEEP_RANK_LOGS_MAX_MB) * 1024 * 1024)
        os.makedirs(root, exist_ok=True)
        base = _keep_label(label)
        for k in range(1, 10000):
            dest = os.path.join(root, base if k == 1 else f"{base}.{k}")
            try:
                os.mkdir(dest)
                break
            except FileExistsError:
                continue
        else:
            return None
        for n in names:
            try:
                _copy_capped(os.path.join(src_dir, n), os.path.join(dest, n), cap)
            except OSError:
                pass
        return dest
    except Exception:  # noqa: BLE001  (OverflowError from MK_KEEP_RANK_LOGS_MAX_MB=inf, ...: never fails a leg)
        return None


# from: kernel_workflow/layer/scripts/mp_harness.py:regime_env:299 @044c6464
def regime_env(meta):
    """``meta.regime.env`` (or the older ``regime.deploy_env``) as a str -> str dict."""
    reg = meta.get("regime") or {}
    env = reg.get("env") or reg.get("deploy_env") or {}
    return {str(k): str(v) for k, v in env.items()} if isinstance(env, dict) else {}


# R5: a Contract-built kernel (fuse_gate prepare writes this file into the workspace's kernel_src/) addresses the KV cache
# through the Contract's kv_strides, so its candidate leg is handed a cache of that layout (cases_vllm KV_LAYOUT_ENV);
# the native legs keep the replay layout of the task (cases_vllm LayerEnv.planned_kv: the engine core's for a live-prefix
# task). A kernel_src without the file (the Freeze stub, a kernel built before R5) and every
# native leg get no override: the behaviour of every task and candidate as before.
KV_LAYOUT_FILE = "mk_kv_layout.json"
KV_LAYOUT_ENV = "MK_KV_LAYOUT"
KV_LAYOUTS = ("contract",)


# from: kernel_workflow/layer/scripts/mp_harness.py:candidate_kv_layout:316 @044c6464
def candidate_kv_layout(overlay):
    """The KV layout a leg on ``overlay`` asks for: "contract" for the candidate overlay (``<task>/_cand_overlay``,
    harness_lib.build_candidate_overlay) of a task whose kernel_src/mk_kv_layout.json says ``{"cache": "contract"}``;
    None otherwise (the baseline overlay, no file). A file with another value is refused (a typo must not silently
    fall back to the engine layout)."""
    ov = os.path.normpath(os.path.abspath(overlay or ""))
    if os.path.basename(ov) != "_cand_overlay":
        return None
    path = os.path.join(os.path.dirname(ov), "kernel_src", KV_LAYOUT_FILE)
    if not os.path.isfile(path):
        return None
    try:
        with open(path) as fh:
            cache = (json.load(fh) or {}).get("cache")
    except (OSError, ValueError, AttributeError) as e:
        raise RuntimeError(f"{path}: unreadable ({e})") from e
    if cache not in KV_LAYOUTS:
        raise RuntimeError(f"{path}: cache {cache!r} is not one of {KV_LAYOUTS}")
    return cache


# from: kernel_workflow/layer/scripts/mp_harness.py:_leg_env:337 @044c6464
def _leg_env(meta, overlay, tp=None, devices=None):
    """(tp, env) shared by every rank process of a leg."""
    tp = int(tp or meta.get("tp", 1))
    if devices is None:
        raw = os.environ.get("HIP_VISIBLE_DEVICES", "")
        devices = [d for d in raw.split(",") if d.strip()] if raw else [str(i) for i in range(tp)]
    if len(devices) < tp:
        raise RuntimeError(f"leg needs {tp} GPUs, HIP_VISIBLE_DEVICES has {devices}")
    env = dict(os.environ)
    # Concurrent pools on one GPU group are co-resident engines: aiter's custom all-reduce then fails
    # hipIpcGetMemHandle on its torch.empty input pool unless it uses a raw hipMalloc pool. Allocation
    # only, the math is unchanged; meta.regime.env can still override it.
    env.setdefault("AITER_CUSTOM_AR_RAW_INPUT_POOL", "1")
    # Frameworks read their env at import (vLLM caches VLLM_ROCM_USE_AITER), before cases.setup runs,
    # so the frozen deploy env is set on the rank processes, overriding the caller's shell.
    env.update(regime_env(meta))
    # R5: only a candidate leg of a Contract-built kernel gets the Contract's KV layout; never inherited from the caller.
    env.pop(KV_LAYOUT_ENV, None)
    kvl = candidate_kv_layout(overlay)
    if kvl:
        env[KV_LAYOUT_ENV] = kvl
    env["PYTHONPATH"] = os.pathsep.join([overlay] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    env["HIP_VISIBLE_DEVICES"] = ",".join(devices[:tp])
    env.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(_free_port()), WORLD_SIZE=str(tp))
    # P6 (as stage_scaffold._run): a cold vLLM modelinfos cache spawns `python -m
    # vllm.model_executor.models.registry` in the task dir, and `-m` puts the cwd first on sys.path: torch's
    # `import unittest.mock` then finds the task's unittest.py ("Model architectures [...] failed to be
    # inspected"). Safe path keeps the cwd / script dir off sys.path in every python of the leg; the ranks
    # load their siblings by path (mp_harness, harness_lib, cases, cases_*, tp_group_lock via sys.path.insert).
    env["PYTHONSAFEPATH"] = "1"
    # PR_SET_PDEATHSIG fires when the spawning thread exits, so only a main-thread spawn asks for it.
    env.pop("MK_PARENT_PID", None)
    if threading.current_thread() is threading.main_thread():
        env["MK_PARENT_PID"] = str(os.getpid())
    return tp, env


# from: kernel_workflow/layer/scripts/mp_harness.py:_die_with_parent:374 @044c6464
def _die_with_parent():
    """Kill this rank when the driver dies. A killed verify or unittest otherwise leaves its ranks
    holding GPU memory: one still in setup or blocked in a collective never reads stdin again."""
    ppid = os.environ.get("MK_PARENT_PID")
    if not ppid or not sys.platform.startswith("linux"):
        return
    import ctypes
    PR_SET_PDEATHSIG = 1
    ctypes.CDLL(None, use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGKILL)
    if os.getppid() != int(ppid):
        os._exit(1)


# from: kernel_workflow/layer/scripts/mp_harness.py:RankPool:387 @044c6464 cut: serve command <task>/mp_harness.py -> <task>/mk_ut/rank_exec.py (D-3)
class RankPool:
    """A leg whose ``tp`` rank processes set up once and then run any number of leg commands.

    Each rank runs ``mp_harness.py serve``: ``cases.setup``, a ready file, then one command per
    stdin line, answered by a result file. Every rank gets the same commands in the same order, so
    the collectives line up exactly as in a one-shot leg. Pools of different overlays never share a
    process, so the native and candidate legs stay isolated; several pools may live at once on the
    same GPUs (their setup overlaps), but only one may run a ``time`` command at a time.

    A rank that exits or fails takes the whole pool down, as in ``run_leg``.
    """

    def __init__(self, task_dir, overlay, *, label="", timeout=3600, tp=None, devices=None):
        self.task = os.path.abspath(task_dir)
        self.overlay, self.label, self.timeout = overlay, label or os.path.basename(overlay), timeout
        self._spawn_args = (overlay, tp, devices)
        self.seq, self.procs, self.ready, self._lost_port = 0, [], None, False
        self.profile = {"label": self.label, "commands": []}
        self._spawn()

    def _spawn(self):
        overlay, tp, devices = self._spawn_args
        self.tp, env = _leg_env(_meta(self.task), overlay, tp, devices)
        self.dir = tempfile.mkdtemp(prefix=f"mk_pool_{self.label}_")
        self.procs = []
        self.t_spawn_wall = time.time()
        for r in range(self.tp):
            renv = dict(env, RANK=str(r), LOCAL_RANK=str(r), MK_TASK_DIR=self.task)
            cmd = [sys.executable, os.path.join(self.task, "mk_ut", "rank_exec.py"), "serve",
                   "--task", self.task, "--ctl", self.dir]
            with open(os.path.join(self.dir, f"rank{r}.log"), "w") as log:
                self.procs.append(subprocess.Popen(cmd, env=renv, stdin=subprocess.PIPE, stdout=log,
                                                   stderr=subprocess.STDOUT, start_new_session=True,
                                                   text=True))

    def _port_lost(self):
        """Setup failed only because the rendezvous port was taken (then a respawn is safe)."""
        if not any(p.poll() not in (None, 0) for p in self.procs):
            return False
        for r in range(self.tp):
            try:
                with open(os.path.join(self.dir, f"rank{r}.log")) as fh:
                    if any(e in fh.read()[-4000:].lower() for e in _PORT_ERRORS):
                        return True
            except OSError:
                pass
        return False

    def _fail(self, what):
        bad = [r for r, p in enumerate(self.procs) if p.poll() not in (None, 0)]
        r = bad[0] if bad else 0
        tail = _log_tail(os.path.join(self.dir, f"rank{r}.log"))
        self._lost_port = what == "setup" and self._port_lost()
        self.close(kill=True)
        raise RuntimeError(f"pool {self.label}: {what}; rank {r} exited {self.procs[r].returncode}:\n{tail}")

    def _wait(self, names, what):
        deadline = time.monotonic() + self.timeout
        paths = [os.path.join(self.dir, n) for n in names]
        while not all(os.path.exists(p) for p in paths):
            if any(p.poll() is not None for p in self.procs):
                self._fail(what)
            if time.monotonic() >= deadline:
                self.close(kill=True)
                raise TimeoutError(f"pool {self.label}: {what} exceeded {self.timeout}s")
            time.sleep(0.05)
        out = []
        for p in paths:
            with open(p) as fh:
                out.append(json.load(fh))
        return out

    def wait_ready(self):
        if self.ready is None:
            names = [f"rank{r}.ready.json" for r in range(self.tp)]
            try:
                self.ready = self._wait(names, "setup")
            except RuntimeError:
                if not self._lost_port:
                    raise
                self.profile["respawned"] = "rendezvous port taken"
                self._spawn()
                self.ready = self._wait(names, "setup")
            last = max(r.get("ready_wall") or 0 for r in self.ready)
            self.profile.update(spawn_to_ready_s=round(last - self.t_spawn_wall, 2) if last else None,
                                ranks=[{k: v for k, v in r.items() if k not in ("pid", "ready_wall")}
                                       for r in self.ready])
        return self.ready

    def submit(self, mode, **params):
        """Send one leg command to every rank without waiting; ``collect`` the result."""
        self.wait_ready()
        self.seq += 1
        line = json.dumps({"seq": self.seq, "mode": mode, "params": params}) + "\n"
        for p in self.procs:
            try:
                p.stdin.write(line)
                p.stdin.flush()
            except (BrokenPipeError, OSError):
                self._fail(f"{mode}: rank stdin closed")
        self._pending = (self.seq, mode, params, time.monotonic())
        return self.seq

    def collect(self):
        """Per-rank results of the last ``submit``, in rank order."""
        seq, mode, params, t0 = self._pending
        out = self._wait([f"rank{r}.{seq}.json" for r in range(self.tp)], mode)
        self.profile["commands"].append({"mode": mode, "bucket": params.get("bucket", ""),
                                         "s": round(time.monotonic() - t0, 2)})
        return out

    def run(self, mode, **params):
        """Run one leg command on every rank; per-rank results in rank order."""
        self.submit(mode, **params)
        return self.collect()

    def request_exit(self):
        for p in self.procs:
            if p.poll() is None:
                try:
                    p.stdin.write(json.dumps({"mode": "exit"}) + "\n")
                    p.stdin.close()
                except (BrokenPipeError, OSError, ValueError):
                    pass

    def close(self, kill=False, grace=20.0):
        if not kill:
            self.request_exit()
            deadline = time.monotonic() + grace
            while any(p.poll() is None for p in self.procs) and time.monotonic() < deadline:
                time.sleep(0.05)
        _kill_all(self.procs)
        if os.environ.get(KEEP_RANK_LOGS_ENV):
            keep_rank_logs(self.dir, self.label)
        shutil.rmtree(self.dir, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close(kill=exc[0] is not None)


# from: kernel_workflow/layer/scripts/mp_harness.py:open_pools:530 @044c6464
def open_pools(task_dir, specs, *, timeout=3600, parallel=None):
    """Start one ``RankPool`` per ``(label, overlay[, task dir])`` (default ``task_dir``), ``parallel`` at a
    time (their setups overlap), and wait until all are ready. On any failure every pool is torn down.
    Returns {label: pool}."""
    pools = {}
    parallel = parallel or pool_parallel(_meta(os.path.abspath(task_dir)))
    try:
        pending = list(specs)
        while pending:
            wave, pending = pending[:parallel], pending[parallel:]
            for label, overlay, *own in wave:
                pools[label] = RankPool(own[0] if own else task_dir, overlay, label=label, timeout=timeout)
            for label, *_ in wave:
                pools[label].wait_ready()
        return pools
    except BaseException:
        close_pools(pools, kill=True)
        raise


# from: kernel_workflow/layer/scripts/mp_harness.py:close_pools:550 @044c6464
def close_pools(pools, kill=False, grace=20.0):
    """Ask every pool to exit at once, then wait for all of them together."""
    pools = list(pools.values())
    if not kill:
        for p in pools:
            p.request_exit()
        deadline = time.monotonic() + grace
        while any(q.poll() is None for p in pools for q in p.procs) and time.monotonic() < deadline:
            time.sleep(0.05)
    for p in pools:
        p.close(kill=True)


# from: kernel_workflow/layer/scripts/mp_harness.py:pool_parallel:563 @044c6464
def pool_parallel(meta, default=8):
    """How many pools may set up at once: ``MK_POOL_PARALLEL`` or ``meta.pool_parallel``; 1 = serial."""
    raw = os.environ.get("MK_POOL_PARALLEL") or meta.get("pool_parallel") or default
    return max(1, int(raw))


_OOM_ERRORS = ("out of memory", "outofmemoryerror", "hipErrorOutOfMemory".lower())


# from: kernel_workflow/layer/scripts/mp_harness.py:is_oom:572 @044c6464
def is_oom(exc):
    """A pool failure caused by the GPUs being full (retrying with fewer pools alive is safe)."""
    return any(e in str(exc).lower() for e in _OOM_ERRORS)


# from: kernel_workflow/layer/scripts/mp_harness.py:run_leg:577 @044c6464 cut: rank command <task>/mp_harness.py -> <task>/mk_ut/rank_exec.py (D-3)
def run_leg(task_dir, overlay, mode, *, bucket="", baseline_blob="", seed=0, draws=0,
            timeout=3600, tp=None, devices=None):
    """Run one leg on all ranks. Returns the list of per-rank JSON results (rank order).

    A rank that fails takes the others down at once: the survivors would otherwise sit in a
    collective until the timeout, holding every GPU of the group.
    """
    task = os.path.abspath(task_dir)
    meta = _meta(task)
    tp, env = _leg_env(meta, overlay, tp, devices)
    out_dir = tempfile.mkdtemp(prefix=f"mk_{mode}_")
    procs = []
    for r in range(tp):
        renv = dict(env, RANK=str(r), LOCAL_RANK=str(r), MK_TASK_DIR=task)
        cmd = [sys.executable, os.path.join(task, "mk_ut", "rank_exec.py"), "rank", "--task", task,
               "--mode", mode, "--out", os.path.join(out_dir, f"rank{r}.json"), "--seed", str(int(seed))]
        if bucket:
            cmd += ["--bucket", bucket]
        if draws:
            cmd += ["--draws", str(int(draws))]
        if baseline_blob:
            cmd += ["--baseline-blob", baseline_blob]
        with open(os.path.join(out_dir, f"rank{r}.log"), "w") as log:
            procs.append(subprocess.Popen(cmd, env=renv, stdout=log, stderr=subprocess.STDOUT,
                                          start_new_session=True))
    try:
        deadline = time.monotonic() + timeout
        failed = None
        while any(p.poll() is None for p in procs):
            bad = [r for r, p in enumerate(procs) if p.poll() not in (None, 0)]
            if bad:
                failed = bad[0]
                break
            if time.monotonic() >= deadline:
                _kill_all(procs)
                raise TimeoutError(f"leg({mode}) under {overlay} exceeded {timeout}s")
            time.sleep(0.1)
        if failed is None:
            bad = [r for r, p in enumerate(procs) if p.returncode != 0]
            failed = bad[0] if bad else None
        if failed is not None:
            _kill_all(procs)
            tail = _log_tail(os.path.join(out_dir, f"rank{failed}.log"))
            raise RuntimeError(f"leg({mode}) under {overlay}: rank {failed} exited "
                               f"{procs[failed].returncode}:\n{tail}")
        results = []
        for r in range(tp):
            with open(os.path.join(out_dir, f"rank{r}.json")) as fh:
                results.append(json.load(fh))
        return results
    finally:
        _kill_all(procs)
        if os.environ.get(KEEP_RANK_LOGS_ENV):
            keep_rank_logs(out_dir, f"leg_{mode}")
        shutil.rmtree(out_dir, ignore_errors=True)


# from: kernel_workflow/layer/scripts/mp_harness.py:merge_time:634 @044c6464 cut: MKMTP-T07 rank_align agreement + start_skew_us (host launch skew per sample) + align_retakes
def merge_time(per_rank):
    """Per case: ms/wall_ms/host_ms = max over ranks, primed = AND (absent if any rank lacks it)."""
    merged = []
    for i, row in enumerate(per_rank[0]["cases"]):
        rows = [pr["cases"][i] for pr in per_rank]
        if any(r["sig"] != row["sig"] for r in rows):
            raise RuntimeError(f"ranks disagree on case order at index {i}")
        # time_op falls back to eager when capture fails; a rank that did so issued its
        # collectives outside the graph its peers replayed, so the sample is meaningless.
        timers = {r.get("timer") for r in rows}
        if len(timers) > 1:
            raise RuntimeError(f"case {row['sig']}: ranks used different timers {sorted(map(str, timers))}")
        aligns = {r.get("rank_align") for r in rows}     # new: MKMTP-T07
        if len(aligns) > 1:
            raise RuntimeError(f"case {row['sig']}: ranks used different alignments {sorted(map(str, aligns))}")
        out = dict(row)
        out.pop("samples", None)
        out.pop("start_ns", None)
        starts = [r.get("start_ns") for r in rows]
        if len(rows) > 1 and all(starts) and len({len(s) for s in starts}) == 1:
            # new: MKMTP-T07 the ranks' host start-event stamps per sample (median skew, us; the stamp follows
            # start.record()): with rank_align "none" it is what the per-sample max adds to the layer; with
            # "deadline_gate" the host side of what is left of it: the gate-open stamps (rank_gap_us: the device side)
            out["start_skew_us"] = round(_median([(max(col) - min(col)) / 1e3 for col in zip(*starts)]), 1)
        retakes = [r.get("align_retakes") for r in rows]
        if all(x is not None for x in retakes):
            out["align_retakes"] = max(retakes)     # new: MKMTP2 samples retaken by all ranks (a missed deadline)
        for k in ("ms", "wall_ms", "host_ms"):
            vals = [r.get(k) for r in rows]
            out[k] = None if any(v is None for v in vals) else max(vals)
        samples = [r.get("samples") for r in rows]
        if out["ms"] is not None and all(samples) and len({len(s) for s in samples}) == 1:
            # A sample ends when its slowest rank does; take that per sample, then the median.
            cols = [max(col) for col in zip(*samples)]
            out["ms"] = _median(cols)
            # S1: the 90th percentile of the same per-sample times (the leg's dispersion; _measure's contention check)
            out["ms_p90"] = _quantile(cols, 0.9)
            # new: MKMTP2 information: median per-sample |slowest - fastest rank| elapsed (us), the start skew as the
            # GPUs saw it (a rank that starts early waits for the others inside its window)
            out["rank_gap_us"] = round(_median([(max(col) - min(col)) * 1e3 for col in zip(*samples)]), 1)
        primed = [r.get("primed") for r in rows]
        if any(p is None for p in primed):
            out.pop("primed", None)
        else:
            out["primed"] = all(primed)
        out["rank_ms"] = [r.get("ms") for r in rows]
        merged.append(out)
    return merged


# from: kernel_workflow/layer/scripts/mp_harness.py:merge_correct:668 @044c6464
def merge_correct(per_rank):
    ok = all(pr.get("ok") is True for pr in per_rank)
    incomplete = [pr.get("incomplete") for pr in per_rank if pr.get("incomplete")]
    return ok, incomplete, {f"rank{r}": pr.get("report") for r, pr in enumerate(per_rank)}


_CHECKS = None


# from: kernel_workflow/layer/scripts/mp_harness.py:check_legs_async:677 @044c6464
def check_legs_async(h, task_dir, base, overlay, meta):
    """``harness_lib.assert_legs_differ`` in a background thread (a Future): it only imports the
    framework on the CPU, so it runs while the pools set up. Call ``.result()`` before sending a
    pool any command."""
    global _CHECKS
    if _CHECKS is None:
        from concurrent.futures import ThreadPoolExecutor
        _CHECKS = ThreadPoolExecutor(max_workers=16, thread_name_prefix="legs_differ")
    return _CHECKS.submit(h.assert_legs_differ, task_dir, base, overlay, meta)


# from: kernel_workflow/layer/scripts/mp_harness.py:start_legs:688 @044c6464 cut: <task>/harness_lib.py -> <task>/mk_ut/harness_lib.py (D-3)
def start_legs(task_dir, meta):
    """(harness_lib, baseline_overlay, candidate_overlay, check Future) -- see check_legs_async."""
    h = _load("harness_lib", os.path.join(task_dir, "mk_ut", "harness_lib.py"))
    # Adapters copied into an overlay find the task through this, not through their own path.
    os.environ["MK_TASK_DIR"] = os.path.abspath(task_dir)
    base, cand = h.build_candidate_overlay(task_dir, meta)
    return h, base, cand, check_legs_async(h, task_dir, base, cand, meta)


# from: kernel_workflow/layer/scripts/mp_harness.py:legs:697 @044c6464
def legs(task_dir, meta):
    """(baseline_overlay, candidate_overlay) after the harness_lib direction assert."""
    h, base, cand, check = start_legs(task_dir, meta)
    check.result()
    return h, base, cand


# from: kernel_workflow/layer/scripts/mp_harness.py:_median:704 @044c6464
def _median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


# from: kernel_workflow/layer/scripts/mp_harness.py:_quantile:710 @044c6464
def _quantile(xs, q):
    """Linear-interpolated ``q`` quantile of a non-empty list."""
    s = sorted(xs)
    pos = (len(s) - 1) * float(q)
    i = int(math.floor(pos))
    j = min(i + 1, len(s) - 1)
    return s[i] + (s[j] - s[i]) * (pos - i)


# S1 (2026-11-25): how a leg pair is timed. Bands are NOT here and did not change: the stub band is
# freeze_layer.SPEED_BAND / verify_freeze.SPEEDUP_BAND [0.90, 1.10]; this only decides how many interleaved
# baseline/candidate pairs are taken and how they are reduced.
#  "candidate" (default: unittest runs of a real candidate, gates, optimize lanes): exactly TIMING_MIN_PAIRS pairs.
#      Before S1 the loop stopped at the first pair whose ratio left ``undecided`` (one outlier pair could decide a
#      speedup on reps=1); the speedup is still median(baseline ms) / median(candidate ms) over the pairs.
#  "stub" (the Freeze stub == native: freeze smoke, verify_freeze timing, stage native-vs-native smoke): at least
#      STUB_MIN_PAIRS clean pairs, speedup = median of the clean pairs' ratios; a pair one of whose legs shows the
#      interference signature (below) is "contended": recorded, counted in reps, not used, and followed by a backoff
#      sleep; at most STUB_MAX_PAIRS pairs. ``timing_status`` = "contended" when the result cannot be trusted
#      (fewer than STUB_MIN_CLEAN clean pairs, or the clean ratios themselves scatter by more than STUB_SPREAD_MAX):
#      consumers then report "timing contended" -- still a failure when the speedup is out of band, but a
#      different category from "the stub is really slower".
# from: kernel_workflow/layer/scripts/mp_harness.py:TIMING_MODES:732 @044c6464 cut: pair counts / spread bound from CONSTANTS.json
TIMING_MODES = ("candidate", "stub")
TIMING_MIN_PAIRS = C["TIMING_MIN_PAIRS"]
STUB_MIN_PAIRS = C["STUB_MIN_PAIRS"]
STUB_MAX_PAIRS = C["STUB_MAX_PAIRS"]
STUB_MIN_CLEAN = C["STUB_MIN_CLEAN"]
STUB_SPREAD_MAX = C["STUB_SPREAD_MAX"]   # (p75 - p25) / median of the clean pair ratios
STUB_BACKOFF_S = (2.0, 5.0, 10.0, 20.0)
STUB_BACKOFF_BUDGET_S = 60.0    # per case
# Interference signature of one leg of a pair, judged against the OTHER leg of the same pair (in a stub pair both
# legs run the same kernels, so a dispersion one leg has and the other has not is not the code's): the slowest /
# fastest rank median, or the per-sample p90 / p50, exceeds CONTENDED_ABS and CONTENDED_REL x the other leg's.
# from: kernel_workflow/layer/scripts/mp_harness.py:CONTENDED_ABS:743 @044c6464 cut: values bound from CONSTANTS.json
CONTENDED_ABS = C["CONTENDED_ABS"]
CONTENDED_REL = C["CONTENDED_REL"]


# from: kernel_workflow/layer/scripts/mp_harness.py:measure_legs:747 @044c6464
def measure_legs(task_dir, meta, *, base, cand, timeout=3600, max_reps=None, undecided=(0.95, 1.10),
                 pools=None, mode="candidate", sleep=None, labels=("native", "candidate")):
    """``harness_lib.measure_legs`` semantics (interleaved B,C pairs, medians), with every leg on all ranks.
    Also returns per-case timing receipts. ``mode`` "candidate" | "stub" (S1, see TIMING_MODES); ``max_reps``
    caps the candidate pairs (default TIMING_MIN_PAIRS, never fewer); ``undecided`` is kept for callers and no
    longer stops the loop early.

    The legs run in the ``labels`` (baseline, candidate) pools of ``pools`` (opened here when absent).
    No other pool may be running a command meanwhile: the samples would share the GPUs."""
    if mode not in TIMING_MODES:
        raise ValueError(f"timing mode {mode!r} is not one of {TIMING_MODES}")
    own = pools is None
    if own:
        pools = open_pools(task_dir, [("native", base), ("candidate", cand)], timeout=timeout)
    try:
        return _measure(pools[labels[0]], pools[labels[1]], undecided, max_reps, mode=mode, sleep=sleep)
    finally:
        if own:
            close_pools(pools)


# from: kernel_workflow/layer/scripts/mp_harness.py:_leg_dispersion:768 @044c6464
def _leg_dispersion(rec):
    """(rank spread, sample spread) of one merged timing row: slowest / fastest rank median and the per-sample
    p90 / p50 (1.0 when not reported)."""
    rk = [x for x in (rec.get("rank_ms") or []) if isinstance(x, (int, float)) and x > 0]
    rank = (max(rk) / min(rk)) if len(rk) > 1 else 1.0
    ms, p90 = rec.get("ms"), rec.get("ms_p90")
    samp = (p90 / ms) if isinstance(ms, (int, float)) and ms > 0 and isinstance(p90, (int, float)) else 1.0
    return rank, samp


# from: kernel_workflow/layer/scripts/mp_harness.py:pair_contended:778 @044c6464
def pair_contended(brec, orec):
    """The legs of one pair whose dispersion is the interference signature (see CONTENDED_ABS / _REL): a list of
    "baseline" / "current", empty for a clean pair."""
    b, o = _leg_dispersion(brec), _leg_dispersion(orec)
    out = []
    for leg, mine, other in (("baseline", b, o), ("current", o, b)):
        if any(m > CONTENDED_ABS and m > CONTENDED_REL * x for m, x in zip(mine, other)):
            out.append(leg)
    return out


# from: kernel_workflow/layer/scripts/mp_harness.py:_host_load:789 @044c6464
def _host_load():
    try:
        return round(os.getloadavg()[0] / (os.cpu_count() or 1), 2)
    except (OSError, AttributeError):
        return None


# from: kernel_workflow/layer/scripts/mp_harness.py:_measure:796 @044c6464 cut: MKMTP-T07 rank_align + start_skew_us in the per-case row
def _measure(bpool, cpool, undecided, max_reps, mode="candidate", sleep=None):
    sleep = sleep or time.sleep
    stub = mode == "stub"
    n_cand = max(TIMING_MIN_PAIRS, int(max_reps or TIMING_MIN_PAIRS))
    sigs = bpool.run("list")[0]["sigs"]
    per_case, receipt = [], {}
    for sig in sigs:
        row, pairs, backoff_i, slept = None, [], 0, 0.0
        while True:
            b = merge_time(bpool.run("time", bucket=sig))
            o = merge_time(cpool.run("time", bucket=sig))
            if not b or not o:
                break
            row = row or b[0]
            bm_, om_ = b[0].get("ms"), o[0].get("ms")
            pairs.append({"b": b[0], "o": o[0], "ratio": (bm_ / om_) if (bm_ and om_) else None,
                          "contended": pair_contended(b[0], o[0]), "load": _host_load()})
            if not stub:
                if len(pairs) >= n_cand:
                    break
                continue
            clean = [p for p in pairs if not p["contended"] and p["ratio"]]
            if len(pairs) >= STUB_MAX_PAIRS:
                break
            if len(clean) >= STUB_MIN_PAIRS and _ratio_spread([p["ratio"] for p in clean]) <= STUB_SPREAD_MAX:
                break
            if pairs[-1]["contended"] and backoff_i < len(STUB_BACKOFF_S) and slept < STUB_BACKOFF_BUDGET_S:
                d = min(STUB_BACKOFF_S[backoff_i], STUB_BACKOFF_BUDGET_S - slept)
                backoff_i += 1
                slept += d
                sleep(d)
        if row is None:
            continue
        bms = [p["b"].get("ms") for p in pairs]
        oms = [p["o"].get("ms") for p in pairs]
        ratios = [p["ratio"] for p in pairs]
        use = [p for p in pairs if p["ratio"]]
        clean = [p for p in use if not p["contended"]]
        if stub and len(clean) >= STUB_MIN_CLEAN:
            use = clean     # too few clean pairs: every pair is used and the case is "contended" (never dropped)
        gb = [p["b"]["ms"] for p in use]
        go = [p["o"]["ms"] for p in use]
        bm, om = (_median(gb) if gb else None), (_median(go) if go else None)
        if stub:
            ur = [p["ratio"] for p in use]
            speedup = _median(ur) if ur else None
            spread = _ratio_spread(ur) if ur else None
            status = ("contended" if len(clean) < STUB_MIN_CLEAN or (spread is not None and spread > STUB_SPREAD_MAX)
                      else "ok")
        else:
            speedup = (bm / om) if (bm and om) else None
            spread = _ratio_spread([r for r in ratios if r]) if any(ratios) else None
            status = "ok"
        # the receipt / rank_ms of the pair whose ratio is the median of the pairs used (the last pair if none)
        rep = _median_pair(use) or pairs[-1]
        brec, orec = rep["b"], rep["o"]
        good = [r for r in ratios if r]
        loads = [p["load"] for p in pairs if p["load"] is not None]
        per_case.append({"sig": sig, "regime": row.get("regime", ""), "m": row.get("m"),
                         "baseline_ms": bm, "optimized_ms": om,
                         "speedup": speedup, "reps": len(pairs),
                         "speedup_spread": ((max(good) - min(good)) / _median(good)) if len(good) > 1 else 0.0,
                         "timing_mode": mode, "timing_status": status, "clean": len(clean),
                         "pair_ratios": [round(r, 4) if r else r for r in ratios],
                         "contended_pairs": [i for i, p in enumerate(pairs) if p["contended"]],
                         "ratio_spread": round(spread, 4) if spread is not None else None,
                         "backoff_s": round(slept, 1), "host_load": [min(loads), max(loads)] if loads else None,
                         "rank_align": brec.get("rank_align"),                    # new: MKMTP-T07
                         "start_skew_us": {"baseline": brec.get("start_skew_us"), "current": orec.get("start_skew_us")},
                         "align_retakes": {"baseline": brec.get("align_retakes"), "current": orec.get("align_retakes")},
                         "rank_ms": {"baseline": brec.get("rank_ms"), "current": orec.get("rank_ms")}})
        # the receipt of ONE pair (the representative one, as rank_ms; before S1: the last pair's) -- not the AND over
        # every pair, which would make the primed check stricter than before with more pairs
        receipt[sig] = {leg: ({"primed": rec.get("primed"), "host_ms": rec.get("host_ms")}
                              if "primed" in rec else {})
                        for leg, rec in (("baseline", brec), ("current", orec))}
        receipt[sig]["cache_mode"] = (brec.get("cache_condition") or {}).get("mode")
    return per_case, receipt


# from: kernel_workflow/layer/scripts/mp_harness.py:_ratio_spread:873 @044c6464
def _ratio_spread(rs):
    """(p75 - p25) / median of a list of ratios (0.0 for one value)."""
    rs = [r for r in rs if r]
    if len(rs) < 2:
        return 0.0
    m = _median(rs)
    return (_quantile(rs, 0.75) - _quantile(rs, 0.25)) / m if m else float("inf")


# from: kernel_workflow/layer/scripts/mp_harness.py:_median_pair:882 @044c6464
def _median_pair(pairs):
    ps = sorted((p for p in pairs if p["ratio"]), key=lambda p: p["ratio"])
    return ps[(len(ps) - 1) // 2] if ps else None


# from: kernel_workflow/layer/scripts/mp_harness.py:baseline_noise:887 @044c6464
def baseline_noise(report):
    """Worst random-draw error of the native ``refs`` leg against the native ``oracle`` leg.

    Two processes, same seeds, same code: this is the run-to-run noise of the native layer,
    the floor any tolerance must clear. ``None`` when no finite number was reported.
    """
    errs = [c.get("max_rel_err") for rep in (report or {}).values() if isinstance(rep, dict)
            for c in rep.get("random") or [] if isinstance(c, dict)]
    errs = [e for e in errs if isinstance(e, (int, float)) and math.isfinite(e)]
    return {"max_rel_err": max(errs) if errs else None, "cases": len(errs)}


CORRECTNESS_POOLS = ("native", "native_refs", "candidate")


# from: kernel_workflow/layer/scripts/mp_harness.py:correctness_specs:902 @044c6464
def correctness_specs(base, cand):
    """Pools for ``run_correctness`` + ``measure_legs``. ``oracle`` and ``refs`` run in two
    different native processes, so ``BASELINE_NOISE`` stays a run-to-run (cross-process) noise."""
    return [("native", base), ("native_refs", base), ("candidate", cand)]


# D6 (design §6.3): an Optimize task dir times its candidate against the fused seed, not the native layer.
PERF_BASELINE_KINDS = ("kernel_src",)
PERF_BASELINE_POOL = "perf_baseline"
_SEED_TASK_SKIP = ("kernel_src", "_cand_overlay", "__pycache__", ".git", ".geak", "gate_work")


# from: kernel_workflow/layer/scripts/mp_harness.py:perf_baseline:914 @044c6464
def perf_baseline(task, meta):
    """None without ``meta.perf_baseline``; else {kind, dir, sha256 of the seed tree}. A malformed marker, a
    missing seed dir or a seed whose tree no longer matches the marker's ``sha256`` raises RuntimeError."""
    pb = meta.get("perf_baseline")
    if pb is None:
        return None
    rel = pb.get("dir") if isinstance(pb, dict) else None
    if not isinstance(pb, dict) or pb.get("kind") not in PERF_BASELINE_KINDS:
        raise RuntimeError(f"meta.perf_baseline {pb!r}: kind must be one of {PERF_BASELINE_KINDS}")
    if not isinstance(rel, str) or rel in ("", ".", "..", "kernel_src") or os.path.isabs(rel) or os.sep in rel:
        raise RuntimeError(f"meta.perf_baseline.dir {rel!r}: must name a dir of the task other than kernel_src")
    path = os.path.join(task, rel)
    if not os.path.isdir(path):
        raise RuntimeError(f"meta.perf_baseline.dir {rel}: no such dir in {task}")
    sha = sha256_tree(path)
    if pb.get("sha256") and pb["sha256"] != sha:
        raise RuntimeError(f"{rel}/ changed: sha256 {sha[:12]} != {str(pb['sha256'])[:12]} (the seed is the timing "
                           "baseline and is never edited)")
    return {"kind": pb["kind"], "dir": rel, "sha256": sha}


# from: kernel_workflow/layer/scripts/mp_harness.py:seed_task:935 @044c6464
def seed_task(task, pb):
    """A scratch task dir whose kernel_src/ is the seed ``<task>/<pb.dir>``; every other entry links to the task's
    (a top-level .py is copied: a script's dir must be the leg's own for the sys.path guard). Its candidate
    overlay (``harness_lib.build_candidate_overlay``) binds the seed exactly as the task's binds kernel_src, and
    MK_TASK_DIR/kernel_src lookups and candidate_kv_layout then read the seed. The caller removes it."""
    root = tempfile.mkdtemp(prefix="mk_perf_baseline_")
    for name in sorted(os.listdir(task)):
        src = os.path.join(task, name)
        if name in _SEED_TASK_SKIP or name == pb["dir"] or name.startswith("_baseline_random"):
            continue
        if name.endswith(".py") and os.path.isfile(src):
            shutil.copy2(src, os.path.join(root, name))
        else:
            os.symlink(src, os.path.join(root, name))
    os.symlink(os.path.join(task, pb["dir"]), os.path.join(root, "kernel_src"))
    return root


# from: kernel_workflow/layer/scripts/mp_harness.py:leg_plan:953 @044c6464
def leg_plan(base, cand, do_corr, do_time, seed=None):
    """(pool specs, timing (baseline, candidate) pool labels, late specs) of ``main``. ``seed`` = (seed task dir,
    its overlay) when meta.perf_baseline is set: the timing baseline is then that pool; correctness keeps its
    pools. With correctness the seed pool is a late spec, opened only for timing after the native pools close
    (at most three pools resident); a timing-only run opens it up front instead of the native pool."""
    specs = correctness_specs(base, cand) if do_corr else [("native", base), ("candidate", cand)]
    if not (seed and do_time):
        return specs, ("native", "candidate"), []
    pool = [(PERF_BASELINE_POOL, seed[1], seed[0])]
    if do_corr:
        return specs, (PERF_BASELINE_POOL, "candidate"), pool
    return [s for s in specs if s[0] != "native"] + pool, (PERF_BASELINE_POOL, "candidate"), []


# from: kernel_workflow/layer/scripts/mp_harness.py:blob_prefix:967 @044c6464
def blob_prefix(task_dir):
    return os.path.join(os.path.abspath(task_dir), "_baseline_random")


# from: kernel_workflow/layer/scripts/mp_harness.py:run_correctness:971 @044c6464
def run_correctness(task_dir, meta, *, base, cand, seed=0, timeout=3600, pools=None):
    """Native ``oracle`` + ``refs`` legs record every reference; the candidate leg checks against them.

    Runs in ``pools`` (``correctness_specs``; opened and closed here when absent).
    Returns ``(ok, incomplete, report, noise)``.
    """
    own = pools is None
    if own:
        pools = open_pools(task_dir, correctness_specs(base, cand), timeout=timeout)
    try:
        return _correctness(pools, blob_prefix(task_dir), seed)
    finally:
        if own:
            close_pools(pools)


# from: kernel_workflow/layer/scripts/mp_harness.py:_correctness:987 @044c6464
def _correctness(pools, blob, seed):
    oracle = pools["native"].run("oracle", baseline_blob=blob, seed=seed)
    b_ok, b_incomplete, b_report = merge_correct(pools["native_refs"].run("refs", baseline_blob=blob, seed=seed))
    noise = baseline_noise(b_report)
    blind = next((r.get("blind") for r in oracle or [] if isinstance(r, dict) and r.get("blind")), None)
    if blind:
        noise["blind_draws"] = blind
    screen = draw_screen(oracle)
    if screen is not None:
        noise["draw_screen"] = screen
    if b_incomplete:
        return False, b_incomplete, b_report, noise
    if not b_ok:
        return False, ["the NATIVE layer fails this task's own checks (baseline refs leg); cases.py "
                       "or the tolerance is wrong, not the candidate: "
                       + json.dumps(b_report, default=str)[:2000]], b_report, noise
    ok, incomplete, report = merge_correct(pools["candidate"].run("correct", baseline_blob=blob, seed=seed))
    return ok, incomplete, report, noise


# ---------------------------------------------------------------------------
# Rank-agreeing capture and timing
# ---------------------------------------------------------------------------
# harness_lib captures and times per process. With a collective in the callable that is
# unsound twice over: a capture that fails on one rank only (harness_lib then silently runs
# that rank eager) leaves the ranks issuing mismatched collectives, and each rank's own
# cache flush skews the ranks so a collective mostly measures the skew. These versions keep
# harness_lib's measurement policy (read-evict flush, CUDA events, receipt fields) and add
# cross-rank agreement on the capture and a host barrier before every sample.
#
# MKMTP-T07 / MKMTP2 (2026-12-23): + the ranks open every timed sample at one agreed instant (``start_deadline``).
# Each rank times its own window from ITS start event, and the callable's collectives make the earliest-started rank
# wait for the last one, so a rank's sample = the layer + its lead over the slowest-to-start rank, and merge_time's
# per-sample max measures layer + |start skew|. With a host barrier only the skew is bimodal on the T07 host (gloo
# barrier exit; the waiting thread's core in C6, exit latency 190 us): ~5-30 us or ~100-600 us, so a native-vs-native
# stub pair showed 0.62-1.50, none contended (MKMTP/t07 FINDINGS: per-sample |rank0 - rank1 elapsed| tracks the host
# start skew, correlation +0.92..+0.99).
# A GPU rendezvous (device all_reduce, then a host busy-poll of an event after it; MKMTP 387e1ae7) did NOT remove it:
# the ranks see the collective complete at different times (MKMTP2 probe d1: rank gap tracks the skew of the first
# true query, correlation +1.00; 65-90 us when one rank enters the collective ~200 us late on a slow host), and in
# trial i2 rounds 1-2 every leg carried 84-160 us. Its first version (a GPU delay ahead of the start event) did align
# the GPUs but hid host work of the timed call (review), so it is not an option either.
# Now (MKMTP2): after the host barrier the ranks agree on a start deadline on the host's CLOCK_MONOTONIC (gloo
# all-reduce MAX of each rank's now + lead). Each rank then enqueues a GPU-side GATE (``_StartGate``: a stream wait
# on a host-memory flag, hipStreamWaitValue32) followed by its start event, busy-spins to the deadline (no sleeping
# thread), opens the gate with ONE host store and only then launches the call: the start event is stamped when the
# GPU sees the store, so the window opens at the deadline whatever the host costs of start.record(), and host work
# inside the call is still inside the window (the stream is empty up to the gate: nothing of the call is enqueued
# before the deadline, unlike 940a0b2e's GPU delay). Measured on T07 (MKMTP2 probes d3-d7): with the deadline alone
# (start.record() after the spin) one rank's record + launch ran 3-5x slower than its peer's for whole legs on this
# shared host (core speed; start skew 10-28 us, acceptance a1-a6 not met); with the gate, rank gaps <= 10 us there.
# A sample whose deadline was missed by any rank (the deadline already passed when it became known, or the gate
# opened more than RANK_ALIGN_SLACK_US after it) is retaken by ALL ranks together (ctl.agree), decided on host stamps
# only, never on the sample's duration. The lead is FIXED (the same idle gap before every start event of every leg,
# MKMTP2 review) and long enough that the spinning core is at full speed when it launches the call (a core that
# slept in the gloo wait runs at ~40% speed for the first 3-4 ms of a spin: intel_pstate HWP ramp on the T07 host).
# Too many retakes refuse the leg (RuntimeError: no timing, never unaligned samples). Ranks on different hosts /
# clock namespaces are refused (one CLOCK_MONOTONIC is required); so is multi-rank timing without the HIP gate.
# Unchanged: the per-sample max over ranks, the medians, the band [0.9, 1.1], the contention / dispersion rules,
# the reductions.
RANK_ALIGN_LEAD_US = 8000               # the start deadline is this far ahead of the last rank's proposal
RANK_ALIGN_SLACK_US = 50                # a gate opened later than this after the deadline: retake
RANK_ALIGN_MAX_RETAKES = 100            # per time_case: beyond this the leg is refused (RuntimeError)


# from: kernel_workflow/layer/scripts/mp_harness.py:_Ctl:1017 @044c6464 cut: MKMTP2 hosts (one clock check) + agree_max for start_deadline
class _Ctl:
    """Host-side control plane over a gloo group (no GPU stream involvement). ``hosts``: each rank's host / clock
    identity (``_clock_identity``), gathered once; ``start_deadline`` needs them all equal (MKMTP2)."""

    def __init__(self, torch):
        self.torch, self.group, self.hosts = torch, None, None
        dist = torch.distributed
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            self.group = dist.new_group(backend="gloo")
            hosts = [None] * dist.get_world_size()                  # new: MKMTP2
            dist.all_gather_object(hosts, _clock_identity(), group=self.group)
            self.hosts = hosts

    def agree_max(self, value):
        """new: MKMTP2 the max over the ranks of an integer (gloo all-reduce MAX); ``value`` for one rank."""
        if self.group is None:
            return int(value)
        t = self.torch.tensor([int(value)], dtype=self.torch.int64)
        self.torch.distributed.all_reduce(t, op=self.torch.distributed.ReduceOp.MAX, group=self.group)
        return int(t.item())

    def agree(self, ok):
        if self.group is None:
            return bool(ok)
        flag = self.torch.tensor([1 if ok else 0], dtype=self.torch.int32)
        self.torch.distributed.all_reduce(flag, op=self.torch.distributed.ReduceOp.MIN, group=self.group)
        return bool(flag.item())

    def barrier(self):
        if self.group is not None:
            self.torch.distributed.barrier(group=self.group)


# from: kernel_workflow/layer/scripts/mp_harness.py:_capture_ctx:1038 @044c6464
def _capture_ctx(cases):
    import contextlib
    make = getattr(cases, "capture_context", None)
    return make() if make else contextlib.nullcontext()


# from: kernel_workflow/layer/scripts/mp_harness.py:_capture:1044 @044c6464
def _capture(torch, call, *, cases, settle_s, warmup=3):
    """Capture one ``call()`` into a CUDA graph; None on failure.

    ``settle_s`` lets the NCCL watchdog retire the warm-up collectives first: it queries
    their events from another thread, which HIP rejects while the stream is capturing.
    """
    try:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(max(1, warmup)):
                call()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        time.sleep(settle_s)
        g = torch.cuda.CUDAGraph()
        with _capture_ctx(cases):
            with torch.cuda.graph(g, capture_error_mode="thread_local"):
                call()
        torch.cuda.synchronize()
        return g
    except Exception as exc:
        sys.stderr.write(f"[mp_harness] capture failed: {exc!r}\n")
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        return None


# from: kernel_workflow/layer/scripts/mp_harness.py:capture_agreed:1074 @044c6464
def capture_agreed(torch, ctl, call, *, cases, settle_s, tries=3):
    """A graph every rank captured, or None on every rank."""
    for _ in range(max(1, tries)):
        g = _capture(torch, call, cases=cases, settle_s=settle_s)
        if ctl.agree(g is not None):
            return g
        del g
        ctl.barrier()
    return None


# from: kernel_workflow/layer/scripts/mp_harness.py:time_case:1085 @044c6464 cut: MKMTP2 agreed deadline + GPU start gate before every start event (+ retake by all ranks) + start_ns / rank_align / align_retakes
def time_case(h, torch, ctl, call, *, graph, cases, settle_s, warmup=10, repeats=50):
    """``harness_lib.time_op(detail=True)`` fields plus per-sample ``samples`` (ms)."""
    if not torch.cuda.is_available():
        return h.time_op(call, graph=graph, detail=True) or {}
    policy = h.cache_policy()
    h._flush_buffer(torch, policy["bytes"])
    g = capture_agreed(torch, ctl, call, cases=cases, settle_s=settle_s) if graph else None
    fn, timer = (g.replay, "cuda_event_graph") if g is not None else (call, "cuda_event")
    for _ in range(max(1, warmup)):
        fn()
    aligned = _rank_aligned(ctl)             # new: MKMTP2 (refuses ranks that do not share one host clock)
    gate = _start_gate(torch) if aligned else None     # new: MKMTP2 (refuses a platform without a working HIP gate)
    torch.cuda.synchronize()
    ctl.barrier()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    dev, wall, starts = [], [], []
    stream, retakes = torch.cuda.current_stream(), 0     # new: MKMTP2 (looked up outside the deadline path)
    while len(dev) < max(1, repeats):
        h.flush_cache(torch, mb=policy["bytes"] // (1 << 20))
        torch.cuda.synchronize()
        ctl.barrier()
        if aligned:                          # new: MKMTP2 every rank's window opens at one agreed host instant
            deadline, known_in_time = start_deadline(ctl, RANK_ALIGN_LEAD_US)
            token = gate.arm(stream)         # the GPU waits here for the gate ...
            try:
                start.record(stream)         # ... so the start event is stamped when the gate opens
                spin_until(deadline)
            finally:
                gate.open(token)             # one host store (always: a closed gate would hang the stream)
        else:
            start.record(stream)
        t0 = time.perf_counter()
        stamp = time.monotonic_ns()          # new: MKMTP-T07 host start stamp (merge_time: start_skew_us)
        fn()
        end.record(stream)
        end.synchronize()
        if aligned and not ctl.agree(known_in_time and stamp - deadline <= RANK_ALIGN_SLACK_US * 1000):
            # new: MKMTP2 a missed deadline (host stamps only): every rank drops this sample and retakes it
            retakes += 1
            if retakes > RANK_ALIGN_MAX_RETAKES:
                raise RuntimeError(f"rank alignment: {retakes} timed samples missed their start deadline "
                                   f"(lead {RANK_ALIGN_LEAD_US} us, slack {RANK_ALIGN_SLACK_US} us); the leg is not timed")
            continue
        wall.append((time.perf_counter() - t0) * 1e3)
        dev.append(start.elapsed_time(end))
        starts.append(stamp)
    ctl.barrier()
    host = h._host_dispatch_ms(torch, fn)
    ctl.barrier()
    d, w = _median(dev), _median(wall)
    out = h._timing_result(d, w, timer, True, host, host < d, policy)
    out["samples"] = dev
    out["start_ns"] = starts
    out["rank_align"] = "deadline_gate" if aligned else "none"
    out["align_retakes"] = retakes
    return out


# new: MKMTP2
def _clock_identity():
    """This process's host and CLOCK_MONOTONIC identity: hostname, kernel boot id, time namespace (a time namespace
    may offset CLOCK_MONOTONIC). Ranks with equal identities read one CLOCK_MONOTONIC."""
    def read(path, how):
        try:
            return how(path)
        except OSError:
            return None
    def text(path):
        with open(path) as fh:
            return fh.read().strip()
    boot = read("/proc/sys/kernel/random/boot_id", text)
    tns = read("/proc/self/ns/time", lambda p: os.stat(p).st_ino)     # None: a kernel without time namespaces
    return [socket.gethostname(), boot, tns]


# new: MKMTP2
def _rank_aligned(ctl):
    """True when the ranks' timed samples are opened at a shared deadline (more than one rank), False for one rank;
    refuses (RuntimeError) ranks that do not share one host clock (no aligned timing is possible for them)."""
    if getattr(ctl, "group", None) is None:
        return False
    hosts = ctl.hosts or []
    if len(hosts) < 2 or any(x is None for x in hosts[0][:2]) or any(x != hosts[0] for x in hosts):
        raise RuntimeError(f"rank alignment: the ranks of this leg do not share one host clock {hosts}; "
                           "multi-rank timing needs every rank on one host (one CLOCK_MONOTONIC)")
    return True


# new: MKMTP2
def start_deadline(ctl, lead_us):
    """Agree on a start instant on the shared CLOCK_MONOTONIC: the max over the ranks of now + ``lead_us``. Returns
    (deadline_ns, known_in_time): False when the deadline had already passed when this rank learnt it, i.e. this rank
    starts late (the caller retakes the sample on every rank)."""
    deadline = ctl.agree_max(time.monotonic_ns() + int(lead_us) * 1000)
    return deadline, time.monotonic_ns() < deadline


# new: MKMTP2
def spin_until(deadline):
    """Busy-spin until CLOCK_MONOTONIC reaches ``deadline`` (ns); never sleep (a sleeping thread's wake-up latency is
    the skew being removed, and a core that slept runs slow for its first milliseconds)."""
    while time.monotonic_ns() < deadline:
        pass


# new: MKMTP2
class _StartGate:
    """A GPU-side gate on this rank's stream: ``arm(stream)`` enqueues a wait until a host-memory flag reaches a new
    token (hipStreamWaitValue32, GTE, on coherent mapped pinned memory), ``open(token)`` stores the token (one host
    store, the GPU proceeds). Built once per process; RuntimeError where the HIP API is not available."""

    HOST_MALLOC_FLAGS = 0x40000000 | 0x2      # hipHostMallocCoherent | hipHostMallocMapped
    WAIT_GTE = 0x0                            # hipStreamWaitValueGte

    def __init__(self, torch):
        import ctypes
        if not getattr(getattr(torch, "version", None), "hip", None):
            raise RuntimeError("rank alignment: the start gate needs ROCm/HIP (hipStreamWaitValue32); multi-rank "
                               "timing without it is refused (MKMTP2)")
        lib, err = None, []
        for name in _loaded_hip_paths() + ["libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"]:
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError as exc:
                err.append(str(exc))
        if lib is None:
            raise RuntimeError(f"rank alignment: libamdhip64 not loadable ({err}); multi-rank timing refused")
        host, dev = ctypes.c_void_p(), ctypes.c_void_p()
        rc = lib.hipHostMalloc(ctypes.byref(host), ctypes.c_size_t(64), ctypes.c_uint(self.HOST_MALLOC_FLAGS))
        if rc == 0:
            rc = lib.hipHostGetDevicePointer(ctypes.byref(dev), host, ctypes.c_uint(0))
        if rc != 0:
            raise RuntimeError(f"rank alignment: start gate memory not available (hip error {rc})")
        lib.hipStreamWaitValue32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint,
                                             ctypes.c_uint32]
        self._ctypes, self.lib, self.dev = ctypes, lib, dev
        self.flag = ctypes.c_uint32.from_address(host.value)
        self.flag.value = 0
        self.token = 0

    def arm(self, stream):
        if self.token >= 0xFFFFFFF0:          # 32-bit wrap: the stream is idle here (the last sample synchronized)
            self.flag.value, self.token = 0, 0
        self.token += 1
        rc = self.lib.hipStreamWaitValue32(self._ctypes.c_void_p(stream.cuda_stream), self.dev, self.token,
                                           self.WAIT_GTE, 0xFFFFFFFF)
        if rc != 0:
            self.flag.value = self.token
            raise RuntimeError(f"rank alignment: hipStreamWaitValue32 failed (hip error {rc})")
        return self.token

    def open(self, token):
        self.flag.value = token

    def self_test(self, torch, hold_s=0.002):
        """The gate must hold the stream: an event recorded behind a closed gate is not complete after ``hold_s``,
        and is once the gate opens. RuntimeError otherwise (the wait was not applied: no aligned timing)."""
        stream = torch.cuda.current_stream()
        torch.cuda.synchronize()
        ev = torch.cuda.Event()
        token = self.arm(stream)
        try:
            ev.record(stream)
            spin_until(time.monotonic_ns() + int(hold_s * 1e9))
            held = not ev.query()
        finally:
            self.open(token)
        ev.synchronize()
        if not held:
            raise RuntimeError("rank alignment: the start gate did not hold the stream (hipStreamWaitValue32 not "
                               "applied); multi-rank timing refused")


# new: MKMTP2
def _loaded_hip_paths():
    """The libamdhip64 file(s) this process has mapped (torch's own HIP runtime), first: a second runtime loaded by
    name would not know torch's stream handles."""
    try:
        with open("/proc/self/maps") as fh:
            paths = [ln.split()[-1] for ln in fh if "libamdhip64.so" in ln and ln.split()[-1].startswith("/")]
    except OSError:
        return []
    return list(dict.fromkeys(paths))


_GATE = []


# new: MKMTP2
def _start_gate(torch):
    if not _GATE:
        gate = _StartGate(torch)
        gate.self_test(torch)
        _GATE.append(gate)
    return _GATE[0]


# from: kernel_workflow/layer/scripts/mp_harness.py:check_graph_replay_agreed:1119 @044c6464
def check_graph_replay_agreed(h, torch, ctl, *, cases_mod, settle_s):
    """Drop-in for ``harness_lib.check_graph_replay`` with an agreed capture.

    Unlike harness_lib, a capture that fails everywhere is a FAIL, not a skip: the layer
    deploys under the graph, and an uncapturable candidate cannot be deployed.
    """
    def check(fill, run, read_out, cases, tol, capture_idx=0, warmup=3):
        if not cases:
            return True, [{"case": "graph_replay", "correct": True, "max_rel_err": None,
                           "note": "skipped: no cases"}]
        fill(cases[capture_idx])
        g = capture_agreed(torch, ctl, run, cases=cases_mod, settle_s=settle_s)
        if g is None:
            return False, [{"case": "graph_replay", "correct": False, "max_rel_err": None,
                            "note": "capture failed on at least one rank"}]
        per, all_ok = [], True
        for c in cases:
            try:
                fill(c)
                g.replay()
                torch.cuda.synchronize()
                ok, err = h.correct(read_out(), c["ref"], tol)
                per.append({"case": c.get("sig", ""), "correct": ok,
                            "max_rel_err": round(err, 5) if math.isfinite(err) else None,
                            "note": "graph_replay"})
            except Exception as exc:
                ok = False
                per.append({"case": c.get("sig", ""), "correct": False, "max_rel_err": None,
                            "note": f"graph_replay_raised: {exc!r}"})
            all_ok = all_ok and ok
        return all_ok, per
    return check


# ---------------------------------------------------------------------------
# Rank worker
# ---------------------------------------------------------------------------

# from: kernel_workflow/layer/scripts/mp_harness.py:_Rank:1157 @044c6464 cut: hook module <task>/cases.py -> <task>/layer_hooks.py (D-1); <task>/harness_lib.py -> mk_ut/; layer_compare.py -> mk_ut/compare.py (self.cmp); new lines: S-6 install_s6, S-7 install_judge_fix_t25b under meta.judge_options.judge_fix, S-3 wrap_topk under meta.compare.topk_out
class _Rank:
    """One rank's process state: the framework set up once, then any number of leg commands."""

    def __init__(self, task):
        t0 = time.monotonic()
        self.task = os.path.abspath(task)
        self.meta = _meta(self.task)
        self.h = _load("harness_lib", os.path.join(self.task, "mk_ut", "harness_lib.py"))
        self.cases = _load("layer_hooks", os.path.join(self.task, "layer_hooks.py"))     # the hook module (D-1)
        self.cmp = _load("mk_ut_compare", os.path.join(self.task, "mk_ut", "compare.py"))
        self.cmp.install_s6(self.h)          # new: S-6 integer / bool leaves exact
        self.rank, self.world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
        self.torch = self.h._torch()
        if self.torch.cuda.is_available():
            self.torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", self.rank)))
        t1 = time.monotonic()
        self.cases.setup(self.h, self.meta, self.rank, self.world)
        if (self.meta.get("judge_options") or {}).get("judge_fix") == self.cmp.JUDGE_FIX_T25B:   # new: S-7
            self.cmp.install_judge_fix_t25b(self.h, self.meta)
        self.ctl = _Ctl(self.torch)
        self.settle_s = float(self.meta.get("capture_settle_s", 0.3))
        self.h.check_graph_replay = check_graph_replay_agreed(self.h, self.torch, self.ctl,
                                                              cases_mod=self.cases, settle_s=self.settle_s)
        cmp = self.meta.get("compare") or {}
        if cmp.get("form") in ("decoder_residual", "carried"):
            self.h.correct = self.cmp.make_correct(self.h, cmp)
        if self.cmp.declared(self.meta):     # new: S-3 the returned top-k judged (OLD: cases_sglang_topk._arm)
            self.h.correct = self.cmp.wrap_topk(self.h, self.h.correct)
        start = _proc_start_wall()
        self.profile = {"pre_harness_s": round(_EXEC_WALL - start, 2) if start else None,
                        "import_s": round(t1 - t0, 2), "setup_s": round(time.monotonic() - t1, 2),
                        "ready_wall": time.time()}
        try:
            # The caching allocator only: HIP context, RCCL and library workspaces come on top.
            self.profile["torch_reserved_gb"] = round(self.torch.cuda.memory_reserved() / 1e9, 2)
        except Exception:
            pass

    def do(self, mode, *, bucket="", seed=0, draws=0, baseline_blob=""):
        h, cases, meta, torch, rank = self.h, self.cases, self.meta, self.torch, self.rank
        a = argparse.Namespace(bucket=bucket, seed=int(seed), draws=int(draws), baseline_blob=baseline_blob)
        result = {"rank": rank}
        if mode == "list":
            result["sigs"] = [c["sig"] for c in cases.timing_cases(h, meta)]
        elif mode == "time":
            graph = h.deployment_graph_mode(meta.get("regime", {}))
            sel = [c for c in cases.timing_cases(h, meta) if not a.bucket or c["sig"] == a.bucket]
            rows = []
            for c in sel:
                r = time_case(h, torch, self.ctl, lambda c=c: cases.call(c["args"]), graph=graph,
                              cases=cases, settle_s=self.settle_s)
                row = {"sig": c["sig"], "regime": c.get("regime", ""), "m": c.get("m"),
                       "ms": r.get("ms"), "wall_ms": r.get("wall_ms"), "timer": r.get("timer"),
                       "cache_condition": r.get("cache_condition"), "samples": r.get("samples"),
                       "start_ns": r.get("start_ns"), "rank_align": r.get("rank_align"),    # new: MKMTP-T07
                       "align_retakes": r.get("align_retakes")}
                if "primed" in r:
                    row.update(primed=r["primed"], host_ms=r["host_ms"])
                rows.append(row)
            result["cases"] = rows
        elif mode == "oracle":
            device = "cuda" if torch.cuda.is_available() else "cpu"
            draws = a.draws or int(meta.get("random_draws", 3))
            pick = _draw_picker(cases, self.ctl, torch, device)
            blob, seeds = {}, {"random": {}, "replay": {}}
            for shape in cases.random_shapes(h, meta):
                for i in range(max(1, draws)):
                    s0 = int(a.seed) + i
                    sd, out = pick(shape["make_inputs"], s0, label=shape["sig"])
                    if sd != s0:
                        seeds["random"][f"{shape['sig']}|{s0}"] = sd
                    blob[f"{shape['sig']}|{i}"] = _detach(out)
            spec = getattr(cases, "replay_draws_spec", None)
            if spec is not None and hasattr(cases, "informative"):
                rs = spec(h, meta)
                for s0 in rs["seeds"]:
                    sd, _ = pick(rs["make_inputs"], int(s0), with_alt=bool(rs.get("with_alt")), label="replay")
                    if sd != int(s0):
                        seeds["replay"][str(s0)] = sd
            if pick.blind:
                seeds["blind"] = pick.blind
            if pick.screened:
                seeds["screened"] = pick.screened
            seeds["screen_stats"], seeds["screen_log"] = pick.stats, pick.log
            path = f"{a.baseline_blob}.rank{rank}.pt"
            torch.save(blob, path)
            with open(_seeds_path(a.baseline_blob, rank), "w") as fh:
                json.dump(seeds, fh)
            if rank == 0 and (seeds["random"] or seeds["replay"]):
                why = {k: v["reasons"] for k, v in pick.screened.items()}
                sys.stderr.write("[mp_harness] redrew uninformative draws (router near tie / indexer top-k boundary "
                                 f"tie): {json.dumps({k: seeds[k] for k in ('random', 'replay')})} "
                                 f"screened {json.dumps(why)}\n")
            result.update(out=path, n=len(blob), redrawn=seeds, blind=pick.blind)
        elif mode == "refs":
            book = RefBook(h)
            result.update(_correct(h, cases, meta, a, rank, torch, book))
            torch.save(book.dump(), _refs_path(a.baseline_blob, rank))
        elif mode == "correct":
            path = _refs_path(a.baseline_blob, rank)
            if not os.path.isfile(path):
                result.update(ok=False, incomplete=f"native refs missing: {path}", report={})
            else:
                book = RefBook(h, torch.load(path, map_location="cpu"))
                result.update(_correct(h, cases, meta, a, rank, torch, book))
        else:
            raise ValueError(mode)
        return result

    def close(self):
        if hasattr(self.cases, "teardown"):
            self.cases.teardown()


# from: kernel_workflow/layer/scripts/mp_harness.py:_write_json:1264 @044c6464
def _write_json(path, obj):
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, default=str)
    os.replace(tmp, path)


# from: kernel_workflow/layer/scripts/mp_harness.py:_rank_main:1271 @044c6464
def _rank_main(a):
    rk = _Rank(a.task)
    try:
        result = rk.do(a.mode, bucket=a.bucket, seed=a.seed, draws=a.draws, baseline_blob=a.baseline_blob)
    finally:
        rk.close()
    _write_json(a.out, result)


# from: kernel_workflow/layer/scripts/mp_harness.py:_serve_main:1280 @044c6464
def _serve_main(a):
    """Pool worker: set up once, then run one leg command per stdin line (see ``RankPool``)."""
    rank = int(os.environ["RANK"])
    rk = _Rank(a.task)
    _write_json(os.path.join(a.ctl, f"rank{rank}.ready.json"), dict(rk.profile, pid=os.getpid()))
    try:
        for line in sys.stdin:
            if not line.strip():
                continue
            cmd = json.loads(line)
            if cmd.get("mode") == "exit":
                break
            t0 = time.monotonic()
            result = rk.do(cmd["mode"], **cmd.get("params", {}))
            result["seconds"] = round(time.monotonic() - t0, 3)
            _write_json(os.path.join(a.ctl, f"rank{rank}.{int(cmd['seq'])}.json"), result)
    finally:
        rk.close()


# from: kernel_workflow/layer/scripts/mp_harness.py:_to_device:1300 @044c6464
def _to_device(obj, device):
    if isinstance(obj, (tuple, list)):
        return type(obj)(_to_device(o, device) for o in obj)
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    return obj.to(device) if hasattr(obj, "to") else obj


# from: kernel_workflow/layer/scripts/mp_harness.py:RefBook:1308 @044c6464
class RefBook:
    """Native outputs of the eager / sequence / graph-replay / KV-write comparisons, in check order.

    ``wrap(kind, check, attr, owner)`` returns ``check`` with ``owner.<attr>`` (the comparison it makes,
    ``h.correct`` by default) swapped for the duration of the call. Recording (native ``refs``
    leg): every compared output is kept. Replaying
    (candidate ``correct`` leg): the n-th comparison of ``kind`` is made against the n-th
    recorded native output, whatever ``ref`` the case carries. Both legs run the same
    ``cases.py`` through the same sequence of checks, so the n-th comparisons line up; a
    count that differs is a failure.
    """

    KINDS = ("eager", "graph_replay", "sequence", "kv_write")

    def __init__(self, h, recorded=None):
        self.h = h
        self.recording = recorded is None
        self.recorded = {k: list((recorded or {}).get(k, [])) for k in self.KINDS}
        self.cursor = {k: 0 for k in self.KINDS}

    def wrap(self, kind, check, attr="correct", owner=None):
        h, book = self.h, self
        owner = h if owner is None else owner

        def correct_against_native(out, ref, tol, _orig):
            i = book.cursor[kind]
            book.cursor[kind] += 1
            if book.recording:
                book.recorded[kind].append(_detach(out))
                return _orig(out, ref, tol) if ref is not None else (True, 0.0)
            native = book.recorded[kind]
            if i >= len(native):
                return False, float("inf")
            dev = next((t.device for t in h.flatten_outputs(out) if hasattr(t, "device")), "cpu")
            return _orig(out, _to_device(native[i], dev), tol)

        def wrapped(*args, **kwargs):
            orig = getattr(owner, attr)
            setattr(owner, attr, lambda out, ref, tol: correct_against_native(out, ref, tol, orig))
            try:
                return check(*args, **kwargs)
            finally:
                setattr(owner, attr, orig)

        return wrapped

    def mismatches(self):
        if self.recording:
            return []
        return [f"{k}: candidate made {self.cursor[k]} comparisons, the native leg recorded "
                f"{len(self.recorded[k])}" for k in self.KINDS if self.cursor[k] != len(self.recorded[k])]

    def dump(self):
        return dict(self.recorded)


# from: kernel_workflow/layer/scripts/mp_harness.py:_detach:1364 @044c6464
def _detach(out):
    if isinstance(out, (tuple, list)):
        return type(out)(_detach(o) for o in out)
    if isinstance(out, dict):
        return {k: _detach(v) for k, v in out.items()}
    if hasattr(out, "detach"):
        return out.detach().clone().cpu()
    return out


# -- Sequence and KV-write checks (layer tasks only, so here and not in the shared harness_lib) ---------

# from: kernel_workflow/layer/scripts/mp_harness.py:check_correct_sequence:1376 @044c6464 cut: MKDRAFT5-3 the case's phase copied into its report entry (_case_phase); G-1: a case's own tol is capped by compare.fresh_tol(meta) (case_tol; meta passed in, default None = the layer tol for every tol-carrying case); the report's tol is the effective one
def check_correct_sequence(h, call, ordered_cases, tol, meta=None):
    """``harness_lib.check_correct_sequence`` with a per-case tol: the cases run in their recorded
    temporal order (WITH repeats), every output held live, then each is compared with ``h.correct``
    (so the ``RefBook`` / ``layer_compare`` swaps apply).

    `ordered_cases` is a list of {"args", "ref", "sig"}, optionally "tol" (that case's own tol, else
    `tol`). Returns (all_ok, per_case_list)."""
    outs = [call(c["args"]) for c in ordered_cases]     # all live — a shared-buffer return is caught
    per_case = []
    all_ok = True
    for i, (c, out) in enumerate(zip(ordered_cases, outs)):
        ctol = case_tol(c, tol, meta)     # new: G-1 (was: c.get("tol") or tol)
        ok, err = h.correct(out, c["ref"], ctol)
        all_ok = all_ok and ok
        per_case.append({"case": f"seq[{i}]:{c.get('sig','')}", "correct": ok,
                         "max_rel_err": round(err, 5) if math.isfinite(err) else None,
                         **({"tol": ctol} if c.get("tol") else {}), **_case_phase(c)})
    return all_ok, per_case


# new: MKDRAFT5-3 (runbook 8 gap 2)
def _case_phase(c):
    """``{"phase": ...}`` of a hook case that names the phase of the step it was built from (a sequence / fresh /
    kv_write step whose sig does not parse to a phase), else {}: copied into the report entry, judged by
    ``controls.case_phase`` (an unknown phase, or one contradicting the sig, counts as none)."""
    ph = c.get("phase") if isinstance(c, dict) else None
    return {"phase": ph} if isinstance(ph, str) and ph else {}


# new: G-1
def case_tol(c, tol, meta):
    """The tol a sequence case is judged at. The layer ``tol``, unless the case carries its own ``"tol"`` (the
    hook's fresh-sequence steps): that one is never trusted as is -- it is capped by the judge's
    ``compare.fresh_tol(meta)`` (``min(case tol, fresh_tol)``; a case tol that is not a finite number counts as
    the fresh tol), and without a fresh tol (``fresh_tol(meta)`` None, or no meta) the case is judged at the
    layer tol."""
    if not c.get("tol"):
        return tol
    ft = _compare.fresh_tol(meta)
    if ft is None:
        return tol
    try:
        ct = float(c["tol"])
    except (TypeError, ValueError):
        return ft
    return min(ct, ft) if math.isfinite(ct) else ft


# One code of the cache format = the spacing of its values at the larger magnitude of the two:
# (mantissa bits, minimum normal exponent).
KV_FORMATS = {"fp8_e4m3fnuz": (3, -7), "fp8_e4m3fn": (3, -6), "bf16": (7, -126)}
# from: kernel_workflow/layer/scripts/mp_harness.py:KV_WRITE_MAX_FAR:1398 @044c6464 cut: values bound from CONSTANTS.json
KV_WRITE_MAX_FAR = C["KV_WRITE_MAX_FAR"]        # of the written entries: more than one code apart
# of the written entries: one code apart. A correct fused MiMo full_moe layer flips up to 15% (random
# fresh steps); a wrong rounding mode (truncation for RTNE) flips about half.
KV_WRITE_MAX_DIFFER = C["KV_WRITE_MAX_DIFFER"]
# x rms of the written entries: near zero the codes are finer than the upstream noise (MiMo full_moe:
# 2 - 4 codes, up to 1.5% of rms, on entries below 10% of rms).
KV_WRITE_ABS_FLOOR = C["KV_WRITE_ABS_FLOOR"]   # = 2.0 ** -5


# from: kernel_workflow/layer/scripts/mp_harness.py:correct_kv_cache:1407 @044c6464
def correct_kv_cache(out, ref, fmt):
    """The candidate's cache after a step against the native leg's, entry by entry, in codes of ``fmt``.

    ``out`` / ``ref``: ``(cache after, cache before)`` as float32 values of the same layout; the
    written entries are those either leg changed. One code apart is what a bf16-level difference
    upstream of the write rounds to (another GEMM order); a wrong scale, slot or layout is several
    codes on most of them, a skipped write the whole captured value. Returns (ok, frac one code
    apart, note)."""
    import torch
    if str(fmt).startswith("state:"):
        # a Mamba-style state cache's values (cases_vllm.state_values): judged as an fp32 state, in bf16
        # codes (both legs' after / before rounded to bf16, then the bf16 rule)
        def r16(x):
            if isinstance(x, (tuple, list)):
                return type(x)(r16(v) for v in x)
            return x.to(torch.bfloat16).float() if hasattr(x, "to") else x
        r = correct_kv_cache(r16(out), r16(ref), "bf16")
        return (r[0], r[1], "state judged in bf16 codes: " + (r[2] if len(r) > 2 else ""))
    a, s = out
    b = (ref[0] if isinstance(ref, (tuple, list)) else ref).to(a.device)
    s = s.to(a.device)
    mant, emin = KV_FORMATS[fmt]

    def same(x, y):
        return (x == y) | (torch.isnan(x) & torch.isnan(y))

    written = ~same(a, s) | ~same(b, s)
    n = int(written.sum())
    if n == 0:
        return True, 0.0, "no entry written by either leg"
    a, b = a[written], b[written]
    mag = torch.maximum(a.abs(), b.abs()).nan_to_num(nan=0.0)
    code = torch.exp2(torch.floor(torch.log2(mag.clamp_min(2.0 ** emin))) - mant)
    rms = float(b.nan_to_num(nan=0.0).pow(2).mean().sqrt())
    d = torch.where(same(a, b), torch.zeros_like(a), (a - b).abs())
    differ = int((d != 0).sum())
    far_m = ~(d <= torch.clamp_min(code, KV_WRITE_ABS_FLOOR * rms) * 1.001)
    far = int(far_m.sum())
    ok = far <= KV_WRITE_MAX_FAR * n and differ <= KV_WRITE_MAX_DIFFER * n
    note = f"{n} written, {differ} differ, {far} more than one {fmt} code apart"
    if far:
        note += (f" (|ref| up to {float(b[far_m].abs().nan_to_num(nan=float('inf')).max()):.3g}, "
                 f"diff up to {float(d[far_m].nan_to_num(nan=float('inf')).max()):.3g}, rms {rms:.3g})")
    return ok, differ / n, note


# The comparison ``check_kv_write`` / ``check_kv_write_caches`` make, looked up at call time so
# ``RefBook.wrap(..., attr="correct_kv_cache", owner=KV_CHECK)`` can swap it for one call.
KV_CHECK = types.SimpleNamespace(correct_kv_cache=correct_kv_cache)


# from: kernel_workflow/layer/scripts/mp_harness.py:check_kv_write:1458 @044c6464 cut: MKDRAFT5-3 the case's phase copied into its report entry (_case_phase)
def check_kv_write(call, cases, written, fmt):
    """Run each case, then compare the whole cache it left to the native leg's (``correct_kv_cache``).

    ``cases``: [{"sig", "args", "seed"}], ``seed`` the cache before the call as ``written`` returns
    it; ``written(args)`` -> the cache after the call as float32 values. The comparison is recorded
    on the native leg and replayed on the candidate's (``RefBook``). The verdict does not depend on
    the layer tol, so ``max_rel_err`` is None (a failure is a failure at every tol) and the fraction
    one code apart is ``kv_code_frac``. Returns (all_ok, per_case_list)."""
    per_case, all_ok = [], True
    for i, c in enumerate(cases):
        call(c["args"])
        r = KV_CHECK.correct_kv_cache((written(c["args"]), c["seed"]), None, fmt)
        ok, frac = bool(r[0]), float(r[1])
        all_ok = all_ok and ok
        per_case.append({"case": f"kv_write[{i}]:{c.get('sig', '')}", "correct": ok, "max_rel_err": None,
                         "kv_code_frac": round(frac, 5), **({"note": r[2]} if len(r) > 2 else {}), **_case_phase(c)})
    return all_ok, per_case


# -- KV-write check of a layer with several caches ---------------------------------------------------
#
# Packed records mix fields (fp8 codes, bf16, UE8M0 / fp32 scales). A raw "one byte apart" budget is
# unsound on a scale or bf16 high byte (2x..4x). Known layouts are judged field-aware / decoded:
#   bytes:fp8_ds_mla  — vLLM block page [..., bs, R]: all tokens' 576 B data then all 8 B UE8M0
#                       scales (not per-token 584). Decoded nope (fp8×scale) one fp8 code; rope one
#                       bf16 code. A bare scale+1 with stale codes still fails (~2x values).
#   132 B fp8 rows    — same block packing (all dim-B data, then all fp32 scales); decoded one fp8
#                       code.
# Unknown packed shapes stay exact (fail-closed).

_DS_MLA_NOPE, _DS_MLA_ROPE, _DS_MLA_QB = 448, 64, 64
_DS_MLA_DATA = _DS_MLA_NOPE + 2 * _DS_MLA_ROPE                 # 576
_DS_MLA_SCALE = 8
_DS_MLA_RECORD = _DS_MLA_DATA + _DS_MLA_SCALE                  # 584
_FP8_ROW_DIM, _FP8_ROW_SCALE_B, _FP8_ROW_RECORD = 128, 4, 132
# Same budgets as correct_kv_cache (one code of the field's format).
_PACKED_KV_FORMATS = {"fp8": (3, -7), "bf16": (7, -126)}
# from: kernel_workflow/layer/scripts/mp_harness.py:_PACKED_MAX_FAR:1495 @044c6464 cut: values bound from CONSTANTS.json (KV_WRITE_*: the same 0.01, 0.25, 2.0 ** -5)
_PACKED_MAX_FAR, _PACKED_MAX_DIFFER, _PACKED_ABS_FLOOR = C["KV_WRITE_MAX_FAR"], C["KV_WRITE_MAX_DIFFER"], C["KV_WRITE_ABS_FLOOR"]


# from: kernel_workflow/layer/scripts/mp_harness.py:_packed_cds:1498 @044c6464
def _packed_cds(fmt):
    s = str(fmt)
    return s.split(":", 1)[1] if s.startswith("bytes:") else s


# from: kernel_workflow/layer/scripts/mp_harness.py:_as_u8:1503 @044c6464
def _as_u8(x):
    import torch
    return x.round().clamp(0, 255).to(torch.uint8)


# from: kernel_workflow/layer/scripts/mp_harness.py:_one_code_stats:1508 @044c6464
def _one_code_stats(a, b, mant, emin):
    """Compare value tensors ``a`` / ``b`` with the correct_kv_cache one-code rule. Returns
    (n, differ, far)."""
    import torch

    def same(x, y):
        return (x == y) | (torch.isnan(x) & torch.isnan(y))

    n = int(a.numel())
    if n == 0:
        return 0, 0, 0
    mag = torch.maximum(a.abs(), b.abs()).nan_to_num(nan=0.0)
    code = torch.exp2(torch.floor(torch.log2(mag.clamp_min(2.0 ** emin))) - mant)
    rms = float(b.nan_to_num(nan=0.0).pow(2).mean().sqrt())
    d = torch.where(same(a, b), torch.zeros_like(a), (a - b).abs())
    differ = int((d != 0).sum())
    far = int((~(d <= torch.clamp_min(code, _PACKED_ABS_FLOOR * rms) * 1.001)).sum())
    return n, differ, far


# from: kernel_workflow/layer/scripts/mp_harness.py:_one_code_ok:1528 @044c6464
def _one_code_ok(n, differ, far):
    if n == 0:
        return True
    return far <= _PACKED_MAX_FAR * n and differ <= _PACKED_MAX_DIFFER * n


# from: kernel_workflow/layer/scripts/mp_harness.py:_fp8_view:1534 @044c6464
def _fp8_view(u):
    """``u`` uint8 codes -> float32 fp8 values (try fnuz then fn)."""
    import torch
    for dt in (getattr(torch, "float8_e4m3fnuz", None), torch.float8_e4m3fn):
        if dt is None:
            continue
        try:
            return u.contiguous().view(dt).float()
        except Exception:
            continue
    raise RuntimeError("no fp8 dtype available for packed KV decode")


# from: kernel_workflow/layer/scripts/mp_harness.py:_block_split_bytes:1547 @044c6464
def _block_split_bytes(pages_u8, data_bytes, scale_bytes):
    """``pages_u8`` [..., bs, R] -> (data [..., bs, data_bytes], scale [..., bs, scale_bytes])."""
    bs = pages_u8.shape[-2]
    flat = pages_u8.reshape(*pages_u8.shape[:-2], -1)
    need = bs * (data_bytes + scale_bytes)
    if flat.shape[-1] < need:
        raise ValueError(f"block of {flat.shape[-1]} bytes < {bs} x ({data_bytes}+{scale_bytes})")
    data = flat[..., :bs * data_bytes].reshape(*pages_u8.shape[:-2], bs, data_bytes)
    scale = flat[..., bs * data_bytes:need].reshape(*pages_u8.shape[:-2], bs, scale_bytes)
    return data, scale, need


# from: kernel_workflow/layer/scripts/mp_harness.py:_block_written_tokens:1559 @044c6464
def _block_written_tokens(written, bs, data_bytes, scale_bytes, row_bytes):
    """Which of the ``bs`` tokens in each page had any written byte (data or scale)."""
    import torch
    # written [..., bs, R] -> flat [..., bs*R]; map token t's bytes
    lead = written.shape[:-2]
    Wf = written.reshape(*lead, -1)
    tok = torch.zeros(*lead, bs, dtype=torch.bool, device=written.device)
    for t in range(bs):
        d = Wf[..., t * data_bytes:(t + 1) * data_bytes]
        sc = Wf[..., bs * data_bytes + t * scale_bytes: bs * data_bytes + (t + 1) * scale_bytes]
        tok[..., t] = d.any(-1) | sc.any(-1)
    return tok


# from: kernel_workflow/layer/scripts/mp_harness.py:_correct_kv_ds_mla:1573 @044c6464
def _correct_kv_ds_mla(a, b, s, written, fmt):
    """Field-aware compare for ``fp8_ds_mla`` in vLLM **block** page layout.

    Pages are ``[..., bs, R]`` (R >= 584): bytes ``[0, bs*576)`` are per-token data (448 fp8 + 128
    bf16), bytes ``[bs*576, bs*584)`` are per-token UE8M0 scales. Trailing pad must match on write.
    Judged on decoded values (fp8×scale one fp8 code, rope one bf16 code) so GEMM-order / near-zero
    code noise within one code still passes; a wrong scale without matching codes fails."""
    import torch
    nope, rope, qb = _DS_MLA_NOPE, _DS_MLA_ROPE, _DS_MLA_QB
    data_b, sc_b, rec = _DS_MLA_DATA, _DS_MLA_SCALE, _DS_MLA_RECORD
    if a.dim() < 2 or a.shape[-1] < rec:
        return False, 1.0, f"ds_mla shape {tuple(a.shape)} needs [..., bs, R>={rec}] ({fmt})"
    bs, R = int(a.shape[-2]), int(a.shape[-1])
    A, B, W = _as_u8(a), _as_u8(b), written
    try:
        Ad, As, need = _block_split_bytes(A, data_b, sc_b)
        Bd, Bs, _ = _block_split_bytes(B, data_b, sc_b)
    except ValueError as e:
        return False, 1.0, f"{e}; field-aware ds_mla ({fmt})"
    # pad beyond the block payload
    if R * bs > need:
        Wf = W.reshape(*W.shape[:-2], -1)
        Af = A.reshape(*A.shape[:-2], -1)
        Bf = B.reshape(*B.shape[:-2], -1)
        pad_w = Wf[..., need:]
        if bool(pad_w.any()) and bool(((Af[..., need:] != Bf[..., need:]) & pad_w).any()):
            return False, 1.0, f"packed pad bytes differ; field-aware ds_mla block ({fmt})"
    tok_w = _block_written_tokens(W, bs, data_b, sc_b, R)
    if not bool(tok_w.any()):
        return True, 0.0, "no byte written by either leg"
    # decode written tokens only
    Ad_w, As_w = Ad[tok_w], As[tok_w]
    Bd_w, Bs_w = Bd[tok_w], Bs[tok_w]
    n_sc = -(-nope // qb)  # 7; 8th scale byte is pad
    try:
        qa = _fp8_view(Ad_w[..., :nope]) * torch.exp2(As_w[..., :n_sc].float() - 127.0).repeat_interleave(qb, -1)[..., :nope]
        qb_ = _fp8_view(Bd_w[..., :nope]) * torch.exp2(Bs_w[..., :n_sc].float() - 127.0).repeat_interleave(qb, -1)[..., :nope]
    except Exception:
        return False, 1.0, f"fp8 decode unavailable; field-aware ds_mla block ({fmt})"
    mant_f, emin_f = _PACKED_KV_FORMATS["fp8"]
    n_c, d_c, f_c = _one_code_stats(qa.reshape(-1), qb_.reshape(-1), mant_f, emin_f)
    ok_c = _one_code_ok(n_c, d_c, f_c)
    ra = Ad_w[..., nope:data_b].contiguous().view(torch.bfloat16).float().reshape(-1)
    rb = Bd_w[..., nope:data_b].contiguous().view(torch.bfloat16).float().reshape(-1)
    mant_b, emin_b = _PACKED_KV_FORMATS["bf16"]
    n_r, d_r, f_r = _one_code_stats(ra, rb, mant_b, emin_b)
    ok_r = _one_code_ok(n_r, d_r, f_r)
    # unused UE8M0 pad bytes (per-token indices n_sc..sc_b) must match when written
    if sc_b > n_sc:
        Wf = W.reshape(*W.shape[:-2], -1)
        Af = A.reshape(*A.shape[:-2], -1)
        Bf = B.reshape(*B.shape[:-2], -1)
        for t in range(bs):
            off0 = bs * data_b + t * sc_b + n_sc
            off1 = bs * data_b + t * sc_b + sc_b
            ww = Wf[..., off0:off1]
            if bool(ww.any()) and bool(((Af[..., off0:off1] != Bf[..., off0:off1]) & ww).any()):
                return False, 1.0, f"unused UE8M0 pad differs; field-aware ds_mla block ({fmt})"
    n, differ, far = n_c + n_r, d_c + d_r, f_c + f_r
    ok = ok_c and ok_r
    note = (f"{n} field entries, {differ} differ, {far} far "
            f"(decoded fp8×UE8M0 one-code / bf16 one-code); field-aware ds_mla block ({fmt})")
    return ok, (differ / n if n else 0.0), note


# from: kernel_workflow/layer/scripts/mp_harness.py:_correct_kv_fp8_row:1638 @044c6464
def _correct_kv_fp8_row(a, b, s, written, fmt):
    """Field-aware compare for index-key pages in **block** layout: all ``dim`` fp8 bytes then all
    fp32 scales (page ``[..., bs, R]``, R >= 132)."""
    import torch
    dim, sc_b, rec = _FP8_ROW_DIM, _FP8_ROW_SCALE_B, _FP8_ROW_RECORD
    if a.dim() < 2 or a.shape[-1] < rec:
        return False, 1.0, f"fp8_row shape {tuple(a.shape)} needs [..., bs, R>={rec}] ({fmt})"
    bs, R = int(a.shape[-2]), int(a.shape[-1])
    A, B, W = _as_u8(a), _as_u8(b), written
    try:
        Ad, As, need = _block_split_bytes(A, dim, sc_b)
        Bd, Bs, _ = _block_split_bytes(B, dim, sc_b)
    except ValueError as e:
        return False, 1.0, f"{e}; field-aware fp8_row ({fmt})"
    if R * bs > need:
        Wf = W.reshape(*W.shape[:-2], -1)
        Af = A.reshape(*A.shape[:-2], -1)
        Bf = B.reshape(*B.shape[:-2], -1)
        pad_w = Wf[..., need:]
        if bool(pad_w.any()) and bool(((Af[..., need:] != Bf[..., need:]) & pad_w).any()):
            return False, 1.0, f"packed pad bytes differ; field-aware fp8_row block ({fmt})"
    tok_w = _block_written_tokens(W, bs, dim, sc_b, R)
    if not bool(tok_w.any()):
        return True, 0.0, "no byte written by either leg"
    try:
        qa = _fp8_view(Ad[tok_w]) * As[tok_w].contiguous().view(torch.float32).reshape(-1, 1)
        qb = _fp8_view(Bd[tok_w]) * Bs[tok_w].contiguous().view(torch.float32).reshape(-1, 1)
    except Exception:
        return False, 1.0, f"fp8 decode unavailable; field-aware fp8_row block ({fmt})"
    mant, emin = _PACKED_KV_FORMATS["fp8"]
    n, differ, far = _one_code_stats(qa.reshape(-1), qb.reshape(-1), mant, emin)
    ok = _one_code_ok(n, differ, far)
    note = (f"{n} field entries, {differ} differ, {far} far "
            f"(decoded fp8×fp32 one-code); field-aware fp8_row block ({fmt})")
    return ok, (differ / n if n else 0.0), note


# from: kernel_workflow/layer/scripts/mp_harness.py:correct_kv_bytes:1675 @044c6464
def correct_kv_bytes(out, ref, fmt):
    """``correct_kv_cache`` for a packed cache (``bytes:<dtype>``, values = bytes 0..255).

    Known layouts are compared field-aware (see module note above). Unknown shapes stay byte-exact
    (fail-closed). Returns (ok, frac differing, note)."""
    a, s = out
    b = (ref[0] if isinstance(ref, (tuple, list)) else ref).to(a.device)
    s = s.to(a.device)
    if a.shape != b.shape or a.shape != s.shape:
        return False, 1.0, f"cache shape {tuple(a.shape)} vs native {tuple(b.shape)} ({fmt})"
    written = (a != s) | (b != s)
    n = int(written.sum())
    if n == 0:
        return True, 0.0, "no byte written by either leg"
    cds = _packed_cds(fmt)
    last = a.shape[-1] if a.dim() >= 1 else 0
    # vLLM pages are [n_blocks, bs, R]; require a block axis so we don't misread a flat vector.
    if cds == "fp8_ds_mla" and a.dim() >= 2 and last >= _DS_MLA_RECORD:
        return _correct_kv_ds_mla(a, b, s, written, fmt)
    if (a.dim() >= 2 and last >= _FP8_ROW_RECORD and last < _DS_MLA_RECORD and cds != "fp8_ds_mla"):
        return _correct_kv_fp8_row(a, b, s, written, fmt)
    d = (a[written] - b[written]).abs()
    differ, far = int((d != 0).sum()), int((d > 1).sum())
    return differ == 0, differ / n, (f"{n} bytes written, {differ} differ ({far} more than one apart); "
                                     f"packed records are compared exactly ({fmt})")


# from: kernel_workflow/layer/scripts/mp_harness.py:kv_compare:1702 @044c6464
def kv_compare(orig, h):
    """``correct_kv_cache`` extended to the formats of a multi-cache layer: ``fp32`` state in bf16 codes
    (the layer's activations are bf16; an fp32-exact write passes trivially), ``bytes:*`` packed records
    (``correct_kv_bytes``: field-aware for known layouts, else exact); the value formats go to ``orig``
    unchanged."""
    def bf16(x):
        import torch
        if isinstance(x, (tuple, list)):
            return type(x)(bf16(v) for v in x)
        return x.to(torch.bfloat16).float() if hasattr(x, "to") else x

    def cmp(out, ref, fmt):
        if fmt == "fp32":   # both legs' after / before rounded to bf16, then the bf16 rule
            r = orig(bf16(out), bf16(ref), "bf16")
            return (r[0], r[1], "fp32 state judged in bf16 codes: " + (r[2] if len(r) > 2 else "")) \
                if len(r) > 1 else r
        if str(fmt).startswith("bytes"):
            return correct_kv_bytes(out, ref, fmt)
        return orig(out, ref, fmt)
    return cmp


# from: kernel_workflow/layer/scripts/mp_harness.py:check_kv_write_caches:1724 @044c6464 cut: MKDRAFT5-3 the case's phase copied into its report entry (_case_phase)
def check_kv_write_caches(h, call, cases, written, fmts):
    """``check_kv_write`` for a layer with several KV caches: each case runs once, then every
    cache it left is compared to the native leg's in that cache's format (``fmts``: {name: format},
    ``written(args)`` / ``case["seed"]``: {name: float32 values}), one report entry per cache
    ``kv_write:<name>[i]:<sig>``, so a cache whose write is wrong fails on its own."""
    per_case, all_ok = [], True
    for i, c in enumerate(cases):
        call(c["args"])
        after = written(c["args"])
        for name, fmt in fmts.items():
            r = KV_CHECK.correct_kv_cache((after[name], c["seed"][name]), None, fmt)
            ok, frac = bool(r[0]), float(r[1])
            all_ok = all_ok and ok
            per_case.append({"case": f"kv_write:{name}[{i}]:{c.get('sig', '')}", "correct": ok,
                             "max_rel_err": None, "kv_code_frac": round(frac, 5),
                             **({"note": r[2]} if len(r) > 2 else {}), **_case_phase(c)})
    return all_ok, per_case


# from: kernel_workflow/layer/scripts/mp_harness.py:check_kv_write_caches_book:1743 @044c6464
def check_kv_write_caches_book(h, book, call, cases, written, fmts):
    """``check_kv_write_caches`` through the RefBook (native leg records, candidate leg compares against
    the record), with ``correct_kv_cache`` extended by ``kv_compare`` for the call."""
    saved = KV_CHECK.correct_kv_cache
    KV_CHECK.correct_kv_cache = kv_compare(saved, h)
    try:
        check = book.wrap("kv_write", lambda *a: check_kv_write_caches(h, *a), attr="correct_kv_cache",
                          owner=KV_CHECK)
        return check(call, cases, written, fmts)
    finally:
        KV_CHECK.correct_kv_cache = saved


# from: kernel_workflow/layer/scripts/mp_harness.py:_compare_call:1756 @044c6464
def _compare_call(cases):
    """The call the correctness checks compare (``cases.compare_call`` when the cases define one, e.g. to
    hand ``layer_compare`` the native side's inputs); timing and independence use ``cases.call``."""
    return getattr(cases, "compare_call", cases.call)


# from: kernel_workflow/layer/scripts/mp_harness.py:_refs_path:1762 @044c6464
def _refs_path(blob_prefix, rank):
    return f"{blob_prefix}.refs.rank{rank}.pt"


# from: kernel_workflow/layer/scripts/mp_harness.py:_seeds_path:1766 @044c6464
def _seeds_path(blob_prefix, rank):
    return f"{blob_prefix}.seeds.rank{rank}.json"


# from: kernel_workflow/layer/scripts/mp_harness.py:REDRAWS:1770 @044c6464 cut: values bound from CONSTANTS.json
REDRAWS, REDRAW_STRIDE = C["REDRAWS"], C["REDRAW_STRIDE"]


SCREEN_REASONS = ("router_near_tie", "indexer_topk_tie")   # cases.screen_note()["reasons"] (cases_vllm)


# from: kernel_workflow/layer/scripts/mp_harness.py:_draw_picker:1776 @044c6464
def _draw_picker(cases, ctl, torch, device):
    """``pick(make_inputs, seed, with_alt=True) -> (seed used, native output)``: with ``cases.informative``,
    a draw whose native output every rank does not find informative (e.g. its only token a router near tie,
    so the branch is never compared; or an indexer top-k boundary tie, so the native output is not a function
    of the inputs) is redrawn at ``seed + k * REDRAW_STRIDE``, at most ``REDRAWS`` times.
    ``with_alt`` False for a draw compared without an alternative branch. A draw still uninformative after
    the last redraw is kept and listed in ``pick.blind`` (``"<label>|<seed>"``).

    With ``cases.screen_note`` every screened-out draw is recorded in ``pick.screened``
    (``{"<label>|<seed tried>": {"reasons": [...], "topk": this rank's evidence}}``): the reasons are agreed
    over the ranks (a reason any rank saw), the evidence is the rank's own (``cases_vllm.TopkTieWatch.note``).
    ``pick.stats`` sums the indexer top-k screen over every draw tried (calls, rows, seconds, smallest gap)."""
    call, inf = _compare_call(cases), getattr(cases, "informative", None)
    note_of = getattr(cases, "screen_note", None)

    def pick(make, s0, with_alt=True, label=""):
        for k in range(REDRAWS + 1):
            sd = s0 + k * REDRAW_STRIDE
            out = call(make(torch.Generator(device=device).manual_seed(sd)))
            if inf is None:
                return sd, out
            ok = ctl.agree(inf(out) if with_alt else inf(out, False))
            note = (note_of() if note_of is not None else None) or {}
            _screen_stats(pick.stats, note.get("topk"))
            t = note.get("topk") or {}
            pick.log.append({"draw": f"{label}|{sd}", "ok": ok, "calls": t.get("calls"), "n_ties": t.get("n_ties"),
                             "min_gap_ulps": t.get("min_gap_ulps"), "mismatch_rows": t.get("mismatch_rows")})
            if ok:
                return sd, out
            mine = note.get("reasons") or []
            # every rank makes the same agree calls: the verdict above was the same on all of them
            reasons = [r for r in SCREEN_REASONS if not ctl.agree(r not in mine)]
            pick.screened[f"{label}|{sd}"] = {"reasons": reasons or ["uninformative"], "topk": note.get("topk")}
            if k == REDRAWS:
                pick.blind.append(f"{label}|{s0}")
                return sd, out
    pick.blind, pick.screened, pick.log = [], {}, []
    pick.stats = {"draws": 0, "topk_calls": 0, "topk_rows": 0, "topk_s": 0.0, "min_gap_ulps": None,
                  "mismatch_rows": 0}
    return pick


# from: kernel_workflow/layer/scripts/mp_harness.py:_screen_stats:1818 @044c6464
def _screen_stats(st, topk):
    st["draws"] += 1
    if not topk:
        return
    st["topk_calls"] += int(topk.get("calls") or 0)
    st["topk_rows"] += int(topk.get("rows") or 0)
    st["topk_s"] = round(st["topk_s"] + float(topk.get("seconds") or 0.0), 6)
    st["mismatch_rows"] += int(topk.get("mismatch_rows") or 0)
    g = topk.get("min_gap_ulps")
    if isinstance(g, (int, float)) and (st["min_gap_ulps"] is None or g < st["min_gap_ulps"]):
        st["min_gap_ulps"] = g


# from: kernel_workflow/layer/scripts/mp_harness.py:draw_screen:1831 @044c6464
def draw_screen(oracle):
    """The redraw decisions of an ``oracle`` leg (its per-rank results), rank-independent: {random, replay
    (default seed -> seed used), screened ({"<label>|<seed>": sorted reasons}), blind}. Freeze records it with
    the baseline noise (meta.numerics.baseline_noise.draw_screen); verify_freeze recomputes it and compares."""
    rs = [r for r in oracle or [] if isinstance(r, dict) and isinstance(r.get("redrawn"), dict)]
    if not rs:
        return None
    s = rs[0]["redrawn"]
    screened = {}
    for r in rs:
        for key, v in (r["redrawn"].get("screened") or {}).items():
            screened[key] = sorted(set(screened.get(key, [])) | set((v or {}).get("reasons") or []))
    out = {"random": dict(s.get("random") or {}), "replay": dict(s.get("replay") or {}), "screened": screened}
    if s.get("blind"):
        out["blind"] = list(s["blind"])
    return out


# from: kernel_workflow/layer/scripts/mp_harness.py:_load_seeds:1849 @044c6464
def _load_seeds(blob_prefix, rank):
    try:
        with open(_seeds_path(blob_prefix, rank)) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


# from: kernel_workflow/layer/scripts/mp_harness.py:_correct:1857 @044c6464
def _correct(h, cases, meta, a, rank, torch, book):
    # A pool worker runs this more than once: wrap for this call only.
    saved = h.check_correct_multi, h.check_graph_replay
    try:
        h.check_correct_multi = book.wrap("eager", h.check_correct_multi)
        h.check_graph_replay = book.wrap("graph_replay", h.check_graph_replay)
        return _correct_body(h, cases, meta, a, rank, torch, book)
    finally:
        h.check_correct_multi, h.check_graph_replay = saved


# from: kernel_workflow/layer/scripts/mp_harness.py:_correct_body:1868 @044c6464 cut: G-1: meta passed to check_correct_sequence; D-17: report.kv_format recorded
def _correct_body(h, cases, meta, a, rank, torch, book):
    tol = meta.get("tol") or (meta.get("numerics") or {}).get("layer_tol")
    check_sequence = book.wrap("sequence", lambda *s: check_correct_sequence(h, *s, meta=meta))
    regime = meta.get("regime", {})
    blob = torch.load(f"{a.baseline_blob}.rank{rank}.pt", map_location="cpu")
    seeds = _load_seeds(a.baseline_blob, rank)
    if hasattr(cases, "set_draw_seeds"):
        cases.set_draw_seeds(seeds.get("replay"))
    eager = cases.eager_cases(h, meta) if hasattr(cases, "eager_cases") else []
    replay = cases.replay(h, meta) if hasattr(cases, "replay") else None
    shapes = cases.random_shapes(h, meta)
    redrawn = seeds.get("random") or {}

    # run_correctness draws with seeds 0..draws-1; the oracle leg used seed+i, or the seed it redrew.
    def _reseed(make, sig):
        def inner(rng):
            s0 = int(a.seed) + rng.initial_seed()
            return make(rng.manual_seed(int(redrawn.get(f"{sig}|{s0}", s0))))
        return inner
    if int(a.seed) or redrawn:
        shapes = [dict(s, make_inputs=_reseed(s["make_inputs"], s.get("sig", ""))) for s in shapes]
    try:
        ok, report = h.run_correctness(regime, eager_cases=eager, current_call=_compare_call(cases),
                                       random_shapes=shapes, tol=tol,
                                       baseline_outputs=blob, replay=replay,
                                       draws=a.draws or int(meta.get("random_draws", 3)))
    except h.HarnessIncompleteError as exc:
        return {"ok": False, "incomplete": str(exc), "report": {}}
    if hasattr(cases, "sequence_cases"):
        s_ok, s_rep = check_sequence(_compare_call(cases), cases.sequence_cases(h, meta), tol)
        report["sequence"] = s_rep
        ok = ok and s_ok
    if hasattr(cases, "kv_write_cases"):
        # Reported with the sequence cases: the controls that must fail there (skip_kv_write) fail here.
        fmt = cases.kv_format()
        report["kv_format"] = fmt   # D-17: ut_gates holds the judged format to facts/kv.json
        if isinstance(fmt, dict):   # several KV caches: every cache's write, in its own format
            k_ok, k_rep = check_kv_write_caches_book(h, book, cases.call, cases.kv_write_cases(h, meta),
                                                     cases.kv_written, fmt)
        else:
            check_write = book.wrap("kv_write", check_kv_write, attr="correct_kv_cache", owner=KV_CHECK)
            k_ok, k_rep = check_write(cases.call, cases.kv_write_cases(h, meta), cases.kv_written, fmt)
        report.setdefault("sequence", []).extend(k_rep)
        ok = ok and k_ok
    if hasattr(cases, "independence_pair"):
        args_a, args_b = cases.independence_pair(h, meta)
        i_ok, why = h.assert_independent_outputs(cases.call, args_a, args_b)
        report["independence"] = "ok" if i_ok else f"FAIL: {why}"
        ok = ok and i_ok
    elif meta.get("require_independence", True):
        report["independence"] = "FAIL: cases.independence_pair missing"
        ok = False
    mismatched = book.mismatches()
    if mismatched:
        report["native_refs"] = mismatched
        ok = False
    return {"ok": bool(ok), "report": report}


# ---------------------------------------------------------------------------
# unittest.py entry
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# -- the GPU lease (D-9), the exposed rank launcher (Module B I-5), the margin-controls stub (S3)
# ---------------------------------------------------------------------------

# new: D-9
class LeaseError(RuntimeError):
    """The outer ``gpu_lock.sh group:<ids>`` lease does not cover the task's TP group (EXIT_ENV)."""


# new: D-9
def _ids(raw):
    return [d.strip() for d in str(raw or "").split(",") if d.strip()]


# new: D-9
def lease_group(meta, environ=None):
    """``(None, ids)``: the first ``meta.tp`` GPU ids of the lease this process runs under -- ``HIP_VISIBLE_DEVICES``
    (what the GPU runtime exposes), else ``GEAK_GPU_GROUP`` (gpu_lease.py sets both to the leased ids). No nested
    lock is taken (replaces OLD ``tp_group_lock.widen``); the lease object is always None. Raises ``LeaseError``
    (the caller exits EXIT_ENV) when fewer than ``tp`` distinct ids are visible, when an id repeats, or when
    ``HIP_VISIBLE_DEVICES`` names an id outside ``GEAK_GPU_GROUP``."""
    env = os.environ if environ is None else environ
    tp = int((meta or {}).get("tp", 1) or 1)
    group, visible = _ids(env.get("GEAK_GPU_GROUP")), _ids(env.get("HIP_VISIBLE_DEVICES"))
    ids = visible or group
    how = "HIP_VISIBLE_DEVICES" if visible else "GEAK_GPU_GROUP"
    if group and visible and not set(visible) <= set(group):
        raise LeaseError(f"HIP_VISIBLE_DEVICES {','.join(visible)} names GPUs outside the leased group "
                         f"GEAK_GPU_GROUP {','.join(group)}")
    if len(set(ids)) != len(ids):
        raise LeaseError(f"{how} {','.join(ids)} repeats a GPU id")
    if len(ids) < tp:
        raise LeaseError(f"the task needs tp={tp} GPUs but the lease shows {len(ids)} "
                         f"({how}={','.join(ids) or '<unset>'}): run it under "
                         f"`gpu_lock.sh group:<{tp} ids> -- ...` (no nested lock is taken)")
    return None, ids[:tp]


# new: S1e I-5
class IntegrityError(RuntimeError):
    """``meta.integrity`` does not match the task (EXIT_ENV)."""


# new: S1e I-5
RankResult = collections.namedtuple("RankResult", "rank returncode out log")


# new: S1e I-5 (the spawn / wait / kill-all of run_leg, exposed)
def run_ranks(task_dir, module, argv, *, timeout=3600, overlay=None):
    """Start ``python3 <module> <argv...>`` once per rank of the task's TP group, the way the legs are started
    (``_leg_env``: the leased ids, ``RANK`` / ``LOCAL_RANK`` / ``WORLD_SIZE`` / ``MASTER_ADDR`` / ``MASTER_PORT``,
    ``MK_TASK_DIR``, the regime env, ``overlay`` -- default ``<task>/baseline_overlay`` -- first on ``PYTHONPATH``)
    and wait for all of them. ``MK_RANK_OUT`` names a per-rank JSON file the module may write; its content is the
    result's ``out`` (None when absent). A rank that fails takes the others down at once (their collectives would
    hang). Starts with ``verify_integrity`` (``IntegrityError``) and ``lease_group`` (``LeaseError``); a run past
    ``timeout`` raises TimeoutError. Returns ``[RankResult(rank, returncode, out, log tail)]`` in rank order."""
    task = os.path.abspath(task_dir)
    meta = _meta(task)
    bad = verify_integrity(task, meta)
    if bad:
        raise IntegrityError("; ".join(bad))
    _, group = lease_group(meta)
    module = module if os.path.isabs(module) else os.path.join(task, module)
    tp, env = _leg_env(meta, overlay or os.path.join(task, "baseline_overlay"), devices=group)
    out_dir = tempfile.mkdtemp(prefix="mk_ranks_")
    procs = []
    try:
        for r in range(tp):
            renv = dict(env, RANK=str(r), LOCAL_RANK=str(r), MK_TASK_DIR=task,
                        MK_RANK_OUT=os.path.join(out_dir, f"rank{r}.json"))
            with open(os.path.join(out_dir, f"rank{r}.log"), "w") as log:
                procs.append(subprocess.Popen([sys.executable, module] + [str(x) for x in argv], env=renv,
                                              stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
        deadline = time.monotonic() + timeout
        while any(p.poll() is None for p in procs):
            if any(p.poll() not in (None, 0) for p in procs):
                break
            if time.monotonic() >= deadline:
                _kill_all(procs)
                raise TimeoutError(f"run_ranks({module}) exceeded {timeout}s")
            time.sleep(0.1)
        _kill_all(procs)
        results = []
        for r, p in enumerate(procs):
            out_path = os.path.join(out_dir, f"rank{r}.json")
            try:
                with open(out_path) as fh:
                    out = json.load(fh)
            except (OSError, ValueError):
                out = None
            results.append(RankResult(r, p.returncode, out, _log_tail(os.path.join(out_dir, f"rank{r}.log"))))
        return results
    finally:
        _kill_all(procs)
        if os.environ.get(KEEP_RANK_LOGS_ENV):
            keep_rank_logs(out_dir, "ranks")
        shutil.rmtree(out_dir, ignore_errors=True)


# new: U-D15 (S3)
MARGIN_CONTROLS_S1 = "MARGIN_CONTROLS: not available in S1 (Module B, S3)"


# new: U-D15 (S3)
def margin_controls(task_dir, out_json):
    """Module B's margin rerun (``--margin-controls --out <json>``: native refs + stub correctness + every task
    control, no timing). Not implemented in S1: prints the refusal and returns EXIT_ENV; writes nothing."""
    print(MARGIN_CONTROLS_S1)
    return EXIT_ENV


# Only UT-lite tasks (live prefix reference) run here; dump-mode tasks stay in the development tree.
DEV_TREE_HINT = "use the development tree (monokernel_workflow_ut-lite) for dump-mode or server-captured tasks"


# from: kernel_workflow/layer/scripts/mp_harness.py:ut_mode_error:2021 @044c6464
def ut_mode_error(meta):
    """None for a UT-lite task, else why it cannot run here (a meta without ``ut_mode`` is an old dump task)."""
    mode = (meta or {}).get("ut_mode")
    if mode == "lite":
        return None
    return f"meta.ut_mode is {mode or 'absent'}, not lite: {DEV_TREE_HINT}"


# from: kernel_workflow/layer/scripts/mp_harness.py:_geomean:2029 @044c6464
def _geomean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


# from: kernel_workflow/layer/scripts/mp_harness.py:parse_args:2034 @044c6464 cut: U-D15 (S3) --margin-controls / --out added
def parse_args(argv=None):
    """The unittest.py CLI -> (args, do_corr, do_time). `--validation-mode` is upstream's flag (design 8.3):
    correctness = correctness only, performance = correctness then timing (a bare run). `--correctness` /
    `--benchmark` are the gates' flags; combining them with `--validation-mode` is refused."""
    ap = argparse.ArgumentParser(description="layer task unittest (multi-rank)")
    ap.add_argument("--validation-mode", choices=("correctness", "performance"), default=None,
                    help="correctness: correctness only; performance: correctness then timing (= a bare run)")
    ap.add_argument("--correctness", action="store_true", help="correctness only")
    ap.add_argument("--benchmark", action="store_true", help="timing only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timing-mode", default="candidate", choices=TIMING_MODES,
                    help="candidate (default) | stub: the candidate is the Freeze stub, timed against the stub band "
                         "(freeze smoke; see TIMING_MODES)")
    ap.add_argument("--margin-controls", action="store_true",     # new: U-D15 (S3)
                    help="Module B margin rerun (native refs + stub correctness + task controls) -> --out; S3")
    ap.add_argument("--out", default=None, help="--margin-controls: the report JSON")
    a = ap.parse_args(argv)
    if a.validation_mode and (a.correctness or a.benchmark):
        ap.error("--validation-mode cannot be combined with --correctness / --benchmark")
    if a.validation_mode == "correctness":
        return a, True, False
    if a.validation_mode == "performance":
        return a, True, True
    return a, a.correctness or not a.benchmark, a.benchmark or not a.correctness


# from: kernel_workflow/layer/scripts/mp_harness.py:main:2057 @044c6464 cut: U-D15 --margin-controls stub; integrity mismatch exits EXIT_ENV (OLD EXIT_FAIL; judge_specs §4 O-2); tp_group_lock.widen -> lease_group(meta) (D-9); synth_ref from <ref_task>/mk_ut/synth_ref.py; U-R1 GEAK_GEOMEAN_SPEEDUP / GEAK_WEIGHTED_SPEEDUP / GEAK_WEIGHTED_NOTE in space form
def main(task_dir, argv=None):
    a, do_corr, do_time = parse_args(argv)
    task = os.path.abspath(task_dir)
    if a.margin_controls:                  # new: U-D15 (S3)
        return margin_controls(task, a.out)
    phases, t = {}, [time.monotonic()]

    def lap(name):
        now = time.monotonic()
        phases[name] = round(now - t[0], 2)
        t[0] = now

    meta = _meta(task)
    ref_task = os.path.abspath(meta.get("layer_task") or task)     # a stage task replays its layer task's reference
    bad_mode = ut_mode_error(_meta(ref_task))
    if bad_mode:
        print(f"UT_MODE: FAIL {ref_task}: {bad_mode}")
        return EXIT_ENV
    bad = verify_integrity(task, meta)
    lap("integrity")
    if bad:
        print("INTEGRITY: FAIL " + "; ".join(bad))
        return EXIT_ENV
    try:
        pb = perf_baseline(task, meta)
    except RuntimeError as exc:
        print(f"PERF_BASELINE: FAIL {exc}")
        return EXIT_FAIL
    try:
        lease, group = lease_group(meta)
    except Exception as exc:
        print(f"GPU_GROUP: FAIL {exc}")
        return EXIT_ENV
    if group:
        os.environ["HIP_VISIBLE_DEVICES"] = ",".join(str(g) for g in group)
    lap("gpu_group")
    # UT-lite: the reference is generated on the native layer (synth_ref), once per generator / manifest /
    # facts / weights; every pool below reads that cache, none records its own
    try:
        sr = _load("synth_ref", os.path.join(ref_task, "mk_ut", "synth_ref.py"))
        r = sr.build(ref_task, widen=False)
    except Exception as exc:  # noqa: BLE001
        r = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    print("UT_LITE_REF: " + json.dumps({k: r.get(k) for k in ("ok", "built", "key", "seconds", "error")}))
    if not r.get("ok"):
        if lease is not None:
            lease.release()
        return EXIT_ENV
    lap("lite_ref")
    pools, done, seed = {}, [], None
    try:
        h, base, cand, differ = start_legs(task, meta)
        if pb and do_time:
            seed = (seed_task(task, pb),)
            seed += (h.build_candidate_overlay(seed[0], meta)[1],)
            print("PERF_BASELINE: " + json.dumps(pb))
        lap("overlays")
        leg_timeout = int(meta.get("leg_timeout_s", 1800))
        specs, timing, late = leg_plan(base, cand, do_corr, do_time, seed)
        pools = open_pools(task, specs, timeout=leg_timeout)
        lap("pools_ready")
        differ.result()
        lap("legs_differ")
        if do_corr:
            ok, incomplete, report, noise = run_correctness(task, meta, base=base, cand=cand,
                                                            seed=a.seed, pools=pools)
            lap("correctness")
            refs = pools.pop("native_refs")
            refs.close()
            done.append(refs.profile)
            lap("refs_close")
            tol = meta.get("tol") or (meta.get("numerics") or {}).get("layer_tol")
            print("BASELINE_NOISE: " + json.dumps(dict(noise, tol=tol)))
            print("CORRECTNESS_REPORT: " + json.dumps(report, default=str)[:20000])
            if incomplete:
                print(f"{h.UT_HARNESS_INCOMPLETE_SENTINEL}: {incomplete[0]}")
                return EXIT_INCOMPLETE
            print(f"CORRECTNESS: {'PASS' if ok else 'FAIL'}")
            if not ok:
                return EXIT_FAIL
            if timing[0] != "native":      # perf_baseline: the native pool has no timing role, free its GPUs
                nat = pools.pop("native")
                nat.close()
                done.append(nat.profile)
        if late:                           # perf_baseline after correctness: the seed pool opens only now
            pools.update(open_pools(task, late, timeout=leg_timeout))
            lap("seed_pool_ready")
        if do_time:
            per_case, receipt = measure_legs(task, meta, base=base, cand=cand, pools=pools, labels=timing,
                                             mode=a.timing_mode)
            lap("timing")
            for c in per_case:
                # rank_ms= stays the last field (stage_scaffold._rank_stats anchors on it)
                print(f"case {c['sig']}: baseline_ms={c['baseline_ms']} optimized_ms={c['optimized_ms']} "
                      f"speedup={c['speedup']} reps={c['reps']} clean={c['clean']} "
                      f"timing={c['timing_status']} pair_ratios={json.dumps(c['pair_ratios'])} "
                      f"contended_pairs={json.dumps(c['contended_pairs'])} ratio_spread={c['ratio_spread']} "
                      f"backoff_s={c['backoff_s']} host_load={json.dumps(c['host_load'])} "
                      f"rank_ms={json.dumps(c['rank_ms'])}")
            gm = _geomean([c["speedup"] for c in per_case])
            print(f"GEAK_GEOMEAN_SPEEDUP {gm}")    # new: U-R1 (space form)
            if meta.get("workload"):
                res = h.serving_weighted_speedup(per_case, meta)
                print(f"GEAK_WEIGHTED_SPEEDUP {res['weighted']}")    # new: U-R1
                if res.get("reason"):
                    print(f"GEAK_WEIGHTED_NOTE {res['reason']}")    # new: U-R1
            legs_primed = [v.get("primed") for c in receipt.values() for k, v in c.items()
                           if k in ("baseline", "current")]
            modes = {c.get("cache_mode") for c in receipt.values()}
            rec = {
                "timing_mode": a.timing_mode,
                "contended_cases": [c["sig"] for c in per_case if c.get("timing_status") == "contended"],
                "all_primed": bool(legs_primed) and all(p is True for p in legs_primed),
                "timer_unprimed": any(p is None for p in legs_primed),
                "cache_mode": (modes.pop() if len(modes) == 1 else "mixed") or "unknown_write_evict",
                "cases": {s: {k: v for k, v in c.items() if k != "cache_mode"} for s, c in receipt.items()},
            }
            # geak_timing_receipt/v2 (PR636, read by kernel_lane for a multi-GPU UT task): world_size and, per
            # leg, the merged ms (median over the samples of the slowest rank) and each rank's ms. Additive: the
            # same numbers as the case lines above.
            rec["version"] = "geak_timing_receipt/v2"
            rec["world_size"] = int(meta.get("tp", 1) or 1)
            for c in per_case:
                legs = rec["cases"].setdefault(c["sig"], {})
                for leg, ms in (("baseline", c["baseline_ms"]), ("current", c["optimized_ms"])):
                    legs.setdefault(leg, {}).update(ms=ms, rank_ms=(c.get("rank_ms") or {}).get(leg))
            if seed:       # the baseline of every number above is the seed, not the native layer
                rec["perf_baseline"] = pb
            print("GEAK_TIMING_RECEIPT: " + json.dumps(rec))
        return 0
    finally:
        profiles = done + [p.profile for p in pools.values()]
        close_pools(pools)
        if seed:
            shutil.rmtree(seed[0], ignore_errors=True)
        lap("close")
        if profiles:
            print("POOL_PROFILE: " + json.dumps(profiles))
        print("UT_PHASES: " + json.dumps(phases))
        if lease:
            lease.release()


# from: kernel_workflow/layer/scripts/mp_harness.py:_cli:2201 @044c6464
def _cli(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rank")
    r.add_argument("--task", required=True)
    r.add_argument("--mode", required=True, choices=("list", "time", "oracle", "refs", "correct"))
    r.add_argument("--out", required=True)
    r.add_argument("--bucket", default="")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--draws", type=int, default=0)
    r.add_argument("--baseline-blob", default="")
    s = sub.add_parser("serve")
    s.add_argument("--task", required=True)
    s.add_argument("--ctl", required=True)
    u = sub.add_parser("unittest")
    u.add_argument("--task", required=True)
    a, rest = ap.parse_known_args(argv)
    if a.cmd == "rank":
        _die_with_parent()
        _cap_file_size()
        _rank_main(a)
        return 0
    if a.cmd == "serve":
        _die_with_parent()
        _cap_file_size()
        _serve_main(a)
        return 0
    return main(a.task, rest)


if __name__ == "__main__":
    sys.exit(_cli())
