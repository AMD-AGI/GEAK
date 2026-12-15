#!/usr/bin/env python3
"""Multi-rank counterpart of ``harness_lib.measure_legs`` / ``leg_runner.py`` for layer tasks.

A layer task is an e2e op task dir whose callable is one decoder layer running on ``tp``
ranks. The two-leg mechanism is unchanged: both legs run THIS file and the task's own
``cases.py``; the overlay on PYTHONPATH alone decides which code ``meta.target_callable``
lands on. What changes is that every leg is ``tp`` processes, one per GPU of a TP group:

  driver   ``measure_legs`` / ``run_correctness`` / ``main`` (the task's unittest.py)
           -> ``run_leg(task, overlay, mode)`` spawns ``tp`` rank processes, waits, merges
  rank     ``python3 mp_harness.py rank --task T --mode M ...`` (env: RANK, WORLD_SIZE,
           LOCAL_RANK, MASTER_ADDR, MASTER_PORT) -> ``cases.setup`` then the mode's work
           with the vendored ``harness_lib`` primitives, one JSON result per rank

Merging: a case's time is the MAX over ranks (the layer finishes when its slowest rank
does); correctness holds only if it holds on EVERY rank; identity comes from rank 0.

Correctness runs three legs: ``oracle`` (baseline: random-draw outputs), ``refs`` (baseline:
the full check sequence, recording the native output of every eager / sequence /
graph-replay comparison) and ``correct`` (candidate: the same sequence, compared against
those recordings). The ``ref`` a ``cases.py`` hook returns is therefore never what the
candidate is judged against: a ref computed by calling the layer would come from the
candidate itself in its own leg. The ``refs`` leg also reports the native run-to-run noise
(``BASELINE_NOISE``), and a native layer that fails its own checks makes the task incomplete.

``cases.py`` contract (in addition to leg_runner's ``call`` / ``timing_cases`` /
``random_shapes`` / ``eager_cases``), every hook optional unless marked:

  setup(h, meta, rank, world)    REQUIRED: init the framework's distributed state + TP group,
                                 load this rank's weights, build static buffers
  teardown()                     release them
  eager_cases(h, meta)           [{args, ref}] (``ref`` is
                                 checked against the native leg only; the candidate is
                                 judged against the native leg's recorded output)
  replay(h, meta)                harness_lib.run_correctness replay bundle (graph deploy)
  sequence_cases(h, meta)        ordered [{args, ref, tol?}] for check_correct_sequence
  (all hooks must build the same args on both legs: draw them from seeded generators)
  independence_pair(h, meta)     (args_a, args_b) same dims, different values

  capture_context()              context manager entered around every CUDA-graph capture
                                 (e.g. the framework's ``graph_capture()``)

Rank-local state (which rank am I) lives in ``cases.py`` module globals set by ``setup``.
Every rank must issue the same collectives in the same order: hooks may not branch on rank.

Timing and graph-replay correctness use this module's rank-agreeing capture (``time_case``,
``check_graph_replay_agreed``) instead of harness_lib's per-process one; see that section.
``meta.capture_settle_s`` (default 0.3) and ``meta.leg_timeout_s`` (default 1800) tune them.

``meta.perf_baseline`` ``{"kind": "kernel_src", "dir": D}`` (an Optimize task dir, ``fuse_gate.py optimize-task``):
correctness is unchanged (native reference); the timing baseline leg is the seed ``<task>/D`` bound like the
candidate's kernel_src (``seed_task``), so the speedup is seed_ms / candidate_ms; the receipt records it.
In a full run the seed pool opens only after CORRECTNESS: PASS, once the native pools are closed.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import re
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

EXIT_FAIL, EXIT_ENV, EXIT_INCOMPLETE = 1, 2, 3


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _meta(task):
    with open(os.path.join(task, "meta.json")) as fh:
        return json.load(fh)


_PORTS_LOCK = threading.Lock()
_PORTS_GIVEN = set()
_PORT_RNG = random.SystemRandom()  # independent of any seeding the harness does


def _port_floor():
    try:
        with open("/proc/sys/net/ipv4/ip_local_port_range") as fh:
            return int(fh.read().split()[0])
    except (OSError, ValueError, IndexError):
        return 32768


PORT_RANGE_ENV = "MK_PORT_RANGE"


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


def _file_cap_note(path):
    """Why a write of ``path`` failed, when the file stands at this process's RLIMIT_FSIZE (``_cap_file_size``); else "".

    torch.save past the cap fails with ``RuntimeError: [enforce fail at inline_container.cc] . unexpected pos N vs M``
    (the write is cut at the cap), which names neither the cap nor its setting.
    """
    try:
        import resource
        soft = resource.getrlimit(resource.RLIMIT_FSIZE)[0]
        if soft == resource.RLIM_INFINITY:
            return ""
        size = os.path.getsize(path)
        if size < soft:
            return ""
        return (f"{RANK_MAX_FILE_ENV} cap reached: the per-file size cap of this rank is {soft / (1024 * 1024):g} MB "
                f"({RANK_MAX_FILE_ENV}={os.environ.get(RANK_MAX_FILE_ENV) or f'unset, default {RANK_MAX_FILE_MB}'}; "
                f"RLIMIT_FSIZE {soft} bytes) and the write of {path} stopped there ({size} bytes written): the file "
                f"needs more. Raise {RANK_MAX_FILE_ENV} (MB; 0 = no cap) and rerun")
    except (OSError, ValueError, ImportError):
        return ""


def _save_capped(torch, obj, path):
    """``torch.save(obj, path)``; a failure that left ``path`` at the file size cap is raised with the cap named
    (``_file_cap_note``), any other failure as it is."""
    try:
        torch.save(obj, path)
    except Exception as exc:
        note = _file_cap_note(path)
        if not note:
            raise
        raise RuntimeError(f"{note} ({type(exc).__name__}: {' '.join(str(exc).split())[:300]})") from exc


_TB_START = "Traceback (most recent call last):"
_RANK_PREFIX_RE = re.compile(r"^\[rank\d+\]: ?")
_EXC_LINE_RE = re.compile(r"^(?:[A-Za-z_][\w.]*\.)?[A-Za-z_]\w*(?:Error|Exception|Exit|Interrupt)\b")
_ERROR_SCAN = 1 << 20


def _rank_error(text, cap=800):
    """The exception line of the last traceback in ``text`` that was not printed by ``Exception ignored ...`` (a
    destructor at interpreter exit -- aiter's CustomAllreduce / IPCBuffer ``__del__`` -- prints several of those after
    the rank's real error, pushing it out of the tail), or ""."""
    lines = [_RANK_PREFIX_RE.sub("", ln) for ln in text.splitlines()]
    hit = ""
    for i, ln in enumerate(lines):
        if ln.strip() != _TB_START or (i and lines[i - 1].startswith("Exception ignored")):
            continue
        hit = next((x.strip() for x in lines[i + 1:] if _EXC_LINE_RE.match(x)), hit)
    return hit[:cap]


def _log_tail(path, n=1500):
    """The last ``n`` characters of a rank log, without reading a runaway log whole. When the rank's error (its last
    traceback's exception, ``_rank_error``) lies above the tail, its line comes first."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - max(4 * n, _ERROR_SCAN)))
            text = fh.read().decode("utf-8", "replace")
    except OSError:
        return ""
    tail = text[-n:]
    err = _rank_error(text)
    if err and err not in tail:
        tail = f"[rank error above the tail] {err}\n" + tail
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


def _keep_label(label):
    s = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(label or "")).strip("._")
    return s[:120] or "pool"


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
            cmd = [sys.executable, os.path.join(self.task, "mp_harness.py"), "serve",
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

    def _rank_state(self, paths, what):
        """Which ranks answered and which did not when ``what`` timed out, as one line to append to the timeout
        message: ``; done: rank 1 after 118 s, ...; not done: rank 0 (log 5310 bytes, last written 2 s ago)``
        (``after`` = since the spawn, for setup only). One slow rank among fast ones (a host fault on that rank's
        load path, docs/freeze_docker.md section 9) then reads differently from a setup that is slow on every rank.
        Numbers only, no log text: the message is matched by freeze_docker/signatures.py. "" on any error."""
        try:
            done, late, now = [], [], time.time()
            for r, p in enumerate(paths):
                try:
                    t = os.path.getmtime(p)
                    done.append(f"rank {r}" + (f" after {max(0.0, t - self.t_spawn_wall):.0f} s" if what == "setup" else ""))
                except OSError:
                    try:
                        st = os.stat(os.path.join(self.dir, f"rank{r}.log"))
                        late.append(f"rank {r} (log {st.st_size} bytes, last written {max(0.0, now - st.st_mtime):.0f} s ago)")
                    except OSError:
                        late.append(f"rank {r}")
            return f"; done: {', '.join(done) or 'no rank'}; not done: {', '.join(late) or 'no rank'}"
        except Exception:        # a report must never replace the timeout
            return ""

    def _wait(self, names, what):
        deadline = time.monotonic() + self.timeout
        paths = [os.path.join(self.dir, n) for n in names]
        while not all(os.path.exists(p) for p in paths):
            if any(p.poll() is not None for p in self.procs):
                self._fail(what)
            if time.monotonic() >= deadline:
                state = self._rank_state(paths, what)        # before close(): it removes the rank files
                self.close(kill=True)
                raise TimeoutError(f"pool {self.label}: {what} exceeded {self.timeout}s{state}")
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


def pool_parallel(meta, default=8):
    """How many pools may set up at once: ``MK_POOL_PARALLEL`` or ``meta.pool_parallel``; 1 = serial."""
    raw = os.environ.get("MK_POOL_PARALLEL") or meta.get("pool_parallel") or default
    return max(1, int(raw))


_OOM_ERRORS = ("out of memory", "outofmemoryerror", "hipErrorOutOfMemory".lower())


def is_oom(exc):
    """A pool failure caused by the GPUs being full (retrying with fewer pools alive is safe)."""
    return any(e in str(exc).lower() for e in _OOM_ERRORS)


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
        cmd = [sys.executable, os.path.join(task, "mp_harness.py"), "rank", "--task", task,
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
        out = dict(row)
        out.pop("samples", None)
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
        primed = [r.get("primed") for r in rows]
        if any(p is None for p in primed):
            out.pop("primed", None)
        else:
            out["primed"] = all(primed)
        out["rank_ms"] = [r.get("ms") for r in rows]
        merged.append(out)
    return merged


def merge_correct(per_rank):
    ok = all(pr.get("ok") is True for pr in per_rank)
    incomplete = [pr.get("incomplete") for pr in per_rank if pr.get("incomplete")]
    return ok, incomplete, {f"rank{r}": pr.get("report") for r, pr in enumerate(per_rank)}


_CHECKS = None


def check_legs_async(h, task_dir, base, overlay, meta):
    """``harness_lib.assert_legs_differ`` in a background thread (a Future): it only imports the
    framework on the CPU, so it runs while the pools set up. Call ``.result()`` before sending a
    pool any command."""
    global _CHECKS
    if _CHECKS is None:
        from concurrent.futures import ThreadPoolExecutor
        _CHECKS = ThreadPoolExecutor(max_workers=16, thread_name_prefix="legs_differ")
    return _CHECKS.submit(h.assert_legs_differ, task_dir, base, overlay, meta)


def start_legs(task_dir, meta):
    """(harness_lib, baseline_overlay, candidate_overlay, check Future) -- see check_legs_async."""
    h = _load("harness_lib", os.path.join(task_dir, "harness_lib.py"))
    # Adapters copied into an overlay find the task through this, not through their own path.
    os.environ["MK_TASK_DIR"] = os.path.abspath(task_dir)
    base, cand = h.build_candidate_overlay(task_dir, meta)
    return h, base, cand, check_legs_async(h, task_dir, base, cand, meta)


def legs(task_dir, meta):
    """(baseline_overlay, candidate_overlay) after the harness_lib direction assert."""
    h, base, cand, check = start_legs(task_dir, meta)
    check.result()
    return h, base, cand


def _median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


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
TIMING_MODES = ("candidate", "stub")
TIMING_MIN_PAIRS = 3
STUB_MIN_PAIRS = 5
STUB_MAX_PAIRS = 9
STUB_MIN_CLEAN = 3
STUB_SPREAD_MAX = 0.10          # (p75 - p25) / median of the clean pair ratios
STUB_BACKOFF_S = (2.0, 5.0, 10.0, 20.0)
STUB_BACKOFF_BUDGET_S = 60.0    # per case
# Interference signature of one leg of a pair, judged against the OTHER leg of the same pair (in a stub pair both
# legs run the same kernels, so a dispersion one leg has and the other has not is not the code's): the slowest /
# fastest rank median, or the per-sample p90 / p50, exceeds CONTENDED_ABS and CONTENDED_REL x the other leg's.
CONTENDED_ABS = 1.25
CONTENDED_REL = 1.25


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


def _leg_dispersion(rec):
    """(rank spread, sample spread) of one merged timing row: slowest / fastest rank median and the per-sample
    p90 / p50 (1.0 when not reported)."""
    rk = [x for x in (rec.get("rank_ms") or []) if isinstance(x, (int, float)) and x > 0]
    rank = (max(rk) / min(rk)) if len(rk) > 1 else 1.0
    ms, p90 = rec.get("ms"), rec.get("ms_p90")
    samp = (p90 / ms) if isinstance(ms, (int, float)) and ms > 0 and isinstance(p90, (int, float)) else 1.0
    return rank, samp


def pair_contended(brec, orec):
    """The legs of one pair whose dispersion is the interference signature (see CONTENDED_ABS / _REL): a list of
    "baseline" / "current", empty for a clean pair."""
    b, o = _leg_dispersion(brec), _leg_dispersion(orec)
    out = []
    for leg, mine, other in (("baseline", b, o), ("current", o, b)):
        if any(m > CONTENDED_ABS and m > CONTENDED_REL * x for m, x in zip(mine, other)):
            out.append(leg)
    return out


def _host_load():
    try:
        return round(os.getloadavg()[0] / (os.cpu_count() or 1), 2)
    except (OSError, AttributeError):
        return None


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
                         "rank_ms": {"baseline": brec.get("rank_ms"), "current": orec.get("rank_ms")}})
        # the receipt of ONE pair (the representative one, as rank_ms; before S1: the last pair's) -- not the AND over
        # every pair, which would make the primed check stricter than before with more pairs
        receipt[sig] = {leg: ({"primed": rec.get("primed"), "host_ms": rec.get("host_ms")}
                              if "primed" in rec else {})
                        for leg, rec in (("baseline", brec), ("current", orec))}
        receipt[sig]["cache_mode"] = (brec.get("cache_condition") or {}).get("mode")
    return per_case, receipt


def _ratio_spread(rs):
    """(p75 - p25) / median of a list of ratios (0.0 for one value)."""
    rs = [r for r in rs if r]
    if len(rs) < 2:
        return 0.0
    m = _median(rs)
    return (_quantile(rs, 0.75) - _quantile(rs, 0.25)) / m if m else float("inf")


def _median_pair(pairs):
    ps = sorted((p for p in pairs if p["ratio"]), key=lambda p: p["ratio"])
    return ps[(len(ps) - 1) // 2] if ps else None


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


def correctness_specs(base, cand):
    """Pools for ``run_correctness`` + ``measure_legs``. ``oracle`` and ``refs`` run in two
    different native processes, so ``BASELINE_NOISE`` stays a run-to-run (cross-process) noise."""
    return [("native", base), ("native_refs", base), ("candidate", cand)]


# D6 (design §6.3): an Optimize task dir times its candidate against the fused seed, not the native layer.
PERF_BASELINE_KINDS = ("kernel_src",)
PERF_BASELINE_POOL = "perf_baseline"
_SEED_TASK_SKIP = ("kernel_src", "_cand_overlay", "__pycache__", ".git", ".geak", "gate_work")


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


def blob_prefix(task_dir):
    return os.path.join(os.path.abspath(task_dir), "_baseline_random")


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

class _Ctl:
    """Host-side control plane over a gloo group (no GPU stream involvement)."""

    def __init__(self, torch):
        self.torch, self.group = torch, None
        dist = torch.distributed
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            self.group = dist.new_group(backend="gloo")

    def agree(self, ok):
        if self.group is None:
            return bool(ok)
        flag = self.torch.tensor([1 if ok else 0], dtype=self.torch.int32)
        self.torch.distributed.all_reduce(flag, op=self.torch.distributed.ReduceOp.MIN, group=self.group)
        return bool(flag.item())

    def barrier(self):
        if self.group is not None:
            self.torch.distributed.barrier(group=self.group)


def _capture_ctx(cases):
    import contextlib
    make = getattr(cases, "capture_context", None)
    return make() if make else contextlib.nullcontext()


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


def capture_agreed(torch, ctl, call, *, cases, settle_s, tries=3):
    """A graph every rank captured, or None on every rank."""
    for _ in range(max(1, tries)):
        g = _capture(torch, call, cases=cases, settle_s=settle_s)
        if ctl.agree(g is not None):
            return g
        del g
        ctl.barrier()
    return None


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
    torch.cuda.synchronize()
    ctl.barrier()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    dev, wall = [], []
    for _ in range(max(1, repeats)):
        h.flush_cache(torch, mb=policy["bytes"] // (1 << 20))
        torch.cuda.synchronize()
        ctl.barrier()
        t0 = time.perf_counter()
        start.record()
        fn()
        end.record()
        end.synchronize()
        wall.append((time.perf_counter() - t0) * 1e3)
        dev.append(start.elapsed_time(end))
    ctl.barrier()
    host = h._host_dispatch_ms(torch, fn)
    ctl.barrier()
    d, w = _median(dev), _median(wall)
    out = h._timing_result(d, w, timer, True, host, host < d, policy)
    out["samples"] = dev
    return out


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

class _Rank:
    """One rank's process state: the framework set up once, then any number of leg commands."""

    def __init__(self, task):
        t0 = time.monotonic()
        self.task = os.path.abspath(task)
        self.meta = _meta(self.task)
        self.h = _load("harness_lib", os.path.join(self.task, "harness_lib.py"))
        self.cases = _load("cases", os.path.join(self.task, "cases.py"))
        self.rank, self.world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
        self.torch = self.h._torch()
        if self.torch.cuda.is_available():
            self.torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", self.rank)))
        t1 = time.monotonic()
        self.cases.setup(self.h, self.meta, self.rank, self.world)
        self.ctl = _Ctl(self.torch)
        self.settle_s = float(self.meta.get("capture_settle_s", 0.3))
        self.h.check_graph_replay = check_graph_replay_agreed(self.h, self.torch, self.ctl,
                                                              cases_mod=self.cases, settle_s=self.settle_s)
        cmp = self.meta.get("compare") or {}
        if cmp.get("form") in ("decoder_residual", "carried"):
            lc = _load("layer_compare", os.path.join(self.task, "layer_compare.py"))
            self.h.correct = lc.make_correct(self.h, cmp)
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
                       "cache_condition": r.get("cache_condition"), "samples": r.get("samples")}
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
            _save_capped(torch, blob, path)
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
            _save_capped(torch, book.dump(), _refs_path(a.baseline_blob, rank))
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


def _write_json(path, obj):
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, default=str)
    os.replace(tmp, path)


def _rank_main(a):
    rk = _Rank(a.task)
    try:
        result = rk.do(a.mode, bucket=a.bucket, seed=a.seed, draws=a.draws, baseline_blob=a.baseline_blob)
    finally:
        rk.close()
    _write_json(a.out, result)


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


def _to_device(obj, device):
    if isinstance(obj, (tuple, list)):
        return type(obj)(_to_device(o, device) for o in obj)
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    return obj.to(device) if hasattr(obj, "to") else obj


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


def _detach(out):
    if isinstance(out, (tuple, list)):
        return type(out)(_detach(o) for o in out)
    if isinstance(out, dict):
        return {k: _detach(v) for k, v in out.items()}
    if hasattr(out, "detach"):
        return out.detach().clone().cpu()
    return out


# -- Sequence and KV-write checks (layer tasks only, so here and not in the shared harness_lib) ---------

def check_correct_sequence(h, call, ordered_cases, tol):
    """``harness_lib.check_correct_sequence`` with a per-case tol: the cases run in their recorded
    temporal order (WITH repeats), every output held live, then each is compared with ``h.correct``
    (so the ``RefBook`` / ``layer_compare`` swaps apply).

    `ordered_cases` is a list of {"args", "ref", "sig"}, optionally "tol" (that case's own tol, else
    `tol`). Returns (all_ok, per_case_list)."""
    outs = [call(c["args"]) for c in ordered_cases]     # all live — a shared-buffer return is caught
    per_case = []
    all_ok = True
    for i, (c, out) in enumerate(zip(ordered_cases, outs)):
        ok, err = h.correct(out, c["ref"], c.get("tol") or tol)
        all_ok = all_ok and ok
        per_case.append({"case": f"seq[{i}]:{c.get('sig','')}", "correct": ok,
                         "max_rel_err": round(err, 5) if math.isfinite(err) else None,
                         **({"tol": c["tol"]} if c.get("tol") else {})})
    return all_ok, per_case


# One code of the cache format = the spacing of its values at the larger magnitude of the two:
# (mantissa bits, minimum normal exponent).
KV_FORMATS = {"fp8_e4m3fnuz": (3, -7), "fp8_e4m3fn": (3, -6), "bf16": (7, -126)}
KV_WRITE_MAX_FAR = 0.01        # of the written entries: more than one code apart
# of the written entries: one code apart. A correct fused MiMo full_moe layer flips up to 15% (random
# fresh steps); a wrong rounding mode (truncation for RTNE) flips about half.
KV_WRITE_MAX_DIFFER = 0.25
# x rms of the written entries: near zero the codes are finer than the upstream noise (MiMo full_moe:
# 2 - 4 codes, up to 1.5% of rms, on entries below 10% of rms).
KV_WRITE_ABS_FLOOR = 2.0 ** -5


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
                         "kv_code_frac": round(frac, 5), **({"note": r[2]} if len(r) > 2 else {})})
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
_PACKED_MAX_FAR, _PACKED_MAX_DIFFER, _PACKED_ABS_FLOOR = 0.01, 0.25, 2.0 ** -5


def _packed_cds(fmt):
    s = str(fmt)
    return s.split(":", 1)[1] if s.startswith("bytes:") else s


def _as_u8(x):
    import torch
    return x.round().clamp(0, 255).to(torch.uint8)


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


def _one_code_ok(n, differ, far):
    if n == 0:
        return True
    return far <= _PACKED_MAX_FAR * n and differ <= _PACKED_MAX_DIFFER * n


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
                             **({"note": r[2]} if len(r) > 2 else {})})
    return all_ok, per_case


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


def _compare_call(cases):
    """The call the correctness checks compare (``cases.compare_call`` when the cases define one, e.g. to
    hand ``layer_compare`` the native side's inputs); timing and independence use ``cases.call``."""
    return getattr(cases, "compare_call", cases.call)


def _refs_path(blob_prefix, rank):
    return f"{blob_prefix}.refs.rank{rank}.pt"


def _seeds_path(blob_prefix, rank):
    return f"{blob_prefix}.seeds.rank{rank}.json"


REDRAWS, REDRAW_STRIDE = 64, 1000


SCREEN_REASONS = ("router_near_tie", "indexer_topk_tie")   # cases.screen_note()["reasons"] (cases_vllm)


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


def _load_seeds(blob_prefix, rank):
    try:
        with open(_seeds_path(blob_prefix, rank)) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def _correct(h, cases, meta, a, rank, torch, book):
    # A pool worker runs this more than once: wrap for this call only.
    saved = h.check_correct_multi, h.check_graph_replay
    try:
        h.check_correct_multi = book.wrap("eager", h.check_correct_multi)
        h.check_graph_replay = book.wrap("graph_replay", h.check_graph_replay)
        return _correct_body(h, cases, meta, a, rank, torch, book)
    finally:
        h.check_correct_multi, h.check_graph_replay = saved


def _correct_body(h, cases, meta, a, rank, torch, book):
    tol = meta.get("tol") or (meta.get("numerics") or {}).get("layer_tol")
    check_sequence = book.wrap("sequence", lambda *s: check_correct_sequence(h, *s))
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

def sha256_file(path):
    hsh = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            hsh.update(chunk)
    return hsh.hexdigest()


def _tree_files(root):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in ("__pycache__", "build"))
        for name in sorted(filenames):
            if not name.endswith((".pyc", ".so", ".o")):
                yield os.path.join(dirpath, name)


def sha256_tree(root):
    hsh = hashlib.sha256()
    for path in _tree_files(root):
        hsh.update(os.path.relpath(path, root).encode() + b"\0")
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                hsh.update(chunk)
    return hsh.hexdigest()


def _stat_sig(path):
    paths = list(_tree_files(path)) if os.path.isdir(path) else [path]
    sig = []
    for p in paths:
        st = os.stat(p)
        sig.append([os.path.relpath(p, path) if p != path else "", st.st_size, st.st_mtime_ns,
                    st.st_ctime_ns, st.st_ino])
    return sig


def _hash_cache_dir():
    return os.environ.get("MK_HASH_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "mk_sha256")


HASH_CACHE_MIN_BYTES = 16 << 20
# A file modified this close to (or after) the cache entry was written may change again within the
# filesystem's timestamp granularity without changing its stat -- always rehash it (git's "racy" rule).
_RACY_NS = 2_000_000_000


def sha256_path(path, cache=False):
    """sha256 of a file or tree. With ``cache``, a path of at least HASH_CACHE_MIN_BYTES reuses the
    hash stored for it when no file's size, mtime, ctime or inode changed (the cache lives outside
    the task dir); smaller paths are always hashed. ``verify_freeze`` never uses the cache."""
    path = os.path.abspath(path)
    is_dir = os.path.isdir(path)
    sig = _stat_sig(path) if cache else None
    if not sig or sum(s[1] for s in sig) < HASH_CACHE_MIN_BYTES:
        return sha256_tree(path) if is_dir else sha256_file(path)
    entry = os.path.join(_hash_cache_dir(), hashlib.sha256(path.encode()).hexdigest() + ".json")
    try:
        with open(entry) as fh:
            hit = json.load(fh)
        if hit.get("sig") == sig and max(s[2] for s in sig) < hit["written_ns"] - _RACY_NS:
            return hit["sha256"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    written_ns = time.time_ns()
    got = sha256_tree(path) if is_dir else sha256_file(path)
    try:
        os.makedirs(os.path.dirname(entry), exist_ok=True)
        _write_json(entry, {"path": path, "sig": sig, "sha256": got, "written_ns": written_ns})
    except OSError:
        pass
    return got


def verify_integrity(task, meta, cache=True):
    """``meta.integrity`` maps a task-relative path (file or dir) to its sha256."""
    bad = []
    for rel, want in sorted((meta.get("integrity") or {}).items()):
        path = os.path.join(task, rel)
        if not os.path.exists(path):
            bad.append(f"{rel}: missing")
            continue
        got = sha256_path(path, cache=cache)
        if got != want:
            bad.append(f"{rel}: sha256 {got[:12]} != {want[:12]}")
    return bad


# Only UT-lite tasks (live prefix reference) run here; dump-mode tasks stay in the development tree.
DEV_TREE_HINT = "use the development tree (monokernel_workflow_ut-lite) for dump-mode or server-captured tasks"


def ut_mode_error(meta):
    """None for a UT-lite task, else why it cannot run here (a meta without ``ut_mode`` is an old dump task)."""
    mode = (meta or {}).get("ut_mode")
    if mode == "lite":
        return None
    return f"meta.ut_mode is {mode or 'absent'}, not lite: {DEV_TREE_HINT}"


def _geomean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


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
    a = ap.parse_args(argv)
    if a.validation_mode and (a.correctness or a.benchmark):
        ap.error("--validation-mode cannot be combined with --correctness / --benchmark")
    if a.validation_mode == "correctness":
        return a, True, False
    if a.validation_mode == "performance":
        return a, True, True
    return a, a.correctness or not a.benchmark, a.benchmark or not a.correctness


def main(task_dir, argv=None):
    a, do_corr, do_time = parse_args(argv)
    task = os.path.abspath(task_dir)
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
        return EXIT_FAIL
    try:
        pb = perf_baseline(task, meta)
    except RuntimeError as exc:
        print(f"PERF_BASELINE: FAIL {exc}")
        return EXIT_FAIL
    sys.path.insert(0, task)
    import tp_group_lock  # vendored next to this file
    sys.path.pop(0)
    try:
        lease, group = tp_group_lock.widen(task, int(meta.get("tp", 1)))
    except Exception as exc:
        print(f"GPU_GROUP: FAIL {exc}")
        return EXIT_ENV
    if group:
        os.environ["HIP_VISIBLE_DEVICES"] = ",".join(str(g) for g in group)
    lap("gpu_group")
    # UT-lite: the reference is generated on the native layer (synth_ref), once per generator / manifest /
    # facts / weights; every pool below reads that cache, none records its own
    try:
        sr = _load("synth_ref", os.path.join(ref_task, "synth_ref.py"))
        r = sr.build(ref_task, widen=False)
    except Exception as exc:  # noqa: BLE001
        r = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    print("UT_LITE_REF: " + json.dumps({k: r.get(k) for k in ("ok", "built", "key", "seconds", "timeout", "error")}))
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
            print(f"GEAK_GEOMEAN_SPEEDUP: {gm}")
            if meta.get("workload"):
                res = h.serving_weighted_speedup(per_case, meta)
                print(f"GEAK_WEIGHTED_SPEEDUP: {res['weighted']}")
                if res.get("reason"):
                    print(f"GEAK_WEIGHTED_NOTE: {res['reason']}")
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
