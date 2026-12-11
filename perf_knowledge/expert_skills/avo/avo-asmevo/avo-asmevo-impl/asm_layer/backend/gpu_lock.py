#!/usr/bin/env python3
"""Per-GPU advisory lock to serialize contention-sensitive steps.

rocprofv3 / Linex instruction profiling and real-dispatch capture (Kerncap) must NOT
run concurrently on the same GPU -- the profiler/capture channel is a single shared
resource and parallel use yields starvation, corrupt traces, or hangs (see
geak_asm_integration.md §10.7). Wrap such steps in this lock so many GEAK workers can
share a node while GPU-exclusive phases run one-at-a-time per device.

Usage:
    from gpu_lock import gpu_lock
    with gpu_lock():                 # device from HIP_VISIBLE_DEVICES (or 0)
        run_profiler(...)

    with gpu_lock(device=3, timeout=600):
        run_capture(...)

CLI (wrap an arbitrary command):
    python -m gpu_lock -- rocprofv3 -i input.json -- ./bin
"""
from __future__ import annotations

import contextlib
import errno
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

def _geak_root() -> Path:
    """The GEAK checkout this backend lives in (the directory holding perf_knowledge/expert_skills/kerncap).

    AsmEvo ships this file under perf_knowledge/expert_skills/avo/avo-asmevo/
    avo-asmevo-impl/asm_layer/backend, the binary lane under kernel_workflow/asm/backend.
    Both must resolve the same checkout root so they share one lock directory
    (<GEAK>/../.avo_gpu_locks) and never time a kernel on a GPU the other holds.
    """
    env = os.environ.get("GEAK_ROOT")
    if env:
        return Path(env).resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "perf_knowledge" / "expert_skills" / "kerncap" / "ensure_kerncap.sh").is_file():
            return parent
    return here.parents[3]


_REPO_ROOT = _geak_root()
_LOCK_DIR = (os.environ.get("AVO_GPU_LOCK_DIR")
             or os.environ.get("GEAK_GPU_LOCK_DIR")
             or str(_REPO_ROOT.parent / ".avo_gpu_locks"))


class GpuPreflightError(RuntimeError):
    """The requested GPU is not clean enough for a trustworthy benchmark."""


def _device_id(device=None) -> str:
    if device is not None:
        value = str(device).strip()
        if "," in value:
            raise ValueError("one GPU per benchmark process is required")
        return value
    visible = {}
    for var in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        value = os.environ.get(var)
        if value:
            if "," in value:
                raise ValueError(
                    f"{var}={value!r}: one GPU per benchmark process is required")
            visible[var] = value.strip()
    unique = set(visible.values())
    if len(unique) > 1:
        raise ValueError(f"conflicting GPU visibility: {visible}")
    if unique:
        return unique.pop()
    if os.environ.get("GEAK_ALLOW_DEFAULT_GPU", "").lower() in ("1", "true", "yes"):
        return "0"
    raise ValueError("physical GPU id required; set HIP_VISIBLE_DEVICES or pass --device")


def _device_identity(device=None) -> dict[str, str]:
    """Resolve a runtime ordinal to stable host UUID/BDF identity."""
    ordinal = _device_id(device)
    cards = _rocm_smi_json("--showuniqueid", "--showbus")
    card = cards.get(f"card{ordinal}")
    if not isinstance(card, dict):
        raise GpuPreflightError(
            f"rocm-smi has no card{ordinal}; visible keys={list(cards)}")
    uuid = str(card.get("Unique ID", "")).strip().lower()
    bdf = str(card.get("PCI Bus", "")).strip().lower()
    if not uuid or not bdf:
        raise GpuPreflightError(
            f"card{ordinal} missing stable UUID/BDF identity: {card}")
    return {
        "ordinal": ordinal,
        "uuid": uuid,
        "bdf": bdf,
        "lock_key": f"{uuid}_{bdf}".replace(":", "_").replace(".", "_"),
    }


def lock_path(device=None, name=None) -> str:
    os.makedirs(_LOCK_DIR, mode=0o1777, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(_LOCK_DIR, 0o1777)
    if name:
        if not all(ch.isalnum() or ch in "._-" for ch in str(name)):
            raise ValueError(f"invalid node-wide lock name: {name!r}")
        return os.path.join(_LOCK_DIR, f"lock_{name}.lock")
    return os.path.join(_LOCK_DIR, f"gpu_{_device_identity(device)['lock_key']}.lock")


def bind_device_env(device) -> dict[str, str | None]:
    """Bind a child to one physical GPU and remove ambiguous secondary masks."""
    dev = _device_id(device)
    old = {k: os.environ.get(k) for k in (
        "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")}
    os.environ["HIP_VISIBLE_DEVICES"] = dev
    os.environ.pop("ROCR_VISIBLE_DEVICES", None)
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    return old


def restore_device_env(old: dict[str, str | None]) -> None:
    for key, value in old.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


@contextlib.contextmanager
def gpu_lock(device=None, timeout: float = 1800.0, poll: float = 0.5, name=None):
    """Exclusive flock on a lock file. With ``name`` the lock is node-wide (e.g. a
    profiler lock shared across all GPUs); otherwise it is per-GPU. Blocks (up to
    ``timeout`` s) until acquired; raises TimeoutError if it cannot. Released on context
    exit / crash."""
    identity = None if name else _device_identity(device)
    dev = None if name else identity["ordinal"]
    lock_key = None if name else identity["lock_key"]
    path = lock_path(dev, name)
    inherited = os.environ.get("AVO_GPU_LOCK_HELD_KEY")
    inherited_owner = os.environ.get("AVO_GPU_LOCK_OWNER_PID")
    flags = (os.O_RDWR | os.O_CREAT | getattr(os, "O_CLOEXEC", 0)
             | getattr(os, "O_NOFOLLOW", 0))
    if not name and inherited == lock_key and inherited_owner:
        try:
            owner_pid = int(inherited_owner)
            os.kill(owner_pid, 0)
            metadata = Path(path).read_text()
            if f"pid={owner_pid} " in metadata:
                probe_fd = os.open(path, flags, 0o666)
                try:
                    try:
                        fcntl.flock(
                            probe_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except OSError as exc:
                        if exc.errno not in (errno.EAGAIN, errno.EACCES):
                            raise
                        yield f"inherited:{lock_key}"
                        return
                    else:
                        fcntl.flock(probe_fd, fcntl.LOCK_UN)
                finally:
                    os.close(probe_fd)
        except (ValueError, ProcessLookupError, PermissionError, OSError):
            pass
    fd = os.open(path, flags, 0o666)
    # Containers commonly run as root with umask 022. Keep lock files writable by
    # host/non-root AVO groups that share the same mounted lock directory.
    with contextlib.suppress(OSError):
        os.chmod(path, 0o666)
    deadline = time.monotonic() + timeout
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as e:
                if e.errno not in (errno.EAGAIN, errno.EACCES):
                    raise
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"gpu_lock: {path} busy > {timeout}s") from e
                time.sleep(poll)
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, (f"pid={os.getpid()} pgid={os.getpgrp()} "
                      f"gpu={dev or name} uuid={identity['uuid'] if identity else ''} "
                      f"bdf={identity['bdf'] if identity else ''} t={time.time():.0f}\n").encode())
        os.fsync(fd)
        previous_held = os.environ.get("AVO_GPU_LOCK_HELD_KEY")
        previous_owner = os.environ.get("AVO_GPU_LOCK_OWNER_PID")
        if dev is not None:
            os.environ["AVO_GPU_LOCK_HELD_KEY"] = lock_key
            os.environ["AVO_GPU_LOCK_OWNER_PID"] = str(os.getpid())
        try:
            yield path
        finally:
            if dev is not None:
                if previous_held is None:
                    os.environ.pop("AVO_GPU_LOCK_HELD_KEY", None)
                else:
                    os.environ["AVO_GPU_LOCK_HELD_KEY"] = previous_held
                if previous_owner is None:
                    os.environ.pop("AVO_GPU_LOCK_OWNER_PID", None)
                else:
                    os.environ["AVO_GPU_LOCK_OWNER_PID"] = previous_owner
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def run_process_group(argv, timeout=None, *, capture_output=False, text=False, env=None,
                      cwd=None, grace_seconds=10.0):
    """Run a command in a new process group and always reap the complete tree.

    ``subprocess.run(timeout=...)`` only guarantees termination of the direct child.
    Kerncap may create ``kerncap-replay`` descendants, so timeout/cancellation must
    signal the whole PGID before the GPU lock can be released.
    """
    stdout = subprocess.PIPE if capture_output else None
    stderr = subprocess.PIPE if capture_output else None
    proc = subprocess.Popen(argv, start_new_session=True, stdout=stdout, stderr=stderr,
                            text=text, env=env, cwd=cwd)

    def _kill_group(sig=signal.SIGTERM):
        with contextlib.suppress(ProcessLookupError, OSError):
            os.killpg(proc.pid, sig)

    escalation = [None]
    def _forward(signum, _frame):
        _kill_group(signum)
        if escalation[0] is None:
            escalation[0] = threading.Timer(
                grace_seconds, lambda: _kill_group(signal.SIGKILL))
            escalation[0].daemon = True
            escalation[0].start()

    def _cleanup_lingering_group():
        """A direct child may exit while kerncap descendants remain in its PGID."""
        try:
            os.killpg(proc.pid, 0)
        except (ProcessLookupError, OSError):
            return
        _kill_group(signal.SIGTERM)
        deadline = time.monotonic() + grace_seconds
        while time.monotonic() < deadline:
            try:
                os.killpg(proc.pid, 0)
            except (ProcessLookupError, OSError):
                return
            time.sleep(0.05)
        _kill_group(signal.SIGKILL)

    prev = {}
    if threading.current_thread() is threading.main_thread():
        prev = {s: signal.signal(s, _forward) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            sys.stderr.write(f"gpu_lock: cmd > {timeout}s -> killing process group\n")
            _kill_group(signal.SIGTERM)
            try:
                out, err = proc.communicate(timeout=grace_seconds)
            except subprocess.TimeoutExpired:
                _kill_group(signal.SIGKILL)
                out, err = proc.communicate()
            raise subprocess.TimeoutExpired(
                exc.cmd, exc.timeout, output=out, stderr=err) from None
        _cleanup_lingering_group()
        return subprocess.CompletedProcess(argv, proc.returncode, out, err)
    finally:
        if escalation[0] is not None:
            escalation[0].cancel()
        for s, h in prev.items():
            with contextlib.suppress(Exception):
                signal.signal(s, h)


def _run_group(argv, cmd_timeout):
    """Backward-compatible CLI adapter; returns 124 on timeout."""
    try:
        return run_process_group(argv, timeout=cmd_timeout).returncode
    except subprocess.TimeoutExpired:
        return 124


def _rocm_smi_json(*args) -> dict:
    rocm_smi = os.environ.get("ROCM_SMI_BIN", "rocm-smi")
    try:
        cp = subprocess.run([rocm_smi, *args, "--json"], capture_output=True,
                            text=True, timeout=20, check=False)
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
        raise GpuPreflightError(f"rocm-smi unavailable: {exc}") from exc
    if cp.returncode != 0:
        raise GpuPreflightError(
            f"rocm-smi {' '.join(args)} failed rc={cp.returncode}: {cp.stderr.strip()}")
    try:
        return json.loads(cp.stdout)
    except json.JSONDecodeError as exc:
        raise GpuPreflightError(f"invalid rocm-smi JSON: {exc}") from exc


def _properties(path: Path) -> dict[str, str]:
    values = {}
    for line in path.read_text().splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2:
            values[parts[0]] = parts[1]
    return values


def _bdf_topology_identity(bdf: str) -> tuple[int, int] | None:
    """Convert ``dddd:bb:dd.f`` into KFD ``domain``/``location_id`` values."""
    match = re.fullmatch(
        r"([0-9a-fA-F]{4}):([0-9a-fA-F]{2}):"
        r"([0-9a-fA-F]{2})\.([0-7])",
        str(bdf).strip(),
    )
    if not match:
        return None
    domain, bus, device, function = (
        int(value, 16) for value in match.groups())
    location_id = (bus << 8) | (device << 3) | function
    return domain, location_id


def _kfd_processes(identity: dict[str, str]) -> list[dict]:
    """Map KFD queue GPU IDs to the requested physical GPU.

    ROCm SMI's ``Unique ID`` is not guaranteed to equal KFD topology's
    ``unique_id`` (MI300X/ROCm 7.2 is one such configuration). PCI BDF maps
    losslessly to KFD ``domain``/``location_id``, so require that identity when
    ROCm SMI supplies a BDF and use UUID only for older environments without it.
    """
    topology = Path(os.environ.get(
        "KFD_TOPOLOGY_ROOT", "/sys/class/kfd/kfd/topology/nodes"))
    processes = Path(os.environ.get(
        "KFD_PROCESS_ROOT", "/sys/class/kfd/kfd/proc"))
    try:
        target_unique = int(identity["uuid"], 16)
        bdf = identity.get("bdf", "")
        target_bdf = _bdf_topology_identity(bdf)
        if bdf and target_bdf is None:
            raise GpuPreflightError(
                f"cannot map malformed GPU BDF {bdf!r} into KFD topology")
        target_gpuid = None
        topology_nodes = []
        for node in topology.iterdir():
            props_path = node / "properties"
            gpuid_path = node / "gpu_id"
            if not props_path.is_file() or not gpuid_path.is_file():
                continue
            props = _properties(props_path)
            topology_nodes.append((props, gpuid_path))
            if target_bdf is not None:
                domain, location_id = target_bdf
                if (
                    int(props.get("domain", "-1")) == domain
                    and int(props.get("location_id", "-1")) == location_id
                ):
                    target_gpuid = gpuid_path.read_text().strip()
                    break
        if not target_gpuid and target_bdf is None:
            for props, gpuid_path in topology_nodes:
                if int(props.get("unique_id", "0")) == target_unique:
                    target_gpuid = gpuid_path.read_text().strip()
                    break
        if not target_gpuid:
            raise GpuPreflightError(
                "KFD topology has no GPU matching "
                f"BDF {identity.get('bdf')} or UUID {identity['uuid']}")

        found = []
        for proc_dir in processes.iterdir():
            if not proc_dir.name.isdigit() or int(proc_dir.name) == os.getpid():
                continue
            queue_gpuids = {
                path.read_text().strip()
                for path in (proc_dir / "queues").glob("*/gpuid")
                if path.is_file()
            }
            if target_gpuid not in queue_gpuids:
                continue
            pid = int(proc_dir.name)
            try:
                name = (Path("/proc") / proc_dir.name / "comm").read_text().strip()
                pid_visible = True
            except OSError:
                name = "unknown"
                pid_visible = False
            found.append({
                "pid": pid,
                "name": name,
                "pid_visible": pid_visible,
                "kfd_gpu_id": target_gpuid,
            })
        return found
    except GpuPreflightError:
        raise
    except (OSError, ValueError) as exc:
        raise GpuPreflightError(f"cannot inspect KFD GPU processes: {exc}") from exc


def gpu_snapshot(device=None) -> dict:
    """Capture utilization, clocks and compute PIDs for one physical GPU."""
    identity = _device_identity(device)
    dev = identity["ordinal"]
    health = _rocm_smi_json("--showuse", "--showmemuse", "--showclocks", "--showtemp")
    card = health.get(f"card{dev}")
    if not isinstance(card, dict):
        raise GpuPreflightError(f"rocm-smi has no card{dev}; visible keys={list(health)}")
    pids = _kfd_processes(identity)
    use = card.get("GPU use (%)")
    try:
        use_pct = float(use)
    except (TypeError, ValueError):
        raise GpuPreflightError(f"missing GPU use for card{dev}: {card}")
    common = _common_mode_use_pct(health, f"card{dev}")
    return {"device": dev, "identity": identity, "gpu_use_pct": use_pct,
            "common_mode_use_pct": common,
            "excess_use_pct": max(0.0, use_pct - common),
            "processes": pids, "telemetry": card}


def _common_mode_use_pct(health: dict, own_key: str) -> float:
    """Node-wide GPU-use floor: the lowest reading among the other GPUs.

    On MI300X nodes ``GPU use (%)`` of idle GPUs moves in lockstep (1% -> 15% ->
    1% on every card at once, median ~8%) with no KFD queue on any of them, so an
    absolute 5% gate on the target GPU alone rejects most formal sessions. The
    minimum over the other GPUs in the same rocm-smi sample estimates that shared
    floor; it is capped (``GEAK_GPU_COMMON_MODE_MAX_PCT``) so a node where every
    other GPU is genuinely busy cannot hide real load on the target GPU.
    ``GEAK_GPU_COMMON_MODE_BUSY=0`` restores the absolute gate.
    """
    if os.environ.get("GEAK_GPU_COMMON_MODE_BUSY", "1").strip().lower() in (
            "0", "false", "no", "off"):
        return 0.0
    try:
        cap = float(os.environ.get("GEAK_GPU_COMMON_MODE_MAX_PCT", "20"))
    except ValueError as exc:
        raise GpuPreflightError(f"invalid GEAK_GPU_COMMON_MODE_MAX_PCT: {exc}") from exc
    others = []
    for key, value in health.items():
        if key == own_key or not str(key).startswith("card") or not isinstance(value, dict):
            continue
        try:
            others.append(float(value.get("GPU use (%)")))
        except (TypeError, ValueError):
            continue
    if not others:
        return 0.0
    return max(0.0, min(min(others), cap))


def _over_use(snap: dict, max_use_pct: float) -> bool:
    return bool(snap["processes"]) or snap.get(
        "excess_use_pct", snap["gpu_use_pct"]) > max_use_pct


def _use_text(snap: dict) -> str:
    common = snap.get("common_mode_use_pct", 0.0)
    return (f"use={snap['gpu_use_pct']}%" if not common
            else f"use={snap['gpu_use_pct']}% (node floor {common}%)")


def _live_busy_wait_seconds() -> float:
    """Bounded wait for GPU use to fall back when no KFD process is on the GPU.

    A GPU with a live KFD occupant still fails immediately; this only rides out
    transient readings (node-wide spikes, the previous lock holder's decaying
    utilization average)."""
    try:
        return max(0.0, float(os.environ.get(
            "GEAK_GPU_LIVE_BUSY_WAIT_SECONDS", "60")))
    except ValueError as exc:
        raise GpuPreflightError(
            f"invalid GEAK_GPU_LIVE_BUSY_WAIT_SECONDS: {exc}") from exc


def _telemetry_number(telemetry: dict, label: str) -> float:
    for key, raw in telemetry.items():
        if label.lower() in str(key).lower():
            match = re.search(r"-?[\d.]+", str(raw))
            if match:
                return float(match.group(0))
    raise GpuPreflightError(f"missing telemetry field {label!r}: {telemetry}")


def _stale_kfd_only(processes) -> bool:
    """True when every reported KFD occupant is an invisible/stale queue."""
    return bool(processes) and all(
        not process.get("pid_visible", True) for process in processes)


def _default_stale_kfd_wait_seconds(*, formal: bool = False) -> float:
    """Bounded wait for stale KFD queues after abrupt HIP/kerncap exits.

    Default raised from 60s to 180s: campaign logs showed formal/verify failing
    closed on pid_visible=False residue that often drains within a few minutes.
    Live busy processes still fail immediately (no long wait).
    """
    primary = (
        "GEAK_GPU_FORMAL_STALE_KFD_WAIT_SECONDS" if formal
        else "GEAK_GPU_PREFLIGHT_STALE_KFD_WAIT_SECONDS")
    fallback = "GEAK_GPU_PREFLIGHT_STALE_KFD_WAIT_SECONDS"
    raw = os.environ.get(primary)
    if raw is None and formal:
        raw = os.environ.get(fallback)
    if raw is None:
        raw = "180"
    return float(raw)


def wait_for_kfd_idle(
        device=None, *, timeout_s=None, interval=None,
        max_use_pct=None) -> dict:
    """Poll until the GPU has no KFD occupants (or timeout).

    Invisible (pid_visible=False) queues cannot be killed from userspace; this
    only waits for the driver to reclaim them. Returns a status dict and never
    raises — callers decide whether unmet idle is fatal.
    """
    try:
        if timeout_s is None:
            timeout_s = _default_stale_kfd_wait_seconds(formal=False)
        else:
            timeout_s = float(timeout_s)
        if interval is None:
            interval = float(os.environ.get(
                "GEAK_GPU_KFD_DRAIN_INTERVAL", "0.5"))
        else:
            interval = float(interval)
        if max_use_pct is None:
            max_use_pct = float(os.environ.get(
                "GEAK_GPU_PREFLIGHT_MAX_USE", "5"))
        else:
            max_use_pct = float(max_use_pct)
    except (TypeError, ValueError) as exc:
        return {
            "idle": False,
            "reason": f"invalid_kfd_drain_configuration:{exc}",
            "waited_s": 0.0,
            "snapshot": None,
        }
    started = time.monotonic()
    deadline = started + max(0.0, timeout_s)
    snap = None
    while True:
        try:
            snap = gpu_snapshot(device)
        except GpuPreflightError as exc:
            return {
                "idle": False,
                "reason": f"snapshot_failed:{exc}",
                "waited_s": time.monotonic() - started,
                "snapshot": None,
            }
        clean = not _over_use(snap, max_use_pct)
        if clean:
            return {
                "idle": True,
                "reason": "idle",
                "waited_s": time.monotonic() - started,
                "snapshot": snap,
            }
        if time.monotonic() >= deadline:
            reason = (
                "stale_kfd_timeout" if _stale_kfd_only(snap["processes"])
                else "live_busy_timeout")
            return {
                "idle": False,
                "reason": reason,
                "waited_s": time.monotonic() - started,
                "snapshot": snap,
            }
        time.sleep(min(interval, max(0.0, deadline - time.monotonic())))


_SYSFS_PCI = "/sys/bus/pci/devices"


def _clock_policy(bdf: str, root: str | None = None) -> dict | None:
    """DPM policy of fclk/mclk from sysfs; ``None`` when it cannot be read.

    The policy is the forced performance level plus the fclk/mclk DPM level
    tables (without the '*' marking the current level). Pinning clocks, a
    deterministic/profile performance level or a narrowed DPM range all change
    it; the current idle level under ``auto`` does not.
    """
    device = os.path.join(root or _SYSFS_PCI, str(bdf).strip().lower())
    policy = {}
    try:
        with open(os.path.join(device, "power_dpm_force_performance_level"),
                  encoding="utf-8") as stream:
            policy["performance_level"] = stream.read().strip()
        for name in ("fclk", "mclk"):
            with open(os.path.join(device, f"pp_dpm_{name}"),
                      encoding="utf-8") as stream:
                levels = [line.replace("*", "").strip()
                          for line in stream.read().splitlines()
                          if line.strip()]
            if not levels:
                return None
            policy[f"{name}_levels"] = levels
    except OSError:
        return None
    return policy if policy.get("performance_level") else None


def formal_health_snapshot(
        device=None, *, reference: dict | None = None,
        deadline: float | None = None) -> dict:
    """Fail-closed health sample between formal paired blocks.

    sclk/socclk are recorded but not equality-gated because normal power
    management changes them between an active replay and the idle sampling
    point.

    fclk/mclk (``GEAK_GPU_FORMAL_CLOCK_GATE``):
    * ``policy`` (default): the sysfs clock policy (performance level and the
      fclk/mclk DPM tables, see ``_clock_policy``) must equal the session
      reference. Under the ``auto`` performance level the *idle* fclk/mclk
      level is DPM state, not policy: on MI300X it is 1300/900 MHz idle,
      1550/1800 for ~0.3 s after any activity, and 1800/1300 during every
      replay batch (the timed launches never run at the idle level), and
      transient co-tenant activity on the node raises it on every GPU at once.
      Equality of that idle sample made ~1/3 of small-kernel formal sessions
      `infrastructure_unhealthy` while saying nothing about the measurement.
      It is recorded, and the clocks the batch actually ran at are gated
      in-batch against the A/A calibration (geak_asm_harness). With any
      non-``auto`` level (fixed clocks expected) the legacy exact equality of
      the current fclk/mclk level still applies.
    * ``idle_level``: legacy -- exact fclk/mclk equality of the idle sample.
    If the sysfs policy cannot be read, the legacy rule applies (fail closed).
    """
    try:
        max_use = float(os.environ.get("GEAK_GPU_PREFLIGHT_MAX_USE", "5"))
        max_temp = float(os.environ.get("GEAK_GPU_FORMAL_MAX_TEMP_C", "85"))
        max_temp_drift = float(os.environ.get(
            "GEAK_GPU_FORMAL_MAX_TEMP_DRIFT_C", "5"))
        max_clock_drift = float(os.environ.get(
            "GEAK_GPU_FORMAL_MAX_CLOCK_DRIFT_MHZ", "0"))
        clock_gate = os.environ.get(
            "GEAK_GPU_FORMAL_CLOCK_GATE", "policy").strip().lower()
        if clock_gate not in ("policy", "idle_level"):
            raise ValueError(
                "GEAK_GPU_FORMAL_CLOCK_GATE must be policy or idle_level")
        stale_wait = _default_stale_kfd_wait_seconds(formal=True)
        stale_interval = float(os.environ.get(
            "GEAK_GPU_FORMAL_STALE_KFD_INTERVAL", "0.5"))
    except ValueError as exc:
        raise GpuPreflightError(f"invalid formal health configuration: {exc}") from exc
    snap = gpu_snapshot(device)
    stale_deadline = time.monotonic() + max(0.0, stale_wait)
    if deadline is not None:
        stale_deadline = min(stale_deadline, deadline)
    while (
        _stale_kfd_only(snap["processes"])
        and time.monotonic() < stale_deadline
    ):
        print(
            f"gpu_lock: stale_kfd_waiting device={snap['device']} "
            f"processes={snap['processes']}",
            file=sys.stderr,
        )
        time.sleep(min(stale_interval, max(
            0.0, stale_deadline - time.monotonic())))
        snap = gpu_snapshot(device)
    live_deadline = time.monotonic() + _live_busy_wait_seconds()
    if deadline is not None:
        live_deadline = min(live_deadline, deadline)
    while (
        not snap["processes"]
        and _over_use(snap, max_use)
        and time.monotonic() < live_deadline
    ):
        time.sleep(min(stale_interval, max(
            0.0, live_deadline - time.monotonic())))
        snap = gpu_snapshot(device)
    if _over_use(snap, max_use):
        kind = (
            "stale_kfd_timeout" if _stale_kfd_only(snap["processes"])
            else "live_busy")
        raise GpuPreflightError(
            f"GPU {snap['device']} contaminated between blocks ({kind}): "
            f"{_use_text(snap)}, processes={snap['processes']}")
    telemetry = snap["telemetry"]
    junction = _telemetry_number(telemetry, "Temperature (Sensor junction)")
    clocks = {
        name: _telemetry_number(telemetry, f"{name} clock speed")
        for name in ("fclk", "mclk", "sclk", "socclk")
    }
    if junction > max_temp:
        raise GpuPreflightError(
            f"GPU {snap['device']} temperature {junction}C > {max_temp}C")
    checks = {"junction_temp_c": junction, "clocks_mhz": clocks}
    policy = None
    if clock_gate == "policy":
        policy = _clock_policy(snap.get("identity", {}).get("bdf", ""))
        checks["clock_policy"] = policy
    if reference is not None:
        ref = reference.get("formal_checks") or {}
        ref_temp = float(ref.get("junction_temp_c", junction))
        if abs(junction - ref_temp) > max_temp_drift:
            raise GpuPreflightError(
                f"GPU {snap['device']} temperature drift "
                f"{junction - ref_temp:+.1f}C > {max_temp_drift}C")
        ref_policy = ref.get("clock_policy")
        if policy is not None and ref_policy is not None:
            if policy != ref_policy:
                raise GpuPreflightError(
                    f"GPU {snap['device']} clock policy changed: "
                    f"{ref_policy} -> {policy}")
        exact_idle_clocks = (
            policy is None or ref_policy is None
            or policy.get("performance_level") != "auto")
        ref_clocks = ref.get("clocks_mhz") or {}
        for name in ("fclk", "mclk") if exact_idle_clocks else ():
            if name not in ref_clocks:
                raise GpuPreflightError(f"reference missing stable clock {name}")
            drift = abs(clocks[name] - float(ref_clocks[name]))
            if drift > max_clock_drift:
                raise GpuPreflightError(
                    f"GPU {snap['device']} {name} drift {drift}MHz "
                    f"> {max_clock_drift}MHz")
    snap["formal_checks"] = checks
    return snap


def should_failover_formal_gpu(status: str, returncode: int = 0) -> bool:
    """Whether formal retest should try the next physical GPU candidate.

    Accepted/unstable/no_significant_gain on rc=0 are terminal for that attempt.
    infrastructure_unhealthy always fails over (measurement contamination is not
    a candidate verdict). Other failures also fail over so multi-GPU lists remain
    useful for lock contention / transient harness errors.
    """
    normalized = str(status or "").strip().lower()
    if returncode == 0 and normalized in {
        "accepted", "no_significant_gain", "unstable",
    }:
        return False
    return True


def preflight_gpu(device=None, *, samples=None, interval=None, max_use_pct=None) -> dict:
    """Require several consecutive idle samples before benchmark timing."""
    try:
        samples = int(samples if samples is not None
                      else os.environ.get("GEAK_GPU_PREFLIGHT_SAMPLES", "3"))
        interval = float(interval if interval is not None
                         else os.environ.get("GEAK_GPU_PREFLIGHT_INTERVAL", "1"))
        max_use_pct = float(max_use_pct if max_use_pct is not None
                            else os.environ.get("GEAK_GPU_PREFLIGHT_MAX_USE", "5"))
        stale_wait = _default_stale_kfd_wait_seconds(formal=False)
    except (TypeError, ValueError) as exc:
        raise GpuPreflightError(f"invalid preflight configuration: {exc}") from exc
    snapshots = []
    required = max(1, samples)
    stale_deadline = time.monotonic() + max(0.0, stale_wait)
    live_deadline = time.monotonic() + _live_busy_wait_seconds()
    while len(snapshots) < required:
        snap = gpu_snapshot(device)
        if _over_use(snap, max_use_pct):
            if not snap["processes"] and time.monotonic() < live_deadline:
                snapshots.clear()
                time.sleep(min(interval, max(
                    0.0, live_deadline - time.monotonic())))
                continue
            if (_stale_kfd_only(snap["processes"])
                    and time.monotonic() < stale_deadline):
                print(
                    f"gpu_lock: stale_kfd_waiting device={snap['device']} "
                    f"processes={snap['processes']}",
                    file=sys.stderr,
                )
                snapshots.clear()
                time.sleep(min(interval, max(
                    0.0, stale_deadline - time.monotonic())))
                continue
            kind = (
                "stale_kfd_timeout" if _stale_kfd_only(snap["processes"])
                else "live_busy")
            raise GpuPreflightError(
                f"GPU {snap['device']} not clean ({kind}): "
                f"{_use_text(snap)}, "
                f"processes={snap['processes']}")
        snapshots.append(snap)
        if len(snapshots) < required:
            time.sleep(interval)
    return {"status": "healthy", "snapshots": snapshots}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    device = None
    name = None
    timeout = 1800.0
    cmd_timeout = None
    while argv and argv[0].startswith("-") and argv[0] != "--":
        if argv[0] in ("-d", "--device"):
            device = argv[1]; argv = argv[2:]
        elif argv[0] in ("-n", "--name"):
            name = argv[1]; argv = argv[2:]
        elif argv[0] in ("-t", "--timeout"):
            timeout = float(argv[1]); argv = argv[2:]
        elif argv[0] in ("-c", "--cmd-timeout"):
            cmd_timeout = float(argv[1]); argv = argv[2:]
        else:
            print(f"unknown flag {argv[0]}", file=sys.stderr); return 2
    if argv and argv[0] == "--":
        argv = argv[1:]
    if not argv:
        print("usage: python -m gpu_lock [-d DEV|-n NAME] [-t SEC] [-c CMD_SEC] -- CMD ...",
              file=sys.stderr)
        return 2
    env_ct = os.environ.get("GEAK_GPU_LOCK_CMD_TIMEOUT")
    if cmd_timeout is None and env_ct:
        with contextlib.suppress(ValueError):
            cmd_timeout = float(env_ct)
    old_env = None
    if device is not None and name is None:
        old_env = bind_device_env(device)
    try:
        with gpu_lock(device=device, timeout=timeout, name=name):
            if cmd_timeout and cmd_timeout > 0:
                rc = _run_group(argv, cmd_timeout)
            else:
                rc = run_process_group(argv).returncode
            # Drain stale KFD queues before releasing the flock so the next
            # preflight does not immediately see our own residue.
            if device is not None and name is None:
                drain = wait_for_kfd_idle(device)
                if not drain.get("idle"):
                    print(
                        f"gpu_lock: kfd_drain unmet after cmd "
                        f"reason={drain.get('reason')} "
                        f"waited_s={drain.get('waited_s'):.1f}",
                        file=sys.stderr,
                    )
            return rc
    finally:
        if old_env is not None:
            restore_device_env(old_env)


if __name__ == "__main__":
    raise SystemExit(main())
