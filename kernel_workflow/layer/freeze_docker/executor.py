"""Where a phase runs: ``InPlace`` (this image) or ``Docker`` (a sibling container of ``image``).

A phase is one harness command (plan, spec, run, verify, infer_prefix) written to ``<attempt dir>/<phase>.sh`` and
started detached in its own session (the ``setsid`` of ``Popen(start_new_session=True)``: PGID = PID), output to
``<phase>.log``. The driver polls it and kills only that process group (and, in docker mode, the container it
named), never anything else.

GPU scheme (both modes): every device is visible (docker: ``--device /dev/kfd --device /dev/dri``) and nothing
restricts or remaps ``HIP_VISIBLE_DEVICES``; the group is handed to the harness as ``MK_TP_GROUPS=<group>``, the
pool as ``GPU_POOL=<leader>`` (and ``--tp-groups`` / ``--gpu-pool`` of init / from-kf). ``gpu_lock.sh`` then
leases the leader by its physical id and ``tp_group_lock.py`` widens to the group, both on the lock files of
``KERNEL_EXTRACT_LOCK_DIR`` (the lock dir is bind-mounted at the same path, so the leases serialize with every
other user of the host's GPUs). Remapping (``HIP_VISIBLE_DEVICES=<group>`` on the container, ids 0..TP-1 inside)
would make the recorded ``tp_groups`` and the lock-file names disagree with the host.
"""

from __future__ import annotations

import os
import shlex
import signal
import subprocess
import time

from .util import write_text

DOCKER_DEVICE_ARGS = ("--device", "/dev/kfd", "--device", "/dev/dri", "--group-add", "video", "--ipc=host",
                      "--network=host", "--security-opt", "seccomp=unconfined")


class Phase:
    def __init__(self, name, argv, cwd, env, attempt_dir, timeout_s=None):
        self.name = name
        self.argv = [str(a) for a in argv]
        self.cwd = cwd
        self.env = {k: str(v) for k, v in (env or {}).items()}
        self.dir = attempt_dir
        self.timeout_s = timeout_s
        self.script = os.path.join(attempt_dir, f"{name}.sh")
        self.log = os.path.join(attempt_dir, f"{name}.log")

    def script_text(self):
        lines = ["#!/bin/bash", f"# freeze_docker phase {self.name}", f"cd {shlex.quote(self.cwd)} || exit 97"]
        lines += [f"export {k}={shlex.quote(v)}" for k, v in sorted(self.env.items())]
        lines.append("exec " + " ".join(shlex.quote(a) for a in self.argv))
        return "\n".join(lines) + "\n"


def _under(path, roots):
    path = os.path.abspath(path)
    return any(path == r or path.startswith(r.rstrip("/") + "/") for r in roots)


def mount_list(paths, ro=()):
    """``[(path, mode)]`` of the existing-or-not absolute paths, a path inside another one dropped."""
    uniq = []
    for p in sorted({os.path.abspath(p) for p in paths if p}, key=len):
        if not _under(p, [u for u, _ in uniq]):
            uniq.append((p, "ro" if os.path.abspath(p) in {os.path.abspath(r) for r in ro} else "rw"))
    return sorted(uniq)


class Executor:
    mode = "base"

    def __init__(self, dry_run=False):
        self.dry_run = dry_run

    def launch_argv(self, phase, tag):
        raise NotImplementedError

    def prepare(self, phase):
        write_text(phase.script, phase.script_text(), 0o755)

    def start(self, phase, tag):
        """Start the phase detached; ``{"pid", "pgid", "container", "argv"}``."""
        self.prepare(phase)
        argv = self.launch_argv(phase, tag)
        log = open(phase.log, "ab")
        try:
            proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    start_new_session=True, env=self.popen_env(phase))
        finally:
            log.close()
        return proc, {"pid": proc.pid, "pgid": proc.pid, "container": self.container_name(tag), "argv": argv}

    def popen_env(self, phase):
        return None

    def container_name(self, tag):
        return None

    def kill(self, proc, rec, grace_s=10):
        """SIGTERM then SIGKILL to the phase's own process group (and remove its own container)."""
        pgid = rec.get("pgid")
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(pgid, sig)
            except (ProcessLookupError, PermissionError, TypeError):
                break
            t0 = time.monotonic()
            while time.monotonic() - t0 < grace_s and proc.poll() is None:
                time.sleep(0.2)
            if proc.poll() is not None:
                break
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass


class InPlace(Executor):
    """The harness is in this image: run the phase script with bash."""
    mode = "in-place"

    def launch_argv(self, phase, tag):
        return ["bash", phase.script]

    def popen_env(self, phase):
        env = dict(os.environ)
        env.update(phase.env)
        return env


class Docker(Executor):
    """A sibling container per phase (``docker run --rm``), every path mounted at the same path."""
    mode = "docker"

    def __init__(self, image, mounts, ro=(), docker_bin="docker", extra_args=(), name_prefix="freeze_docker",
                 dry_run=False):
        super().__init__(dry_run)
        self.image = image
        self.mounts = mount_list(mounts, ro)
        self.docker_bin = docker_bin
        self.extra_args = list(extra_args)
        self.name_prefix = name_prefix

    def container_name(self, tag):
        return f"{self.name_prefix}_{tag}"

    def launch_argv(self, phase, tag):
        argv = [self.docker_bin, "run", "--rm", "--name", self.container_name(tag)] + list(DOCKER_DEVICE_ARGS)
        for p, mode in self.mounts:
            argv += ["-v", f"{p}:{p}" + (":ro" if mode == "ro" else "")]
        for k, v in sorted(phase.env.items()):
            argv += ["-e", f"{k}={v}"]
        argv += ["-w", phase.cwd] + self.extra_args + ["--entrypoint", "/bin/bash", self.image, phase.script]
        return argv

    def kill(self, proc, rec, grace_s=10):
        super().kill(proc, rec, grace_s)
        name = rec.get("container")
        if name:   # the docker CLI's death does not stop the container: remove the one this driver named
            subprocess.run([self.docker_bin, "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           check=False)


def wait(proc, deadline, poll_s, on_tick=None):
    """Wait for ``proc`` until the monotonic ``deadline``; ``on_tick()`` between polls. True = it exited."""
    while True:
        if proc.poll() is not None:
            return True
        if deadline is not None and time.monotonic() >= deadline:
            return False
        if on_tick:
            on_tick()
        time.sleep(max(0.05, min(poll_s, (deadline - time.monotonic()) if deadline else poll_s)))
