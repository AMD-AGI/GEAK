#!/usr/bin/env python3
"""Whole GPUs of this node, leased under one host-local flock per card.

Card N is the N-th GPU node of ROCm's KFD topology. Every GEAK component that leases
cards (gpu_run.py, the optimize scheduler, the UT broker) locks gpu_<N>.lock in the same
directory, so their leases exclude one another. A render-minor stride (renderD128+8i)
holds only on some nodes and partition modes; never derive a card from it.
"""
import fcntl
import glob
import json
import os
import signal
import socket
import time
from pathlib import Path

from gpu_lock_files import open_lock

TOPOLOGY = '/sys/class/kfd/kfd/topology/nodes'
SYS_DRM = Path('/sys/class/drm')


def lock_dir():
    return os.path.abspath(os.environ.get('KERNEL_EXTRACT_LOCK_DIR', '/tmp/team_gpu_locks'))


def render_devices(topology=TOPOLOGY):
    """ROCm topology order, excluding CPU nodes; never assume a render-minor stride.

    A node whose properties this process may not read is a card another job was granted
    (a scheduler that hands out part of a node hides them); it keeps its number as None."""
    devices = []
    for node in sorted(Path(topology).iterdir(), key=lambda p: int(p.name)):
        try:
            text = (node / "properties").read_text()
        except PermissionError:
            devices.append(None)
            continue
        fields = dict(line.split() for line in text.splitlines())
        minor = int(fields.get("drm_render_minor", 0))
        if minor:
            devices.append("/dev/dri/renderD%d" % minor)
    return devices


def idle(node, sys_drm=None):
    """gpu_lock.sh's busy/VRAM test of one render node; an unknown device does not block."""
    if os.environ.get('GEAK_GPU_REQUIRE_IDLE', '1') != '1':
        return True
    dev = Path(sys_drm or SYS_DRM) / node / 'device'
    if not (dev / 'gpu_busy_percent').exists():
        return True  # same unknown-device policy as gpu_lock.sh; allocation is still required
    try:
        return (int((dev / 'gpu_busy_percent').read_text()) <= int(os.environ.get('GEAK_GPU_MAX_BUSY_PCT', 5))
                and int((dev / 'mem_info_vram_used').read_text()) // 1048576
                <= int(os.environ.get('GEAK_GPU_MAX_VRAM_MB', 1024)))
    except OSError:
        return False


def release(fds):
    for fd in fds:
        os.close(fd)


def try_lease(pool, count, lock_dir, idle):
    """Never wait while holding a partial set; share gpu_lock.sh's physical locks."""
    fds, selected = [], []
    try:
        for gpu in sorted(pool):
            fd = open_lock(os.path.join(lock_dir, 'gpu_%d.lock' % gpu))
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if not idle(gpu):
                    os.close(fd)
                    continue
            except BlockingIOError:
                os.close(fd)
                continue
            except BaseException:
                os.close(fd)
                raise
            fds.append(fd)
            selected.append(gpu)
            if len(selected) == count:
                return selected, fds
        return [], []
    finally:
        if len(selected) != count:
            release(fds)


def note(cards, lock_dir, **info):
    """Say who holds the cards. Best effort: a lease never fails on its description."""
    info.update(host=socket.gethostname(), since=int(time.time()))
    previous = os.umask(0)
    try:
        for card in cards:
            try:
                fd = os.open(os.path.join(lock_dir, 'gpu_%d.json' % card),
                             os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o666)
                with os.fdopen(fd, 'w') as f:
                    json.dump(info, f)
            except OSError:
                pass
    finally:
        os.umask(previous)


def holder(card, lock_dir):
    """None when the card is free, else what its holder noted ({} if nothing)."""
    fd = open_lock(os.path.join(lock_dir, 'gpu_%d.lock' % card))
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return None
    except BlockingIOError:
        try:
            with open(os.path.join(lock_dir, 'gpu_%d.json' % card)) as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}
    finally:
        os.close(fd)


def descendants():
    """All descendants of this Linux subreaper, including setsid/double-fork workers."""
    parents = {}
    for file in glob.glob('/proc/[0-9]*/stat'):
        try:
            fields = Path(file).read_text().split(') ', 1)[1].split()
            parents[int(file.split('/')[2])] = int(fields[1])
        except (OSError, ValueError, IndexError):
            pass
    found = {os.getpid()}
    while True:
        more = {pid for pid, ppid in parents.items() if ppid in found} - found
        if not more:
            return found - {os.getpid()}
        found.update(more)


def drain_children():
    deadline = time.monotonic() + 2
    while True:
        children = descendants()
        for pid in children:
            try:
                os.kill(pid, signal.SIGTERM if time.monotonic() < deadline else signal.SIGKILL)
            except ProcessLookupError:
                pass
        while True:
            try:
                if os.waitpid(-1, os.WNOHANG)[0] == 0:
                    break
            except ChildProcessError:
                break
        if not descendants():
            return
        time.sleep(.05)
