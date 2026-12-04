#!/usr/bin/env python3
"""Extend a single-GPU lease from ``gpu_lock.sh`` to the whole TP group of that GPU.

``kernel_lane`` runs every GPU command as ``gpu_lock.sh <pool> <cmd>``, which leases ONE
GPU from the pool and sets ``HIP_VISIBLE_DEVICES`` to it. For a layer task the pool holds
one *leader* per TP group (``"0,4"`` for groups ``0+1+2+3`` and ``4+5+6+7``). This module
finds the group whose leader was leased, takes the other members' locks in the SAME lock
directory and file naming as ``gpu_lock.sh`` (so single-GPU users of those cards serialize
against us), checks them idle, and widens ``HIP_VISIBLE_DEVICES`` to the group.

Groups are disjoint and only leaders are in the pool, so a non-leader is only ever
requested by the holder of its leader: hold-and-wait cannot form a cycle.

Group source, first match wins: ``MK_TP_GROUPS`` env, then ``tp_groups`` in
``<task>/meta.json``. Format: ``"0+1+2+3,4+5+6+7"`` or ``[[0,1,2,3],[4,5,6,7]]``.

CLI (wraps a command, keeps the locks until it exits)::

    python3 tp_group_lock.py --task <task_dir> -- <command...>
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
import time
from typing import List, Optional, Sequence

LOCK_DIR_ENV = "KERNEL_EXTRACT_LOCK_DIR"
DEFAULT_LOCK_DIR = "/tmp/team_gpu_locks"


def parse_groups(spec) -> List[List[int]]:
    if spec is None or spec == "" or spec == []:
        return []
    if isinstance(spec, str):
        groups = [[int(x) for x in g.split("+") if x.strip()] for g in spec.split(",") if g.strip()]
    else:
        groups = [[int(x) for x in g] for g in spec]
    seen = set()
    for g in groups:
        if not g:
            raise ValueError("empty TP group")
        if len(set(g)) != len(g) or seen & set(g):
            raise ValueError(f"TP groups must be disjoint and duplicate-free: {groups}")
        seen |= set(g)
    return groups


def format_groups(groups: Sequence[Sequence[int]]) -> str:
    return ",".join("+".join(str(x) for x in g) for g in groups)


def leaders(groups: Sequence[Sequence[int]]) -> str:
    """The ``gpu_ids`` pool to hand to ``kernel_lane``: one leader per group."""
    return ",".join(str(g[0]) for g in groups)


def load_groups(task_dir: str = "") -> List[List[int]]:
    env = os.environ.get("MK_TP_GROUPS", "").strip()
    if env:
        return parse_groups(env)
    if task_dir:
        path = os.path.join(task_dir, "meta.json")
        if os.path.exists(path):
            with open(path) as fh:
                return parse_groups(json.load(fh).get("tp_groups"))
    return []


def visible_ids() -> List[int]:
    raw = os.environ.get("HIP_VISIBLE_DEVICES", "").strip()
    return [int(x) for x in raw.split(",") if x.strip()] if raw else []


def group_for(groups: Sequence[Sequence[int]], visible: Sequence[int], tp: int) -> Optional[List[int]]:
    """The group to run on, or None when the visible set already IS a full group."""
    if tp <= 1:
        return None
    if len(visible) == tp and any(sorted(visible) == sorted(g) for g in groups):
        return None
    if len(visible) == tp and not groups:
        return None
    if len(visible) != 1:
        raise RuntimeError(f"expected one leased leader GPU or a full TP{tp} group in "
                           f"HIP_VISIBLE_DEVICES, got {list(visible)}")
    for g in groups:
        if g[0] == visible[0]:
            if len(g) != tp:
                raise RuntimeError(f"TP group {g} has {len(g)} GPUs but the layer needs tp={tp}")
            return list(g)
    raise RuntimeError(f"GPU {visible[0]} is not the leader of any TP group in {format_groups(groups)}; "
                       "pass gpu_ids as the group leaders (tp_group_lock.leaders)")


def _is_idle(gpu: int) -> bool:
    dev = os.path.realpath(f"/sys/class/drm/renderD{128 + 8 * gpu}/device")
    try:
        busy = int(open(os.path.join(dev, "gpu_busy_percent")).read().strip() or 0)
        vram_mb = int(open(os.path.join(dev, "mem_info_vram_used")).read().strip() or 0) // 1048576
    except OSError:
        return True
    return (busy <= int(os.environ.get("GEAK_GPU_MAX_BUSY_PCT", "5"))
            and vram_mb <= int(os.environ.get("GEAK_GPU_MAX_VRAM_MB", "1024")))


class GroupLease:
    """Holds flocks on ``members`` (the leader is already held by gpu_lock.sh)."""

    def __init__(self, members: Sequence[int], *, wait_s: float = None, settle_s: float = None):
        self.members = list(members)
        self.wait_s = float(os.environ.get("GEAK_GPU_POOL_WAIT", "1200") if wait_s is None else wait_s)
        self.settle_s = float(os.environ.get("GEAK_GPU_SETTLE_S", "30") if settle_s is None else settle_s)
        self.lock_dir = os.environ.get(LOCK_DIR_ENV, DEFAULT_LOCK_DIR)
        self._fds: List[int] = []

    def acquire(self) -> "GroupLease":
        os.makedirs(self.lock_dir, exist_ok=True)
        deadline = time.monotonic() + self.wait_s
        for gpu in sorted(self.members):
            fd = os.open(os.path.join(self.lock_dir, f"gpu_{gpu}.lock"), os.O_WRONLY | os.O_CREAT, 0o666)
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        os.close(fd)
                        self.release()
                        raise TimeoutError(f"GPU {gpu} of TP group {self.members} still locked "
                                           f"after {self.wait_s:.0f}s")
                    time.sleep(0.2)
            self._fds.append(fd)
            if os.environ.get("GEAK_GPU_REQUIRE_IDLE", "1") == "1":
                t0 = time.monotonic()
                while not _is_idle(gpu):
                    if time.monotonic() - t0 >= self.settle_s:
                        self.release()
                        raise RuntimeError(f"GPU {gpu} of TP group {self.members} shows foreign work "
                                           f"after {self.settle_s:.0f}s; refusing to measure on it")
                    time.sleep(0.25)
        return self

    def release(self) -> None:
        for fd in self._fds:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)
            except OSError:
                pass
        self._fds = []

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *exc):
        self.release()


def widen(task_dir: str, tp: int):
    """Lease the rest of the TP group if needed. Returns ``(lease_or_None, visible_ids)``.

    The caller keeps the lease alive for as long as the rank processes run and passes
    ``HIP_VISIBLE_DEVICES=",".join(visible_ids)`` to them.
    """
    vis = visible_ids()
    group = group_for(load_groups(task_dir), vis, tp)
    if group is None:
        return None, vis
    others = [g for g in group if g != vis[0]]
    lease = GroupLease(others).acquire()
    return lease, group


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="", help="layer task dir (for meta.tp_groups / meta.tp)")
    ap.add_argument("--tp", type=int, default=0, help="defaults to meta.tp")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not cmd:
        ap.error("a command is required")
    tp = a.tp
    if not tp and a.task:
        with open(os.path.join(a.task, "meta.json")) as fh:
            tp = int(json.load(fh).get("tp", 1))
    lease, group = widen(a.task, tp or 1)
    env = dict(os.environ)
    if group:
        env["HIP_VISIBLE_DEVICES"] = ",".join(str(g) for g in group)
        env["GEAK_GPU_LOCKED_SET"] = env["HIP_VISIBLE_DEVICES"]
    import subprocess
    try:
        return subprocess.call(cmd, env=env)
    finally:
        if lease:
            lease.release()


if __name__ == "__main__":
    sys.exit(main())
