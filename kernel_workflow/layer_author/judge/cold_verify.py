#!/usr/bin/env python3
"""Cold verify of the layer author stages (contract | direct | optimize | final).  # new: cold_verify

Only this file writes ``<W>/verdict/``. ``lock`` records the stage inputs (sha list + read-only snapshot) and the
upstream verdict shas; ``verify`` re-hashes the snapshot, the frozen task (except ``kernel_src/``) and the upstream
chain, then runs the stage judge in a NEW interpreter with a clean environment on scratch copies; the agents' working
dirs, logs and returned JSON are never evidence. Exit codes (same as kernel-ut ``mkut.py``): 0 ok, 1 fail (judged),
2 usage, 3 no_verdict (rerun the same lock), 4 judge tampered, 5 inputs / upstream / env changed.
"""
from __future__ import annotations

import datetime
import fnmatch
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import traceback

sys.dont_write_bytecode = True
JUDGE = os.path.dirname(os.path.abspath(__file__))
LA = os.path.dirname(JUDGE)
GEAK = os.path.abspath(os.path.join(LA, "..", ".."))
KUT = os.path.join(GEAK, "e2e_workflow", "knowledge", "kernel_extraction_skills", "kernel-ut")
UT_MANIFEST = os.path.join(KUT, "layer", "judge", "manifest.json")
MKUT = os.path.join(KUT, "layer", "mkut.py")
GPU_LOCK = os.path.join(GEAK, "kernel_workflow", "scripts", "gpu_lock.sh")
MANIFEST = os.path.join(JUDGE, "manifest.json")
with open(os.path.join(JUDGE, "CONSTANTS.json")) as _fh:
    C = json.load(_fh)

# --- shared with kernel-ut cold_verify (tests/test_cold_verify.py::test_cold_schema_shared) ---------------------
SCHEMA_INPUTS, SCHEMA_VERDICT = "mk.cold_inputs/1", "mk.cold_verdict/1"
EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_NO_VERDICT, EXIT_TAMPERED, EXIT_CHANGED = 0, 1, 2, 3, 4, 5
GATE_LOCK_RETRIES = C["GATE_LOCK_RETRIES"]
UNSIGNED_DEV = "UNSIGNED_DEV"
ENV_PASS = ("PATH", "HOME", "LANG", "LC_ALL", "USER", "TMPDIR", "LD_LIBRARY_PATH")
LAUNCH_ENV_FILE = "/proc/1/environ"
KNOBS = ("MK_POOL_PARALLEL", "MK_KEEP_RANK_LOGS", "MK_KEEP_RANK_LOGS_MAX_MB", "MK_RANK_MAX_FILE_MB", "MK_PRUNE_CACHE",
         "MK_PORT_RANGE", "MK_VERIFY_SCRATCH",
         "KERNEL_EXTRACT_LOCK_DIR", "GEAK_GPU_RUN_TIMEOUT", "GEAK_GPU_POOL_WAIT", "GEAK_GPU_REQUIRE_IDLE",
         "GEAK_GPU_MAX_BUSY_PCT", "GEAK_GPU_MAX_VRAM_MB", "GEAK_GPU_REAP_ROOT")
RUN_TIMEOUT_DEFAULT = "21600"
LEASE_ENV = ("GEAK_GPU_LEASE_ACTIVE", "GEAK_GPU_LEASE_IDS", "GEAK_GPU_GROUP", "HIP_VISIBLE_DEVICES",
             "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
# --- the UT lock rules (kernel-ut judge/cold_verify.py LOCK_EXCLUDE / LOCK_DIRS; drift test) -------------------------
UT_LOCK_EXCLUDE = ("verdict", "verdict/*", "REPORT.md", "run/ut_result.json", "run/RETURN.json", "*.log",
                   "*/__pycache__", "*/__pycache__/*", "__pycache__", "__pycache__/*", ".git", ".git/*", "cache",
                   "cache/*", ".geak", ".geak/*", ".torch_ext", ".torch_ext/*", "_baseline_random*", "_cand_overlay",
                   "_cand_overlay/*", "_verify_controls", "_verify_controls/*", "_verify_overlay_*", "_rank_logs",
                   "_rank_logs/*")
UT_LOCK_DIRS = ("mk_ut", "hooks", "facts", "reference_io", "layer_weights", "controls", "kernel_src",
                "baseline_overlay", "baseline_ref")
CANDIDATE_AREA = "kernel_src"          # S-26 / OLD fuse_gate.oracle_problems:1873: the only part a copy may change

STAGES = ("contract", "direct", "optimize", "final")
UPSTREAM = {"contract": ("ut",), "direct": ("ut", "contract"), "optimize": ("ut", "contract", "direct"),
            "final": ("ut", "contract", "direct")}          # + optimize when verdict/optimize.json exists
SPEED_STAGES = ("direct", "optimize", "final")                # G-9: only on the task's frozen GPU group
STAGE_EXCLUDE = ("*.log", "__pycache__", "*/__pycache__", "*/__pycache__/*", "__pycache__/*", "*.pyc", ".git",
                 ".git/*", "scratch", "scratch/*", "dry_*.json", "gate_work", "gate_work/*", "_cand_overlay",
                 "_cand_overlay/*", "_baseline_random*", ".torch_ext", ".torch_ext/*", ".rocprofv3", ".rocprofv3/*",
                 "build", "build/*", "*.so", "*.o", "cache", "cache/*", "_verify_overlay_*", "_rank_logs",
                 "_rank_logs/*")
DIR_ENTRY = "dir:"                     # stage_files: an empty kept directory (MKE2E-2)
DIRECT_SIDE = ("prepare.json", "mk_kv_layout.json", "mk_guard.json", "mk_desc.json", "template_fills.json")


# new: cold_verify
class ColdError(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = code


# new: cold_verify
def _now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# new: cold_verify
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# new: cold_verify
def _json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


# new: cold_verify
def write_json_atomic(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, sort_keys=True, default=str)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


# new: cold_verify (kernel-ut tree_sha rule)
def tree_sha(root, exclude=()):
    lines = []
    for d, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(x for x in dirs if x != "__pycache__")
        for name in sorted(files) + [x for x in dirs if os.path.islink(os.path.join(d, x))]:
            p = os.path.join(d, name)
            rel = os.path.relpath(p, root)
            if exclude and any(fnmatch.fnmatch(rel, g) for g in exclude):
                continue
            if os.path.islink(p):
                lines.append(f"{rel}\0link\0{os.readlink(p)}\n")
            elif os.path.isfile(p):
                lines.append(f"{rel}\0{oct(os.stat(p).st_mode & 0o111)}\0{sha256_file(p)}\n")
    return hashlib.sha256("".join(sorted(lines)).encode()).hexdigest()


# new: cold_verify (kernel-ut locked_set rule, M2-2)
def ut_locked_set(task):
    files, dirs = {}, {}
    for d, subdirs, names in os.walk(task, followlinks=False):
        rel_d = os.path.relpath(d, task)
        keep = []
        for s in sorted(subdirs):
            rel = os.path.normpath(os.path.join(rel_d, s))
            if any(fnmatch.fnmatch(rel, g) for g in UT_LOCK_EXCLUDE):
                continue
            if rel in UT_LOCK_DIRS:
                dirs[rel] = tree_sha(os.path.join(task, rel))
                continue
            keep.append(s)
        subdirs[:] = keep
        for n in sorted(names):
            rel = os.path.normpath(os.path.join(rel_d, n))
            if not any(fnmatch.fnmatch(rel, g) for g in UT_LOCK_EXCLUDE):
                p = os.path.join(task, rel)
                files[rel] = f"link:{os.readlink(p)}" if os.path.islink(p) else sha256_file(p)
    return files, dirs


# new: cold_verify
def stage_files(root, exclude=STAGE_EXCLUDE):
    """{rel: sha | link:<target> | dir:} of every file under ``root`` minus ``exclude`` globs; a kept directory with
    nothing recorded below it is recorded as ``dir:`` (MKE2E-2: an empty pinned dir such as a UT-lite task's
    ``baseline_overlay/`` is part of the workspace -- synth_ref refuses a task without it -- and was lost by the
    file-only snapshot, so the cold run judged a different workspace than the dry run)."""
    out, kept = {}, []
    if not os.path.isdir(root):
        return out
    for d, subdirs, names in os.walk(root, followlinks=False):
        rel_d = os.path.relpath(d, root)
        keep = []
        for s in sorted(subdirs):
            rel = os.path.normpath(os.path.join(rel_d, s))
            if any(fnmatch.fnmatch(rel, g) for g in exclude):
                continue
            if os.path.islink(os.path.join(d, s)):
                out[rel] = f"link:{os.readlink(os.path.join(d, s))}"
                continue
            keep.append(s)
            kept.append(rel)
        subdirs[:] = keep
        for n in sorted(names):
            rel = os.path.normpath(os.path.join(rel_d, n))
            if any(fnmatch.fnmatch(rel, g) for g in exclude):
                continue
            p = os.path.join(root, rel)
            out[rel] = f"link:{os.readlink(p)}" if os.path.islink(p) else sha256_file(p)
    covered = {os.path.dirname(rel) for rel in out}
    for rel in list(covered):
        while rel:
            rel = os.path.dirname(rel)
            covered.add(rel)
    for rel in kept:
        if rel not in covered:
            out[rel] = DIR_ENTRY
    return out


# new: cold_verify
def farm(src_root, files, dest, *, readonly=True):
    """Byte copies of ``files`` (symlinks as symlinks), read-only mode bits. Copies, not hard links: the agent keeps
    editing its live dir after a lock (a hard link would make its file read-only, or let an edit reach the snapshot)."""
    for rel in files:
        src, dst = os.path.join(src_root, rel), os.path.join(dest, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.islink(src):
            os.symlink(os.readlink(src), dst)
            continue
        if os.path.isdir(src):          # an empty dir recorded by stage_files (DIR_ENTRY)
            os.makedirs(dst, exist_ok=True)
            continue
        shutil.copy2(src, dst)
        if readonly and not os.path.islink(dst):
            os.chmod(dst, os.stat(dst).st_mode & ~0o222 | 0o444)


# new: cold_verify
def copy_tree(src, dst):
    """Writable copy (fresh files; symlinks kept) for the judge's scratch."""
    shutil.copytree(src, dst, symlinks=True)
    for d, dirs, names in os.walk(dst):
        for n in dirs + names:
            p = os.path.join(d, n)
            if not os.path.islink(p):
                os.chmod(p, os.stat(p).st_mode | 0o200)


# new: cold_verify
BIG_DIRS = ("layer_weights", "reference_io", "baseline_ref")   # read-only data: hard links (never written by a leg)


# new: cold_verify
def link_tree(src, dst):
    """The judge's scratch copy of a read-only snapshot: writable byte copies of every file, except the big data dirs
    (``BIG_DIRS``), which are hard-linked (never chmod-ed, so the snapshot stays read-only); symlinks stay symlinks."""
    for d, dirs, names in os.walk(src, followlinks=False):
        rel = os.path.relpath(d, src)
        os.makedirs(os.path.join(dst, rel), exist_ok=True)
        big = rel.split(os.sep)[0] in BIG_DIRS
        for n in names + [x for x in dirs if os.path.islink(os.path.join(d, x))]:
            s, t = os.path.join(d, n), os.path.join(dst, rel, n)
            if os.path.islink(s):
                os.symlink(os.readlink(s), t)
                continue
            if big:
                try:
                    os.link(s, t)
                    continue
                except OSError:
                    pass
            shutil.copy2(s, t)
            if not big:
                os.chmod(t, os.stat(t).st_mode | 0o200)
        dirs[:] = [x for x in dirs if not os.path.islink(os.path.join(d, x))]
    for d, dirs, _ in os.walk(dst):
        for x in dirs:
            p = os.path.join(d, x)
            if not os.path.islink(p):
                os.chmod(p, os.stat(p).st_mode | 0o700)


# --------------------------------------------------------------------------------------------------------------
# selfcheck / manifests
# --------------------------------------------------------------------------------------------------------------

# new: cold_verify
def selfcheck(manifest_path=None, judge_dir=None):
    """(code, problems, manifest): every pinned file matches, no unlisted judge .py, a signed block, and a non-empty
    ``accepts_ut_manifest``; else 4."""
    manifest_path, judge_dir = manifest_path or MANIFEST, judge_dir or JUDGE
    man = _json(manifest_path)
    if not isinstance(man, dict) or man.get("schema") != "mk.judge_manifest/1":
        return EXIT_TAMPERED, [f"JUDGE_TAMPERED: {manifest_path} missing or not mk.judge_manifest/1"], None
    probs = []
    root = os.path.dirname(judge_dir)
    for rel, want in sorted((man.get("files") or {}).items()):
        p = os.path.join(root, rel)
        got = sha256_file(p) if os.path.isfile(p) else "missing"
        if got != want:
            probs.append(f"JUDGE_TAMPERED: {rel} {want[:12]} != {got[:12]}")
    for name in sorted(os.listdir(judge_dir)):
        if name.endswith(".py") and f"judge/{name}" not in (man.get("files") or {}):
            probs.append(f"JUDGE_TAMPERED: judge/{name} is not in the manifest")
    if not man.get("accepts_ut_manifest"):
        probs.append("JUDGE_TAMPERED: accepts_ut_manifest is empty")
    signed = man.get("signed")
    if not isinstance(signed, dict) or not (signed.get("by") or signed.get("status") == UNSIGNED_DEV):
        probs.append("JUDGE_TAMPERED: manifest has no signed block")
    return (EXIT_TAMPERED if probs else EXIT_OK), probs, man


# new: cold_verify
def judge_signed(man):
    s = (man or {}).get("signed") or {}
    return bool(s.get("by")) and s.get("status") != UNSIGNED_DEV


# --------------------------------------------------------------------------------------------------------------
# the frozen task (upstream "ut")
# --------------------------------------------------------------------------------------------------------------

# new: MKMTP M1-4 (INCIDENT-2): the exact re-judge of a UT verdict made under another UT manifest
def ut_rejudge_hint(task, accepted):
    """The commands that re-judge the UT of ``task`` under this branch's UT judge (mkrejudge's sequence: move the old
    verdict aside on purpose, re-vendor, re-run from generate, lock, verify); '' when this LA judge would not accept
    the branch's UT manifest either (then the LA manifest is the problem, no task command fixes it)."""
    if not accepted:
        return ""
    t, layer = os.path.abspath(task), os.path.join(KUT, "layer")
    g = "<its TP group>"
    return (f" [run (a UT re-judge; layer-ut.md section 11, never for an unchanged FAILED task): mv {t}/verdict "
            f"{t}/verdict.pre_<date> (+ chmod -R u+w {t} inside the container), python3 -B "
            f"{os.path.join(layer, 'tools', 'revendor.py')} --task {t} --apply, python3 -B {MKUT} run --task {t} "
            f"--gpu-ids {g} --from generate, python3 -B {MKUT} lock ut --task {t} --gpu-ids {g}, python3 -B {MKUT} "
            f"verify ut --task {t} --gpu-ids {g}]")


# new: cold_verify (00_OVERVIEW §3.3; S-26)
def ut_upstream_problems(task, man=None):
    """Problems (exit 5) that keep Module B from accepting the frozen task."""
    task = os.path.abspath(task)
    vdir = os.path.join(task, "verdict")
    v, inputs = _json(os.path.join(vdir, "ut.json")), _json(os.path.join(vdir, "ut.inputs.json"))
    if not isinstance(v, dict) or not isinstance(inputs, dict):
        return [f"UPSTREAM: {task}/verdict/ut.json or ut.inputs.json missing (freeze and `mkut.py verify ut` first)"]
    probs = []
    if v.get("ok") is not True:
        probs.append("UPSTREAM: verdict/ut.json is not ok")
    if v.get("judge_signed") is not True:
        probs.append("UPSTREAM: verdict/ut.json comes from an unsigned UT judge (judge_signed false): re-verify the "
                     "task under the pinned UT judge")
    if v.get("inputs_sha") != sha256_file(os.path.join(vdir, "ut.inputs.json")):
        probs.append("UPSTREAM: verdict/ut.json does not belong to verdict/ut.inputs.json")
    man = man if man is not None else (_json(MANIFEST) or {})
    ut_sha = v.get("judge_manifest_sha")
    if ut_sha not in (man.get("accepts_ut_manifest") or []):
        probs.append(f"UPSTREAM: UT judge manifest {str(ut_sha)[:12]} is not in accepts_ut_manifest")
    cur = sha256_file(UT_MANIFEST) if os.path.isfile(UT_MANIFEST) else None
    if ut_sha != cur:
        probs.append(f"UPSTREAM: the task was verified under UT manifest {str(ut_sha)[:12]}, the branch's is "
                     f"{str(cur)[:12]} (re-verify the task: the margin rerun uses the branch's UT judge)"
                     + ut_rejudge_hint(task, cur in (man.get("accepts_ut_manifest") or [])))
    files, dirs = ut_locked_set(task)
    for kind, want, got in (("file", inputs.get("files") or {}, files), ("dir", inputs.get("dirs") or {}, dirs)):
        for rel in sorted(set(want) | set(got)):
            if rel == CANDIDATE_AREA or rel.startswith(CANDIDATE_AREA + "/"):
                continue
            if want.get(rel) != got.get(rel):
                probs.append(f"UT_CHANGED: {kind} {rel} {str(want.get(rel))[:12]} != {str(got.get(rel))[:12]}")
    snap = os.path.join(vdir, "ut.snapshot")
    sfiles, sdirs = ut_locked_set(snap) if os.path.isdir(snap) else ({}, {})
    if (sfiles, sdirs) != (inputs.get("files") or {}, inputs.get("dirs") or {}):
        probs.append("UT_CHANGED: verdict/ut.snapshot differs from verdict/ut.inputs.json")
    utm = _json(UT_MANIFEST) or {}
    for f in utm.get("runtime") or []:
        p = os.path.join(snap, "mk_ut", os.path.basename(f))
        if os.path.isfile(p) and sha256_file(p) != (utm.get("files") or {}).get(f):
            probs.append(f"UT_CHANGED: snapshot mk_ut/{os.path.basename(f)} != UT manifest {f}")
    return probs[:40]


# new: cold_verify
def ut_sha(task):
    return sha256_file(os.path.join(task, "verdict", "ut.json"))


# new: cold_verify (G-9)
def frozen_group(task):
    env = (_json(os.path.join(task, "verdict", "ut.inputs.json"), {}) or {}).get("env") or {}
    return env.get("gpu_ids")


# new: cold_verify
def _ids(raw):
    return sorted(x.strip() for x in str(raw or "").replace("+", ",").split(",") if x.strip())


# --------------------------------------------------------------------------------------------------------------
# environment (kernel-ut rules)
# --------------------------------------------------------------------------------------------------------------

# new: cold_verify (kernel-ut UT8 B-1)
def launch_env(path=None):
    paths = [path] if path else [LAUNCH_ENV_FILE] + ([os.environ["MK_LAUNCH_ENV_FILE"]]
                                                     if os.environ.get("MK_LAUNCH_ENV_FILE") else [])
    raw = None
    for p in paths:
        try:
            with open(p, "rb") as fh:
                raw = fh.read()
            break
        except OSError:
            continue
    if raw is None:
        return None
    env = {}
    for item in raw.split(b"\0"):
        k, sep, v = item.decode("utf-8", "replace").partition("=")
        if sep and k:
            env[k] = v
    return env


# new: cold_verify
def launch_env_sha(env):
    if env is None:
        return None
    return hashlib.sha256(json.dumps(env, sort_keys=True).encode()).hexdigest()


# new: cold_verify
def environment(task, gpu_ids):
    ut_env = (_json(os.path.join(task, "verdict", "ut.inputs.json"), {}) or {}).get("env") or {}
    return {"gpu_ids": ",".join(_ids(gpu_ids)), "pythonpath": os.environ.get("PYTHONPATH", ""),
            "image_digest": os.environ.get("IMAGE_DIGEST") or ut_env.get("image_digest"),
            "regime_env": ut_env.get("regime_env") or {}, "ut_pythonpath": ut_env.get("pythonpath", ""),
            "launch_env_sha": launch_env_sha(launch_env())}


# new: cold_verify
def check_env(inputs, gpu_ids):
    env = inputs.get("env") or {}
    probs = []
    dig = os.environ.get("IMAGE_DIGEST")
    if env.get("image_digest") and dig and dig != env["image_digest"]:
        probs.append(f"ENV_CHANGED: IMAGE_DIGEST {dig[:19]} != locked {env['image_digest'][:19]}")
    if _ids(gpu_ids) != _ids(env.get("gpu_ids")):
        probs.append(f"ENV_CHANGED: gpu ids {gpu_ids} != locked {env.get('gpu_ids')} (re-lock on the new group)")
    if os.environ.get("PYTHONPATH", "") != env.get("pythonpath", ""):
        probs.append("ENV_CHANGED: PYTHONPATH differs from the lock")
    if env.get("launch_env_sha") and launch_env_sha(launch_env()) != env["launch_env_sha"]:
        probs.append("ENV_CHANGED: the container launch env (/proc/1/environ) differs from the lock")
    return probs


# new: cold_verify
def child_env(inputs, gpu_ids):
    ienv = inputs.get("env") or {}
    env = dict(launch_env() or {}) if ienv.get("launch_env_sha") else {}
    env.update({k: os.environ[k] for k in ENV_PASS + KNOBS if k in os.environ})
    env.update(ienv.get("regime_env") or {})
    for k in LEASE_ENV:
        if k in os.environ:
            env[k] = os.environ[k]
    env["HIP_VISIBLE_DEVICES"] = ",".join(_ids(gpu_ids))
    pp = ienv.get("ut_pythonpath") or ienv.get("pythonpath")
    if pp:
        env["PYTHONPATH"] = pp
    else:
        env.pop("PYTHONPATH", None)
    if os.environ.get("IMAGE_DIGEST"):
        env["IMAGE_DIGEST"] = os.environ["IMAGE_DIGEST"]
    env.setdefault("GEAK_GPU_RUN_TIMEOUT", RUN_TIMEOUT_DEFAULT)
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONSAFEPATH="1", MK_COLD_VERIFY="1")
    return env


# --------------------------------------------------------------------------------------------------------------
# work dir records
# --------------------------------------------------------------------------------------------------------------

# new: cold_verify
def vpath(work, stage, tag=None, kind="json"):
    name = stage + (f".{tag}" if tag else "")
    return os.path.join(work, "verdict", f"{name}.{kind}" if kind != "snapshot" else f"{name}.snapshot")


# new: cold_verify (R10: never delete a verdict)
def supersede(work, names):
    """Move ``verdict/<name>.*`` (inputs, verdict, snapshot, no_verdict records) to ``verdict/superseded/<iso>/``."""
    vdir = os.path.join(work, "verdict")
    if not os.path.isdir(vdir):
        return []
    dest = os.path.join(vdir, "superseded", _now().replace(":", "") + f"-{os.getpid()}")
    moved = []
    for n in sorted(os.listdir(vdir)):
        if any(n == f"{x}.json" or n.startswith(f"{x}.") for x in names):
            os.makedirs(dest, exist_ok=True)
            os.replace(os.path.join(vdir, n), os.path.join(dest, n))
            moved.append(n)
    return moved


# new: cold_verify
def verdict_sha(work, stage):
    p = vpath(work, stage)
    return sha256_file(p) if os.path.isfile(p) else None


# new: cold_verify
def task_of(work):
    rec = _json(os.path.join(work, "verdict", "task.json"), {}) or {}
    return rec.get("task")


# new: cold_verify
def upstream_names(work, stage):
    names = list(UPSTREAM[stage])
    if stage == "final" and os.path.isfile(vpath(work, "optimize")):
        names.append("optimize")
    return names


# new: cold_verify
def upstream_problems(work, task, stage, recorded=None):
    """Upstream verdicts ok (+ their sha == the lock's record when ``recorded``); the frozen task accepted."""
    probs = ut_upstream_problems(task)
    for n in upstream_names(work, stage):
        if n == "ut":
            if recorded is not None and recorded.get("ut") != ut_sha(task):
                probs.append("UPSTREAM_CHANGED: verdict/ut.json changed since the lock")
            continue
        v = _json(vpath(work, n))
        if not isinstance(v, dict):
            probs.append(f"UPSTREAM: verdict/{n}.json missing")
            continue
        ok = v.get("ok") is True or (n == "optimize" and v.get("status") in ("accepted", "unchanged", "rejected",
                                                                             "no_verdict"))
        if not ok:
            probs.append(f"UPSTREAM: verdict/{n}.json is not ok")
        if recorded is not None and recorded.get(n) != verdict_sha(work, n):
            probs.append(f"UPSTREAM_CHANGED: verdict/{n}.json changed since the lock")
        inp = vpath(work, n, kind="inputs.json") if n != "direct" else _accepted_inputs(work)
        if inp and os.path.isfile(inp) and v.get("inputs_sha") != sha256_file(inp):
            probs.append(f"UPSTREAM_CHANGED: verdict/{n}.json does not belong to its inputs record")
        probs += stale_chain_problems(work, task, n, v)
    return probs


# new: MKREV-1 (transitive chain): an upstream verdict counts only while ITS upstream is still the current chain
def stale_chain_problems(work, task, name, v):
    """``verdict/<name>.json`` was judged on the upstream verdicts it recorded at its lock; each must still be the
    current one (e.g. an optimize verdict of an earlier direct / contract must never feed ``final``)."""
    out = []
    for k, want in sorted(((v or {}).get("upstream") or {}).items()):
        if k == "direct_accepted":
            got = (_json(os.path.join(work, "verdict", "direct.accepted.json"), {}) or {}).get("tag")
        elif k == "ut":
            got = ut_sha(task)
        else:
            got = verdict_sha(work, k)
        if want != got:
            out.append(f"UPSTREAM_STALE: verdict/{name}.json was judged on another {k} ({str(want)[:12]} != current "
                       f"{str(got)[:12]}): re-run {name}")
    return out


# new: cold_verify (B-3)
def _accepted_inputs(work):
    acc = _json(os.path.join(work, "verdict", "direct.accepted.json"), {}) or {}
    return vpath(work, "direct", acc.get("tag"), kind="inputs.json") if acc.get("tag") else None


# --------------------------------------------------------------------------------------------------------------
# lock
# --------------------------------------------------------------------------------------------------------------

# new: MKREV-3 (the record = the bytes judged: hash the snapshot copy, not the live dir a writer may still change)
def _farm_hashed(src_root, files, dest):
    farm(src_root, files, dest)
    want = set(files)
    return {rel: v for rel, v in stage_files(dest, exclude=()).items() if rel in want}


# new: cold_verify
def lock(stage, work, task, gpu_ids, *, workspace=None, lane_ws=None, max_n=None, tag=None):
    work, task = os.path.abspath(work), os.path.abspath(task)
    code, probs, man = selfcheck()
    if code:
        raise ColdError(code, "; ".join(probs))
    rec = _json(os.path.join(work, "verdict", "task.json"))
    if rec and rec.get("task") != task:
        raise ColdError(EXIT_CHANGED, f"UPSTREAM: {work} belongs to task {rec.get('task')}, not {task}")
    probs = upstream_problems(work, task, stage)
    if stage in SPEED_STAGES and frozen_group(task) and _ids(gpu_ids) != _ids(frozen_group(task)):
        probs.append(f"G-9: {stage} speed verdicts only on the task's frozen GPU group {frozen_group(task)} "
                     f"(asked {gpu_ids})")
    if probs:
        raise ColdError(EXIT_CHANGED, "; ".join(probs[:12]))
    if not rec:
        write_json_atomic(os.path.join(work, "verdict", "task.json"), {"task": task, "ut_sha": ut_sha(task)})
    supersede(work, [stage + (f".{tag}" if tag else "")] if stage != "direct" or tag else [stage])
    snap = vpath(work, stage, tag, kind="snapshot")
    params = {}
    if stage == "contract":
        src = os.path.join(work, "contract")
        if not os.path.isdir(src):
            raise ColdError(EXIT_FAIL, f"lock contract: {src} missing")
        files = _farm_hashed(src, stage_files(src), os.path.join(snap, "contract"))
        files = {f"contract/{k}": v for k, v in files.items()}
    elif stage == "direct":
        ws = os.path.abspath(workspace or os.path.join(work, "direct", "workspace"))
        if not os.path.isdir(os.path.join(ws, "kernel_src")):
            raise ColdError(EXIT_FAIL, f"lock direct: {ws}/kernel_src missing")
        wfiles = _farm_hashed(ws, stage_files(ws), os.path.join(snap, "workspace"))
        files = {f"workspace/{k}": v for k, v in wfiles.items()}
        side = {n: os.path.join(work, "direct", n) for n in DIRECT_SIDE}
        side = {n: p for n, p in side.items() if os.path.isfile(p)}
        sfiles = _farm_hashed(os.path.join(work, "direct"), list(side), os.path.join(snap, "side"))
        files.update({f"side/{n}": v for n, v in sfiles.items()})
        params["workspace"] = ws
    elif stage == "optimize":
        sys.path.insert(0, JUDGE)
        import walkback
        max_n = min(int(max_n or C["OPTIMIZE_WALKBACK_MAX"]), int(C["OPTIMIZE_WALKBACK_MAX"]))   # MKREV-4: a cap
        os.makedirs(snap, exist_ok=True)
        cands = walkback.export_candidates(os.path.abspath(lane_ws), os.path.join(snap, "candidates"), max_n)
        rel = [dict(c, kernel_src=os.path.relpath(c["kernel_src"], snap)) for c in cands]
        write_json_atomic(os.path.join(snap, "candidates.json"), rel)
        files = stage_files(snap)
        for d, _, names in os.walk(snap):
            for n in names:
                p = os.path.join(d, n)
                if not os.path.islink(p):
                    os.chmod(p, os.stat(p).st_mode & ~0o222 | 0o444)
        params.update(lane_ws=os.path.abspath(lane_ws), max_n=max_n)
    elif stage == "final":
        src = os.path.join(work, "handback")
        if not os.path.isdir(src):
            raise ColdError(EXIT_FAIL, f"lock final: {src} missing")
        files = _farm_hashed(src, stage_files(src), os.path.join(snap, "handback"))
        files = {f"handback/{k}": v for k, v in files.items()}
    else:
        raise ColdError(EXIT_USAGE, f"unknown stage {stage}")
    upstream = {n: (ut_sha(task) if n == "ut" else verdict_sha(work, n)) for n in upstream_names(work, stage)}
    if stage in ("optimize", "final"):
        upstream["direct_accepted"] = _json(os.path.join(work, "verdict", "direct.accepted.json"), {}).get("tag")
    inputs = {"schema": SCHEMA_INPUTS, "stage": stage, "tag": tag, "judge_manifest_sha": sha256_file(MANIFEST),
              "task": task, "work": work, "files": files, "upstream": upstream, "params": params,
              "env": environment(task, gpu_ids), "locked_at": _now(), "host": socket.gethostname(),
              "judge_signed": judge_signed(man)}
    write_json_atomic(vpath(work, stage, tag, kind="inputs.json"), inputs)
    return inputs


# --------------------------------------------------------------------------------------------------------------
# verify
# --------------------------------------------------------------------------------------------------------------

# new: cold_verify
def check_inputs(work, stage, tag, inputs):
    snap = vpath(work, stage, tag, kind="snapshot")
    if not os.path.isdir(snap):
        return [f"INPUTS_CHANGED: {os.path.basename(snap)} missing"]
    if stage == "optimize":
        got = stage_files(snap)
    else:
        got = {}
        for sub in ("contract", "workspace", "side", "handback"):
            if os.path.isdir(os.path.join(snap, sub)):
                got.update({f"{sub}/{k}": v for k, v in stage_files(os.path.join(snap, sub), exclude=()).items()})
    want = inputs.get("files") or {}
    return [f"INPUTS_CHANGED: {rel} {str(want.get(rel))[:12]} != {str(got.get(rel))[:12]}"
            for rel in sorted(set(want) | set(got)) if want.get(rel) != got.get(rel)][:20]


# new: cold_verify
def _no_verdict_count(work, stage, tag):
    vdir, name = os.path.join(work, "verdict"), stage + (f".{tag}" if tag else "")
    return len([n for n in os.listdir(vdir) if n.startswith(f"{name}.no_verdict.")]) if os.path.isdir(vdir) else 0


# new: cold_verify
def preflight(stage, work, tag=None, gpu_ids=None):
    """Shared by verify and check-only: (inputs, inputs_sha, task, man); raises ColdError on 1 / 4 / 5."""
    work = os.path.abspath(work)
    code, probs, man = selfcheck()
    if code:
        raise ColdError(code, "; ".join(probs))
    ip = vpath(work, stage, tag, kind="inputs.json")
    inputs = _json(ip)
    if not isinstance(inputs, dict) or inputs.get("schema") != SCHEMA_INPUTS:
        raise ColdError(EXIT_FAIL, f"verify {stage}: not locked (run `cold_verify.py lock {stage}` first)")
    if inputs.get("judge_manifest_sha") != sha256_file(MANIFEST):
        raise ColdError(EXIT_CHANGED, "INPUTS_CHANGED: the judge manifest changed since the lock (re-lock)")
    task = inputs.get("task")
    probs = check_inputs(work, stage, tag, inputs) + upstream_problems(work, task, stage, inputs.get("upstream"))
    if gpu_ids is not None:
        probs += check_env(inputs, gpu_ids)
    if probs:
        raise ColdError(EXIT_CHANGED, "; ".join(probs[:12]))
    return inputs, sha256_file(ip), task, man


# new: cold_verify
def verify(stage, work, *, tag=None, gpu_ids=None, runner=None, lease=True):
    work = os.path.abspath(work)
    started, t0 = _now(), time.time()
    locked = (_json(vpath(work, stage, tag, kind="inputs.json"), {}) or {}).get("env", {}).get("gpu_ids")
    gpu_ids = ",".join(_ids(gpu_ids)) if gpu_ids else locked
    inputs, inputs_sha, task, man = preflight(stage, work, tag, gpu_ids)
    last = _json(vpath(work, stage, tag))
    if last and last.get("inputs_sha") == inputs_sha and not last.get("no_verdict"):
        if last.get("ok"):
            raise ColdError(EXIT_OK, f"ALREADY_PASSED: verdict/{os.path.basename(vpath(work, stage, tag))} is ok")
        raise ColdError(EXIT_FAIL, "ALREADY_JUDGED: this lock was judged FAIL; fix the method and re-lock (a judged "
                                   "FAIL is never re-verified)")
    if _no_verdict_count(work, stage, tag) > GATE_LOCK_RETRIES:
        raise ColdError(EXIT_NO_VERDICT, f"no_verdict limit: {_no_verdict_count(work, stage, tag)} no_verdict runs "
                                         f"on this lock (> {GATE_LOCK_RETRIES} reruns): stop and report")
    base = os.environ.get("MK_VERIFY_SCRATCH") or os.path.join(work, ".cold_scratch")
    os.makedirs(base, exist_ok=True)
    scratch = tempfile.mkdtemp(prefix=f"la_{stage}_", dir=base)
    try:
        link_tree(os.path.join(task, "verdict", "ut.snapshot"), os.path.join(scratch, "task"))
        copy_tree(vpath(work, stage, tag, kind="snapshot"), os.path.join(scratch, "in"))
        for up in ("contract",) if stage != "contract" else ():
            copy_tree(vpath(work, "contract", kind="snapshot"), os.path.join(scratch, "up_contract"))
        out = os.path.join(scratch, "body.json")
        cmd = [sys.executable, "-B", os.path.join(JUDGE, "cold_verify.py"), "_run", stage, "--work", work,
               "--scratch", scratch, "--gpu-ids", gpu_ids, "--out", out] + (["--tag", tag] if tag else [])
        if lease and os.environ.get("GEAK_GPU_LEASE_ACTIVE") != "1":
            cmd = ["bash", GPU_LOCK, f"group:{gpu_ids}", "--"] + cmd
        rc, text = (runner or _run_cmd)(cmd, child_env(inputs, gpu_ids), scratch)
        body = _json(out)
        if not isinstance(body, dict):
            body = {"ok": False, "problems": [], "warnings": [], "no_verdict": False, "judge_error": True,
                    "traceback": f"judge child exit {rc}, no body; output tail:\n{(text or '')[-4000:]}"}
            nv = _lock_no_verdict(rc, text)
            if nv:
                body.update(no_verdict=True, no_verdict_reason=nv, judge_error=False, traceback=None)
        ip = vpath(work, stage, tag, kind="inputs.json")
        if not os.path.isfile(ip) or sha256_file(ip) != inputs_sha:     # MKREV-2: re-locked / superseded meanwhile
            raise ColdError(EXIT_CHANGED, f"INPUTS_CHANGED: {os.path.basename(ip)} was re-locked or superseded while "
                                          "this verify ran; no verdict written, nothing installed (verify the new lock)")
        if stage == "optimize" and isinstance(body.get("winner"), dict) and body.get("status") == "accepted":
            _install(os.path.join(scratch, "in", body["winner"].get("kernel_src_rel") or ""),
                     os.path.join(work, "optimize", "installed", "kernel_src"), body)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    verdict = dict(body, schema=SCHEMA_VERDICT, stage=stage, tag=tag, inputs_sha=inputs_sha,
                   judge_manifest_sha=sha256_file(MANIFEST), judge_signed=judge_signed(man),
                   upstream=inputs.get("upstream"), started=started, seconds=round(time.time() - t0, 1),
                   host=socket.gethostname(), gpu_ids=gpu_ids)
    if body.get("judge_error") and not any(str(p).startswith("JUDGE_BUG") for p in verdict.get("problems") or []):
        tb = str(body.get("traceback") or "")
        verdict["problems"] = list(verdict.get("problems") or []) + [f"JUDGE_BUG: {tb.strip().splitlines()[-1:]}"]
    verdict["ok"] = bool(not verdict.get("problems") and not verdict.get("no_verdict")
                         and not verdict.get("judge_error") and not verdict.get("blocked"))
    if stage == "optimize":   # judge_specs §8: ok for accepted / unchanged; the direct seed stays otherwise
        verdict["ok"] = verdict["ok"] and verdict.get("status") in ("accepted", "unchanged")
    if verdict.get("no_verdict"):
        write_json_atomic(os.path.join(work, "verdict", f"{stage}{'.' + tag if tag else ''}.no_verdict."
                                       f"{_no_verdict_count(work, stage, tag) + 1}.json"), verdict)
        return EXIT_NO_VERDICT, verdict
    write_json_atomic(vpath(work, stage, tag), verdict)
    return (EXIT_OK if verdict["ok"] else EXIT_FAIL), verdict


# new: cold_verify (optimize winner: the judged bytes)
def _install(src, dst, body):
    if not os.path.isdir(src):
        body.setdefault("warnings", []).append(f"install: winner kernel_src {src} missing")
        return
    if os.path.isdir(dst):
        old = dst + ".superseded." + _now().replace(":", "")
        os.replace(dst, old)
    copy_tree(src, dst)
    body["installed"] = dst


# new: cold_verify
def check_only(stage, work, tag=None):
    """Resume: an existing ok verdict whose inputs and upstream chain are unchanged (no recompute)."""
    if stage == "direct" and tag is None:
        acc = _json(os.path.join(work, "verdict", "direct.accepted.json"))
        if not acc:
            raise ColdError(EXIT_FAIL, "check-only direct: no accepted direct verdict")
        tag = acc.get("tag")
        if verdict_sha(work, "direct") != acc.get("verdict_sha"):
            raise ColdError(EXIT_CHANGED, "INPUTS_CHANGED: verdict/direct.json != the accepted tagged verdict")
    inputs, inputs_sha, _, _ = preflight(stage, work, tag)
    v = _json(vpath(work, stage, tag))
    if not isinstance(v, dict):
        raise ColdError(EXIT_FAIL, f"check-only {stage}: no verdict")
    if v.get("inputs_sha") != inputs_sha:
        raise ColdError(EXIT_CHANGED, f"INPUTS_CHANGED: verdict/{stage} does not belong to its lock")
    if not v.get("ok"):
        raise ColdError(EXIT_FAIL, f"check-only {stage}: verdict not ok")
    return v


# new: cold_verify (B-3; replaces OLD fuse_gate.install:3735)
def accept_direct(work, tag):
    work = os.path.abspath(work)
    v = check_only("direct", work, tag)
    snap = os.path.join(vpath(work, "direct", tag, kind="snapshot"), "workspace", "kernel_src")
    dst = os.path.join(work, "direct", "installed", "kernel_src")
    if os.path.isdir(dst):
        os.replace(dst, dst + ".superseded." + _now().replace(":", ""))
    copy_tree(snap, dst)
    for n in ("direct.json", "direct.accepted.json"):
        p = os.path.join(work, "verdict", n)
        if os.path.exists(p):
            os.makedirs(os.path.join(work, "verdict", "superseded"), exist_ok=True)
            os.replace(p, os.path.join(work, "verdict", "superseded", f"{_now().replace(':', '')}-{n}"))
    shutil.copyfile(vpath(work, "direct", tag), vpath(work, "direct"))
    write_json_atomic(os.path.join(work, "verdict", "direct.accepted.json"),
                      {"tag": tag, "verdict_sha": verdict_sha(work, "direct"), "installed": dst,
                       "kernel_src_sha": v.get("kernel_src_sha"), "at": _now()})
    return v, dst


# new: cold_verify
def _lock_no_verdict(rc, text):
    lock_re = re.compile(r"ERROR: (Failed to acquire GPU \S+ lock after|no free\+idle GPU in pool|GPU \S+ still shows "
                         r"foreign work after)|GPU_GROUP: FAIL|gpu_lease.*(timeout|timed out)", re.I)
    if rc != 0 and lock_re.search(text or "") and "LA_JUDGE:" not in (text or ""):
        return "GPU lock timeout without a verdict line"
    return None


# new: cold_verify
def _run_cmd(cmd, env, cwd):
    p = subprocess.run(cmd, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    sys.stdout.write(p.stdout[-20000:])
    return p.returncode, p.stdout


# --------------------------------------------------------------------------------------------------------------
# the fresh-interpreter child: the stage judges
# --------------------------------------------------------------------------------------------------------------

# new: cold_verify
def judge_stage(stage, work, task, inp, up_contract, gpu_ids, jwork, *, tag=None, only=None):
    """The stage computation (same for verify and dry): returns the body dict."""
    sys.path.insert(0, JUDGE)
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    if stage == "contract":
        import contract_finish
        import ref_lib
        import tol_rule
        cdir = os.path.join(inp, "contract") if os.path.isdir(os.path.join(inp, "contract")) else inp
        check = ref_lib.check_refs(task, cdir)
        cal = tol_rule.calibrate(task, cdir, check, gpu_ids=gpu_ids, work=jwork, kut=KUT)
        return contract_finish.finish(task, cdir, check, cal, options=meta.get("judge_options") or {})
    cv = _json(vpath(work, "contract"), {}) or {}
    patch = cv.get("meta_patch") or {}
    if stage == "direct":
        import direct_gate
        ws = os.path.join(inp, "workspace") if os.path.isdir(os.path.join(inp, "workspace")) else inp
        # MKE2E-2: ``ws`` is always the judge's scratch copy; the lock never snapshots cache/ (STAGE_EXCLUDE), so the
        # UT-lite live reference is regenerated by the judge. Give the copy one real, empty cache/ that every GPU leg
        # links (copy_ws): the L1 leg builds the reference into it and the hollow / census / probe legs read it
        # (without it the L1 build died with its leg copy and the probe found no reference)
        direct_gate.scratch_ws_cache(task, ws)
        return direct_gate.check(task, ws, phase="direct", contract=up_contract, meta_patch=patch, work=jwork,
                                 gpu_ids=gpu_ids, only=only)
    if stage == "optimize":
        import walkback
        cands = _json(os.path.join(inp, "candidates.json"), []) or []
        for c in cands:
            c["kernel_src_rel"] = c["kernel_src"]
            c["kernel_src"] = os.path.join(inp, c["kernel_src"])
        dv = _json(vpath(work, "direct"), {}) or {}
        body = walkback.walkback(task, cands, jwork, seed_sha=dv.get("kernel_src_sha"), meta_patch=patch,
                                 contract=up_contract, gpu_ids=gpu_ids,
                                 max_n=int((_json(vpath(work, "optimize", kind="inputs.json"), {}) or {})
                                           .get("params", {}).get("max_n") or C["OPTIMIZE_WALKBACK_MAX"]))
        win = body.get("winner")
        if isinstance(win, dict):
            match = [c for c in cands if c.get("label") == win.get("label")]
            if match:
                win["kernel_src_rel"] = match[0]["kernel_src_rel"]
        return body
    if stage == "final":
        import handback_check
        ov = _json(vpath(work, "optimize"))
        acc_stage = "optimize" if isinstance(ov, dict) and ov.get("status") == "accepted" else "direct"
        acc = _json(vpath(work, acc_stage), {}) or {}
        if acc_stage == "optimize":
            acc = dict(acc, kernel_src_sha=(acc.get("winner") or {}).get("kernel_src_sha"))
        hb = os.path.join(inp, "handback") if os.path.isdir(os.path.join(inp, "handback")) else inp
        body = handback_check.verify_final(hb, task, accepting=acc, accepting_sha=verdict_sha(work, acc_stage),
                                           contract=up_contract, meta_patch=patch, work=jwork, gpu_ids=gpu_ids)
        body.setdefault("accepted_from", acc_stage)
        return body
    raise ValueError(stage)


# new: cold_verify
def _child(stage, work, scratch, gpu_ids, out, tag=None, only=None, prod="on"):
    print("LA_JUDGE: start", flush=True)
    jwork = os.path.join(scratch, "work")
    os.makedirs(jwork, exist_ok=True)
    try:
        body = judge_stage(stage, work, os.path.join(scratch, "task"), os.path.join(scratch, "in"),
                           os.path.join(scratch, "up_contract", "contract"), gpu_ids, jwork, tag=tag, only=only)
        body = dict(body)
        body.setdefault("problems", [])
        body.setdefault("warnings", [])
        body.setdefault("no_verdict", False)
        body.setdefault("judge_error", False)
    except Exception as exc:  # noqa: BLE001 -- NoVerdict = environment (exit 3); anything else is a JUDGE_BUG
        if type(exc).__name__ == "NoVerdict":
            body = {"ok": False, "problems": [], "warnings": [], "no_verdict": True,
                    "no_verdict_reason": str(exc)[:2000], "judge_error": False}
        else:
            tb = traceback.format_exc()
            where = re.findall(r'File "([^"]+)", line (\d+)', tb)
            loc = f"{os.path.basename(where[-1][0])}:{where[-1][1]}" if where else "?"
            body = {"ok": False, "problems": [f"JUDGE_BUG: {loc} {exc!r}"[:600]], "warnings": [],
                    "no_verdict": False, "judge_error": True, "traceback": tb[-8000:]}
    if stage in SPEED_STAGES and not only and not body.get("no_verdict") and not body.get("judge_error"):
        # MKPROD: the judged body is on disk before the report-only leg starts (a runner timeout / kill during the
        # leg leaves this body, with an "interrupted" record, never a lost verdict)
        write_json_atomic(out, dict(body, prod_timing={"schema": "mk.prod_timing/1", "status": "error",
                                                       "why": "interrupted: the production leg did not finish"}))
        body["prod_timing"] = _prod_timing(stage, work, scratch, gpu_ids, jwork, body, prod != "off")
    write_json_atomic(out, body)
    print("LA_JUDGE: done " + json.dumps({k: body.get(k) for k in ("ok", "no_verdict", "judge_error")}), flush=True)
    return 0


# new: MKPROD (report-only production-regime speed, judge/prod_timing.py; DECISIONS MKPROD-1: the record never changes
# ok / problems / warnings / exit / routing; any failure is the record's own status)
def _prod_timing(stage, work, scratch, gpu_ids, jwork, body, enabled):
    try:
        if JUDGE not in sys.path:
            sys.path.insert(0, JUDGE)
        import prod_timing
        if stage == "final":
            ov = _json(vpath(work, "optimize"))
            acc_stage = "optimize" if isinstance(ov, dict) and ov.get("status") == "accepted" else "direct"
            return prod_timing.carried(acc_stage, vpath(work, acc_stage), verdict_sha(work, acc_stage),
                                       _json(vpath(work, acc_stage)))
        inp = os.path.join(scratch, "in")
        ws = os.path.join(inp, "workspace") if os.path.isdir(os.path.join(inp, "workspace")) else inp
        return prod_timing.stage_record(stage, task=os.path.join(scratch, "task"), ws=ws, body=body, jwork=jwork,
                                        gpu_ids=gpu_ids, enabled=enabled)
    except Exception as exc:  # noqa: BLE001 -- report-only
        return {"schema": "mk.prod_timing/1", "status": "error", "why": f"{type(exc).__name__}: {exc}"[:600]}


# new: cold_verify (B-4: the same computation on live dirs; never a verdict)
def dry(stage, work, gpu_ids, *, task=None, only=None, runner=None, workspace=None, prod_timing=False):
    work = os.path.abspath(work)
    task = os.path.abspath(task or task_of(work) or "")
    if not task or not os.path.isdir(task):
        raise ColdError(EXIT_USAGE, "dry: --task needed (no verdict/task.json in the work dir yet)")
    probs = ut_upstream_problems(task)
    if probs:
        raise ColdError(EXIT_CHANGED, "; ".join(probs[:8]))
    live = {"contract": os.path.join(work, "contract"),
            "direct": os.path.abspath(workspace) if workspace else os.path.join(work, "direct", "workspace"),
            "final": os.path.join(work, "handback")}.get(stage)
    if live is None:
        raise ColdError(EXIT_USAGE, f"dry {stage}: not supported (dry contract | direct | final)")
    base = os.environ.get("MK_VERIFY_SCRATCH") or os.path.join(work, ".cold_scratch")
    os.makedirs(base, exist_ok=True)
    scratch = tempfile.mkdtemp(prefix=f"la_dry_{stage}_", dir=base)
    try:
        link_tree(os.path.join(task, "verdict", "ut.snapshot"), os.path.join(scratch, "task"))
        os.makedirs(os.path.join(scratch, "in"), exist_ok=True)
        sub = {"contract": "contract", "direct": "workspace", "final": "handback"}[stage]
        shutil.copytree(live, os.path.join(scratch, "in", sub), symlinks=True,
                        ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", "gate_work"))
        csrc = vpath(work, "contract", kind="snapshot") if stage != "contract" else None
        if csrc and os.path.isdir(csrc):
            copy_tree(csrc, os.path.join(scratch, "up_contract"))
        elif stage != "contract":
            shutil.copytree(os.path.join(work, "contract"), os.path.join(scratch, "up_contract", "contract"),
                            symlinks=True)
        out = os.path.join(scratch, "body.json")
        cmd = [sys.executable, "-B", os.path.join(JUDGE, "cold_verify.py"), "_run", stage, "--work", work,
               "--scratch", scratch, "--gpu-ids", gpu_ids, "--out", out] + (["--only", only] if only else [])
        # MKPROD: a dry run times the production leg only when asked (fix rounds stay one L1 timing)
        cmd += ["--prod-timing", "on" if prod_timing or os.environ.get("MK_PROD_TIMING_DRY") == "1" else "off"]
        if only != "static" and os.environ.get("GEAK_GPU_LEASE_ACTIVE") != "1":
            cmd = ["bash", GPU_LOCK, f"group:{gpu_ids}", "--"] + cmd
        inputs = {"env": environment(task, gpu_ids)}
        rc, text = (runner or _run_cmd)(cmd, child_env(inputs, gpu_ids), scratch)
        body = _json(out) or {"ok": False, "judge_error": True, "problems": [f"dry child exit {rc}"],
                              "traceback": (text or "")[-4000:]}
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    body = dict(body, dry=True, stage=stage, at=_now())
    dest = os.path.join(work, "direct" if stage == "direct" else stage if stage == "contract" else "handback",
                        f"dry_{stage}{'_' + only if only else ''}.json")
    if stage == "final":
        dest = os.path.join(work, f"dry_final.json")
    write_json_atomic(dest, body)
    ok = bool(not body.get("problems") and not body.get("no_verdict") and not body.get("judge_error"))
    return (EXIT_NO_VERDICT if body.get("no_verdict") else EXIT_OK if ok else EXIT_FAIL), body, dest


# new: cold_verify (lane self-check: the optimize-phase gate on one candidate, OLD fuse_gate check --phase optimize)
def dry_optimize_candidate(work, kernel_src, out, gpu_ids, runner=None):
    work = os.path.abspath(work)
    task = task_of(work)
    if not task:
        raise ColdError(EXIT_USAGE, "dry optimize-candidate: no verdict/task.json in the work dir")
    scratch = tempfile.mkdtemp(prefix="la_dry_opt_", dir=os.environ.get("MK_VERIFY_SCRATCH") or None)
    try:
        link_tree(os.path.join(task, "verdict", "ut.snapshot"), os.path.join(scratch, "task"))
        os.makedirs(os.path.join(scratch, "in"), exist_ok=True)
        shutil.copytree(kernel_src, os.path.join(scratch, "in", "kernel_src"), symlinks=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        copy_tree(vpath(work, "contract", kind="snapshot"), os.path.join(scratch, "up_contract"))
        body_out = os.path.join(scratch, "body.json")
        code = (f"import sys,json; sys.path.insert(0,{JUDGE!r}); import direct_gate as D; "
                f"cv=json.load(open({vpath(work, 'contract')!r})); "
                f"ws=D.candidate_ws({os.path.join(scratch, 'task')!r},{os.path.join(scratch, 'in', 'kernel_src')!r},"
                f"{os.path.join(scratch, 'ws')!r},cv.get('meta_patch') or {{}}); "
                f"b=D.check({os.path.join(scratch, 'task')!r},ws,phase='optimize',"
                f"contract={os.path.join(scratch, 'up_contract', 'contract')!r},meta_patch=cv.get('meta_patch') or {{}},"
                f"work={os.path.join(scratch, 'work')!r},gpu_ids={gpu_ids!r}); "
                f"json.dump(b,open({body_out!r},'w'),default=str)")
        cmd = [sys.executable, "-B", "-c", code]
        if os.environ.get("GEAK_GPU_LEASE_ACTIVE") != "1":
            cmd = ["bash", GPU_LOCK, f"group:{gpu_ids}", "--"] + cmd
        rc, text = (runner or _run_cmd)(cmd, child_env({"env": environment(task, gpu_ids)}, gpu_ids), scratch)
        body = _json(body_out) or {"ok": False, "judge_error": True, "problems": [f"child exit {rc}"],
                                   "traceback": (text or "")[-4000:]}
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    body = dict(body, dry=True, stage="optimize-candidate", at=_now())
    write_json_atomic(os.path.abspath(out), body)
    return (EXIT_OK if body.get("ok") and not body.get("problems") else EXIT_FAIL), body


# new: MKPROD
def _prod_line(rec):
    if JUDGE not in sys.path:
        sys.path.insert(0, JUDGE)
    import prod_timing
    return prod_timing.summary(rec)


# new: cold_verify
def explain(stage, work, tag=None):
    v = _json(vpath(work, stage, tag))
    if not isinstance(v, dict):
        return f"no verdict/{stage}{'.' + tag if tag else ''}.json"
    lines = [f"{stage}{'.' + tag if tag else ''}: {'PASS' if v.get('ok') else 'FAIL'}"
             f"{' (blocked)' if v.get('blocked') else ''}{' (no_verdict)' if v.get('no_verdict') else ''}"]
    for k in ("category", "first_failure", "status", "layer_tol", "speedup", "kernel_src_sha"):
        if v.get(k) is not None:
            lines.append(f"  {k}: {v[k]}")
    if isinstance(v.get("prod_timing"), dict):     # MKPROD: report-only
        lines.append(f"  speed {_prod_line(v['prod_timing'])}")
    lines += [f"  problem: {p}" for p in v.get("problems") or []]
    lines += [f"  feedback: {f}" for f in v.get("feedback") or []]
    lines += [f"  warning: {w}" for w in (v.get("warnings") or [])[:20]]
    return "\n".join(lines)


# new: cold_verify
def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selfcheck")
    p = sub.add_parser("lock")
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--work", required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--gpu-ids", required=True)
    p.add_argument("--workspace")
    p.add_argument("--lane-ws")
    p.add_argument("--max", type=int, default=None)
    p.add_argument("--tag")
    p = sub.add_parser("verify")
    p.add_argument("stage", choices=STAGES + ("ut-upstream",))
    p.add_argument("--work")
    p.add_argument("--task")
    p.add_argument("--gpu-ids")
    p.add_argument("--tag")
    p.add_argument("--check-only", action="store_true")
    p = sub.add_parser("dry")
    p.add_argument("stage", choices=("contract", "direct", "final", "optimize-candidate"))
    p.add_argument("--work", help="the layer_author work dir (optimize-candidate: or --task <optimize task>)")
    p.add_argument("--task")
    p.add_argument("--gpu-ids", required=True)
    p.add_argument("--only", choices=("probe", "static"))
    p.add_argument("--static-only", action="store_true")
    p.add_argument("--kernel-src")
    p.add_argument("--workspace")
    p.add_argument("--out")
    p.add_argument("--prod-timing", action="store_true", help="dry direct: also time the report-only production-regime "
                   "leg (MKPROD; default off in dry, env MK_PROD_TIMING_DRY=1; every verdict times it)")
    p = sub.add_parser("accept")
    p.add_argument("stage", choices=("direct",))
    p.add_argument("--work", required=True)
    p.add_argument("--tag", required=True)
    p = sub.add_parser("explain")
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--work", required=True)
    p.add_argument("--tag")
    p = sub.add_parser("supersede")
    p.add_argument("--work", required=True)
    p.add_argument("--from", dest="frm", required=True, choices=STAGES)
    p = sub.add_parser("_run")
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--work", required=True)
    p.add_argument("--scratch", required=True)
    p.add_argument("--gpu-ids", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tag")
    p.add_argument("--only")
    p.add_argument("--prod-timing", choices=("on", "off"), default="on")
    a = ap.parse_args(argv)
    if a.cmd == "_run":
        return _child(a.stage, os.path.abspath(a.work), a.scratch, a.gpu_ids, a.out, a.tag, a.only, a.prod_timing)
    if a.cmd == "selfcheck":
        code, probs, _ = selfcheck()
        print("\n".join(probs) or "SELFCHECK: OK")
        return code
    try:
        if a.cmd == "lock":
            inputs = lock(a.stage, a.work, a.task, a.gpu_ids, workspace=a.workspace, lane_ws=a.lane_ws, max_n=a.max,
                          tag=a.tag)
            print(f"LOCKED: {a.stage}{'.' + a.tag if a.tag else ''} {len(inputs['files'])} files")
            return EXIT_OK
        if a.cmd == "verify" and a.stage == "ut-upstream":
            if not a.task:
                raise ColdError(EXIT_USAGE, "verify ut-upstream needs --task")
            code, probs, man = selfcheck()
            if code:
                raise ColdError(code, "; ".join(probs))
            probs = ut_upstream_problems(a.task, man)
            print("\n".join(probs) or "UT_UPSTREAM: OK")
            return EXIT_CHANGED if probs else EXIT_OK
        if a.cmd == "verify" and a.check_only:
            check_only(a.stage, os.path.abspath(a.work), a.tag)
            print(f"CHECK_ONLY: OK {a.stage}")
            return EXIT_OK
        if a.cmd == "verify":
            code, v = verify(a.stage, a.work, tag=a.tag, gpu_ids=a.gpu_ids)
            print(f"LA_VERDICT: " + json.dumps({"stage": a.stage, "tag": a.tag, "ok": v["ok"],
                                                "problems": len(v.get("problems") or []),
                                                "no_verdict": bool(v.get("no_verdict")),
                                                "path": vpath(os.path.abspath(a.work), a.stage, a.tag)}))
            return code
        if a.cmd == "dry" and a.stage == "optimize-candidate":
            if not a.kernel_src or not a.out:
                raise ColdError(EXIT_USAGE, "dry optimize-candidate needs --kernel-src and --out")
            work = a.work or (_json(os.path.join(a.task or "", "mk_origin.json"), {}) or {}).get("work")
            if not work:
                raise ColdError(EXIT_USAGE, "dry optimize-candidate needs --work, or --task <optimize task> with "
                                            "mk_origin.json")
            code, body = dry_optimize_candidate(work, a.kernel_src, a.out, a.gpu_ids)
            print(f"LA_DRY: optimize-candidate {'PASS' if code == 0 else 'FAIL'} -> {a.out}")
            return code
        if a.cmd == "dry":
            if not a.work:
                raise ColdError(EXIT_USAGE, "dry needs --work")
            only = "static" if a.static_only else a.only
            code, body, dest = dry(a.stage, a.work, a.gpu_ids, task=a.task, only=only, workspace=a.workspace,
                                   prod_timing=a.prod_timing)
            print(f"LA_DRY: {a.stage} {'PASS' if code == 0 else 'NO_VERDICT' if code == 3 else 'FAIL'} -> {dest}")
            for prob in (body.get("problems") or [])[:20]:
                print(f"  problem: {prob}")
            return code
        if a.cmd == "accept":
            v, dst = accept_direct(a.work, a.tag)
            print(f"ACCEPTED: direct.{a.tag} -> verdict/direct.json; installed {dst}")
            return EXIT_OK
        if a.cmd == "explain":
            print(explain(a.stage, os.path.abspath(a.work), a.tag))
            return EXIT_OK
        if a.cmd == "supersede":
            names = list(STAGES[STAGES.index(a.frm):])
            moved = supersede(os.path.abspath(a.work), names)
            print(f"SUPERSEDED: {len(moved)} records")
            return EXIT_OK
    except ColdError as e:
        print(f"LA_ERROR: {e}")
        return e.code
    return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
