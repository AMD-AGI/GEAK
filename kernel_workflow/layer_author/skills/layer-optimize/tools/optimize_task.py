#!/usr/bin/env python3
"""The Optimize lane's kernel_path (method tool, unpinned; OLD fuse_gate.py:optimize_task:3910): a copy of the frozen
task snapshot whose ``kernel_src/`` and read-only ``seed_src/`` are the accepted direct kernel, whose ``meta.json`` is
the frozen meta + the Contract's ``meta_patch`` (O-5) + ``perf_baseline`` (Module A rank_exec.perf_baseline, I-2: the
unittest times the candidate against the seed, correctness unchanged against native).

    python3 -B optimize_task.py --task-snapshot <T>/verdict/ut.snapshot --seed <W>/direct/installed/kernel_src \
        --meta-patch <W>/verdict/contract.json --out <W>/optimize/task

Prints one JSON line ``{ok, task, seed_sha256, perf_baseline, kernel_src_sha, copied, linked}``; exit 0 / 1.
The lane's result is judged by ``cold_verify verify optimize`` (walkback on the ORIGINAL frozen task), never here.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys

sys.dont_write_bytecode = True
TOOLS = os.path.dirname(os.path.abspath(__file__))
LA = os.path.abspath(os.path.join(TOOLS, "..", "..", ".."))
JUDGE = os.path.join(LA, "judge")

SEED_DIR = "seed_src"
# The lane's Setup chmods these in its workspace (through a link that would reach the frozen task): copies.
OPTIMIZE_COPIED = ("baseline_overlay", "baseline_ref", "baseline_src")
KS_IGNORE = ("__pycache__", "*.pyc", "build", "*.so", "*.o")
# never carried into the optimize task (the cold-verify record, leg scratch)
SCRATCH = ("verdict", "_cand_overlay", "_verify_controls", "gate_work", ".git", ".geak", "__pycache__")


def _json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def _scratch(name):
    return name in SCRATCH or name.startswith(("_baseline_random", "_verify_overlay_", "_fuse_"))


def _within(path, root):
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def _rmtree(path):
    def retry(fn, p, _exc):
        os.chmod(os.path.dirname(p), 0o755)
        if os.path.lexists(p) and not os.path.islink(p):
            os.chmod(p, 0o755 if os.path.isdir(p) else 0o644)
        fn(p)
    shutil.rmtree(path, **({"onexc": retry} if sys.version_info >= (3, 12) else {"onerror": retry}))


def _link_cache(src, dst):
    """The lite reference cache as a dir of links (``.pt``) and copies (its small side files): a reference the
    unittest generates here (synth_ref.save replaces, never writes through) stays out of the frozen task."""
    os.makedirs(dst)
    for name in sorted(os.listdir(src)):
        p = os.path.join(src, name)
        if os.path.isfile(p):
            if name.endswith(".pt"):
                os.symlink(p, os.path.join(dst, name))
            else:
                shutil.copy2(p, os.path.join(dst, name))


def _task_runtime(task, name):
    """The task's own vendored runtime module (``mk_ut/<name>.py``), loaded by path."""
    spec = importlib.util.spec_from_file_location(f"mk_ut_{name}_optask", os.path.join(task, "mk_ut", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def apply_meta_patch(meta, patch):
    """``contract_finish.apply_meta_patch`` (the one rule DG-1 checks): imported from the judge."""
    if JUDGE not in sys.path:
        sys.path.insert(0, JUDGE)
    import contract_finish
    return contract_finish.apply_meta_patch(meta, patch)


def meta_patch_of(path):
    v = _json(path)
    if not isinstance(v, dict) or not v.get("ok") or not isinstance(v.get("meta_patch"), dict):
        raise SystemExit(f"{path}: not an ok contract verdict with a meta_patch")
    return v["meta_patch"]


def tree_sha(root):
    if JUDGE not in sys.path:
        sys.path.insert(0, JUDGE)
    import handback_lib
    return handback_lib.tree_sha(root)


def optimize_task(task, seed, patch, out):
    task, seed, out = (os.path.abspath(p) for p in (task, seed, out))
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    if meta.get("ut_mode") != "lite":
        raise SystemExit(f"{task}: meta.ut_mode is {meta.get('ut_mode') or 'absent'}, not lite")
    if meta.get("perf_baseline") is not None:
        raise SystemExit(f"{task} is itself an Optimize task dir (meta.perf_baseline): pass the frozen task snapshot")
    real_task, real_out = os.path.realpath(task), os.path.realpath(out)
    if _within(real_out, real_task) or _within(real_task, real_out):
        raise SystemExit(f"--out {out} and --task-snapshot {task} must not contain each other")
    if not os.path.isdir(seed):
        raise SystemExit(f"{seed}: no accepted kernel_src (cold_verify accept direct installs it)")
    integ = _task_runtime(task, "integrity")
    bad = integ.verify_integrity(task, meta)
    if bad:
        raise SystemExit(f"{task}: the frozen task fails its own pins: " + "; ".join(bad))
    if os.path.lexists(out) and (not os.path.isdir(out) or os.path.islink(out) or (
            os.listdir(out) and (_json(os.path.join(out, "meta.json"), {}) or {}).get("perf_baseline") is None)):
        raise SystemExit(f"{out} exists and is not an earlier optimize-task dir: refusing to replace it")
    tmp = out + ".building"
    if os.path.lexists(tmp):
        _rmtree(tmp)
    os.makedirs(tmp)
    copied, linked = [], []
    for name in sorted(os.listdir(task)):
        src, dst = os.path.join(real_task, name), os.path.join(tmp, name)
        if name in ("kernel_src", "meta.json", SEED_DIR) or _scratch(name):
            continue
        if name == "cache" and os.path.isdir(src) and not os.path.islink(src):
            _link_cache(src, dst)
        elif name in OPTIMIZE_COPIED and os.path.isdir(src):
            shutil.copytree(src, dst, symlinks=True)
        elif name.endswith(".py") and os.path.isfile(src):
            shutil.copy2(src, dst)
        else:
            os.symlink(src, dst)
            linked.append(name)
            continue
        copied.append(name)
    for d in ("kernel_src", SEED_DIR):
        shutil.copytree(seed, os.path.join(tmp, d), symlinks=True, ignore=shutil.ignore_patterns(*KS_IGNORE))
    for d in ("kernel_src",):                     # the lane edits kernel_src: the snapshot's read-only bits go
        for root, _dirs, fs in os.walk(os.path.join(tmp, d)):
            for f in fs:
                p = os.path.join(root, f)
                if not os.path.islink(p):
                    os.chmod(p, os.stat(p).st_mode | 0o200)
    for root, _dirs, fs in os.walk(os.path.join(tmp, SEED_DIR)):
        for f in fs:
            p = os.path.join(root, f)
            if not os.path.islink(p):
                os.chmod(p, os.stat(p).st_mode & ~0o222)
    seed_sha = integ.sha256_tree(os.path.join(tmp, SEED_DIR))
    pb = {"kind": "kernel_src", "dir": SEED_DIR, "sha256": seed_sha}
    new_meta = dict(apply_meta_patch(meta, patch), perf_baseline=pb)
    with open(os.path.join(tmp, "meta.json"), "w") as fh:
        json.dump(new_meta, fh, indent=1, sort_keys=True)
    bad = integ.verify_integrity(tmp, new_meta)
    if bad:
        raise SystemExit(f"{tmp}: the Optimize task dir fails the frozen pins: " + "; ".join(bad))
    if os.path.lexists(out):
        _rmtree(out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    os.rename(tmp, out)
    return {"ok": True, "task": out, "frozen_task": task, "seed_sha256": seed_sha, "perf_baseline": pb,
            "kernel_src_sha": tree_sha(os.path.join(out, "kernel_src")), "copied": copied, "linked": linked}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task-snapshot", required=True)
    ap.add_argument("--seed", required=True, help="W/direct/installed/kernel_src")
    ap.add_argument("--meta-patch", required=True, help="W/verdict/contract.json (its meta_patch)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        r = optimize_task(a.task_snapshot, a.seed, meta_patch_of(a.meta_patch), a.out)
    except SystemExit as e:
        if isinstance(e.code, int):
            raise
        r = {"ok": False, "problems": [str(e)]}
    if r.get("ok") and os.path.basename(os.path.dirname(os.path.abspath(a.meta_patch))) == "verdict":
        # the layer_author work dir, so the lane self-check (cold_verify.py dry optimize-candidate --task <this>)
        # finds the contract verdict and the frozen task (not a pinned file; the walkback ignores it)
        with open(os.path.join(r["task"], "mk_origin.json"), "w") as fh:
            json.dump({"work": os.path.dirname(os.path.dirname(os.path.abspath(a.meta_patch)))}, fh)
    print(json.dumps(r, default=str))
    return 0 if r.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
