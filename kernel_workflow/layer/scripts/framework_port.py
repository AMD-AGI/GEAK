#!/usr/bin/env python3
"""framework_port: the bounded automatic port of a Freeze harness to a new framework build (fw_port C, DESIGN.md §3,
§6; workflow ``layer/framework_port.js``, doc ``layer/docs/framework_port.md``). Deterministic driver: every state
lives in the run dir, every subcommand prints ONE JSON object on stdout and exits 0 (1 only when the command itself
crashed; the JSON then is ``{ok: false, crashed: true, error}``). Stdlib only at import time; Python >= 3.8 (it
runs inside the framework images).

    framework_port.py init    --run R --repo GIT --rev REV --framework vllm|sglang --preset P.args --gpus 0+1+2+3
                              [--max-rounds 3] [--wall-hours 8] [--facts-ref TASK] [--framework-src DIR]
                              [--scope harness|shim] [--cache-root DIR] [--prune-cache DIR] [--tool-scripts DIR]
    framework_port.py budget  --run R
    framework_port.py probe   --run R --n N [--timeout-s 1800]
    framework_port.py freeze  --run R --n N [--timeout-s 10800]
    framework_port.py classify --run R --n N [--agent-json FILE]
    framework_port.py guard   --run R --round N
    framework_port.py finish  --run R --status ported|port_failed [--reason rounds|wall|not_port|guard|unknown|error]
    framework_port.py drift   --ref KV_OR_TASK --new KV_OR_TASK

Run dir ``R``: ``snap/`` (git repo: ``git archive <rev> kernel_workflow e2e_workflow/scripts``, commit 0 = the
starting tree; ``snap/kernel_workflow`` is the ``workflow_dir`` layer_author must use after a port),
``state.json``, ``preset.args`` (placeholders substituted), ``trees/<digest>`` (kept copies of accepted trees),
``probe/probe_<n>.json``, ``attempt_<n>/`` (eval dir, freeze / verify logs, ``rank_logs/``, ``outcome.json``),
``round_<n>/`` (``classification.json``, the porter's ``notes.md``, ``diff.patch``, ``guard.json``, optional
``drift_explained.json``), ``port_result.json``.

Rules (record, refuse, route; never judge): the Freeze and verify_freeze verdicts are the snapshot's own, unchanged;
``ok`` of an attempt is FREEZE_EXIT 0 + VERIFY_EXIT 0 + ``FREEZE_VERIFY: PASS``; ``finish --status ported`` re-derives
the class of the recorded attempt and refuses (writes port_failed) unless it is ``pass``. The porter can write the run
dir: init seals the judge parameters (preset, budget, scope), the guard keeps its own copy of every accepted tree, and
the steps use only outcomes / probes they recorded by hash; any mismatch is ``{ok: false, tampered: true}``.
"""

from __future__ import annotations

import argparse
import difflib
import glob
import hashlib
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMA = "mk.framework_port/1"
RESULT_SCHEMA = "mk.port_result/1"
STEPS = ("scaffold", "capture", "generate", "pin", "smoke", "controls", "static")   # freeze_layer.STEPS
SNAP_PATHS = ("kernel_workflow", "e2e_workflow/scripts")
SCRIPTS_REL = "kernel_workflow/layer/scripts"
GPU_LOCK_REL = "kernel_workflow/scripts/gpu_lock.sh"
GIT_ID = ["-c", "user.name=fwport", "-c", "user.email=fwport@localhost", "-c", "commit.gpgsign=false",
          "-c", "gc.auto=0", "-c", "init.defaultBranch=main", "-c", "core.hooksPath=/dev/null"]
# snapshot files never compared / kept (caches the porter's CPU tests leave; purged before every tree check)
CACHE_DIRS = ("__pycache__", ".pytest_cache")
CACHE_EXT = (".pyc", ".pyo")
# state.json fields fixed at init: their hash (+ the preset files' and facts_ref's) is the run's seal
SEAL_KEYS = ("schema", "run", "repo", "rev_sha", "start_commit", "start_tree", "framework", "preset", "preset_args",
             "deployed_flags", "task_name", "gpus", "pool", "facts_ref", "framework_src", "scope", "cache_root",
             "prune_cache", "tool_scripts", "allowed_files", "started_epoch", "deadline_epoch", "max_rounds")
FACTS_FILES = ("kv.json", "layer.json", "steps.json", "checkpoint.json")
PROBE_PASS = ("ok", "degrade")
REASONS = ("rounds", "wall", "not_port", "guard", "unknown", "error")
CLASSES = ("pass", "harness_drift", "not_port", "unknown")
# facts/kv.json per-cache fields that are not compared: values (value_profile), the framework's own spec / scale
# objects and class names (framework facts: reported as info only)
DRIFT_SKIP = ("value_profile", "spec", "scales", "cls", "metadata_cls")
DRIFT_INFO = ("cls", "metadata_cls")
# harness module names (a truncated frame path still names its file); the snapshot's scripts are added at runtime
HARNESS_NAMES = frozenset((
    "freeze_layer.py", "freeze_plan.py", "frameworks.py", "cases_vllm.py", "cases_sglang.py", "cases.py",
    "layer_capture.py", "layer_capture_sglang.py", "prefix_live.py", "prefix_live_sglang.py", "mp_harness.py",
    "synth_ref.py", "prune_checkpoint.py", "harness_lib.py", "leg_runner.py", "overlay_setup.py", "tp_group_lock.py",
    "layer_compare.py", "verify_freeze.py", "task_scaffold.py", "unittest.py", "ut_contract.py", "fw_vllm.py",
    "fw_sglang.py"))
DRIFT_ERRORS = ("ImportError", "ModuleNotFoundError", "AttributeError", "TypeError", "NameError")
LOCK_TIMEOUT_RE = re.compile(r"ERROR: (Failed to acquire GPU \S+ lock after|no free\+idle GPU in pool"
                             r"|GPU \S+ still shows foreign work after)"
                             r"|GPU_GROUP: FAIL GPU \d+ of TP group .* (still locked after|shows foreign work)")
OOM_RE = re.compile(r"out of memory|OutOfMemoryError|hipErrorOutOfMemory", re.I)
HIP_FAULT_RE = re.compile(r"Memory access fault|hipErrorIllegalAddress|illegal memory access|HSA_STATUS_ERROR|"
                          r"hipErrorLaunchFailure|GPU core dump|page fault on GPU|HW Exception", re.I)
ARGPARSE_RE = re.compile(r"^(?P<prog>\S+): error: (?P<msg>.*)$")
UNKNOWN_IF_RE = re.compile(r"UNKNOWN_INTERFACE (?P<cap>\S+?): (?P<detail>.*)")
RANK_PREFIX = re.compile(r"^\[rank\d+\]:\s?")
FRAME_RE = re.compile(r'^\s*(?:File ")?(?P<path>[^"\s][^"]*)", line (?P<line>\d+), in (?P<func>\S.*)$')
EXC_RE = re.compile(r"^(?P<type>[A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt|Warning|Failure|Fault|"
                    r"UnknownInterface|ProbeMismatch))(?::\s?(?P<msg>.*))?$")
ERRLINE_RE = re.compile(r"Error|Exception|Traceback|FAIL|error:|UNKNOWN_INTERFACE|INIT_FAIL|refus", re.I)
TIMING_RE = re.compile(r"noisy GPU|timing contended|timing=contended")


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

class Tampered(RuntimeError):
    """Run state the driver wrote (seal, accepted tree, recorded outcome / probe) no longer matches: refuse."""


def _now():
    return time.time()


def _sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _sha_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def _read_json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def _write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, default=str)
        fh.write("\n")
    os.replace(tmp, path)


def _read_text(path, limit=4 << 20):
    """The last ``limit`` bytes of a text file ('' when unreadable)."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - limit))
            return fh.read().decode("utf-8", "replace")
    except OSError:
        return ""


def _git(args, cwd=None, check=True, **kw):
    cmd = ["git"] + GIT_ID + ["-c", "safe.directory=*"] + (["-C", cwd] if cwd else []) + list(args)
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **kw)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: exit {r.returncode}: {r.stderr.strip()[-800:]}")
    return r


def state_path(run):
    return os.path.join(run, "state.json")


def load_state(run):
    st = _read_json(state_path(run))
    if not isinstance(st, dict):
        raise RuntimeError(f"{run}: no state.json (run framework_port.py init first)")
    return st


def save_state(run, st):
    _write_json(state_path(run), st)


def snap_dir(run):
    return os.path.join(run, "snap")


def scripts_dir(run):
    return os.path.join(snap_dir(run), SCRIPTS_REL)


def read_preset(path):
    """(freeze_layer init args, deployed serve flags after ``--``) of a preset ``.args`` file (one arg per line;
    framework_compat.read_preset)."""
    with open(path) as fh:
        args = [x for x in fh.read().split("\n") if x != ""]
    if "--" in args:
        i = args.index("--")
        return args[:i], args[i + 1:]
    return args, []


def _opt(args, flag):
    return args[args.index(flag) + 1] if flag in args and args.index(flag) + 1 < len(args) else None


def task_name(init_args):
    """``<basename(model)>_<kind>_tp<tp>_task`` (the presets' task dir names)."""
    model, kind, tp = _opt(init_args, "--model"), _opt(init_args, "--kind"), _opt(init_args, "--tp")
    if not (model and kind and tp):
        raise ValueError("preset lacks --model / --kind / --tp")
    return f"{os.path.basename(model.rstrip('/'))}_{kind}_tp{tp}_task"


def preset_digest(init_args):
    try:
        return (json.loads(_opt(init_args, "--framework-info") or "{}") or {}).get("image_digest", "")
    except ValueError:
        return ""


def gpu_group(gpus):
    """(GRP, POOL, VIS) of ``0+1+2+3`` (ut_freeze.sh)."""
    ids = [x for x in str(gpus).split("+") if x != ""]
    if not ids or not all(x.isdigit() for x in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"--gpus must be one TP group like 0+1+2+3, got {gpus!r}")
    return "+".join(ids), ids[0], ",".join(ids)


# ---------------------------------------------------------------------------
# accepted trees and the seal (the guard's ground truth, independent of the snapshot's git)
# ---------------------------------------------------------------------------

def purge_caches(root):
    """Remove Python / pytest caches under ``root`` (not under its top-level ``.git``)."""
    for dp, dns, fns in os.walk(root):
        if dp == root and ".git" in dns:
            dns.remove(".git")
        for d in [x for x in dns if x in CACHE_DIRS]:
            dns.remove(d)
            shutil.rmtree(os.path.join(dp, d), ignore_errors=True)
        for f in fns:
            if f.endswith(CACHE_EXT):
                try:
                    os.remove(os.path.join(dp, f))
                except OSError:
                    pass


def tree_manifest(root):
    """``{relpath: {kind: file|link|special, mode, sha}}`` of every entry under ``root`` except its top-level ``.git``
    (read directly from the files: no git index, attribute, ignore or hook is involved)."""
    out = {}
    for dp, dns, fns in os.walk(root):
        if dp == root and ".git" in dns:
            dns.remove(".git")
        for name in list(dns):
            full = os.path.join(dp, name)
            if os.path.islink(full):
                dns.remove(name)
                fns.append(name)
        for name in fns:
            full = os.path.join(dp, name)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            st_ = os.lstat(full)
            if stat.S_ISLNK(st_.st_mode):
                out[rel] = {"kind": "link", "mode": "120000",
                            "sha": hashlib.sha256(os.readlink(full).encode()).hexdigest()}
            elif stat.S_ISREG(st_.st_mode):
                out[rel] = {"kind": "file", "mode": "100755" if st_.st_mode & 0o111 else "100644",
                            "sha": _sha_file(full)}
            else:
                out[rel] = {"kind": "special", "mode": oct(st_.st_mode), "sha": ""}
    return out


def trees_dir(run):
    return os.path.join(run, "trees")


def save_tree(run, root, man):
    """Keep a copy of the accepted tree ``root`` (manifest ``man``) as ``R/trees/<digest>``; returns the digest."""
    dig = _sha_json(man)
    dst = os.path.join(trees_dir(run), dig)
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    for rel, e in man.items():
        src, out = os.path.join(root, rel), os.path.join(dst, rel)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        if e["kind"] == "link":
            os.symlink(os.readlink(src), out)
        elif e["kind"] == "file":
            shutil.copy2(src, out)
    _write_json(os.path.join(trees_dir(run), dig + ".json"), man)
    return dig


def load_tree(run, dig):
    """(manifest, dir) of the accepted tree ``dig``; Tampered unless both still hash to it."""
    man = _read_json(os.path.join(trees_dir(run), f"{dig}.json"))
    if not isinstance(man, dict) or _sha_json(man) != dig:
        raise Tampered(f"accepted tree {dig[:12]}: manifest missing or altered")
    d = os.path.join(trees_dir(run), dig)
    if tree_manifest(d) != man:
        raise Tampered(f"accepted tree {dig[:12]}: its kept copy was altered")
    return man, d


def snap_tree(run):
    """(digest, manifest) of the snapshot's working tree now (caches purged first)."""
    purge_caches(snap_dir(run))
    man = tree_manifest(snap_dir(run))
    return _sha_json(man), man


def expect_tree(run, st, given=""):
    """The accepted tree the snapshot must equal: the caller's (the workflow holds it) else state's."""
    want = given or st.get("tree") or ""
    if given and st.get("tree") and given != st["tree"]:
        raise Tampered(f"state.json tree {st['tree'][:12]} != the caller's accepted tree {given[:12]}")
    if not want:
        raise Tampered("no accepted tree recorded")
    return want


def check_snapshot(run, st, given=""):
    """Tampered unless the snapshot's working tree is the accepted tree; returns its digest."""
    want = expect_tree(run, st, given)
    dig, _ = snap_tree(run)
    if dig != want:
        raise Tampered(f"the snapshot differs from the accepted tree {want[:12]} (now {dig[:12]}): only the guard "
                       "accepts changes")
    return dig


def _read_lines(path):
    with open(path, "rb") as fh:
        b = fh.read()
    if b"\0" in b:
        return None
    try:
        return b.decode("utf-8").splitlines(True)
    except UnicodeDecodeError:
        return None


def tree_diff(old_dir, old_m, new_dir, new_m):
    """A ``git diff``-shaped unified diff (no renames) between two trees, from the files themselves."""
    out = []
    for rel in sorted(set(old_m) | set(new_m)):
        a, b = old_m.get(rel), new_m.get(rel)
        if a == b:
            continue
        head = [f"diff --git a/{rel} b/{rel}"]
        if a is None:
            head.append(f"new file mode {b['mode']}")
        elif b is None:
            head.append(f"deleted file mode {a['mode']}")
        elif a["mode"] != b["mode"]:
            head += [f"old mode {a['mode']}", f"new mode {b['mode']}"]
        if (a and a["kind"] != "file") or (b and b["kind"] != "file"):
            out += head + [f"Binary files a/{rel} and b/{rel} differ"]
            continue
        if a is not None and b is not None and a["sha"] == b["sha"]:
            out += head
            continue
        la = _read_lines(os.path.join(old_dir, rel)) if a else []
        lb = _read_lines(os.path.join(new_dir, rel)) if b else []
        if la is None or lb is None:
            out += head + [f"Binary files a/{rel} and b/{rel} differ"]
            continue
        la = [x if x.endswith("\n") else x + "\n" for x in la]
        lb = [x if x.endswith("\n") else x + "\n" for x in lb]
        body = list(difflib.unified_diff(la, lb, f"a/{rel}" if a else "/dev/null", f"b/{rel}" if b else "/dev/null",
                                         n=3))
        out += head + [x.rstrip("\n") for x in body]
    return "\n".join(x for x in out) + ("\n" if out else "")


def restore_tree(snap, base_dir, base_m):
    """Make the snapshot's working tree equal the accepted tree again (from its kept copy, not from git)."""
    cur = tree_manifest(snap)
    for rel, e in cur.items():
        if base_m.get(rel) != e:
            p = os.path.join(snap, rel)
            if os.path.isdir(p) and not os.path.islink(p):
                shutil.rmtree(p)
            else:
                os.remove(p)
    for rel, e in base_m.items():
        if cur.get(rel) == e:
            continue
        src, dst = os.path.join(base_dir, rel), os.path.join(snap, rel)
        if os.path.isdir(dst) and not os.path.islink(dst):
            shutil.rmtree(dst)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if e["kind"] == "link":
            os.symlink(os.readlink(src), dst)
        else:
            shutil.copy2(src, dst)
    # directories only the porter created
    for dp, dns, fns in os.walk(snap, topdown=False):
        if dp == snap or os.path.relpath(dp, snap).split(os.sep)[0] == ".git":
            continue
        if not os.listdir(dp):
            os.rmdir(dp)


def seal_of(run, st):
    """sha256 of the init-time fields (SEAL_KEYS) and of the preset files / facts_ref they name."""
    doc = {k: st.get(k) for k in SEAL_KEYS}
    files = {}
    for p in (os.path.join(run, "preset.args"), os.path.join(run, "preset.orig.args")) + tuple(
            _facts_files(st.get("facts_ref") or "")):
        files[p] = _sha_file(p) if os.path.isfile(p) else None
    doc["files"] = files
    return _sha_json(doc)


def check_seal(run, st, given=""):
    """Tampered when a sealed init field, the preset or the facts reference changed since init."""
    now = seal_of(run, st)
    if not st.get("seal") or now != st["seal"] or (given and now != given):
        raise Tampered("the run's sealed init state changed (preset.args / preset.orig.args / facts_ref / state.json "
                       "budget or scope fields): a port never edits the run's judge parameters")
    return now


# ---------------------------------------------------------------------------
# init / budget
# ---------------------------------------------------------------------------

def cmd_init(a):
    run = os.path.abspath(a.run)
    if os.path.exists(state_path(run)):
        return {"ok": False, "command": "init", "already_initialised": True,
                "error": f"{run} is already initialised (state.json exists): a finished run is never re-run in place"}
    if a.framework not in ("vllm", "sglang"):
        return {"ok": False, "command": "init", "error": f"--framework must be vllm or sglang, got {a.framework!r}"}
    if a.scope not in ("harness", "shim"):
        return {"ok": False, "command": "init", "error": f"--scope must be harness or shim, got {a.scope!r}"}
    try:
        grp, pool, _vis = gpu_group(a.gpus)
        preset = os.path.abspath(a.preset)
        init_args, deployed = read_preset(preset)
        tname = task_name(init_args)
    except (ValueError, OSError) as exc:
        return {"ok": False, "command": "init", "error": str(exc)}
    pf = _opt(init_args, "--framework")
    try:
        pfi = (json.loads(_opt(init_args, "--framework-info") or "{}") or {}).get("name")
    except ValueError:
        pfi = None
    for what, v in (("--framework", pf), ("--framework-info name", pfi)):
        if v and v != a.framework:
            return {"ok": False, "command": "init",
                    "error": f"preset {what} is {v!r}, not --framework {a.framework!r}"}
    if a.facts_ref and not os.path.exists(_facts_path(a.facts_ref, "kv.json")):
        return {"ok": False, "command": "init", "error": f"--facts-ref has no facts/kv.json: {a.facts_ref}"}
    repo = os.path.abspath(a.repo)
    sha = _git(["rev-parse", "--verify", a.rev + "^{commit}"], cwd=repo).stdout.strip()
    snap = snap_dir(run)
    os.makedirs(snap, exist_ok=True)
    if os.listdir(snap):
        return {"ok": False, "command": "init", "error": f"{snap} is not empty"}
    arch = subprocess.Popen(["git", "-c", "gc.auto=0", "-c", "safe.directory=*", "-C", repo, "archive", sha]
                            + list(SNAP_PATHS), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    tar = subprocess.run(["tar", "-x", "-C", snap], stdin=arch.stdout, stderr=subprocess.PIPE)
    arch.stdout.close()
    aerr = arch.stderr.read().decode("utf-8", "replace")
    if arch.wait() != 0 or tar.returncode != 0:
        raise RuntimeError(f"git archive {sha} {' '.join(SNAP_PATHS)} | tar -x failed: {aerr.strip()[-600:]} "
                           f"{tar.stderr.decode('utf-8', 'replace').strip()[-300:]}")
    for need in (os.path.join(SCRIPTS_REL, "freeze_layer.py"), os.path.join(SCRIPTS_REL, "verify_freeze.py"),
                 GPU_LOCK_REL):
        if not os.path.isfile(os.path.join(snap, need)):
            raise RuntimeError(f"the snapshot of {repo}@{sha[:12]} has no {need}")
    _git(["init", "-q"], cwd=snap)
    with open(os.path.join(snap, ".git", "info", "exclude"), "a") as fh:
        fh.write("__pycache__/\n*.pyc\n.pytest_cache/\n")
    _git(["add", "-A"], cwd=snap)
    _git(["commit", "-q", "--no-verify", "-m", f"fwport start: {os.path.basename(repo)}@{sha[:12]}"], cwd=snap)
    head = _git(["rev-parse", "HEAD"], cwd=snap).stdout.strip()
    _dig, man = snap_tree(run)
    tree = save_tree(run, snap, man)
    # the preset with the run's lock / group substituted (ut_freeze.sh: @GL@ @TPG@ @POOL@)
    gl = os.path.join(snap, GPU_LOCK_REL)
    with open(preset) as fh:
        text = fh.read()
    with open(os.path.join(run, "preset.orig.args"), "w") as fh:
        fh.write(text)
    with open(os.path.join(run, "preset.args"), "w") as fh:
        fh.write(text.replace("@GL@", gl).replace("@TPG@", grp).replace("@POOL@", pool))
    import port_guard as PG
    names = os.listdir(scripts_dir(run))
    t0 = _now()
    st = {"schema": SCHEMA, "run": run, "repo": repo, "rev": a.rev, "rev_sha": sha, "start_commit": head,
          "head": head, "framework": a.framework, "preset": preset, "preset_args": os.path.join(run, "preset.args"),
          "deployed_flags": deployed, "task_name": tname, "gpus": grp, "pool": pool,
          "facts_ref": os.path.abspath(a.facts_ref) if a.facts_ref else "",
          "framework_src": os.path.abspath(a.framework_src) if a.framework_src else "",
          "scope": a.scope, "cache_root": os.path.abspath(a.cache_root) if a.cache_root else "",
          "prune_cache": a.prune_cache if a.prune_cache is not None else os.environ.get("MK_PRUNE_CACHE", ""),
          "tool_scripts": os.path.abspath(a.tool_scripts or HERE),
          "allowed_files": PG.allowed_files(a.scope, names),
          "started_epoch": t0, "deadline_epoch": t0 + float(a.wall_hours) * 3600.0,
          "max_rounds": int(a.max_rounds), "rounds_used": 0, "attempts": [], "probes": {}, "status": "running",
          "history": [], "start_tree": tree, "tree": tree}
    st["seal"] = seal_of(run, st)
    st["history"].append({"at": t0, "event": "init", "rev": sha})
    save_state(run, st)
    return {"ok": True, "command": "init", "run": run, "snapshot": snap, "scripts": scripts_dir(run),
            "workflow_dir": os.path.join(snap, "kernel_workflow"), "start_commit": head, "rev_sha": sha,
            "task_name": tname, "allowed_files": st["allowed_files"], "scope": a.scope,
            "max_rounds": st["max_rounds"], "deadline_epoch": st["deadline_epoch"], "seal": st["seal"], "tree": tree}


def budget(st, now=None):
    now = _now() if now is None else now
    rounds_left = int(st.get("max_rounds", 0)) - int(st.get("rounds_used", 0))
    seconds_left = float(st.get("deadline_epoch", 0)) - now
    why = "rounds" if rounds_left <= 0 else "wall" if seconds_left <= 0 else ""
    return {"ok": not why, "rounds_left": max(0, rounds_left), "seconds_left": max(0.0, round(seconds_left, 1)),
            "rounds_used": int(st.get("rounds_used", 0)), "max_rounds": int(st.get("max_rounds", 0)), "why": why}


def cmd_budget(a):
    st = load_state(a.run)
    check_seal(a.run, st, a.seal)
    return dict(budget(st), command="budget", status=st.get("status"))


# ---------------------------------------------------------------------------
# process-group bounded commands
# ---------------------------------------------------------------------------

def run_bounded(cmd, *, cwd=None, env=None, log=None, deadline=None, grace=30.0):
    """(returncode | None on timeout, seconds) of ``cmd`` in its own session (setsid); on ``deadline`` only that
    process group is killed (TERM, then KILL after ``grace``)."""
    t0 = _now()
    out = open(log, "ab") if log else subprocess.DEVNULL
    try:
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             start_new_session=True)
        while True:
            rc = p.poll()
            if rc is not None:
                return rc, _now() - t0
            if deadline is not None and _now() >= deadline:
                _kill_group(p, grace)
                return None, _now() - t0
            time.sleep(0.2)
    finally:
        if log:
            out.close()


def _kill_group(p, grace):
    for sig, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, 10.0)):
        try:
            os.killpg(p.pid, sig)
        except (ProcessLookupError, PermissionError):
            return
        t = _now()
        while _now() - t < wait:
            if p.poll() is not None:
                break
            time.sleep(0.2)
        if p.poll() is not None:
            # the leader exited; stragglers of the group still get the KILL
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            return


def _append(log, line):
    with open(log, "a") as fh:
        fh.write(line.rstrip("\n") + "\n")


def _utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ---------------------------------------------------------------------------
# probe
# ---------------------------------------------------------------------------

def probe_path(run, n):
    return os.path.join(run, "probe", f"probe_{n}.json")


def cmd_probe(a):
    st = load_state(a.run)
    check_seal(a.run, st, a.seal)
    tree = check_snapshot(a.run, st, a.tree)
    out = probe_path(a.run, a.n)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    log = out[:-5] + ".log"
    if os.path.exists(out):
        os.remove(out)
    cmd = ["python3", os.path.join(st["tool_scripts"], "fw_probe.py"), "static", "--framework", st["framework"],
           "--scripts", scripts_dir(a.run), "--preset", st["preset_args"], "--out", out]
    if st.get("framework_src"):
        cmd += ["--framework-src", st["framework_src"]]
    deadline = min(_now() + float(a.timeout_s), float(st["deadline_epoch"]) + 60.0)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    _append(log, f"START {_utc()} {' '.join(cmd)}")
    rc, secs = run_bounded(cmd, env=env, log=log, deadline=deadline)
    rec = _read_json(out)
    v = (rec or {}).get("verdict") or {}
    res = {"ok": rec is not None, "command": "probe", "n": a.n, "probe": out, "log": log, "exit": rc,
           "timed_out": rc is None, "seconds": round(secs, 1), "status": v.get("status") or "error",
           "missing": v.get("missing") or [], "guarded_missing": v.get("guarded_missing") or [],
           "rejected_flags": v.get("rejected_flags") or [], "call_keywords": v.get("call_keywords") or [],
           "hazards": v.get("hazards") or [], "unknown_interfaces": v.get("unknown_interfaces") or [],
           "reasons": v.get("reasons") or []}
    if rec is None:
        res["error"] = "fw_probe wrote no probe.json: " + " | ".join(_read_text(log, 4000).splitlines()[-8:])
    elif not v.get("status"):
        res.update(ok=False, error="probe.json has no verdict status")
    res["tree"] = tree
    res["probe_sha"] = _sha_file(out) if rec is not None else ""
    st = load_state(a.run)
    if rec is not None:
        st.setdefault("probes", {})[str(a.n)] = {"path": out, "sha256": res["probe_sha"], "tree": tree,
                                                 "status": res["status"]}
    st["history"].append({"at": _now(), "event": "probe", "n": a.n, "status": res["status"]})
    save_state(a.run, st)
    return res


# ---------------------------------------------------------------------------
# freeze (ut_freeze.sh in Python)
# ---------------------------------------------------------------------------

def attempt_dir(run, n):
    return os.path.join(run, f"attempt_{n}")


RANK_LOGS = "rank_logs"     # attempt_<n>/rank_logs: MK_KEEP_RANK_LOGS of the freeze / verify subprocesses
RANK_LOG_STEPS = ("scaffold", "capture", "generate", "pin", "run")   # failing steps before any verdict


def freeze_env(st, base=None, ranks=""):
    """The environment ut_freeze.sh exports (+ the run's cold framework cache; ``MK_KEEP_RANK_LOGS=ranks``: a tree
    whose mp_harness keeps full rank logs (``mp_harness.keep_rank_logs``) writes them there, one dir per pool / leg;
    any other tree ignores it)."""
    env = dict(os.environ if base is None else base)
    if ranks:
        env["MK_KEEP_RANK_LOGS"] = ranks
    grp, pool, vis = gpu_group(st["gpus"])
    env.update({"HIP_VISIBLE_DEVICES": vis, "GEAK_GPU_ALLOWED": vis, "GPU_POOL": pool,
                "GPU_LOCK": os.path.join(snap_dir(st["run"]), GPU_LOCK_REL), "MK_TP_GROUPS": grp,
                "GEAK_GPU_POOL_WAIT": "7200", "KERNEL_EXTRACT_LOCK_DIR": "/tmp/team_gpu_locks",
                "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "16", "MKL_NUM_THREADS": "16",
                "MK_POOL_PARALLEL": env.get("MK_POOL_PARALLEL") or "6"})
    if st.get("prune_cache"):
        env["MK_PRUNE_CACHE"] = st["prune_cache"]
    env.pop("MK_PREFIX_WEIGHTS_CACHE", None)
    if st.get("cache_root") and st.get("framework") == "vllm":
        env["VLLM_CACHE_ROOT"] = st["cache_root"]
    return env


def smoke_timing_only(task):
    """ut_freeze.sh's rerun rule: the smoke step failed and every reason is the timing band ('noisy GPU')."""
    s = ((_read_json(os.path.join(task, "freeze_status.json")) or {}).get("smoke") or {})
    w = str(s.get("detail", "")).split("; see ")[0].split("; ")
    return (not s.get("ok")) and bool(w) and all("noisy GPU" in x for x in w)


def cmd_freeze(a):
    st = load_state(a.run)
    run = a.run
    check_seal(run, st, a.seal)
    tree = check_snapshot(run, st, a.tree)
    adir = attempt_dir(run, a.n)
    eval_dir = os.path.join(adir, "eval")
    task = os.path.join(eval_dir, "layers", st["task_name"])
    if os.path.exists(adir) and os.listdir(adir):
        return {"ok": False, "command": "freeze", "n": a.n, "error": f"{adir} exists already (one attempt per n)"}
    os.makedirs(os.path.dirname(task), exist_ok=True)
    S = scripts_dir(run)
    gl = os.path.join(snap_dir(run), GPU_LOCK_REL)
    log, vlog = task + ".freeze.log", task + ".verify.log"
    init_args, serve_flags = read_preset(st["preset_args"])
    env = freeze_env(st, ranks=os.path.join(adir, RANK_LOGS))
    t_start = _now()
    deadline = min(t_start + float(a.timeout_s), float(st["deadline_epoch"]))
    o = {"n": a.n, "eval_dir": eval_dir, "task_dir": task, "freeze_exit": None, "verify_exit": None,
         "verify_line": "", "ok": False, "failing_step": "", "timed_out": False, "wall_exhausted": False,
         "logs": {"freeze_log": log, "verify_log": vlog}, "snapshot_head": st.get("head"), "tree": tree}
    pd, digest = preset_digest(init_args), env.get("IMAGE_DIGEST", "")
    if _now() >= float(st["deadline_epoch"]):
        o.update(failing_step="wall", wall_exhausted=True, error="wall budget exhausted before the freeze")
    elif digest and pd != digest:
        o.update(failing_step="preset", error=f"preset image_digest {pd} != container IMAGE_DIGEST {digest}")
        _append(log, o["error"])
    else:
        _append(log, f"START {_utc()} scripts={S} task={task} GRP={st['gpus']} POOL={st['pool']}")
        # ut_freeze.sh passes the whole preset: init args, then the deployed serve flags after ``--``
        rc, _ = run_bounded(["python3", os.path.join(S, "freeze_layer.py"), "init", "--task", task] + init_args +
                            (["--"] + serve_flags if serve_flags else []), env=env, log=log, deadline=deadline)
        if rc is None or rc != 0:
            _append(log, f"INIT_FAIL {rc}")
            o.update(failing_step="timeout" if rc is None else "init", timed_out=rc is None,
                     freeze_exit=rc if rc is not None else None)
        else:
            t0 = _now()
            rc, _ = run_bounded(["python3", os.path.join(S, "freeze_layer.py"), "run", "--task", task],
                                cwd=task, env=env, log=log, deadline=deadline)
            for k in (1, 2):
                if rc is None or not smoke_timing_only(task):
                    break
                _append(log, f"[ut_freeze] smoke failed on the timing band only: rerun {k}/2")
                rc, _ = run_bounded(["python3", os.path.join(S, "freeze_layer.py"), "run", "--task", task],
                                    cwd=task, env=env, log=log, deadline=deadline)
            if rc is None:
                _append(log, f"FREEZE_TIMEOUT step timeout / wall cap after {int(_now() - t0)} s")
                o.update(timed_out=True, failing_step="timeout")
            else:
                _append(log, f"FREEZE_EXIT {rc} wall_s {int(_now() - t0)}")
                o["freeze_exit"] = rc
            if rc == 0 and os.environ.get("NO_VERIFY", "0") != "1":
                t0 = _now()
                with open(vlog, "w"):
                    pass
                vrc, _ = run_bounded(["bash", gl, st["pool"], "python3", os.path.join(S, "verify_freeze.py"),
                                      "--task", "."], cwd=task, env=env, log=vlog, deadline=deadline)
                _append(vlog, f"VERIFY_EXIT {vrc if vrc is not None else 'timeout'} wall_s {int(_now() - t0)}")
                o["verify_exit"] = vrc
                if vrc is None:
                    o.update(timed_out=True, failing_step="timeout")
        _append(log, f"UT_FREEZE_DONE {_utc()}")
    if o["timed_out"] and _now() >= float(st["deadline_epoch"]):
        o["wall_exhausted"] = True
    after, _ = snap_tree(run)
    if after != tree:
        o.update(failing_step="tampered", tree_after=after,
                 error=f"the snapshot changed during the freeze ({tree[:12]} -> {after[:12]})")
    _chown(adir)
    return dict(finish_outcome(st, o, t_start), command="freeze")


def _chown(path):
    """ut_freeze.sh's ``chown -R 11410:11410`` when running as root (inside a container)."""
    if not hasattr(os, "geteuid") or os.geteuid() != 0:
        return
    subprocess.run(["chown", "-R", "11410:11410", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def finish_outcome(st, o, t_start):
    """Complete ``o`` (verdict line, failing step, tracebacks, facts drift), write outcome.json, record the attempt."""
    task, log, vlog = o["task_dir"], o["logs"]["freeze_log"], o["logs"]["verify_log"]
    vtext = _read_text(vlog)
    lines = [x for x in vtext.splitlines() if x.startswith("FREEZE_VERIFY:")]
    o["verify_line"] = lines[-1] if lines else ""
    o["ok"] = (o["freeze_exit"] == 0 and o["verify_exit"] == 0 and o["verify_line"].startswith("FREEZE_VERIFY: PASS")
               and not o.get("timed_out") and o["failing_step"] != "tampered")
    status = _read_json(os.path.join(task, "freeze_status.json")) or {}
    o["step_status"] = {k: {"ok": bool((status.get(k) or {}).get("ok")),
                            "detail": str((status.get(k) or {}).get("detail", ""))[:2000]}
                        for k in STEPS if k in status}
    if not o["failing_step"]:
        if o["freeze_exit"] not in (0, None):
            o["failing_step"] = next((k for k in STEPS if not (status.get(k) or {}).get("ok")), "run")
        elif o["freeze_exit"] == 0 and not o["ok"]:
            o["failing_step"] = "verify"
    m = re.search(r"report=(\S+)", o["verify_line"])
    o["verify_report"] = m.group(1) if m else ""
    rep = _read_json(o["verify_report"]) if o["verify_report"] else None
    o["verify_errors"] = list((rep or {}).get("errors") or [])[:50]
    ranks = os.path.join(attempt_dir(st["run"], o["n"]), RANK_LOGS)
    kept = sorted(x for x in glob.glob(os.path.join(ranks, "**", "*"), recursive=True) if os.path.isfile(x))
    # MK_KEEP_RANK_LOGS keeps every pool / leg, on success too, and a pool whose failure verify_freeze / wait_ready
    # recovered from (lost rendezvous port respawn, OOM retry) leaves a traceback there. Those logs feed the
    # classification (o["tracebacks"], logs.outs -> classify texts) only when the attempt failed before any verdict
    # (RANK_LOG_STEPS: the C3 case, a pool's cause hidden by the 1500-char tail); past that, a recovered pool's
    # harness frames would block rule 6 (numerics). They are always listed under o["rank_logs"].
    merge = not o["ok"] and o["failing_step"] in RANK_LOG_STEPS
    outs = sorted(set(glob.glob(os.path.join(o["eval_dir"], "**", "*.out"), recursive=True)
                      + glob.glob(os.path.join(o["eval_dir"], "**", "rank*.log"), recursive=True)
                      + (kept if merge else [])))
    o["logs"]["outs"] = outs
    tbs, rank_tbs = [], []
    for p in [log, vlog] + outs:
        if p not in kept:
            tbs.extend(parse_tracebacks(_read_text(p), p))
    for p in kept:
        rank_tbs.extend(parse_tracebacks(_read_text(p), p))
    o["tracebacks"] = dedup_tracebacks(tbs)[:20]
    # the merged rank logs' tracebacks are never cut by the 20 above (a long freeze log may hold 20 others), so the
    # cause a 1500-char failure tail hid reaches classify and port_failed
    rank_tbs = dedup_tracebacks(rank_tbs)
    if merge:
        seen = {_tb_key(t) for t in o["tracebacks"]}
        o["tracebacks"] += [t for t in rank_tbs if _tb_key(t) not in seen][:10]
    o["rank_logs"] = {"dir": ranks, "files": [os.path.relpath(x, ranks) for x in kept],
                      "tracebacks": rank_tbs[:20], "merged": merge}
    o["error_excerpt"] = error_excerpt(_read_text(log)) + error_excerpt(vtext, 15)
    o["facts_drift"] = facts_drift(st.get("facts_ref"), task) if st.get("facts_ref") else {
        "checked": False, "reason": "no --facts-ref", "drift": [], "info": []}
    o["wall_s"] = round(_now() - t_start, 1)
    opath = os.path.join(attempt_dir(st["run"], o["n"]), "outcome.json")
    _write_json(opath, o)
    osha = _sha_file(opath)
    st = load_state(st["run"])
    st["attempts"] = [x for x in st.get("attempts", []) if x.get("n") != o["n"]] + [
        {"n": o["n"], "ok": o["ok"], "failing_step": o["failing_step"], "freeze_exit": o["freeze_exit"],
         "verify_exit": o["verify_exit"], "wall_s": o["wall_s"], "head": o.get("snapshot_head"),
         "tree": o.get("tree"), "outcome": opath, "sha256": osha}]
    st["history"].append({"at": _now(), "event": "freeze", "n": o["n"], "ok": o["ok"], "step": o["failing_step"]})
    save_state(st["run"], st)
    return {"ok": o["ok"], "n": o["n"], "outcome": os.path.join(attempt_dir(st["run"], o["n"]), "outcome.json"),
            "task_dir": task, "freeze_exit": o["freeze_exit"], "verify_exit": o["verify_exit"],
            "verify_line": o["verify_line"], "failing_step": o["failing_step"], "timed_out": o["timed_out"],
            "wall_exhausted": o["wall_exhausted"], "facts_drift": len(o["facts_drift"].get("drift") or []),
            "error_excerpt": o["error_excerpt"][-12:], "ran": True, "outcome_sha": osha, "tree": o.get("tree")}


def error_excerpt(text, n=40):
    """The last ``n`` error-looking lines of a log (rank prefixes kept)."""
    rows = [x.rstrip()[:400] for x in text.splitlines() if ERRLINE_RE.search(x)]
    return rows[-n:]


# ---------------------------------------------------------------------------
# tracebacks
# ---------------------------------------------------------------------------

def parse_tracebacks(text, source=""):
    """``[{source, header, exc_type, message, frames: [{path, line, func}]}]`` of every Python traceback in ``text``:
    ``[rankN]:`` prefixes stripped, a traceback without its header (a truncated tail) still parsed from its frames."""
    out, cur = [], None
    for raw in text.splitlines():
        line = RANK_PREFIX.sub("", raw.rstrip("\n"))
        if line.startswith("Traceback (most recent call last):"):
            if cur and cur["frames"]:
                out.append(cur)
            cur = {"source": source, "header": True, "exc_type": "", "message": "", "frames": []}
            continue
        fm = FRAME_RE.match(line)
        if fm:
            if cur is None:
                cur = {"source": source, "header": False, "exc_type": "", "message": "", "frames": []}
            cur["frames"].append({"path": fm.group("path"), "line": int(fm.group("line")),
                                  "func": fm.group("func").strip()})
            continue
        if cur is None or not cur["frames"]:
            continue
        if line[:1] in (" ", "\t") or not line.strip():
            continue
        em = EXC_RE.match(line.strip())
        if em:
            cur["exc_type"] = em.group("type").split(".")[-1]
            cur["message"] = (em.group("msg") or "")[:600]
            out.append(cur)
            cur = None
    if cur and cur["frames"]:
        out.append(cur)
    return out


def _tb_key(t):
    return (t["exc_type"], t["message"][:200], tuple((f["path"], f["line"]) for f in t["frames"][-3:]))


def dedup_tracebacks(tbs):
    seen, res = set(), []
    for t in tbs:
        k = _tb_key(t)
        if k not in seen:
            seen.add(k)
            res.append(t)
    return res


def is_framework_path(p):
    return bool(re.search(r"/(vllm|sglang)/|site-packages/|dist-packages/", p or ""))


def is_harness_path(p, roots=(), names=HARNESS_NAMES):
    """A frame in the snapshot's scripts, a vendored task file, or a file named like a harness module."""
    if not p or is_framework_path(p):
        return False
    if any(r and p.startswith(r.rstrip("/") + "/") for r in roots):
        return True
    if re.search(r"/layers/[^/]+_task/[^/]+\.py$", p):
        return True
    return os.path.basename(p) in names


# ---------------------------------------------------------------------------
# facts drift
# ---------------------------------------------------------------------------

def _facts_path(p, name):
    """``facts/<name>`` of a task dir (``p`` a ``.json`` file: that file itself when ``name`` is kv.json, else none)."""
    p = os.path.abspath(p)
    if p.endswith(".json"):
        return p if name == "kv.json" else ""
    return os.path.join(p, "facts", name)


def _facts_files(ref):
    return [x for x in (_facts_path(ref, n) for n in FACTS_FILES) if x and os.path.isfile(x)] if ref else []


def _caches(kv):
    cs = (kv or {}).get("caches")
    if isinstance(cs, dict):
        return {str(k): v for k, v in cs.items() if isinstance(v, dict)}
    out = {}
    for i, c in enumerate(cs or []):
        if isinstance(c, dict):
            out[str(c.get("key") or c.get("layer_name") or c.get("name") or i)] = c
    return out


def kv_drift(ref, new):
    """``{drift[], info[]}`` between two facts/kv.json documents: per cache key every field except DRIFT_SKIP (and
    the top-level scalars / lists), plus the set of cache keys; class names (cls, metadata_cls, spec.cls) are info."""
    drift, info = [], []
    for k in sorted(set(ref or {}) | set(new or {})):
        if k == "caches":
            continue
        a, b = (ref or {}).get(k), (new or {}).get(k)
        if a != b and not isinstance(a, dict) and not isinstance(b, dict):
            drift.append({"cache": "", "field": k, "ref": a, "new": b})
    rc, nc = _caches(ref), _caches(new)
    if sorted(rc) != sorted(nc):
        drift.append({"cache": "", "field": "cache_keys", "ref": sorted(rc), "new": sorted(nc)})
    for key in sorted(set(rc) & set(nc)):
        a, b = rc[key], nc[key]
        for f in sorted(set(a) | set(b)):
            if f in DRIFT_SKIP:
                if f in DRIFT_INFO and a.get(f) != b.get(f):
                    info.append({"cache": key, "field": f, "ref": a.get(f), "new": b.get(f)})
                continue
            if a.get(f) != b.get(f):
                drift.append({"cache": key, "field": f, "ref": a.get(f), "new": b.get(f)})
        sa, sb = (a.get("spec") or {}), (b.get("spec") or {})
        if isinstance(sa, dict) and isinstance(sb, dict) and sa.get("cls") != sb.get("cls"):
            info.append({"cache": key, "field": "spec.cls", "ref": sa.get("cls"), "new": sb.get("cls")})
    return {"drift": drift, "info": info}


# structural keys of the other facts files (DESIGN §3.3): the layer's class, call names, boundaries, argument
# structure; the step list; the checkpoint's layer cut. Paths / hashes of the checkpoint are image-local.
FACTS_STRUCT = {
    "layer.json": ("layer", "layer_index", "boundaries", "call_names", "top_keys", "step_keys", "args", "kwargs", "out",
                   "arg_roles", "boundary_args", "stream_in", "stream_out"),
    "steps.json": ("n_steps", "steps"),
    "checkpoint.json": ("layer", "keep_layers"),
}


def doc_drift(name, ref, new):
    """Drift entries ``{cache: <file>, field, ref, new}`` of the FACTS_STRUCT keys of one facts file."""
    out = []
    for k in FACTS_STRUCT.get(name, ()):
        a, b = (ref or {}).get(k), (new or {}).get(k)
        if a != b:
            out.append({"cache": name, "field": k, "ref": a, "new": b})
    return out


def facts_drift(ref, new):
    """facts drift of the task (or kv.json) ``new`` against ``ref``: kv.json per cache key (kv_drift), and, when both
    are task dirs, the structural keys of layer.json / steps.json / checkpoint.json (a file absent on either side is
    skipped and listed). ``checked`` false when either kv.json is absent."""
    rp, np_ = _facts_path(ref, "kv.json"), _facts_path(new, "kv.json")
    r, n = _read_json(rp), _read_json(np_)
    if r is None or n is None:
        return {"checked": False, "reason": f"no facts/kv.json ({rp if r is None else np_})", "drift": [], "info": [],
                "ref": rp, "new": np_}
    res = kv_drift(r, n)
    files, skipped = ["kv.json"], []
    for name in FACTS_FILES[1:]:
        fr, fn = _facts_path(ref, name), _facts_path(new, name)
        dr, dn = (_read_json(fr) if fr else None), (_read_json(fn) if fn else None)
        if dr is None or dn is None:
            skipped.append(name)
            continue
        files.append(name)
        res["drift"] += doc_drift(name, dr, dn)
    return dict(res, checked=True, ref=rp, new=np_, files=files, skipped=skipped)


def cmd_drift(a):
    return dict(facts_drift(a.ref, a.new), ok=True, command="drift")


# ---------------------------------------------------------------------------
# classify
# ---------------------------------------------------------------------------

def round_dir(run, n):
    return os.path.join(run, f"round_{n}")


def explained_drift(run, n, drift):
    """(all explained, path list) for the drift entries: ``round_<k>/drift_explained.json`` (k <= n) entries
    ``{cache, field, source: "file:line", why}`` with a source citation each."""
    have, paths = {}, []
    for k in range(int(n), 0, -1):
        p = os.path.join(round_dir(run, k), "drift_explained.json")
        doc = _read_json(p)
        if doc is None:
            continue
        paths.append(p)
        rows = doc.get("explained", doc) if isinstance(doc, dict) else doc
        for e in rows if isinstance(rows, list) else []:
            if isinstance(e, dict) and re.search(r"\S+:\d+", str(e.get("source", ""))) and str(e.get("why", "")).strip():
                have.setdefault((str(e.get("cache", "")), str(e.get("field", ""))), e)
    ok = bool(drift) and all((str(d.get("cache", "")), str(d.get("field", ""))) in have for d in drift)
    return ok, paths


SIG_TYPEERROR_RE = re.compile(r"unexpected keyword argument|required (?:positional|keyword-only) argument|"
                              r"takes \d+ positional|positional arguments? but|got multiple values|"
                              r"takes no (?:keyword )?arguments")
PAST_CAPTURE = ("smoke", "controls", "verify")


def raised_in_harness(tb, roots=(), names=HARNESS_NAMES):
    """The exception of ``tb`` was raised by harness code: its innermost frame (``<frozen ...>`` import machinery
    skipped) is a harness frame, or it is a call-signature TypeError raised by the framework callable a harness frame
    called directly."""
    frames = [f for f in tb.get("frames") or [] if not str(f.get("path", "")).startswith("<")]
    if not frames:
        return False
    if is_harness_path(frames[-1]["path"], roots, names):
        return True
    return (tb.get("exc_type") == "TypeError" and bool(SIG_TYPEERROR_RE.search(tb.get("message") or ""))
            and len(frames) >= 2 and is_harness_path(frames[-2]["path"], roots, names))


def classify(outcome, probe, *, deployed=(), roots=(), names=HARNESS_NAMES, texts=(), explained=False,
             probe_current=True):
    """Rule-based class of one attempt: ``{class, rule, evidence[], suspects{reads, files, frames}}``.

    pass: FREEZE + verify PASS, a probe of this very tree (``probe_current``) with status ok / degrade (inconclusive
    only with its reasons) and no missing name, no facts drift. An ok attempt with facts drift is harness_drift, or
    not_port ``drift_explained`` (review_required) when the porter explained every drifted field with a source
    citation instead of fixing it: an unfixed drift never ends ported. harness_drift: a framework-facing error raised
    by a harness frame, the launcher rejecting a harness-injected flag, UNKNOWN_INTERFACE, a probe block / hazard,
    facts drift. not_port: timing-only failures, infrastructure (lock timeout, OOM, HIP fault), numerics (smoke /
    controls / verify failing without a harness error, decided before the probe's degrade bits), a framework-only
    error with a clean probe. Else unknown."""
    o, pr = outcome or {}, probe or {}
    v = pr.get("verdict") or {}
    tbs = o.get("tracebacks") or []
    text = "\n".join(texts)
    sus = {"reads": [], "files": [], "frames": []}
    ev = []
    review = [False]

    def harness_frames(tb):
        return [f for f in tb.get("frames") or [] if is_harness_path(f["path"], roots, names)]

    def add_frames(tb):
        hf = harness_frames(tb)
        for f in hf[-4:]:
            sus["frames"].append(f"{f['path']}:{f['line']} in {f['func']}")
            sus["files"].append(os.path.basename(f["path"]))
        last = (tb.get("frames") or [])[-1:]
        for f in last:
            if is_framework_path(f["path"]):
                sus["frames"].append(f"{f['path']}:{f['line']} in {f['func']} (framework)")

    probe_reads = list(v.get("missing") or []) + list(v.get("guarded_missing") or [])
    sus["reads"] = probe_reads[:40] + [f"flag {x}" for x in v.get("rejected_flags") or []] + [
        json.dumps(x)[:200] for x in v.get("call_keywords") or []]
    for m in v.get("missing") or []:
        f = str(m).split(":", 1)[0]
        if f.endswith(".py"):
            sus["files"].append(f)
    drift = (o.get("facts_drift") or {}).get("drift") or []

    def done(cls, rule, extra=None):
        sus["files"] = sorted(set(sus["files"]))
        sus["frames"] = list(dict.fromkeys(sus["frames"]))[:20]
        return {"class": cls, "rule": rule, "evidence": (extra or []) + ev, "suspects": sus,
                "review_required": review[0]}

    def probe_bits(with_hazards=True):
        cf = (pr.get("config_fields") or {}).get("harness_keys_missing") or []
        cc = pr.get("capture_cli") or {}
        bits = []
        if v.get("missing"):
            bits.append(f"probe: {len(v['missing'])} names the harness needs are missing: {v['missing'][:3]}")
        if v.get("rejected_flags"):
            bits.append(f"probe: the launcher rejects harness flags {v['rejected_flags']}")
        if v.get("call_keywords"):
            bits.append(f"probe: {len(v['call_keywords'])} harness keywords not taken by the installed callables")
        if cf:
            bits.append(f"probe: harness ServerArgs keys not fields: {cf}")
        if with_hazards and v.get("unknown_interfaces"):
            bits.append(f"probe: unknown interfaces {v['unknown_interfaces']}")
        if with_hazards and v.get("hazards"):
            bits.append(f"probe: hazards {v['hazards']}")
        if v.get("status") == "block" and cc and not cc.get("ok") and cc.get("error"):
            bits.append(f"probe: capture command: {str(cc.get('error'))[:200]}")
        return bits

    def drift_ev():
        return [f"facts/{'kv.json ' + d['cache'] if not str(d['cache']).endswith('.json') else d['cache']}"
                f".{d['field']}: {str(d['ref'])[:120]!r} -> {str(d['new'])[:120]!r}" for d in drift[:10]]

    # 1. the Freeze and verify passed: only what they cannot see remains (probe, silent facts drift)
    if o.get("ok"):
        status = v.get("status")
        clean = bool(probe_current and v and not v.get("missing") and (
            status in PROBE_PASS or (status == "inconclusive" and (v.get("reasons") or v.get("inconclusive")))))
        if v.get("missing"):
            return done("harness_drift", "probe",
                        [f"probe: {len(v['missing'])} names the harness needs are missing: {v['missing'][:3]}"])
        if not clean:
            bits = probe_bits(with_hazards=False) if probe_current else []
            if bits:
                return done("harness_drift", "probe", bits)
            why = ("no probe of this attempt's tree" if not probe_current or not v else
                   f"probe status {status!r} ({'; '.join(map(str, v.get('reasons') or []))[:300] or 'no reasons'})")
            return done("unknown", "probe_unavailable", [f"FREEZE + verify PASS but {why}: PASS needs a clean "
                                                         "static probe of the frozen tree"])
        if drift:
            if explained:
                review[0] = True
                return done("not_port", "drift_explained",
                            [f"{len(drift)} facts drift entries explained by the porter as framework changes, not "
                             "fixed: review required, never ported"] + drift_ev())
            return done("harness_drift", "facts_drift", drift_ev())
        if status != "ok":
            ev.append(f"probe status {status}: {'; '.join(map(str, v.get('reasons') or []))[:300]}")
        return done("pass", "freeze_verify_pass", [o.get("verify_line", "")])
    # 2. refused / bounded before a verdict
    if o.get("failing_step") == "preset":
        return done("not_port", "preset_digest", [o.get("error", "")])
    if o.get("failing_step") == "tampered":
        return done("unknown", "tampered", [o.get("error", "")])
    if o.get("failing_step") == "wall" or o.get("wall_exhausted"):
        return done("unknown", "wall_exhausted", [o.get("error", "") or "the freeze ran into the wall cap"])
    # 3. timing only (the harness ran up to the smoke band / verify timing)
    smoke = (o.get("step_status") or {}).get("smoke") or {}
    errs = o.get("verify_errors") or []
    if o.get("failing_step") == "smoke" and smoke.get("detail"):
        parts = str(smoke["detail"]).split("; see ")[0].split("; ")
        if parts and all(TIMING_RE.search(p) for p in parts):
            return done("not_port", "timing", [f"smoke: {smoke['detail'][:400]}"])
    if o.get("freeze_exit") == 0 and o.get("failing_step") == "verify" and errs and all(
            str(e).startswith("timing") for e in errs):
        return done("not_port", "timing", [f"verify: {str(e)[:200]}" for e in errs[:3]])
    # 4. explicit harness errors (raised by a harness frame)
    for tb in tbs:
        hf = harness_frames(tb)
        if tb.get("exc_type") in DRIFT_ERRORS and hf and raised_in_harness(tb, roots, names):
            add_frames(tb)
            return done("harness_drift", f"{tb['exc_type']}_from_harness",
                        [f"{tb['exc_type']}: {tb.get('message', '')[:300]} (via {hf[-1]['path']}:{hf[-1]['line']} "
                         f"in {hf[-1]['func']})"])
    for m in UNKNOWN_IF_RE.finditer(text):
        return done("harness_drift", "unknown_interface", [m.group(0)[:400]])
    for line in text.splitlines():
        am = ARGPARSE_RE.match(RANK_PREFIX.sub("", line).strip())
        if not am:
            continue
        msg = am.group("msg")
        flags = list(dict.fromkeys(re.findall(r"--[A-Za-z0-9][\w-]*", msg)))
        if "was removed" in msg:
            flags = flags[:1]       # "--x was removed ...; use --y --z": the replacements are advice
        injected = [f for f in flags if f not in set(deployed)]
        if injected and re.search(r"was removed|unrecognized arguments|argument --|invalid choice|expected", msg):
            sus["reads"].extend(f"flag {f}" for f in injected)
            return done("harness_drift", "argparse_harness_flag",
                        [f"{am.group('prog')}: error: {msg[:300]}", f"harness-injected flags {injected}"])
    # 5. infrastructure
    tail = "\n".join("\n".join(t.splitlines()[-300:]) for t in texts)
    for rx, what in ((LOCK_TIMEOUT_RE, "gpu_lock_timeout"), (OOM_RE, "oom"), (HIP_FAULT_RE, "hip_fault")):
        m = rx.search(tail)
        if m:
            return done("not_port", f"infrastructure:{what}", [tail[max(0, m.start() - 80):m.end() + 160].strip()])
    # 6. numerics: the harness got past capture and the judges failed without any harness error (the probe's degrade
    #    bits are evidence only here: a persisting hazard must not turn a numerics failure into a port)
    harness_err = any(harness_frames(tb) for tb in tbs)
    num = []
    if o.get("failing_step") == "smoke" and re.search(r"BASELINE_NOISE max_rel_err|CORRECTNESS: FAIL",
                                                      str(smoke.get("detail", "")) + text):
        num.append(f"smoke: {str(smoke.get('detail', ''))[:300]}")
    if o.get("failing_step") == "controls":
        num.append(f"controls: {str(((o.get('step_status') or {}).get('controls') or {}).get('detail', ''))[:300]}")
    num += [f"verify: {str(e)[:200]}" for e in errs
            if re.search(r"control|correct|stub|noise|max_rel_err|mismatch", str(e), re.I)
            and not str(e).startswith("timing")][:5]
    if num and not harness_err and o.get("failing_step") in PAST_CAPTURE:
        bits = probe_bits()
        return done("not_port", "numerics", num + ([f"(probe, evidence only) {b}" for b in bits[:3]]))
    # 7. probe
    if v:
        bits = probe_bits()
        if bits:
            for tb in tbs[:1]:
                add_frames(tb)
            return done("harness_drift", "probe", bits)
    # 8. facts drift (silent)
    if drift:
        return done("harness_drift", "facts_drift", drift_ev())
    # 9. framework-only error with a clean probe
    if tbs and not harness_err and v.get("status") == "ok":
        tb = tbs[0]
        add_frames(tb)
        return done("not_port", "framework_error",
                    [f"{tb.get('exc_type')}: {tb.get('message', '')[:300]} raised in framework code, no harness frame, "
                     "probe ok"])
    for tb in tbs[:2]:
        add_frames(tb)
        ev.append(f"{tb.get('exc_type') or '?'}: {tb.get('message', '')[:300]}")
    if o.get("timed_out"):
        ev.append("the freeze hit the step timeout")
    ev.append(f"failing step {o.get('failing_step') or '?'}; FREEZE_EXIT {o.get('freeze_exit')}; "
              f"verify {o.get('verify_line') or o.get('verify_exit')}")
    return done("unknown", "no_rule")


def recorded_attempt(run, st, n, attempt=None, sha=""):
    """(k, path, outcome) of the attempt the driver itself recorded (state.json ``attempts``): ``attempt`` when given,
    else the latest k <= n. Tampered when its outcome.json no longer hashes to the recorded (or the caller's) sha256."""
    rows = [x for x in st.get("attempts") or [] if isinstance(x, dict) and isinstance(x.get("n"), int)
            and (x["n"] == attempt if attempt is not None else x["n"] <= int(n))]
    if not rows:
        if sha:
            raise Tampered(f"no recorded attempt for n={n} (attempt {attempt}) although the caller holds one")
        return None, None, None
    rec = max(rows, key=lambda x: x["n"])
    path = rec.get("outcome") or os.path.join(attempt_dir(run, rec["n"]), "outcome.json")
    got = _sha_file(path) if os.path.isfile(path) else ""
    if not rec.get("sha256") or got != rec["sha256"] or (sha and got != sha):
        raise Tampered(f"attempt_{rec['n']}/outcome.json is not the one the freeze wrote")
    return rec["n"], path, _read_json(path)


def recorded_probe(run, st, k, sha=""):
    """(path, probe, record) of the probe the driver recorded for index ``k``; Tampered when it was rewritten."""
    rec = (st.get("probes") or {}).get(str(k)) if k is not None else None
    if not rec:
        if sha:
            raise Tampered(f"no recorded probe {k} although the caller holds one")
        return None, None, None
    got = _sha_file(rec["path"]) if os.path.isfile(rec.get("path", "")) else ""
    if got != rec.get("sha256") or (sha and got != sha):
        raise Tampered(f"probe_{k}.json is not the one fw_probe wrote")
    return rec["path"], _read_json(rec["path"]), rec


def classify_attempt(run, st, n, attempt=None, outcome_sha="", probe_sha=""):
    """The rule classification of the recorded attempt for round ``n`` (see recorded_attempt) with the probe recorded
    for the same index (current only when it probed the same accepted tree)."""
    k, opath, outcome = recorded_attempt(run, st, n, attempt, outcome_sha)
    if outcome is None:
        return {"class": "unknown", "rule": "no_outcome", "evidence": ["no recorded attempt outcome.json"],
                "suspects": {"reads": [], "files": [], "frames": []}, "review_required": False,
                "attempt": None, "outcome": "", "probe": "", "probe_n": None}
    ppath, probe, prec = recorded_probe(run, st, k, probe_sha)
    current = bool(prec and prec.get("tree") and prec.get("tree") == outcome.get("tree"))
    texts = [_read_text(p) for p in [(outcome.get("logs") or {}).get("freeze_log"),
                                     (outcome.get("logs") or {}).get("verify_log")]
             + list((outcome.get("logs") or {}).get("outs") or []) if p]
    names = set(HARNESS_NAMES)
    try:
        names |= {x for x in os.listdir(scripts_dir(run)) if x.endswith(".py")}
    except OSError:
        pass
    drift = (outcome.get("facts_drift") or {}).get("drift") or []
    expl, expl_paths = explained_drift(run, n, drift)
    res = classify(outcome, probe, deployed=st.get("deployed_flags") or [],
                   roots=(scripts_dir(run), os.path.join(snap_dir(run), "e2e_workflow", "scripts"),
                          outcome.get("task_dir") or ""), names=frozenset(names), texts=texts, explained=expl,
                   probe_current=current)
    res["drift_explained"] = expl_paths if expl else []
    if expl:
        res["drift_explanations"] = explanations(expl_paths)
    res.update({"attempt": k, "outcome": opath, "outcome_sha": _sha_file(opath), "probe": ppath or "",
                "probe_n": k if ppath else None, "probe_current": current, "tree": outcome.get("tree")})
    return res


def explanations(paths):
    rows = []
    for p in paths:
        doc = _read_json(p)
        doc = doc.get("explained", doc) if isinstance(doc, dict) else doc
        rows += [dict(e, file=p) for e in doc or [] if isinstance(e, dict)] if isinstance(doc, list) else []
    return rows[:60]


def cmd_classify(a):
    st = load_state(a.run)
    run = a.run
    check_seal(run, st, a.seal)
    out = os.path.join(round_dir(run, a.n), "classification.json")
    res = classify_attempt(run, st, a.n, a.attempt, a.outcome_sha, a.probe_sha)
    res["rules_class"] = res["class"]
    if a.agent_json:
        ag = _read_json(a.agent_json)
        acls = (ag or {}).get("class")
        aev = [str(x) for x in (ag or {}).get("evidence") or [] if str(x).strip()]
        if res["class"] != "unknown":
            res["agent_ignored"] = f"rules already classified {res['class']}; the agent decides only unknown"
        elif res["rule"] in ("probe_unavailable", "tampered", "wall_exhausted", "no_outcome"):
            res["agent_ignored"] = f"rule {res['rule']}: not a matter of reading logs"
        elif acls in ("harness_drift", "not_port") and aev:
            res.update({"class": acls, "rule": f"agent:{(ag or {}).get('rule') or acls}", "classified_by": "agent",
                        "evidence": aev + res["evidence"], "agent_json": a.agent_json})
            for kk in ("reads", "files", "frames"):
                res["suspects"][kk] = list(dict.fromkeys(res["suspects"][kk] + list(
                    ((ag or {}).get("suspects") or {}).get(kk) or [])))
        else:
            res["agent_rejected"] = (f"agent class {acls!r} with {len(aev)} evidence lines: needs harness_drift or "
                                     "not_port with evidence")
    res.update({"n": a.n, "classification": out})
    _write_json(out, res)
    st = load_state(run)
    st["history"].append({"at": _now(), "event": "classify", "n": a.n, "class": res["class"], "rule": res["rule"]})
    save_state(run, st)
    return dict(res, ok=True, command="classify")


# ---------------------------------------------------------------------------
# guard
# ---------------------------------------------------------------------------

def _index_flags(snap):
    """Tracked files the snapshot's git index hides (skip-worktree ``S`` / assume-unchanged lower case); cleared."""
    r = _git(["ls-files", "-v"], cwd=snap, check=False)
    hidden = [ln[2:] for ln in r.stdout.splitlines() if len(ln) > 2 and (ln[0] == "S" or ln[0].islower())]
    if hidden:
        for flag in ("--no-skip-worktree", "--no-assume-unchanged"):    # one flag per call: git keeps only the last
            _git(["update-index", flag, "--"] + hidden, cwd=snap, check=False)
    return hidden


def cmd_guard(a):
    """The round's change = the snapshot's working tree vs the accepted tree's kept copy, both read from the files
    (the snapshot's git index, ignore files, attributes and hooks play no part). Accepted: a new accepted tree + a git
    commit (convenience history). Rejected: the working tree is restored from the kept copy. ``--dry-run``: check
    only (the porter's pre-check)."""
    import port_guard as PG
    st = load_state(a.run)
    run, snap, n = a.run, snap_dir(a.run), a.round
    check_seal(run, st, a.seal)
    base_tree = expect_tree(run, st, a.tree)
    base_m, base_d = load_tree(run, base_tree)
    rd = round_dir(run, n)
    cur_tree, cur_m = snap_tree(run)
    patch = tree_diff(base_d, base_m, snap, cur_m)
    res = PG.check(patch, st.get("scope", "harness"), PG.dir_sources(base_d, snap))
    if a.dry_run:
        return dict(res, ok=True, command="guard", dry_run=True, round=n, base_tree=base_tree)
    os.makedirs(rd, exist_ok=True)
    ppath = os.path.join(rd, "diff.patch")
    with open(ppath, "w") as fh:
        fh.write(patch)
    for rel, e in cur_m.items():
        if e["kind"] == "special":
            res["violations"].append({"rule": "special_file", "path": rel, "detail": "not a regular file / symlink"})
    hidden = _index_flags(snap)
    if hidden:
        res["violations"].append({"rule": "index_flags", "path": "", "detail":
                                  f"skip-worktree / assume-unchanged set on {hidden[:5]}: a port never hides changes"})
    head_now = _git(["rev-parse", "HEAD"], cwd=snap, check=False).stdout.strip()
    if st.get("head") and head_now and head_now != st["head"]:
        res["violations"].append({"rule": "snapshot_head", "path": "", "detail":
                                  f"the snapshot's HEAD moved ({st['head'][:12]} -> {head_now[:12]}): only the guard "
                                  "commits"})
    res["ok"] = not res["violations"]
    warn = []
    if res["ok"] and not res["empty"]:
        tree = save_tree(run, snap, cur_m)
        if tree != cur_tree:
            raise RuntimeError("accepted tree digest mismatch")
        st = load_state(run)
        st["tree"] = tree
        if st.get("head"):
            r = _git(["reset", "-q", "--soft", st["head"]], cwd=snap, check=False)
        r = _git(["add", "-A", "--force", "."], cwd=snap, check=False)
        r = r if r.returncode else _git(["commit", "-q", "--no-verify", "-m", f"round {n}"], cwd=snap, check=False)
        if r.returncode == 0:
            st["head"] = _git(["rev-parse", "HEAD"], cwd=snap, check=False).stdout.strip() or st.get("head")
        else:
            warn.append(f"git commit of round {n} failed (the accepted tree copy is the record): {r.stderr[-300:]}")
        action = "committed"
    elif res["ok"]:
        action = "empty"
        st = load_state(run)
    else:
        restore_tree(snap, base_d, base_m)
        if st.get("head"):
            _git(["reset", "-q", "--hard", st["head"]], cwd=snap, check=False)
            _git(["clean", "-fdxq", "-e", ".git"], cwd=snap, check=False)
            restore_tree(snap, base_d, base_m)
        back, _ = snap_tree(run)
        if back != base_tree:
            raise Tampered(f"the snapshot could not be restored to the accepted tree {base_tree[:12]}")
        action = "rejected"
        st = load_state(run)
    res.update({"round": n, "action": action, "diff": ppath, "head": st.get("head"), "base_tree": base_tree,
                "tree": st.get("tree"), "warnings": warn})
    _write_json(os.path.join(rd, "guard.json"), res)
    st["rounds_used"] = max(int(st.get("rounds_used", 0)), int(n))
    st["history"].append({"at": _now(), "event": "guard", "round": n, "action": action,
                          "violations": len(res["violations"])})
    save_state(run, st)
    return dict(res, ok=True, accepted=action != "rejected", command="guard",
                drift_explained=os.path.exists(os.path.join(rd, "drift_explained.json")))


# ---------------------------------------------------------------------------
# finish
# ---------------------------------------------------------------------------

LOC_RE = re.compile(r"(?P<path>[\w./+-]+\.(?:py|pyi|cpp|cc|h|hpp|cu|hip)):(?P<line>\d+(?:-\d+)?)")


def source_locations(run, framework_src=""):
    """``file:line`` citations of framework source in the porters' round notes."""
    locs = []
    for p in sorted(glob.glob(os.path.join(run, "round_*", "notes.md"))):
        for m in LOC_RE.finditer(_read_text(p, 1 << 20)):
            path = m.group("path")
            if (framework_src and framework_src in path) or re.search(r"(^|/)(vllm|sglang)/", path):
                locs.append(f"{path}:{m.group('line')}")
    return list(dict.fromkeys(locs))[:60]


def _rounds(run):
    out = []
    for p in sorted(glob.glob(os.path.join(run, "round_*")), key=lambda x: int(x.rsplit("_", 1)[1])
                    if x.rsplit("_", 1)[1].isdigit() else -1):
        if not p.rsplit("_", 1)[1].isdigit():
            continue
        c, g = _read_json(os.path.join(p, "classification.json")), _read_json(os.path.join(p, "guard.json"))
        out.append({"round": int(p.rsplit("_", 1)[1]),
                    "class": (c or {}).get("class"), "rule": (c or {}).get("rule"),
                    "classification": os.path.join(p, "classification.json") if c else "",
                    "guard": (g or {}).get("action"), "violations": len((g or {}).get("violations") or []),
                    "diff": os.path.join(p, "diff.patch") if os.path.exists(os.path.join(p, "diff.patch")) else "",
                    "notes": os.path.join(p, "notes.md") if os.path.exists(os.path.join(p, "notes.md")) else ""})
    return out


FINAL = ("ported", "port_failed")


def cmd_finish(a):
    """port_result.json. ``ported`` is re-derived here, never taken from run-dir files: the recorded attempt (``--n`` /
    ``--attempt`` / ``--outcome-sha`` from the workflow, else the last classification's) is re-classified and must be
    ``pass``, the seal must hold and the snapshot must still be the tree that attempt froze; otherwise port_failed
    (reason guard when something was tampered with, else error). A run already finished keeps its port_result.json
    unless ``--force``: the new result goes to ``port_result.rerun_<ts>.json``."""
    run = os.path.abspath(a.run)
    os.makedirs(run, exist_ok=True)
    st = _read_json(state_path(run)) or {}
    now = _now()
    rounds = _rounds(run)
    last_cls = None
    for r in reversed(rounds):
        if r["classification"]:
            last_cls = _read_json(r["classification"])
            break
    n = a.n if a.n is not None else (last_cls or {}).get("n")
    attempt = a.attempt if a.attempt is not None else (last_cls or {}).get("attempt") if a.n is None else None
    base = {"schema": RESULT_SCHEMA, "run": run, "rounds": int(st.get("rounds_used", 0)),
            "max_rounds": st.get("max_rounds"), "wall_s": round(now - float(st.get("started_epoch", now)), 1),
            "attempts": st.get("attempts", []), "per_round": rounds, "framework": st.get("framework"),
            "scope": st.get("scope"), "repo": st.get("repo"), "rev": st.get("rev_sha") or st.get("rev"),
            "facts_ref": st.get("facts_ref", ""), "finished_epoch": now}
    status, reason = a.status, a.reason or ""
    refused, cls, outcome, tampered = "", None, None, ""
    try:
        if st:
            check_seal(run, st, a.seal)
            if n is not None:
                cls = classify_attempt(run, st, n, attempt, a.outcome_sha, a.probe_sha)
                outcome = _read_json(cls["outcome"]) if cls.get("outcome") else None
            if status == "ported":
                check_snapshot(run, st, a.tree)
                if outcome and outcome.get("tree") != expect_tree(run, st, a.tree):
                    raise Tampered("the snapshot is not the tree the passing attempt froze")
    except Tampered as exc:
        tampered = str(exc)
    if cls is None:
        cls = last_cls if not tampered else None
        if cls and cls.get("outcome"):
            outcome = _read_json(cls["outcome"])
    if status == "ported":
        if tampered:
            refused = f"finish --status ported refused: {tampered}"
            status, reason = "port_failed", "guard"
        elif not cls or cls.get("class") != "pass" or not (outcome or {}).get("ok"):
            refused = (f"finish --status ported refused: the re-derived classification is "
                       f"{(cls or {}).get('class')!r} ({(cls or {}).get('rule')}) and the attempt ok is "
                       f"{(outcome or {}).get('ok')!r}")
            status, reason = "port_failed", "error"
    if status == "ported":
        import port_guard as PG
        snap = snap_dir(run)
        start = st.get("start_tree")
        sm, sd = load_tree(run, start)
        em, ed = load_tree(run, outcome["tree"])
        diff = tree_diff(sd, sm, ed, em)
        dpath = os.path.join(run, "port.diff")
        with open(dpath, "w") as fh:
            fh.write(diff)
        res = dict(base, status="ported", diff=dict(PG.stats(PG.parse_diff(diff)), path=dpath, start_tree=start,
                                                    tree=outcome["tree"], start_commit=st.get("start_commit"),
                                                    head=st.get("head")),
                   snapshot=snap, workflow_dir=os.path.join(snap, "kernel_workflow"),
                   task_dir=outcome.get("task_dir"), eval_dir=outcome.get("eval_dir"),
                   verify_report=outcome.get("verify_report"), verify_log=(outcome.get("logs") or {}).get("verify_log"),
                   verify_line=outcome.get("verify_line"), facts_drift=outcome.get("facts_drift") or {},
                   probe=cls.get("probe"), attempt=cls.get("attempt"), review_required=False,
                   classification=cls)
    else:
        if reason not in REASONS:
            reason = "error"
        if tampered and reason != "guard":
            reason, refused = "guard", refused or tampered
        o = outcome or {}
        c = cls or {}
        res = dict(base, status="port_failed", reason=reason, why=a.why or refused,
                   **{"class": c.get("class"), "rule": c.get("rule"), "evidence": c.get("evidence") or []},
                   failing_reads=(c.get("suspects") or {}).get("reads") or [],
                   suspects=c.get("suspects") or {}, tracebacks=(o.get("tracebacks") or [])[:8],
                   error_excerpt=(o.get("error_excerpt") or [])[-30:],
                   new_source_locations=source_locations(run, st.get("framework_src", "")),
                   diffs_tried=[r["diff"] for r in rounds if r["diff"]],
                   verify_errors=o.get("verify_errors") or [], verify_line=o.get("verify_line", ""),
                   verify_report=o.get("verify_report", ""), facts_drift=o.get("facts_drift") or {},
                   review_required=bool(c.get("review_required")),
                   drift_explained=c.get("drift_explained") or [], drift_explanations=c.get("drift_explanations") or [],
                   tampered=tampered,
                   snapshot=snap_dir(run) if os.path.isdir(snap_dir(run)) else "",
                   note="never hand this snapshot or task to layer_author")
    out = os.path.join(run, "port_result.json")
    if st.get("status") in FINAL and not a.force:
        out = os.path.join(run, f"port_result.rerun_{int(now * 1000)}.json")
        res = dict(res, status="port_failed", reason="error",
                   why=f"the run already finished {st['status']}: its port_result.json is kept; this rerun "
                       f"({a.status}) is recorded here only")
        _write_json(out, res)
        return {"ok": True, "command": "finish", "status": "port_failed", "reason": "error", "port_result": out,
                "kept": os.path.join(run, "port_result.json"), "review_required": False, "workflow_dir": "",
                "task_dir": "", "why": res["why"]}
    _write_json(out, res)
    if st:
        st["status"] = res["status"]
        st.setdefault("history", []).append({"at": now, "event": "finish", "status": res["status"],
                                             "reason": res.get("reason", "")})
        save_state(run, st)
    return {"ok": True, "command": "finish", "status": res["status"], "reason": res.get("reason", ""),
            "port_result": out, "review_required": bool(res.get("review_required")),
            "workflow_dir": res.get("workflow_dir", ""), "task_dir": res.get("task_dir", ""), "why": res.get("why", "")}


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def _finish_fallback(a, exc):
    """finish crashed: still leave a port_failed port_result.json (reason error) behind."""
    try:
        run = os.path.abspath(a.run)
        os.makedirs(run, exist_ok=True)
        done = (_read_json(state_path(run)) or {}).get("status") in FINAL and not getattr(a, "force", False)
        _write_json(os.path.join(run, f"port_result.rerun_{int(_now() * 1000)}.json" if done else "port_result.json"),
                    {"schema": RESULT_SCHEMA, "run": run, "status": "port_failed",
                     "reason": "guard" if isinstance(exc, Tampered) else "error",
                     "why": f"finish crashed: {type(exc).__name__}: {exc}", "requested": getattr(a, "status", ""),
                     "requested_reason": getattr(a, "reason", ""), "finished_epoch": _now(),
                     "note": "never hand this snapshot or task to layer_author"})
    except Exception:  # noqa: BLE001
        pass


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init")
    p.add_argument("--run", required=True)
    p.add_argument("--repo", required=True)
    p.add_argument("--rev", required=True)
    p.add_argument("--framework", required=True)
    p.add_argument("--preset", required=True)
    p.add_argument("--gpus", required=True)
    p.add_argument("--max-rounds", type=int, default=3)
    p.add_argument("--wall-hours", type=float, default=8.0)
    p.add_argument("--facts-ref", default="")
    p.add_argument("--framework-src", default="")
    p.add_argument("--scope", default="harness")
    p.add_argument("--cache-root", default="")
    p.add_argument("--prune-cache", default=None)
    p.add_argument("--tool-scripts", default="")
    # --seal / --tree / --outcome-sha / --probe-sha: values the workflow got back from init / guard / freeze / probe
    # and holds outside the run dir; the driver refuses (tampered) when the run dir disagrees
    def sealed(p, tree=False):
        p.add_argument("--run", required=True)
        p.add_argument("--seal", default="")
        if tree:
            p.add_argument("--tree", default="")
        return p
    sealed(sub.add_parser("budget"))
    p = sealed(sub.add_parser("probe"), tree=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--timeout-s", type=float, default=1800.0)
    p = sealed(sub.add_parser("freeze"), tree=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--timeout-s", type=float, default=3 * 3600.0)
    p = sealed(sub.add_parser("classify"))
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--attempt", type=int, default=None)
    p.add_argument("--outcome-sha", default="")
    p.add_argument("--probe-sha", default="")
    p.add_argument("--agent-json", default="")
    p = sealed(sub.add_parser("guard"), tree=True)
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--dry-run", action="store_true")
    p = sealed(sub.add_parser("finish"), tree=True)
    p.add_argument("--status", required=True, choices=("ported", "port_failed"))
    p.add_argument("--reason", default="")
    p.add_argument("--why", default="")
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--attempt", type=int, default=None)
    p.add_argument("--outcome-sha", default="")
    p.add_argument("--probe-sha", default="")
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("drift")
    p.add_argument("--ref", required=True)
    p.add_argument("--new", required=True)
    return ap


COMMANDS = {"init": cmd_init, "budget": cmd_budget, "probe": cmd_probe, "freeze": cmd_freeze,
            "classify": cmd_classify, "guard": cmd_guard, "finish": cmd_finish, "drift": cmd_drift}


def main(argv=None):
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    cmd = ""
    try:
        try:
            a = parser().parse_args(argv)
        except SystemExit as e:
            if e.code in (0, None):
                return 0
            print(json.dumps({"ok": False, "crashed": True, "error": "bad arguments (see stderr)"}))
            return 1
        cmd = a.cmd
        if getattr(a, "run", None):
            a.run = os.path.abspath(a.run)
        res = COMMANDS[a.cmd](a)
        print(json.dumps(res, default=str))
        return 0
    except Tampered as exc:
        if cmd == "finish":
            _finish_fallback(a, exc)
        print(json.dumps({"ok": False, "command": cmd, "tampered": True, "error": f"tampered: {exc}"}))
        return 0
    except Exception as exc:  # noqa: BLE001 - every crash becomes one JSON object
        if cmd == "finish":
            _finish_fallback(a, exc)
        print(json.dumps({"ok": False, "crashed": True, "command": cmd, "error": f"{type(exc).__name__}: {exc}",
                          "traceback": traceback.format_exc()[-3000:]}, default=str))
        return 1


if __name__ == "__main__":
    sys.exit(main())
