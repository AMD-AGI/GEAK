#!/usr/bin/env python3
"""Cold verify of the layer UT (stage ``ut``): selfcheck, lock, verify.  # new: cold_verify_ut.md

Only this file writes ``<task>/verdict/``. ``verify`` re-hashes the locked snapshot, copies it to a scratch dir and
runs the judge (``ut_gates.verify``) in a NEW interpreter with a clean environment; the agent's working dir, logs and
status files are never read as evidence. Exit codes: 0 ok, 1 fail (judged), 2 usage, 3 no_verdict (rerun the same
lock), 4 judge tampered, 5 inputs / env changed or already locked.
"""
from __future__ import annotations

import datetime
import fnmatch
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import traceback

sys.dont_write_bytecode = True
JUDGE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(JUDGE)
GEAK = os.path.abspath(os.path.join(LAYER, "..", "..", "..", "..", ".."))
GPU_LOCK = os.path.join(GEAK, "kernel_workflow", "scripts", "gpu_lock.sh")
MANIFEST = os.path.join(JUDGE, "manifest.json")

SCHEMA_INPUTS, SCHEMA_VERDICT = "mk.cold_inputs/1", "mk.cold_verdict/1"
EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_NO_VERDICT, EXIT_TAMPERED, EXIT_CHANGED = 0, 1, 2, 3, 4, 5
GATE_LOCK_RETRIES = 2            # no_verdict reruns of one lock (OLD layer_author.js:206)
UNSIGNED_DEV = "UNSIGNED_DEV"    # a manifest not yet signed by the user (S1.7): verdicts carry judge_signed=false
RUNTIME_FILES = ("harness_lib.py", "leg_runner.py", "overlay_setup.py", "rank_exec.py", "compare.py", "synth_ref.py",
                 "controls_rt.py", "family.py", "integrity.py", "CONSTANTS.json")
# never locked (task-relative globs): verdicts, agent notes, regenerable caches, leg scratch, tool state
LOCK_EXCLUDE = ("verdict", "verdict/*", "REPORT.md", "run/ut_result.json", "run/RETURN.json", "*.log", "*/__pycache__",
                "*/__pycache__/*", "__pycache__", "__pycache__/*", ".git", ".git/*", "cache", "cache/*", ".geak",
                ".geak/*", ".torch_ext", ".torch_ext/*", "_baseline_random*", "_cand_overlay", "_cand_overlay/*",
                "_verify_controls", "_verify_controls/*", "_verify_overlay_*", "_rank_logs", "_rank_logs/*")
LOCK_DIRS = ("mk_ut", "hooks", "facts", "reference_io", "layer_weights", "controls", "kernel_src", "baseline_overlay",
             "baseline_ref")
# the environment of the fresh interpreter: the container's launch env (image ENV + `docker run -e`, read from
# /proc/1/environ; pinned by sha at lock), then these keys of the caller, the knobs, the locked regime env and
# pythonpath. Without the launch env the child loses the deployed stack's own settings (LD_LIBRARY_PATH: torch does not
# import in w3-rb-vllm032; SGLANG_USE_AITER / HIP_FORCE_DEV_KERNARG / HSA_NO_SCRATCH_RECLAIM: different numerics).
ENV_PASS = ("PATH", "HOME", "LANG", "LC_ALL", "USER", "TMPDIR", "LD_LIBRARY_PATH")
LAUNCH_ENV_FILE = "/proc/1/environ"
KNOBS = ("MK_POOL_PARALLEL", "MK_KEEP_RANK_LOGS", "MK_KEEP_RANK_LOGS_MAX_MB", "MK_RANK_MAX_FILE_MB", "MK_PRUNE_CACHE",
         "MK_PORT_RANGE", "MK_VERIFY_SCRATCH",
         # the v4.3.0 lease wrapper's own knobs (gpu_lock.sh group:): execution only, never verdict-changing
         "KERNEL_EXTRACT_LOCK_DIR", "GEAK_GPU_RUN_TIMEOUT", "GEAK_GPU_POOL_WAIT", "GEAK_GPU_REQUIRE_IDLE",
         "GEAK_GPU_MAX_BUSY_PCT", "GEAK_GPU_MAX_VRAM_MB", "GEAK_GPU_REAP_ROOT")
# gpu_lock.sh group: kills the command after GEAK_GPU_RUN_TIMEOUT s (default 900): a cold verify runs much longer
RUN_TIMEOUT_DEFAULT = "21600"
LEASE_ENV = ("GEAK_GPU_LEASE_ACTIVE", "GEAK_GPU_LEASE_IDS", "GEAK_GPU_GROUP", "HIP_VISIBLE_DEVICES",
             "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")


# new: cold_verify_ut.md
class ColdError(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = code


# new: cold_verify_ut.md
def _now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# new: cold_verify_ut.md
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# new: cold_verify_ut.md
def _json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


# new: cold_verify_ut.md
def write_json_atomic(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, sort_keys=True, default=str)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


# new: cold_verify_ut.md
def _excluded(rel):
    return any(fnmatch.fnmatch(rel, g) for g in LOCK_EXCLUDE)


# new: cold_verify_ut.md
def tree_sha(root):
    """sorted ``relpath\\0mode\\0sha`` lines (symlinks as link text), skipping excluded names under the task."""
    lines = []
    for d, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(x for x in dirs if x != "__pycache__")
        for name in sorted(files) + [x for x in dirs if os.path.islink(os.path.join(d, x))]:
            p = os.path.join(d, name)
            rel = os.path.relpath(p, root)
            if os.path.islink(p):
                lines.append(f"{rel}\0link\0{os.readlink(p)}\n")
            elif os.path.isfile(p):
                lines.append(f"{rel}\0{oct(os.stat(p).st_mode & 0o111)}\0{sha256_file(p)}\n")
    return hashlib.sha256("".join(sorted(lines)).encode()).hexdigest()


# --------------------------------------------------------------------------------------------------------------
# selfcheck
# --------------------------------------------------------------------------------------------------------------

# new: cold_verify_ut.md
def selfcheck(manifest_path=MANIFEST, judge_dir=JUDGE):
    """(code, problems, manifest). 0 = every pinned file matches; 4 = tampered / unlisted / unsigned."""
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
    for fid, want in sorted((man.get("families") or {}).items()):
        p = os.path.join(root, "families", f"{fid}.json")
        got = sha256_file(p) if os.path.isfile(p) else "missing"
        if got != want:
            probs.append(f"JUDGE_TAMPERED: families/{fid}.json {want[:12]} != {got[:12]}")
    signed = man.get("signed")
    if not isinstance(signed, dict) or not (signed.get("by") or signed.get("status") == UNSIGNED_DEV):
        probs.append("JUDGE_TAMPERED: manifest has no signed block")
    return (EXIT_TAMPERED if probs else EXIT_OK), probs, man


# new: cold_verify_ut.md
def manifest_sha(manifest_path=MANIFEST):
    return sha256_file(manifest_path)


# new: cold_verify_ut.md
def judge_signed(man):
    return bool((man or {}).get("signed", {}).get("by")) and (man or {}).get("signed", {}).get("status") != UNSIGNED_DEV


# --------------------------------------------------------------------------------------------------------------
# lock
# --------------------------------------------------------------------------------------------------------------

# new: cold_verify_ut.md
def locked_set(task):
    """({file rel: sha}, {dir rel: tree sha}) over the task minus LOCK_EXCLUDE; LOCK_DIRS hashed as trees."""
    files, dirs = {}, {}
    for d, subdirs, names in os.walk(task, followlinks=False):
        rel_d = os.path.relpath(d, task)
        keep = []
        for s in sorted(subdirs):
            rel = os.path.normpath(os.path.join(rel_d, s))
            if _excluded(rel):
                continue
            if rel in LOCK_DIRS:
                dirs[rel] = tree_sha(os.path.join(task, rel))
                continue
            keep.append(s)
        subdirs[:] = keep
        for n in sorted(names):
            rel = os.path.normpath(os.path.join(rel_d, n))
            if not _excluded(rel):
                p = os.path.join(task, rel)
                files[rel] = f"link:{os.readlink(p)}" if os.path.islink(p) else sha256_file(p)
    return files, dirs


# new: cold_verify_ut.md
def _snapshot(task, dest, files, dirs):
    """hard-link farm of the locked set (copy across devices), files read-only; kernel_src stays readable."""
    def put(src, dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.islink(src):
            os.symlink(os.readlink(src), dst)
            return
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    for rel in files:
        put(os.path.join(task, rel), os.path.join(dest, rel))
    for rel in dirs:
        os.makedirs(os.path.join(dest, rel), exist_ok=True)
        for d, subdirs, names in os.walk(os.path.join(task, rel), followlinks=False):
            subdirs[:] = [s for s in subdirs if s != "__pycache__"]
            for n in names + [s for s in subdirs if os.path.islink(os.path.join(d, s))]:
                src = os.path.join(d, n)
                put(src, os.path.join(dest, os.path.relpath(src, task)))
    for d, _, names in os.walk(dest):
        for n in names:
            p = os.path.join(d, n)
            if not os.path.islink(p):
                os.chmod(p, os.stat(p).st_mode & ~0o222 | 0o444)


# new: cold_verify_ut.md
def _snapshot_sets(snap):
    """The snapshot re-hashed with the same rules as ``locked_set`` (every file in it is locked)."""
    return locked_set(snap)


# new: cold_verify_ut.md
def environment(meta, gpu_ids):
    reg = meta.get("regime") or {}
    fw = meta.get("framework") or {}
    return {"image_digest": os.environ.get("IMAGE_DIGEST") or fw.get("image_digest"),
            "framework_commit": fw.get("commit"), "framework_name": fw.get("name") or reg.get("framework"),
            "gfx": meta.get("gfx"), "gpu_ids": str(gpu_ids), "tp": int(meta.get("tp") or 1),
            "regime_env": {str(k): str(v) for k, v in (reg.get("env") or {}).items()},
            "pythonpath": os.environ.get("PYTHONPATH", ""),
            "launch_env_sha": launch_env_sha(launch_env())}


# new: UT8 (MKUT8 B-1): the container's launch environment (not the agent's shell)
def launch_env(path=None):
    """{key: value} of the container's PID 1 environment, or None when unreadable (host / CPU tests).
    MK_LAUNCH_ENV_FILE (tests) is honoured only where /proc/1/environ is unreadable: in a container it cannot inject."""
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


# new: UT8 (MKUT8 B-1): values never leave the container; only their hash is recorded
def launch_env_sha(env):
    if env is None:
        return None
    return hashlib.sha256(json.dumps(env, sort_keys=True).encode()).hexdigest()


# new: cold_verify_ut.md
def _external(task):
    ck = _json(os.path.join(task, "facts", "checkpoint.json"), {}) or {}
    pick = {k: ck.get(k) for k in ("path", "pruned_path", "index_sha256", "shards", "key", "cache_key") if k in ck}
    return {"checkpoint": dict(pick, sha=sha256_file(os.path.join(task, "facts", "checkpoint.json")))} if ck else {}


# new: cold_verify_ut.md
def lock(task, gpu_ids, *, static_check=None, hook_imports=None):
    """Write verdict/ut.inputs.json + verdict/ut.snapshot/. ``static_check(task, meta) -> list[str]`` and
    ``hook_imports(task) -> list[rel]`` are injected by the CLI (ut_gates.run_static, family.hook_task_imports)."""
    task = os.path.abspath(task)
    vdir = os.path.join(task, "verdict")
    if os.path.exists(os.path.join(vdir, "ut.inputs.json")):
        raise ColdError(EXIT_CHANGED, "ALREADY_LOCKED: verdict/ut.inputs.json exists; a deliberate re-freeze removes "
                                      "verdict/ first (never overwritten silently)")
    code, probs, man = selfcheck()
    if code:
        raise ColdError(code, "; ".join(probs))
    meta = _json(os.path.join(task, "meta.json"))
    if not isinstance(meta, dict):
        raise ColdError(EXIT_FAIL, "lock: meta.json missing or unreadable")
    st = _json(os.path.join(task, "run", "freeze_status.json"), {}) or {}
    need = ("capture", "generate", "smoke", "controls", "static")
    bad = [s for s in need if not (st.get(s) or {}).get("ok")]
    if bad:
        raise ColdError(EXIT_FAIL, f"lock: mkut run steps not ok: {bad} (run/freeze_status.json)")
    files, dirs = locked_set(task)
    if hook_imports is not None:
        unlocked = [r for r in hook_imports(task) if r not in files and not any(
            r == d or r.startswith(d + "/") for d in dirs)]
        if unlocked:
            raise ColdError(EXIT_FAIL, f"lock: hooks import {unlocked} which is not locked (U-L7)")
    if static_check is not None:
        sp = static_check(task, meta)
        if sp:
            raise ColdError(EXIT_FAIL, "lock: static gates fail (a static FAIL is never locked): " + "; ".join(sp[:8]))
    snap = os.path.join(vdir, "ut.snapshot")
    shutil.rmtree(snap, ignore_errors=True)
    os.makedirs(vdir, exist_ok=True)
    _snapshot(task, snap, files, dirs)
    inputs = {"schema": SCHEMA_INPUTS, "stage": "ut", "judge_manifest_sha": manifest_sha(), "files": files,
              "dirs": dirs, "external": _external(task), "env": environment(meta, gpu_ids), "upstream": {},
              "locked_at": _now(), "host": socket.gethostname(), "judge_signed": judge_signed(man)}
    write_json_atomic(os.path.join(vdir, "ut.inputs.json"), inputs)
    return inputs


# --------------------------------------------------------------------------------------------------------------
# verify
# --------------------------------------------------------------------------------------------------------------

# new: cold_verify_ut.md
def check_inputs(task, inputs):
    """problems (exit 5) of the snapshot vs the lock record."""
    snap = os.path.join(task, "verdict", "ut.snapshot")
    if not os.path.isdir(snap):
        return ["INPUTS_CHANGED: verdict/ut.snapshot missing"]
    files, dirs = _snapshot_sets(snap)
    probs = []
    for kind, want, got in (("file", inputs.get("files") or {}, files), ("dir", inputs.get("dirs") or {}, dirs)):
        for rel in sorted(set(want) | set(got)):
            if want.get(rel) != got.get(rel):
                probs.append(f"INPUTS_CHANGED: {kind} {rel} {str(want.get(rel))[:12]} != {str(got.get(rel))[:12]}")
    ck = (inputs.get("external") or {}).get("checkpoint")
    if ck and ck.get("sha") != sha256_file(os.path.join(snap, "facts", "checkpoint.json")):
        probs.append("INPUTS_CHANGED: facts/checkpoint.json (external checkpoint record)")
    return probs


# new: cold_verify_ut.md
def check_env(inputs, gpu_ids):
    env = inputs.get("env") or {}
    probs = []
    dig = os.environ.get("IMAGE_DIGEST")
    if env.get("image_digest") and dig and dig != env["image_digest"]:
        probs.append(f"ENV_CHANGED: IMAGE_DIGEST {dig[:19]} != locked {env['image_digest'][:19]}")
    if str(gpu_ids) and env.get("gpu_ids") and sorted(str(gpu_ids).split(",")) != sorted(env["gpu_ids"].split(",")):
        probs.append(f"ENV_CHANGED: gpu ids {gpu_ids} != locked {env['gpu_ids']} (re-lock on the new TP group)")
    if os.environ.get("PYTHONPATH", "") != env.get("pythonpath", ""):
        probs.append("ENV_CHANGED: PYTHONPATH differs from the lock")
    if "launch_env_sha" in env and launch_env_sha(launch_env()) != env["launch_env_sha"]:
        probs.append("ENV_CHANGED: the container launch env (/proc/1/environ) differs from the lock (re-lock in the "
                     "task's container)")
    return probs


# new: cold_verify_ut.md
def child_env(inputs, gpu_ids):
    env = dict(launch_env() or {}) if "launch_env_sha" in (inputs.get("env") or {}) else {}
    env.update({k: os.environ[k] for k in ENV_PASS + KNOBS if k in os.environ})
    env.update((inputs.get("env") or {}).get("regime_env") or {})
    for k in LEASE_ENV:
        if k in os.environ:
            env[k] = os.environ[k]
    env["HIP_VISIBLE_DEVICES"] = str(gpu_ids)
    if (inputs.get("env") or {}).get("pythonpath"):
        env["PYTHONPATH"] = inputs["env"]["pythonpath"]
    if os.environ.get("IMAGE_DIGEST"):
        env["IMAGE_DIGEST"] = os.environ["IMAGE_DIGEST"]
    env.setdefault("GEAK_GPU_RUN_TIMEOUT", RUN_TIMEOUT_DEFAULT)
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONSAFEPATH="1", MK_COLD_VERIFY="1")
    return env


# new: cold_verify_ut.md
def _last_verdict(vdir):
    return _json(os.path.join(vdir, "ut.json"))


# new: cold_verify_ut.md
def _no_verdict_count(vdir):
    return len([n for n in os.listdir(vdir) if n.startswith("ut.no_verdict.")]) if os.path.isdir(vdir) else 0


# new: cold_verify_ut.md
def verify(task, gpu_ids, *, static_only=False, runner=None, lease=True):
    """The cold verify; returns (exit code, verdict dict). ``runner(cmd, env, cwd) -> (rc, stdout)`` is injectable."""
    task = os.path.abspath(task)
    vdir = os.path.join(task, "verdict")
    started, t0 = _now(), time.time()
    code, probs, man = selfcheck()
    if code:
        raise ColdError(code, "; ".join(probs))
    inputs = _json(os.path.join(vdir, "ut.inputs.json"))
    if not isinstance(inputs, dict) or inputs.get("schema") != SCHEMA_INPUTS:
        raise ColdError(EXIT_FAIL, "verify: not locked (run `mkut.py lock ut` first)")
    if inputs.get("judge_manifest_sha") != manifest_sha():
        raise ColdError(EXIT_CHANGED, "INPUTS_CHANGED: the judge manifest changed since the lock (re-lock)")
    probs = check_inputs(task, inputs) + check_env(inputs, gpu_ids)
    if probs:
        raise ColdError(EXIT_CHANGED, "; ".join(probs[:12]))
    inputs_sha = sha256_file(os.path.join(vdir, "ut.inputs.json"))
    last = _last_verdict(vdir)
    if not static_only and last and last.get("inputs_sha") == inputs_sha and not last.get("ok") \
            and not last.get("no_verdict"):
        raise ColdError(EXIT_FAIL, "ALREADY_JUDGED: this lock was judged FAIL; fix the method, re-freeze and re-lock "
                                   "(a judged FAIL is never re-verified)")
    if not static_only and last and last.get("inputs_sha") == inputs_sha and last.get("ok"):
        raise ColdError(EXIT_OK, "ALREADY_PASSED: verdict/ut.json is ok for this lock")
    if not static_only and _no_verdict_count(vdir) > GATE_LOCK_RETRIES:
        raise ColdError(EXIT_NO_VERDICT, f"no_verdict limit: {_no_verdict_count(vdir)} no_verdict runs on this lock "
                                         f"(> {GATE_LOCK_RETRIES} reruns): stop and report")
    base = os.environ.get("MK_VERIFY_SCRATCH") or tempfile.gettempdir()
    os.makedirs(base, exist_ok=True)
    scratch = tempfile.mkdtemp(prefix="mkut_verify_", dir=base)
    work = os.path.join(scratch, "task")
    try:
        shutil.copytree(os.path.join(vdir, "ut.snapshot"), work, symlinks=True)
        for d, dirs, names in os.walk(work):
            for n in dirs + names:
                p = os.path.join(d, n)
                if not os.path.islink(p):
                    os.chmod(p, os.stat(p).st_mode | 0o200)
        out = os.path.join(scratch, "body.json")
        cmd = [sys.executable, "-B", os.path.join(JUDGE, "cold_verify.py"), "_run", "ut", "--task", work,
               "--gpu-ids", str(gpu_ids), "--out", out] + (["--static-only"] if static_only else [])
        if lease and not static_only and os.environ.get("GEAK_GPU_LEASE_ACTIVE") != "1":
            cmd = ["bash", GPU_LOCK, f"group:{gpu_ids}", "--"] + cmd
        env = child_env(inputs, gpu_ids)
        rc, text = (runner or _run_cmd)(cmd, env, work)
        body = _json(out)
        if not isinstance(body, dict):
            body = {"ok": False, "problems": [], "warnings": [], "no_verdict": False, "judge_error": True,
                    "traceback": f"judge child exit {rc}, no body; output tail:\n{text[-4000:]}"}
            nv = _lock_no_verdict(rc, text)
            if nv:
                body.update(no_verdict=True, no_verdict_reason=nv, judge_error=False, traceback=None)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    verdict = dict(body, schema=SCHEMA_VERDICT, stage="ut", inputs_sha=inputs_sha, judge_manifest_sha=manifest_sha(),
                   judge_signed=judge_signed(man), started=started, seconds=round(time.time() - t0, 1),
                   host=socket.gethostname(), gpu_ids=str(gpu_ids))
    verdict["ok"] = bool(not verdict.get("problems") and not verdict.get("no_verdict")
                         and not verdict.get("judge_error"))
    n_err = len(verdict.get("problems") or [])
    verdict.setdefault("compat", {})["freeze_verify_line"] = f"FREEZE_VERIFY: {'PASS' if verdict['ok'] else 'FAIL'} ({n_err} errors)"
    if static_only:
        write_json_atomic(os.path.join(vdir, "ut.static.json"), verdict)
        return (EXIT_OK if verdict["ok"] else EXIT_FAIL), verdict
    if verdict.get("no_verdict"):
        write_json_atomic(os.path.join(vdir, f"ut.no_verdict.{_no_verdict_count(vdir) + 1}.json"), verdict)
        return EXIT_NO_VERDICT, verdict
    write_json_atomic(os.path.join(vdir, "ut.json"), verdict)
    _write_run_files(task, verdict)
    return (EXIT_OK if verdict["ok"] else EXIT_FAIL), verdict


# new: cold_verify_ut.md
def _lock_no_verdict(rc, text):
    """The GPU-lock half of the closed no_verdict list: the wrapper timed out and the judge never printed a line."""
    import re
    lock_re = re.compile(r"ERROR: (Failed to acquire GPU \S+ lock after|no free\+idle GPU in pool|GPU \S+ still shows "
                         r"foreign work after)|GPU_GROUP: FAIL|gpu_lease.*(timeout|timed out)", re.I)
    if rc != 0 and lock_re.search(text or "") and "MKUT_JUDGE:" not in (text or ""):
        return "GPU lock timeout without a verdict line"
    return None


# new: cold_verify_ut.md
def _run_cmd(cmd, env, cwd):
    p = subprocess.run(cmd, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    sys.stdout.write(p.stdout[-20000:])
    return p.returncode, p.stdout


# new: cold_verify_ut.md
def _write_run_files(task, verdict):
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    tp = int(meta.get("tp") or 1)
    vsha = sha256_file(os.path.join(task, "verdict", "ut.json"))
    status = "frozen" if verdict["ok"] else "freeze_failed"
    probs = verdict.get("problems") or []
    write_json_atomic(os.path.join(task, "run", "ut_result.json"), {
        "schema": "mk.layer_ut_result/2", "status": status, "level": "L4", "layer_kind": meta.get("layer_kind"),
        "required_gpu_count": tp, "ut_mode": meta.get("ut_mode"), "input_source": meta.get("input_source"),
        "failed_step": None if verdict["ok"] else ((probs[0] or {}).get("gate") if probs else "verify"),
        "verdicts": {"verify_ut": {"ok": verdict["ok"], "problems": len(probs),
                                   "line": verdict["compat"]["freeze_verify_line"]}},
        "verdict_sha": vsha, "judge_signed": verdict.get("judge_signed")})
    write_json_atomic(os.path.join(task, "run", "RETURN.json"), {
        "status": status, "required_gpu_count": tp, "verdict": "verdict/ut.json", "verdict_sha": vsha})


# --------------------------------------------------------------------------------------------------------------
# the fresh-interpreter child
# --------------------------------------------------------------------------------------------------------------

# new: cold_verify_ut.md
def _child(task, gpu_ids, out, static_only):
    sys.path.insert(0, JUDGE)
    print("MKUT_JUDGE: start", flush=True)
    try:
        import ut_gates
        body = ut_gates.verify(task, gpu_ids=gpu_ids, static_only=static_only)
    except Exception:  # noqa: BLE001 -- a traceback inside judge/ is a JUDGE_BUG, never a verdict
        body = {"ok": False, "problems": [], "warnings": [], "no_verdict": False, "judge_error": True,
                "traceback": traceback.format_exc()[-8000:]}
    write_json_atomic(out, body)
    print("MKUT_JUDGE: done " + json.dumps({k: body.get(k) for k in ("ok", "no_verdict", "judge_error")}), flush=True)
    return 0


# new: cold_verify_ut.md
def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selfcheck")
    for name in ("lock", "verify", "_run"):
        p = sub.add_parser(name)
        p.add_argument("stage", choices=["ut"])
        p.add_argument("--task", required=True)
        p.add_argument("--gpu-ids", required=True)
        if name != "lock":
            p.add_argument("--static-only", action="store_true")
        if name == "_run":
            p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "_run":
        return _child(os.path.abspath(a.task), a.gpu_ids, a.out, a.static_only)
    if a.cmd == "selfcheck":
        code, probs, _ = selfcheck()
        print("\n".join(probs) or "SELFCHECK: OK")
        return code
    try:
        if a.cmd == "lock":
            inputs = lock(a.task, a.gpu_ids)
            print(f"LOCKED: {len(inputs['files'])} files, {len(inputs['dirs'])} dirs")
            return EXIT_OK
        code, v = verify(a.task, a.gpu_ids, static_only=a.static_only)
    except ColdError as e:
        print(f"MKUT_ERROR: {e}")
        return e.code
    print(v["compat"]["freeze_verify_line"])
    print("MKUT_VERDICT: " + json.dumps({"ok": v["ok"], "problems": len(v.get("problems") or []),
                                         "no_verdict": bool(v.get("no_verdict")),
                                         "path": os.path.join(os.path.abspath(a.task), "verdict", "ut.json")}))
    return code


if __name__ == "__main__":
    sys.exit(main())
