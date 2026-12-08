"""Code-level repair: the GEAK overlay, the patch library, the agent hook and the patch records.

The source repo is never written. The overlay ``<run>/geak_overlay`` is

* ``copy`` (default): ``git archive HEAD`` of the source extracted there, then a private ``git init`` + base commit
  (nothing is written to the source's ``.git``);
* ``worktree``: ``git worktree add --detach <overlay> HEAD`` (adds a worktree entry to the source's ``.git``).

Each code repair stages the overlay's changes, saves the diff (paths relative to the repo root, so ``git apply``
works in the source) as ``<run>/harness_patches/NNNN-<signature>.patch`` and commits it in the overlay, so the
next patch is incremental. ``patches.json`` holds per patch: id, file, signature, source (``patch_lib:<file>`` or
``agent``), evidence excerpt, changed files, the attempt, and the verification result (``pending`` until the next
attempt tells: ``passed`` / ``failed``). Apply the series in order: ``git apply harness_patches/0*.patch``.

The patch library is a dir of ``*.patch`` files with a signature index: ``index.json``
(``{"patches": [{"file", "signatures": [...], "evidence": "<optional regex>", "description"}]}``), or the
``patches.json`` of an earlier run's ``harness_patches`` (so a run's patches are a library for the next run), or,
without either, the file name ``NNNN-<signature>.patch`` / ``<signature>__<anything>.patch``.
"""

from __future__ import annotations

import io
import os
import re
import shlex
import subprocess
import tarfile
import time

from . import SCHEMA_PATCHES
from .util import now_iso, read_json, write_json, write_text

GIT_ID = ["-c", "user.name=freeze_docker", "-c", "user.email=freeze_docker@localhost", "-c", "commit.gpgsign=false"]
EXCLUDES = ("__pycache__/", "*.pyc", "*.pyo", ".torch_ext/", ".pytest_cache/")


def git(repo, *args, check=True, input=None):
    r = subprocess.run(["git", "-C", repo] + GIT_ID + list(args), capture_output=True, input=input, check=False)
    if check and r.returncode:
        raise RuntimeError(f"git {' '.join(args)} in {repo}: rc={r.returncode}: "
                           f"{r.stderr.decode('utf-8', 'replace')[-800:]}")
    return r


def _safe_sig(sig):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", sig)[:60]


class Overlay:
    def __init__(self, run_dir, source_repo, mode="copy"):
        self.path = os.path.join(os.path.abspath(run_dir), "geak_overlay")
        self.source = os.path.abspath(source_repo)
        self.mode = mode
        if mode not in ("copy", "worktree"):
            raise ValueError(f"overlay mode {mode!r}")

    def exists(self):
        return os.path.isdir(os.path.join(self.path, "kernel_workflow"))

    def create(self):
        """Build the overlay (idempotent); ``{"path", "mode", "source_head", "base"}``."""
        head = git(self.source, "rev-parse", "HEAD").stdout.decode().strip()
        if not self.exists():
            if self.mode == "worktree":
                git(self.source, "worktree", "add", "--detach", self.path, "HEAD")
            else:
                os.makedirs(self.path, exist_ok=True)
                data = git(self.source, "archive", "--format=tar", "HEAD").stdout
                with tarfile.open(fileobj=io.BytesIO(data)) as tf:
                    tf.extractall(self.path, filter="tar") if hasattr(tarfile, "tar_filter") else tf.extractall(self.path)
                git(self.path, "init", "-q")
                git(self.path, "add", "-A")
                git(self.path, "commit", "-q", "-m", f"freeze_docker overlay base: {self.source} @ {head}")
            excl = os.path.join(git(self.path, "rev-parse", "--git-path", "info/exclude").stdout.decode().strip())
            excl = excl if os.path.isabs(excl) else os.path.join(self.path, excl)
            os.makedirs(os.path.dirname(excl), exist_ok=True)
            with open(excl, "a") as fh:
                fh.write("\n".join(EXCLUDES) + "\n")
        base = git(self.path, "rev-parse", "HEAD").stdout.decode().strip()
        return {"path": self.path, "mode": self.mode, "source": self.source, "source_head": head, "base": base}

    def staged_diff(self):
        """``(diff text, changed files)`` of the overlay's uncommitted changes (staged first)."""
        git(self.path, "add", "-A")
        diff = git(self.path, "diff", "--cached", "--binary", "HEAD").stdout.decode("utf-8", "replace")
        files = [f for f in git(self.path, "diff", "--cached", "--name-only", "HEAD").stdout.decode().splitlines() if f]
        return diff, files

    def commit(self, msg):
        git(self.path, "commit", "-q", "--allow-empty", "-m", msg)

    def discard(self):
        git(self.path, "reset", "-q", "--hard", "HEAD")
        git(self.path, "clean", "-qfd")

    def apply(self, patch_file):
        """``git apply`` a patch into the overlay (checked first); ``(ok, message)``."""
        r = git(self.path, "apply", "--check", os.path.abspath(patch_file), check=False)
        if r.returncode:
            return False, r.stderr.decode("utf-8", "replace").strip()[-500:]
        git(self.path, "apply", os.path.abspath(patch_file))
        return True, "applied"


class PatchRecorder:
    def __init__(self, run_dir):
        self.dir = os.path.join(os.path.abspath(run_dir), "harness_patches")
        self.index = os.path.join(self.dir, "patches.json")

    def load(self):
        return read_json(self.index, None) or {"schema": SCHEMA_PATCHES, "patches": []}

    def record(self, signature, evidence, diff, files, source, attempt, overlay_info=None):
        data = self.load()
        if overlay_info:
            data.update(source_repo=overlay_info.get("source"), source_head=overlay_info.get("source_head"),
                        overlay=overlay_info.get("path"))
        n = len(data["patches"]) + 1
        name = f"{n:04d}-{_safe_sig(signature)}.patch"
        write_text(os.path.join(self.dir, name), diff)
        entry = {"id": n, "file": name, "signature": signature, "source": source, "attempt": attempt,
                 "evidence": evidence, "changed_files": files, "created": now_iso(),
                 "verification": {"status": "pending"}}
        data["patches"].append(entry)
        write_json(self.index, data)
        return entry

    def verify(self, pid, status, detail, attempt=None):
        data = self.load()
        for e in data["patches"]:
            if e["id"] == pid:
                e["verification"] = {"status": status, "detail": detail, "attempt": attempt, "at": now_iso()}
        write_json(self.index, data)

    def pending(self):
        return [e for e in self.load()["patches"] if (e.get("verification") or {}).get("status") == "pending"]


class PatchLibrary:
    def __init__(self, path):
        self.path = os.path.abspath(path) if path else ""

    def entries(self):
        if not self.path or not os.path.isdir(self.path):
            return []
        idx = read_json(os.path.join(self.path, "index.json"), None)
        if idx is None:
            idx = read_json(os.path.join(self.path, "patches.json"), None)
        if idx is not None:
            out = []
            for e in idx.get("patches") or []:
                sigs = e.get("signatures") or ([e["signature"]] if e.get("signature") else [])
                if e.get("file"):
                    out.append({"file": os.path.join(self.path, e["file"]), "signatures": sigs,
                                "evidence": e.get("evidence_regex") or (e.get("evidence") if "signatures" in e else None),
                                "description": e.get("description", "")})
            return out
        out = []
        for f in sorted(os.listdir(self.path)):
            if not f.endswith(".patch"):
                continue
            m = re.match(r"^\d{4}-(.+)\.patch$", f) or re.match(r"^(.+?)__.*\.patch$", f)
            if m:
                out.append({"file": os.path.join(self.path, f), "signatures": [m.group(1)], "evidence": None,
                            "description": ""})
        return out

    def candidates(self, sig_id, text=""):
        """Library patches indexed under ``sig_id`` whose optional evidence regex occurs in ``text``."""
        out = []
        for e in self.entries():
            if sig_id not in e["signatures"] and "*" not in e["signatures"]:
                continue
            rx = e.get("evidence")
            if rx:
                try:
                    if not re.search(rx, text or "", re.M):
                        continue
                except re.error:
                    continue
            out.append(e)
        return out


AGENT_PROMPT = """You are repairing the GEAK layer-freeze harness (kernel_workflow/layer) inside an overlay copy.

A freeze attempt driven by freeze_docker failed. Fix the harness code defect behind it, in the overlay only.

- signature: {sig} (owner {owner}): {description}
- failed phase / step: {phase} / {step}
- overlay (edit files here only; paths relative to it are the repo's): {overlay}
- task dir (read only, never edit freeze_spec.json or the vendored files): {task}
- logs: {logs}
- attempt: {attempt}; earlier repairs: {history}

Evidence:
```
{evidence}
```

Rules: make the smallest fix in the harness source under {overlay}/kernel_workflow (no test relaxing, no tolerance
widening, no bypassing a check); keep the existing CPU tests passing (`python3 -m pytest -q
kernel_workflow/layer/tests/<related files>` from {overlay}); do not run GPU work outside
kernel_workflow/scripts/gpu_lock.sh; do not commit, push or touch any other directory. When done, print one line
`FREEZE_DOCKER_AGENT: {{"fixed": true|false, "summary": "..."}}`. freeze_docker records your diff as a patch and
re-runs the freeze from scaffold to verify it.
"""


def run_agent(cmd, prompt, overlay_path, log_path, timeout_s, extra_env=None):
    """Run the agent hook ``cmd`` (shell text, e.g. ``claude -p``) with the prompt on stdin, cwd = overlay, in its
    own process group (killed on timeout). ``{"rc", "seconds", "timed_out", "log", "prompt_file"}``."""
    prompt_file = log_path[:-4] + ".prompt.md" if log_path.endswith(".log") else log_path + ".prompt.md"
    write_text(prompt_file, prompt)
    env = dict(os.environ)
    env.update({"FREEZE_DOCKER_PROMPT_FILE": prompt_file, "FREEZE_DOCKER_OVERLAY": overlay_path})
    env.update(extra_env or {})
    t0 = time.monotonic()
    with open(prompt_file, "rb") as fin, open(log_path, "ab") as fout:
        proc = subprocess.Popen(["bash", "-c", cmd], cwd=overlay_path, stdin=fin, stdout=fout,
                                stderr=subprocess.STDOUT, start_new_session=True, env=env)
        try:
            rc = proc.wait(timeout=timeout_s)
            timed_out = False
        except subprocess.TimeoutExpired:
            import signal
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(proc.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    proc.wait(timeout=10)
                    break
                except subprocess.TimeoutExpired:
                    continue
            rc, timed_out = proc.returncode, True
    return {"rc": rc, "seconds": round(time.monotonic() - t0, 1), "timed_out": timed_out, "log": log_path,
            "prompt_file": prompt_file, "cmd": cmd if len(cmd) < 200 else shlex.split(cmd)[0] + " ..."}
