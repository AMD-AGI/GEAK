"""Integrity of a frozen layer task (vendored into ``<task>/mk_ut/integrity.py``).

``meta.integrity`` maps a task-relative path (file or dir) to its sha256: ``mk_ut/rank_exec.py``, ``layer_hooks.py``,
``hooks``, ``cases.json``, ``facts``, ``reference_io``, ``layer_weights`` ... (OLD: task-root file names such as
``mp_harness.py`` / ``cases.py``). ``verify_integrity`` is the OLD rule unchanged: every pinned path must exist and
hash to its recorded value; ``kernel_src/`` (the optimizer workspace) can never be pinned.

Hashes:
  ``sha256_file`` / ``sha256_tree`` / ``sha256_path``  OLD (mp_harness) -- what ``meta.integrity`` records.
  ``tree_sha``                                         new (cold verify, ``meta.judge.mk_ut_sha``): sorted
                                                       ``relpath\\0mode\\0sha256\\n`` lines, symlinks as link text.
``pin`` writes ``meta.integrity``; ``snapshot`` builds the read-only hard-link farm cold verify judges from.
Stdlib only.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import time


# from: kernel_workflow/layer/scripts/mp_harness.py:_write_json:1264 @044c6464
def _write_json(path, obj):
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, default=str)
    os.replace(tmp, path)


# from: kernel_workflow/layer/scripts/mp_harness.py:sha256_file:1930 @044c6464
def sha256_file(path):
    hsh = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            hsh.update(chunk)
    return hsh.hexdigest()


# from: kernel_workflow/layer/scripts/mp_harness.py:_tree_files:1938 @044c6464
def _tree_files(root):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in ("__pycache__", "build"))
        for name in sorted(filenames):
            if not name.endswith((".pyc", ".so", ".o")):
                yield os.path.join(dirpath, name)


# from: kernel_workflow/layer/scripts/mp_harness.py:sha256_tree:1946 @044c6464
def sha256_tree(root):
    hsh = hashlib.sha256()
    for path in _tree_files(root):
        hsh.update(os.path.relpath(path, root).encode() + b"\0")
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                hsh.update(chunk)
    return hsh.hexdigest()


# from: kernel_workflow/layer/scripts/mp_harness.py:_stat_sig:1956 @044c6464
def _stat_sig(path):
    paths = list(_tree_files(path)) if os.path.isdir(path) else [path]
    sig = []
    for p in paths:
        st = os.stat(p)
        sig.append([os.path.relpath(p, path) if p != path else "", st.st_size, st.st_mtime_ns,
                    st.st_ctime_ns, st.st_ino])
    return sig


# from: kernel_workflow/layer/scripts/mp_harness.py:_hash_cache_dir:1966 @044c6464
def _hash_cache_dir():
    return os.environ.get("MK_HASH_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "mk_sha256")


# from: kernel_workflow/layer/scripts/mp_harness.py:HASH_CACHE_MIN_BYTES:1970 @044c6464
HASH_CACHE_MIN_BYTES = 16 << 20
# A file modified this close to (or after) the cache entry was written may change again within the
# filesystem's timestamp granularity without changing its stat -- always rehash it (git's "racy" rule).
_RACY_NS = 2_000_000_000


# from: kernel_workflow/layer/scripts/mp_harness.py:sha256_path:1976 @044c6464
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


# from: kernel_workflow/layer/scripts/mp_harness.py:verify_integrity:2003 @044c6464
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


# ---------------------------------------------------------------------------------------------------------
# new: the tree sha of cold verify (meta.judge.mk_ut_sha, the synth_ref cache key) and the pin / snapshot
# ---------------------------------------------------------------------------------------------------------

# new: C-7/cold
def _git_mode(st):
    """git's normalised mode: 120000 symlink, 100755 any exec bit, else 100644 (a read-only snapshot -- chmod a-w --
    keeps the sha of its source)."""
    if stat.S_ISLNK(st.st_mode):
        return "120000"
    return "100755" if st.st_mode & 0o111 else "100644"


# new: C-7/cold
def tree_sha(root, exclude=()):
    """sha256 over the sorted lines ``relpath\\0mode\\0sha256\\n`` of every file under ``root`` (``relpath`` with
    ``/``; ``mode`` git's 100644 / 100755 / 120000). A symlink is hashed as its link text and never followed (a link
    to a dir is one entry). ``exclude``: names; a file or dir whose relpath has a component in it is left out
    (e.g. ``("__pycache__",)``). Empty dirs carry no line. A missing ``root`` raises FileNotFoundError."""
    root = os.path.abspath(root)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"tree_sha: {root} is not a dir")
    skip = set(exclude or ())
    lines = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        keep = []
        for d in dirnames:
            p = os.path.join(dirpath, d)
            if d in skip:
                continue
            if os.path.islink(p):
                filenames.append(d)      # a symlink to a dir: one entry, its link text
            else:
                keep.append(d)
        dirnames[:] = sorted(keep)
        for name in filenames:
            if name in skip:
                continue
            p = os.path.join(dirpath, name)
            rel = os.path.relpath(p, root).replace(os.sep, "/")
            st = os.lstat(p)
            if stat.S_ISLNK(st.st_mode):
                digest = hashlib.sha256(os.readlink(p).encode()).hexdigest()
            elif stat.S_ISREG(st.st_mode):
                digest = sha256_file(p)
            else:
                raise ValueError(f"tree_sha: {rel} is neither a file, a dir nor a symlink")
            lines.append(f"{rel}\0{_git_mode(st)}\0{digest}\n")
    h = hashlib.sha256()
    for ln in sorted(lines):
        h.update(ln.encode())
    return h.hexdigest()


# new: C-7/cold (pin path rule)
def _check_rel(task, rel):
    """``rel`` normalised; ValueError when it is absolute, leaves the task or is under kernel_src/."""
    r = os.path.normpath(str(rel))
    if os.path.isabs(r) or r == ".." or r.startswith(".." + os.sep) or r in ("", "."):
        raise ValueError(f"{rel}: not a path inside the task")
    if r.split(os.sep)[0] == "kernel_src":
        raise ValueError(f"{rel}: kernel_src/ is the optimizer workspace and cannot be pinned")
    return r


# from: kernel_workflow/layer/scripts/task_scaffold.py:pin:726 @044c6464 cut: rels given by the caller (PINNED / LITE_PINNED / MT / sgl_* / vllm_* / guard_record / mk_overlay file lists and _require_lite_prefix removed: the caller -- mkut generate -- names mk_ut/, layer_hooks.py, hooks, cases.json, facts, reference_io, layer_weights ...); a missing rel raises instead of the per-list existence filter; absolute / '..' rels refused; sha256_path from this module
def pin(task, rels):
    """Write ``meta.integrity = {rel: sha256_path(<task>/rel)}`` for every rel in ``rels`` and return it."""
    task = os.path.abspath(task)
    meta_path = os.path.join(task, "meta.json")
    with open(meta_path) as fh:
        meta = json.load(fh)
    integrity = {}
    for rel in rels:
        rel = _check_rel(task, rel)
        path = os.path.join(task, rel)
        if not os.path.exists(path):
            raise FileNotFoundError(f"{rel}: cannot pin a missing path")
        # Cached, so the unittest run right after the pin does not hash the weights again.
        integrity[rel] = sha256_path(path, cache=True)
    meta["integrity"] = integrity
    with open(meta_path, "w") as fh:
        json.dump(meta, fh, indent=2)
    return integrity


# new: cold verify
def _ro(path):
    st = os.lstat(path)
    if not stat.S_ISLNK(st.st_mode):
        os.chmod(path, stat.S_IMODE(st.st_mode) & ~0o222)


# new: cold verify
def _place(src, dst, link):
    """One file: hard link (``link``), else / across devices a copy; then chmod a-w. A symlink is recreated with
    its link text."""
    if os.path.islink(src):
        os.symlink(os.readlink(src), dst)
        return
    if link:
        try:
            os.link(src, dst)
        except OSError:          # EXDEV (another device), EPERM (fs without hard links): copy
            shutil.copy2(src, dst)
    else:
        shutil.copy2(src, dst)
    _ro(dst)


# new: cold verify
def snapshot(task, dest, rels):
    """A read-only copy of ``rels`` of ``task`` at ``dest`` (created; must not exist): a hard-link farm (a copy
    when ``dest`` is on another device), every file chmod a-w, dirs keep their mode. A hard link shares the inode,
    so the pinned source file becomes read-only too (it is locked). ``kernel_src`` (allowed here, never pinned) is
    always COPIED, so the optimizer's live workspace keeps its mode; its snapshot copy is read-only but readable.
    Symlinks are recreated with their link text. Returns the sorted list of snapshotted relpaths."""
    task, dest = os.path.abspath(task), os.path.abspath(dest)
    os.makedirs(dest, exist_ok=False)
    done = []
    for rel in rels:
        r = os.path.normpath(str(rel))
        if os.path.isabs(r) or r.startswith("..") or r in ("", "."):
            raise ValueError(f"snapshot: {rel}: not a path inside the task")
        src = os.path.join(task, r)
        if not os.path.lexists(src):
            raise FileNotFoundError(f"snapshot: {rel} missing in {task}")
        link = r.split(os.sep)[0] != "kernel_src"
        out = os.path.join(dest, r)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        if os.path.isdir(src) and not os.path.islink(src):
            for dirpath, dirnames, filenames in os.walk(src, followlinks=False):
                rd = os.path.relpath(dirpath, src)
                od = os.path.normpath(os.path.join(out, rd))
                os.makedirs(od, exist_ok=True)
                for d in list(dirnames):
                    if os.path.islink(os.path.join(dirpath, d)):
                        dirnames.remove(d)
                        filenames.append(d)
                for name in sorted(filenames):
                    _place(os.path.join(dirpath, name), os.path.join(od, name), link)
                    done.append(os.path.normpath(os.path.join(r, rd, name)))
        else:
            _place(src, out, link)
            done.append(r)
    return sorted(done)
