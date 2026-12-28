#!/usr/bin/env python3
"""Publish one admitted candidate as component.snapshot/1, with packages/1 when the host selected it.

    python3 interface/snapshot.py --config $RUN/config.json \
        --change "what changed" --evidence path/to/the/evaluate/REPORT.md

Run it on the state Evaluate admitted. Everything is written and checked under
``keeps/.NNNN.tmp``, the complete directory is renamed to ``keeps/NNNN``, then ``LATEST``
is replaced. A crash at any point leaves the last published candidate readable.

Exit codes: 0 published / 2 refused, nothing published / 1 failed, nothing published.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from component_config import ConfigError, Run, write_json  # noqa: E402

SCHEMA, PACKAGES = "component.snapshot/1", "packages/1"
LATEST = "LATEST"
UNPUBLISHED = ".unpublished"
_NUMBER = re.compile(r"^\d{4,}$")
#: Loads code from a path a clean restart does not have, unless the path is in a delivered tree.
_LOAD_PATHS = ("PYTHONPATH", "LD_PRELOAD", "LD_LIBRARY_PATH")
_FINGERPRINTED = (".py", ".so", ".cpp", ".cc", ".h", ".hpp", ".s", ".cl", ".csv")


class Refused(ValueError):
    """The state is no candidate this format can deliver."""


def git(repo, *args, env=None, data=None) -> bytes:
    """Run git in ``repo`` without the repository's or user's diff settings changing what it prints."""
    argv = ["git", "-c", "safe.directory=*", "-c", "core.quotePath=true", "-c", "diff.noprefix=false",
            "-c", "diff.mnemonicPrefix=false", "-c", "core.hooksPath=/dev/null", "-C", str(repo), *args]
    done = subprocess.run(argv, input=data, capture_output=True, env={**os.environ, **(env or {})})
    if done.returncode:
        raise Refused(f"git {args[0]} in {repo}: {done.stderr.decode(errors='replace').strip()[-400:]}")
    return done.stdout


def _rev(repo, name, kind="commit") -> str:
    return git(repo, "rev-parse", "--verify", "--quiet", f"{name}^{{{kind}}}").decode().strip()


def diff(repo, old, new, exclude=()) -> bytes:
    spec = ["--", ".", *(f":(exclude){p}" for p in exclude)] if exclude else []
    return git(repo, "diff", "--binary", "--no-color", "--no-ext-diff", "--no-textconv", "--no-renames", old, new, *spec)


def _replays(repo, base, patch: bytes) -> str:
    """The tree ``patch`` makes of ``base``, in an index of its own: neither the checkout nor its index changes."""
    with tempfile.TemporaryDirectory(prefix="geak-replay-") as tmp:
        env = {"GIT_INDEX_FILE": f"{tmp}/index"}
        git(repo, "read-tree", base, env=env)
        if patch:
            git(repo, "apply", "--cached", "--binary", "--whitespace=nowarn", "-", env=env, data=patch)
        return git(repo, "write-tree", env=env).decode().strip()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def latest(outbox: Path) -> int | None:
    try:
        named = (outbox / LATEST).read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None
    if not _NUMBER.match(named) or not (outbox / named / "keep.json").is_file():
        raise Refused(f"{outbox / LATEST} names {named!r}, which is no published snapshot")
    return int(named)


def reconcile(outbox: Path) -> list[str]:
    """After a crash: set aside what was never published, and leave LATEST as it is. The names set aside.

    A complete directory above LATEST was judged or not; nothing on disk says which, so it is
    never promoted here. Brain publishes it again from the admitted commits."""
    if not outbox.is_dir():
        return []
    newest, aside = latest(outbox) or 0, []
    for entry in sorted(outbox.iterdir()):
        partial = entry.name.startswith(".") and entry.name.endswith(".tmp")
        if entry.is_dir() and partial:
            shutil.rmtree(entry)
            aside.append(entry.name)
        elif entry.is_file() and partial:
            entry.unlink()
        elif entry.is_dir() and _NUMBER.match(entry.name) and int(entry.name) > newest:
            kept, n = outbox / UNPUBLISHED / entry.name, 1
            while kept.exists():
                n += 1
                kept = outbox / UNPUBLISHED / f"{entry.name}.{n}"
            kept.parent.mkdir(exist_ok=True)
            entry.rename(kept)
            aside.append(entry.name)
    return aside


# ---- what the run started from -------------------------------------------------------------

def fingerprint(path) -> str:
    """The content of a guarded tree: its commit and uncommitted changes, or its source files' names, sizes and times."""
    path = Path(path)
    if not path.exists():
        return "absent"
    try:
        top = git(path, "rev-parse", "--show-toplevel").decode().strip()
    except Refused:
        top = ""
    if top and Path(top).resolve() == path.resolve():
        return "git:" + _rev(path, "HEAD", "tree") + ":" + sha256(git(path, "diff", "--binary", "HEAD"))
    digest = hashlib.sha256()
    for folder, dirs, files in os.walk(path):
        dirs[:] = sorted(d for d in dirs if d not in ("__pycache__", ".git", "build"))
        for name in sorted(files):
            if name.endswith(_FINGERPRINTED):
                st = os.stat(os.path.join(folder, name))
                rel = os.path.relpath(os.path.join(folder, name), path)
                digest.update(f"{rel}\0{st.st_size}\0{st.st_mtime_ns}\n".encode())
    return "files:" + digest.hexdigest()


def _untracked(repo) -> list[str]:
    return [n for n in git(repo, "ls-files", "-o", "--exclude-standard", "-z").decode(errors="replace").split("\0") if n]


def record_baseline(run: Run) -> dict:
    """What the run started from, written once before Brain starts: a resumed run keeps the first record."""
    if run.baseline.is_file():
        return json.loads(run.baseline.read_text(encoding="utf-8"))
    repos = {"@workspace": run.workspace, **{p["name"]: Path(p["path"]) for p in run.packages or []}}
    doc = {
        "launch": read_launch(run.launch),
        "untracked": {name: _untracked(path) for name, path in repos.items()},
        "guarded": {p: fingerprint(p) for p in run.doc["task"].get("guarded", [])},
    }
    write_json(run.baseline, doc)
    return doc


def read_launch(path) -> dict:
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        flags, env = doc.get("server_flags", ""), doc.get("server_env") or {}
    except (OSError, ValueError, AttributeError) as exc:
        raise Refused(f"the launch file {path} cannot be read: {exc}") from exc
    if not isinstance(flags, str) or not isinstance(env, dict):
        raise Refused(f"the launch file {path} needs a server_flags string and a server_env object")
    return {"server_flags": flags, "server_env": {str(k): str(v) for k, v in env.items()}}


# ---- the pieces of one snapshot ------------------------------------------------------------

def _admitted(repo: Path, label: str, named: str | None, known: list[str]) -> str:
    """The commit to deliver: the one named, else a HEAD with nothing left uncommitted around it."""
    if named:
        return _rev(repo, named)
    dirty = git(repo, "status", "--porcelain", "--untracked-files=no").decode().strip()
    if dirty:
        raise Refused(f"{label} has uncommitted changes, which no patch would carry: commit them, or name the "
                      f"admitted commit:\n{dirty[:600]}")
    new = [n for n in _untracked(repo) if n not in known]
    if new:
        raise Refused(f"{label} has new untracked files, which no patch would carry: commit, ignore or remove "
                      f"them, or name the admitted commit: {', '.join(new[:10])}")
    return _rev(repo, "HEAD")


def _is_table(name: str, value: str) -> bool:
    parts = [p for p in value.split(":") if p]
    return bool(parts) and all(p.startswith("/") for p in parts) and (
        name.startswith("AITER_CONFIG_") or all(p.endswith(".csv") for p in parts))


def _tables(tmp: Path, env: dict, first: dict) -> dict:
    """Copy every tuning file the launch names to ``tables/<VAR>/``; keep.json's ``tables``."""
    listed = {}
    for name, value in sorted(env.items()):
        before = first.get(name, "")
        if before and _is_table(name, before):
            given, now = [p for p in before.split(":") if p], [p for p in value.split(":") if p]
            if now[: len(given)] != given and now != given:
                raise Refused(f"{name} no longer starts with the list the host gave: append to it, never replace it")
        if not _is_table(name, value):
            continue
        folder, entries = tmp / "tables" / name, []
        folder.mkdir(parents=True)
        for part in (p for p in value.split(":") if p):
            if not Path(part).is_file():
                raise Refused(f"{name} names {part}, which is not a file")
            data, file = Path(part).read_bytes(), Path(part).name
            if (folder / file).exists():
                file = f"{len(entries):02d}-{file}"
            (folder / file).write_bytes(data)
            entries.append({"path": part, "file": file, "sha256": sha256(data)})
        listed[name] = entries[0] if len(entries) == 1 else {"files": entries}
    return listed


def _check_load_paths(run: Run, env: dict, first: dict) -> None:
    delivered = [run.workspace, *(Path(p["path"]) for p in run.packages or [])]
    for name in _LOAD_PATHS:
        old = set(re.split(r"[:\s]+", first.get(name, "")))
        for part in re.split(r"[:\s]+", env.get(name, "")):
            if part and part not in old and not any(Path(part).is_relative_to(d) for d in delivered):
                raise Refused(f"{name} loads {part}, which no delivered tree holds: put the change in the source "
                              f"of the workspace or a supplied package and evaluate that")


def _check_boundary(run: Run, first: dict, depends: list[str]) -> None:
    """Refuse a candidate whose gain depends on a tree this snapshot does not carry."""
    supplied = {p["name"] for p in run.packages or []}
    missing = [name for name in depends if name not in supplied]
    if missing:
        raise Refused(f"the candidate depends on {', '.join(missing)}, which this host cannot take with it"
                      + ("" if run.packages is not None else f" ({PACKAGES} was not selected)"))
    moved = [p for p, was in first["guarded"].items() if fingerprint(p) != was]
    if moved:
        raise Refused(f"{', '.join(moved)} changed since the run started and is not part of the snapshot: "
                      f"restore it and evaluate again")


def _package_manifest(run: Run, tmp: Path, heads: dict, first: dict) -> list[dict]:
    listed = []
    for pkg in run.packages or []:
        name, repo = pkg["name"], Path(pkg["path"])
        if _rev(repo, pkg["base"], "tree") != pkg["base_tree"]:
            raise Refused(f"the package {name}: its base {pkg['base']} does not hold the tree the host recorded")
        head = _admitted(repo, f"the package {name}", heads.get(name), first["untracked"].get(name, []))
        tree, patch = _rev(repo, head, "tree"), None
        if tree != pkg["base_tree"]:
            data = diff(repo, pkg["base"], head)
            if _replays(repo, pkg["base"], data) != tree:
                raise Refused(f"the package {name}: its patch does not make the admitted tree")
            patch = f"packages/{name}.patch"
            (tmp / "packages").mkdir(exist_ok=True)
            (tmp / patch).write_bytes(data)
        listed.append({"name": name, "base": pkg["base"], "base_tree": pkg["base_tree"], "head": head,
                       "head_tree": tree, "patch": patch, "sha256": sha256(data) if patch else None})
    return listed


def _unchanged(outbox: Path, number: int | None, doc: dict, launch: dict, packages: list | None, first: dict) -> bool:
    """Whether the candidate is what the previous snapshot, or the baseline, already is."""
    if number is None:
        return (doc["commit"] == doc["root"] and launch == first["launch"]
                and not any(p["patch"] for p in packages or []))
    folder = outbox / f"{number:04d}"
    before = json.loads((folder / "keep.json").read_text(encoding="utf-8"))
    if before["commit"] != doc["commit"] or before["tables"] != doc["tables"]:
        return False
    if json.loads((folder / "config.json").read_text(encoding="utf-8")) != launch:
        return False
    if packages is None:
        return True
    held = json.loads((folder / "packages.json").read_text(encoding="utf-8"))["packages"]
    return [p["head_tree"] for p in held] == [p["head_tree"] for p in packages]


def _sync(folder: Path) -> None:
    for path in [*folder.rglob("*"), folder]:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def publish(run: Run, change: str, evidence: str, commit: str | None = None, heads: dict | None = None,
            depends: list[str] | None = None, launch_file=None) -> int:
    """Publish the admitted state as the next snapshot; its number. ``Refused`` leaves the outbox as it was."""
    if not change.strip():
        raise Refused("say what the candidate changes (--change)")
    if not Path(evidence).is_file():
        raise Refused(f"no evidence at {evidence}: only a candidate Evaluate admitted is published")
    heads = heads or {}
    unknown = sorted(set(heads) - {p["name"] for p in run.packages or []})
    if unknown:
        raise Refused(f"not a supplied package: {', '.join(unknown)}")
    first = record_baseline(run)
    _check_boundary(run, first, depends or [])
    run.outbox.mkdir(parents=True, exist_ok=True)
    with open(run.outbox / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _publish(run, change, evidence, commit, heads, launch_file, first)


def _publish(run, change, evidence, commit, heads, launch_file, first) -> int:
    outbox = run.outbox
    reconcile(outbox)
    previous = latest(outbox)
    number = (previous or 0) + 1
    parent = run.root
    if previous is not None:
        parent = json.loads((outbox / f"{previous:04d}" / "keep.json").read_text(encoding="utf-8"))["commit"]
    tmp = outbox / f".{number:04d}.tmp"
    tmp.mkdir()
    try:
        head = _admitted(run.workspace, "the workspace", commit, first["untracked"]["@workspace"])
        launch = read_launch(launch_file or run.launch)
        _check_load_paths(run, launch["server_env"], first["launch"]["server_env"])
        try:
            exclude = [str(run.launch.relative_to(run.workspace))]
        except ValueError:
            exclude = []
        for file, old in (("change.patch", parent), ("served.patch", run.root)):
            (tmp / file).write_bytes(diff(run.workspace, old, head, exclude))
        _replays(run.workspace, run.root, (tmp / "served.patch").read_bytes())
        doc = {
            "schema": SCHEMA, "number": number, "previous": previous, "root": run.root, "parent": parent,
            "commit": head, "change": change.strip(), "evidence": str(Path(evidence).resolve()),
            "tables": _tables(tmp, launch["server_env"], first["launch"]["server_env"]),
            "extensions": [PACKAGES] if run.packages is not None else [],
        }
        packages = None
        if run.packages is not None:
            packages = _package_manifest(run, tmp, heads, first)
            write_json(tmp / "packages.json", {"schema": PACKAGES, "number": number, "root": run.root,
                                               "commit": head, "packages": packages})
        if _unchanged(outbox, previous, doc, launch, packages, first):
            raise Refused("nothing differs from " + (f"snapshot {previous:04d}" if previous else "the baseline"))
        write_json(tmp / "config.json", launch)
        write_json(tmp / "keep.json", doc)
        _sync(tmp)
        tmp.rename(outbox / f"{number:04d}")
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    part = outbox / f".{LATEST}.tmp"
    part.write_text(f"{number:04d}\n", encoding="utf-8")
    os.replace(part, outbox / LATEST)
    return number


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--change", required=True, help="what the candidate changes, in one or two sentences")
    p.add_argument("--evidence", required=True, help="the Evaluate report that admitted it")
    p.add_argument("--commit", help="the admitted workspace commit; default a clean HEAD")
    p.add_argument("--package", action="append", default=[], metavar="NAME=COMMIT",
                   help="the admitted commit of a supplied package; default its clean HEAD")
    p.add_argument("--depends", action="append", default=[], metavar="NAME",
                   help="a package outside the workspace the candidate's gain needs")
    p.add_argument("--launch", help="the measured launch file; default the config's")
    a = p.parse_args(argv)
    if any("=" not in item for item in a.package):
        p.error("--package takes NAME=COMMIT")
    try:
        run = Run(a.config)
        number = publish(run, a.change, a.evidence, a.commit, dict(i.split("=", 1) for i in a.package),
                         a.depends, a.launch)
    except (Refused, ConfigError) as exc:
        print(f"[snapshot] refused, nothing published: {exc}", file=sys.stderr)
        return 2
    print(f"[snapshot] published {run.outbox / f'{number:04d}'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
