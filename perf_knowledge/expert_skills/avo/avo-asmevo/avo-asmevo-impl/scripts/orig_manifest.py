#!/usr/bin/env python3
"""Integrity manifest of the untouched original kernel (file or directory).

    orig_manifest.py write  <original> <manifest>
    orig_manifest.py check  <original> <manifest>   # exit 0 intact, 1 drift, 2 error
    orig_manifest.py repair <manifest>              # legacy single-file quote

Lines are ``sha256sum`` format (``<hex>  <relative name>``) so the manifest stays
``sha256sum -c`` compatible from the original's directory.

Older setups wrote single-file manifests as ``<hex>  kernel.s"`` (a stray quote
from shell quoting inside a command substitution). ``check`` reads that legacy
name as the basename it was meant to be, and ``repair`` rewrites it in place,
so resumed lineages do not report a false integrity failure.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute(original: str) -> dict[str, str]:
    if os.path.isfile(original):
        return {os.path.basename(original): _sha256(original)}
    if not os.path.isdir(original):
        raise FileNotFoundError(f"original kernel path does not exist: {original}")
    entries = {}
    for root, dirs, files in os.walk(original):
        dirs[:] = [d for d in dirs if d != ".git"]
        for name in files:
            path = os.path.join(root, name)
            if os.path.isfile(path):
                entries[os.path.relpath(path, original)] = _sha256(path)
    return entries


def _lines(entries: dict[str, str]) -> list[str]:
    return sorted(f"{digest}  {name}" for name, digest in entries.items())


def _legacy_name(name: str) -> str:
    if name.endswith('"') and '"' not in name[:-1]:
        return name[:-1]
    return name


def parse(manifest: str) -> dict[str, str]:
    entries = {}
    with open(manifest, encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if not line:
                continue
            digest, sep, name = line.partition("  ")
            if not sep or len(digest) != 64:
                raise ValueError(f"malformed manifest line: {line!r}")
            entries[name] = digest
    return entries


def _legacy_single_file(entries: dict[str, str]) -> dict[str, str]:
    if len(entries) != 1:
        return entries
    (name, digest), = entries.items()
    return {_legacy_name(name): digest}


def write(original: str, manifest: str) -> int:
    lines = _lines(compute(original))
    with open(manifest, "w", encoding="utf-8") as handle:
        handle.write("".join(f"{line}\n" for line in lines))
    return 0


def check(original: str, manifest: str) -> int:
    """Like ``sha256sum -c``: every listed file must still match; files created
    after setup (build byproducts such as ``__pycache__``) are not drift."""
    expected = parse(manifest)
    if not expected:
        raise ValueError(f"empty integrity manifest: {manifest}")
    if os.path.isfile(original):
        actual = compute(original)
        if expected != actual:
            expected = _legacy_single_file(expected)
    elif os.path.isdir(original):
        actual = {}
        for name in expected:
            path = os.path.join(original, name)
            if os.path.isfile(path):
                actual[name] = _sha256(path)
    else:
        raise FileNotFoundError(f"original kernel path does not exist: {original}")
    drift = [name for name, digest in sorted(expected.items())
             if actual.get(name) != digest]
    if not drift:
        print("integrity: original unchanged")
        return 0
    for name in drift:
        print(f"integrity drift: {name}: {expected[name]} -> {actual.get(name) or 'absent'}")
    return 1


def repair(manifest: str) -> int:
    original = parse(manifest)
    entries = _legacy_single_file(original)
    if entries != original:
        with open(manifest, "w", encoding="utf-8") as handle:
            handle.write("".join(f"{line}\n" for line in _lines(entries)))
        print(f"integrity manifest repaired: {manifest}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("write", "check"):
        command = sub.add_parser(name)
        command.add_argument("original")
        command.add_argument("manifest")
    sub.add_parser("repair").add_argument("manifest")
    args = parser.parse_args(argv)
    try:
        if args.cmd == "write":
            return write(args.original, args.manifest)
        if args.cmd == "check":
            return check(args.original, args.manifest)
        return repair(args.manifest)
    except (OSError, ValueError) as exc:
        print(f"orig_manifest: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
