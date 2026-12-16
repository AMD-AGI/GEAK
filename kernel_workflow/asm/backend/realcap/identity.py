"""Capture and artifact identity helpers shared by ASM and IR.

The capture digest is intentionally identical to the value embedded by
``kerncap.pair_harness``. In particular, files are globally sorted and the
mutable ``output/`` tree is excluded.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any


def capture_asset_dir(capture: str | os.PathLike[str]) -> str:
    """Return the directory containing the capture assets."""
    root = os.fspath(capture)
    nested = os.path.join(root, "capture")
    if os.path.isfile(os.path.join(nested, "dispatch.json")):
        return nested
    return root


def sha256_file(path: str | os.PathLike[str]) -> str:
    """Return the SHA256 digest of one file."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def capture_identity(capture: str | os.PathLike[str]) -> str:
    """Return the immutable, full-content identity of a capture."""
    assets = Path(capture_asset_dir(capture)).resolve()
    digest = hashlib.sha256()
    for path in sorted(item for item in assets.rglob("*") if item.is_file()):
        relative = path.relative_to(assets).as_posix()
        if relative == "output" or relative.startswith("output/"):
            continue
        stat_result = path.stat()
        digest.update(f"{relative}\0{stat_result.st_size}\n".encode())
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def atomic_json_write(
        path: str | os.PathLike[str], value: dict[str, Any]) -> None:
    """Atomically replace a JSON report on the same filesystem."""
    destination = os.fspath(path)
    temporary = f"{destination}.{os.getpid()}.tmp"
    with open(temporary, "w") as stream:
        json.dump(value, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, destination)


def runtime_versions() -> dict[str, str]:
    """Return bounded version strings used in persistent reports."""
    def version(argv: list[str]) -> str:
        try:
            process = subprocess.run(
                argv, capture_output=True, text=True, timeout=10, check=False)
            text = (
                (process.stdout or "") + "\n" + (process.stderr or "")).strip()
            return text.splitlines()[0][:300] if text else (
                f"rc={process.returncode}")
        except (OSError, subprocess.TimeoutExpired) as exc:
            return f"unavailable: {exc}"

    rocm_version = os.environ.get("ROCM_VERSION", "")
    if not rocm_version:
        for path in ("/opt/rocm/.info/version", "/opt/rocm/.info/version-dev"):
            try:
                rocm_version = Path(path).read_text().strip()
                if rocm_version:
                    break
            except OSError:
                continue
    return {
        "kerncap": version(
            [shutil.which("kerncap") or "kerncap", "--version"]),
        "rocm": rocm_version or version(
            [shutil.which("hipcc") or "hipcc", "--version"]),
    }


__all__ = [
    "atomic_json_write",
    "capture_asset_dir",
    "capture_identity",
    "runtime_versions",
    "sha256_file",
]
