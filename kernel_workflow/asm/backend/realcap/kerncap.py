"""Thin subprocess wrappers + output parsers for the external ``kerncap`` CLI.

We shell out to ``kerncap`` (installed via pip from
``third_party/intellikit/kerncap``) rather than import it, so the dependency
stays optional and the bridge is robust to its API changes.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from typing import Optional

# "Result: PASS  (byte-exact, 6 of 6 regions identical)"
_RESULT = re.compile(
    r"Result:\s*(PASS|FAIL)\b.*?(\d+)\s+of\s+(\d+)\s+regions "
    r"(?:identical|equivalent)", re.S)
# replay/validate timing line: "Max: 8.8 us"
_TIMING = re.compile(r"\b(?:Max|Mean|Median|Avg)\s*:?\s*([\d.]+)\s*us", re.I)


@dataclass
class ValidateResult:
    passed: bool
    regions_identical: int
    regions_total: int
    timing_us: Optional[float]
    raw: str

    @property
    def regions_differ(self) -> int:
        return max(0, self.regions_total - self.regions_identical)


def available() -> bool:
    return shutil.which("kerncap") is not None


def _run(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(["kerncap", *args], capture_output=True, text=True)


def parse_validate(output: str) -> ValidateResult:
    m = _RESULT.search(output)
    t = _TIMING.search(output)
    timing = float(t.group(1)) if t else None
    if not m:
        return ValidateResult(False, 0, 0, timing, output)
    return ValidateResult(
        passed=(m.group(1) == "PASS"),
        regions_identical=int(m.group(2)),
        regions_total=int(m.group(3)),
        timing_us=timing,
        raw=output)


def extract(cmd: list[str], kernel: str, outdir: str,
            dispatch: Optional[int] = None) -> str:
    """Capture a real dispatch of ``kernel`` from running ``cmd`` -> ``outdir``."""
    args = ["extract", kernel, "--cmd", " ".join(cmd), "-o", outdir]
    if dispatch is not None:
        args += ["--dispatch", str(dispatch)]
    cp = _run(args)
    if cp.returncode != 0 or not os.path.isdir(os.path.join(outdir, "capture")):
        raise RuntimeError(f"kerncap extract failed:\n{cp.stdout}\n{cp.stderr}")
    return outdir


def validate(capture_dir: str, hsaco: Optional[str] = None) -> ValidateResult:
    """Byte-exact validate a variant ``hsaco`` against the captured reference on
    the REAL captured memory (or a baseline smoke test if ``hsaco`` is None)."""
    args = ["validate", capture_dir]
    if hsaco:
        args += ["--hsaco", hsaco]
    cp = _run(args)
    return parse_validate(cp.stdout + cp.stderr)


def replay(capture_dir: str, hsaco: Optional[str] = None,
           iterations: int = 0) -> ValidateResult:
    args = ["replay", capture_dir]
    if hsaco:
        args += ["--hsaco", hsaco]
    if iterations:
        args += ["--iterations", str(iterations)]
    cp = _run(args)
    return parse_validate(cp.stdout + cp.stderr)
