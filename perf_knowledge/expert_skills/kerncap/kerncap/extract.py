"""Kernel capture pipeline used by GEAK IR / AsmEvo lanes.

This GEAK-vendored kerncap keeps the capture half of upstream kerncap
(``libkerncap.so`` / Triton HSA capture). Standalone source-finder +
reproducer generation is intentionally omitted; correctness/perf for the
lanes go through ``kerncap.pair_harness`` (generated-persistent).
"""

from __future__ import annotations

import logging
import os
import re
import shlex
from dataclasses import dataclass, field
from typing import List, Optional

from kerncap.capturer import run_capture

logger = logging.getLogger(__name__)


@dataclass
class ExtractResult:
    """Result of a kernel capture."""

    output_dir: str
    capture_dir: str
    language: Optional[str] = None
    has_source: bool = False
    generated_files: List[str] = field(default_factory=list)


def _normalize_cmd(cmd: str | list[str]) -> list[str]:
    if isinstance(cmd, str):
        return shlex.split(cmd)
    return list(cmd)


def _safe_dir_name(kernel_name: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", kernel_name).strip("_")
    return name or "kernel"


def run_extract(
    kernel_name: str,
    cmd: str | list[str],
    source_dir: Optional[str] = None,
    output: Optional[str] = None,
    language: Optional[str] = None,
    dispatch: int = -1,
    defines: Optional[List[str]] = None,
    timeout: int = 300,
    triton_backend: str = "hsa",
) -> ExtractResult:
    """Capture a kernel dispatch into ``output/capture``.

    ``source_dir`` / ``defines`` are accepted for CLI compatibility with
    upstream kerncap but ignored: GEAK lanes do not generate standalone
    reproducers from source.
    """
    del source_dir, defines  # compatibility no-ops
    argv = _normalize_cmd(cmd)
    output_dir = output or os.path.join("isolated", _safe_dir_name(kernel_name))
    capture_dir = os.path.join(output_dir, "capture")
    os.makedirs(capture_dir, exist_ok=True)

    logger.info(
        "Capturing kernel %r (language=%s, dispatch=%s) into %s",
        kernel_name,
        language,
        dispatch,
        capture_dir,
    )
    run_capture(
        kernel_name=kernel_name,
        cmd=argv,
        output_dir=capture_dir,
        dispatch=dispatch,
        timeout=timeout,
        language=language,
        triton_backend=triton_backend,
    )
    return ExtractResult(
        output_dir=output_dir,
        capture_dir=capture_dir,
        language=language,
        has_source=False,
        generated_files=["capture/"],
    )
