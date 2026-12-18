"""Stable report-writing APIs for shared real-capture sessions."""

from __future__ import annotations

from typing import Any

from .identity import atomic_json_write


def write_screening_report(
        screening: dict, capture: str, work: str, candidate_co: str,
        iterations: int, timeout: int, backend_name: str,
        correctness: dict | None = None) -> str:
    """Write the established screening-v1 report without schema changes."""
    from geak_asm_harness import _write_screening_report
    return _write_screening_report(
        screening, capture, work, candidate_co, iterations, timeout,
        backend_name, correctness)


def write_json_report(path: str, report: dict[str, Any]) -> str:
    """Atomically persist an already assembled report and return its path."""
    atomic_json_write(path, report)
    return path


__all__ = ["write_json_report", "write_screening_report"]
