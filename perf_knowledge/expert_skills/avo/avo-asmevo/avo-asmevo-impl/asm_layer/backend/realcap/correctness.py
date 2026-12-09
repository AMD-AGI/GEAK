"""Generated persistent correctness public API."""

from __future__ import annotations


def run_generated_correctness(
        binary: str, capture: str, candidate_co: str, timeout: int,
        deadline: float | None = None) -> dict:
    """Run schema-v2 correctness in a private capture view."""
    from geak_asm_harness import _generated_persistent_correctness
    return _generated_persistent_correctness(
        binary, capture, candidate_co, timeout, deadline)


__all__ = ["run_generated_correctness"]
