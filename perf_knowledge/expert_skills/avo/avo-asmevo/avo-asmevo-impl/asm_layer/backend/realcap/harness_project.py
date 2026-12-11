"""Generated persistent harness project lifecycle.

These delegates deliberately keep the established ASM implementation as the
single behavioral source during migration.  Importing lazily also preserves
existing tests that patch the ASM harness at its historical seam.
"""

from __future__ import annotations


def persistent_capture_supported(capture: str) -> tuple[bool, str]:
    """Return whether generated persistent replay supports ``capture``."""
    from geak_asm_harness import _persistent_capture_supported
    return _persistent_capture_supported(capture)


def ensure_generated_persistent_harness(
        capture: str, work: str, candidate_co: str) -> str:
    """Materialize or incrementally update and build a generated project."""
    from geak_asm_harness import _ensure_generated_persistent_harness
    return _ensure_generated_persistent_harness(capture, work, candidate_co)


def verify_generated_persistent_identity(
        binary: str, capture: str, candidate_co: str,
        baseline_co: str | None = None) -> None:
    """Verify source, capture, manifest, and launched module identities."""
    from geak_asm_harness import _verify_generated_persistent_identity
    _verify_generated_persistent_identity(
        binary, capture, candidate_co, baseline_co)


def resolve_performance_backend(
        requested: str, capture: str, work: str,
        candidate_co: str) -> tuple[str, str | None, list[str]]:
    """Resolve the established generated/ABI/replay backend policy."""
    from geak_asm_harness import _resolve_perf_backend
    return _resolve_perf_backend(requested, capture, work, candidate_co)


__all__ = [
    "ensure_generated_persistent_harness",
    "persistent_capture_supported",
    "resolve_performance_backend",
    "verify_generated_persistent_identity",
]
