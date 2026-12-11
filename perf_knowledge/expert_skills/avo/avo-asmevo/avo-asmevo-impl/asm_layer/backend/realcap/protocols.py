"""Language-neutral real-capture measurement protocols."""

from __future__ import annotations


def realcap_profile_command(
        capture: str, candidate_co: str, iterations: int) -> str:
    """Return the established external-profiler replay command."""
    from geak_asm_harness import _realcap_profile_cmd
    return _realcap_profile_cmd(capture, candidate_co, iterations)


def screening_paired(
        capture: str, candidate_co: str, iterations: int, timeout: int,
        deadline: float | None = None, *,
        persistent_binary: str | None = None) -> dict:
    """Run fresh reciprocal screening with the selected persistent runner."""
    if persistent_binary is not None:
        from geak_asm_harness import _hip_abi_screening_paired
        return _hip_abi_screening_paired(
            capture, candidate_co, iterations, timeout, deadline,
            binary=persistent_binary)
    from geak_asm_harness import _realcap_screening_paired
    return _realcap_screening_paired(
        capture, candidate_co, iterations, timeout, deadline)


def formal_paired_abba(
        capture: str, work: str, candidate_co: str, iterations: int,
        timeout: int, deadline: float | None = None, *,
        persistent_binary: str | None = None,
        backend_name: str = "generated-persistent") -> dict:
    """Run A/A calibration and reciprocal paired-ABBA formal validation."""
    if persistent_binary is not None:
        from geak_asm_harness import _hip_abi_formal_paired
        return _hip_abi_formal_paired(
            capture, work, candidate_co, iterations, timeout, deadline,
            binary=persistent_binary, backend_name=backend_name)
    from geak_asm_harness import _realcap_paired
    return _realcap_paired(
        capture, work, candidate_co, iterations, timeout, deadline)


def bootstrap_median_ci(
        values: list[float], samples: int = 2000,
        seed: int = 0) -> tuple[float, float]:
    """Return the established deterministic log-ratio bootstrap interval."""
    from geak_asm_harness import _bootstrap_median_ci
    return _bootstrap_median_ci(values, samples, seed)


def looks_bimodal(values: list[float]) -> bool:
    """Apply the established conservative two-platform detector."""
    from geak_asm_harness import _looks_bimodal
    return _looks_bimodal(values)


__all__ = [
    "bootstrap_median_ci",
    "formal_paired_abba",
    "looks_bimodal",
    "realcap_profile_command",
    "screening_paired",
]
