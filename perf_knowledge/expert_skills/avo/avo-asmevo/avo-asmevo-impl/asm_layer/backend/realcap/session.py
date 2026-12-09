"""Shared real-capture session entrypoint for candidate builders."""

from __future__ import annotations


def run_realcap_session(
        args, capture: str, work: str, candidate_co: str, iters: int) -> int:
    """Run correctness and/or timing while preserving the GEAK stdout contract.

    Session orchestration remains delegated to the compatibility implementation
    in ``geak_asm_harness`` during the first extraction phase.  This keeps ASM
    stdout, return codes, monkeypatch seams, and JSON schemas byte-compatible
    while giving ASM and IR one language-neutral import path.
    """
    from geak_asm_harness import _realcap_main
    return _realcap_main(args, capture, work, candidate_co, iters)


__all__ = ["run_realcap_session"]
