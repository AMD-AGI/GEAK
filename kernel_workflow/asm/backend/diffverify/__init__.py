"""diffverify — the agent's G3 differential-equivalence gate.

The asm-optimization agent has **no source and no reference implementation**: the
original ``.co`` *is* the oracle (docs/09_co_input_workflow/04). This package runs
a candidate ``.co`` (patched / rebuilt) against the original on identical seeded
inputs under the same inferred launch spec and decides equivalence by cosine
similarity per output buffer (asm_opt_agent.md §6, gate G3).

Because there is no source, the launch spec (grid/block, buffer element counts,
dtypes, in/out) must be *inferred from metadata alone* (docs/09.04 §3-§4). We
size buffers conservatively and append canary guard regions so an out-of-bounds
write is detected (and the spec rejected) instead of corrupting the harness.

Built on the sibling ``co2s`` package for ELF + metadata decoding.
"""

__all__ = ["launchspec", "harness", "runner"]
