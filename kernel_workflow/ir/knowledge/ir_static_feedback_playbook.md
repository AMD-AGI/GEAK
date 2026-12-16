# IR static feedback playbook

Before an IR candidate spends realcap/GPU time, build it and compare `kernel.ir` and
`candidate.s` against the reference snapshots.

## Interpret the feedback

- `lowering_noop`: reject. The IR edit did not affect lowered AMDGCN.
- `risk_flags`: resource risk, especially `vgpr_at_or_above_256`, `spill_present`,
  `vgpr_increased`, `spill_increased`, or `lds_increased`.
- `known_pattern_flags`: prior failure shapes that should steer the next direction.
- `isa.counts_delta`: the machine-level evidence. Prefer candidates whose ISA delta
  matches the intended lever.

## Agent expectations

For every non-trivial IR edit, state the expected lowering delta: which instruction
class, resource, or barrier/feed path should change. If the actual delta disagrees,
record the mismatch and avoid repeating that tactic.

## Current default gate

The default gate only rejects `kernel.ir changed && candidate.s unchanged`. This keeps
baseline validation and exploratory source/diff checks safe while eliminating the most
common wasted IR candidate class.
