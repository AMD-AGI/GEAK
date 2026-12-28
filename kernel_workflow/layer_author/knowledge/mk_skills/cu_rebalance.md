# Skill: rebalance the CU plan

## When
The timeline shows one stage's span setting the critical path while other partitions finish early and
wait. The Contract's `cu_plan` was an estimate; Fuse may have kept it as is.

## Recipe
1. Decode GEMV stages are bandwidth-bound: their time ≈ bytes ÷ (bandwidth share). Give each such stage
   CUs in proportion to the bytes it reads (its weights for this rank, plus KV for attention at the
   weighted context). With one workgroup per CU, bandwidth share scales roughly with CU share until a
   stage has too few rows/tiles to feed its CUs.
2. Stages that run **concurrently** (independent data, e.g. a prefetch next to attention) split the CUs;
   stages that run **in sequence** (each waits for the previous) can each use all CUs. A pure pipeline
   rarely wins at width 1: every stage depends on the previous one's output, so the usual best plan is
   "all CUs on the current stage", with hand-offs per tile (`tile_handoff.md`) so the next stage starts
   on the rows that are ready.
3. Tiny stages (RMSNorm, RoPE, residual add; a few µs or less) do not deserve their own partition: run
   them redundantly in every workgroup that needs their output, or fold them into the neighbouring
   stage's prologue/epilogue.
4. Change one share at a time and re-measure the timeline; keep the plan in one table in `mk_<kind>.py`
   (stage → block range) so the timeline and the plan stay in sync.

## Pitfalls
- All workgroups must stay co-resident (≤ one persistent workgroup per CU, `PHYSICAL_CU_COUNT`), or the
  grid barriers deadlock until the deadline.
- A different split of a reduction (K split across more workgroups) changes the summation order: still
  within `meta.tol` normally, but never change the **all-reduce** order (rank order, fp32), which keeps
  ranks bit-identical.
- Every width shares the same compiled structure per build; check the plan for each width in `WIDTHS`.

## Check
Unittest (correctness and the per-width speedup), then the quick gate.
