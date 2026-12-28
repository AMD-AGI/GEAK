# Skill: per-stage task tables with staggered base CTAs

The placement lever of the `task_tables` skeleton template.

## When
All CTAs run every stage in order, and a later stage cannot start on a CU until that CU's earlier tasks finish;
or a stage's weight prefetch starts late because its CTAs are still busy with the previous stage.

## Recipe
1. A stage = n tasks; task i on CTA `(base + i) mod n_blocks`, a CTA loops over its tasks with stride n_blocks.
   A task only waits on earlier stages, so the resident grid cannot deadlock.
2. Choose bases so stages that can overlap use different CTAs: start a stage where the previous stage's tasks
   end (cumulative task counts), so small stages (a task per row for norms) do not all land on the first CTAs.
3. Place a stage whose weights are prefetched before its wait away from the CTAs that finish the previous stage
   last. A simple way: score every candidate base by the tasks it puts on "late" CTAs (very high cost), on CTAs
   another concurrent stage needs (medium) and on CTAs that start their prefetch late (low); take the cheapest.
4. Map tasks that share a cache line of scales or weights to one XCD (confirm the block → XCD mapping first,
   `xcd_placement.md`).

## Pitfalls
- Spreading a small hot read over all CTAs makes a hot spot (every CTA reading the same few KB of router
  logits). A few reader CTAs, one per XCD, writing XCD-local copies is the alternative.
- Placement does not shorten a stage bound by its own dependency chain plus DRAM time; check the stage's floor
  before trying placement variants.
- Index-mapping changes can push a build over the VGPR cap; run the ISA check.

## Check
Timeline: each stage's start relative to its producers' end, and the prefetching stage's first-use gap; the
quick gate.
