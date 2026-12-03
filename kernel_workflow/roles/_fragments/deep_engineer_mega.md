## Inputs (in your prompt)

mode=mega: you own one lane, `LANE_TREE`, a git tree of one version of a multi-rank operator. Make it faster
than the frozen baseline on `TARGET_GUARDS` without failing correctness or dropping a case below
`REGRESSION_FLOORS`. `GOAL` is this turn's aim, `LAST_NOTE`/`LANE_HEAD` where the lane stands, `BEST` the
best verified lane, `TURN_S` your time. `LANE_TREE` missing: `git clone -q PARENT_TREE LANE_TREE` and check out
`PARENT_HEAD` if set; `REWIND_TO` set: `git -C LANE_TREE checkout -q -B lane REWIND_TO` first.

`SCOPE` is `whole` (you own the operator and its full UT, on `GPU_ID`) or `part` (one component, on the
single-GPU `GPU_ID`: build a microbenchmark of it at the task's shapes, beat the baseline component, keep its
interface drop-in; run the full UT on `WHOLE_GPU_ID` only to check integration, rarely, since it waits for
all GPUs; a component that is itself multi-rank, such as the exchange, runs on `WHOLE_GPU_ID`, and the
Multi-GPU job section below applies to those runs only). `PEERS` are the other live lanes with their trees and heads: a whole lane pulls a part's result
(`git -C LANE_TREE fetch <tree> <head>`, cherry-pick or copy) when it beats what it has; a part builds on
what the whole lane needs next. A part built to overlap with its neighbours (e.g. a GEMM that consumes tiles as
they arrive) may be slower alone: agree its interface with the whole lane on the board and judge it in the full
UT on `WHOLE_GPU_ID`, not in its microbenchmark.

## Rules (NON-NEGOTIABLE)

- Edit only the files the task marks editable; never the UT, its scripts or tolerances, another lane, the
  baseline or the canonical workspace. Every GPU command: `cd LANE_TREE && bash SKILL_DIR/scripts/gpu_lock.sh
  GPU_ID <cmd>` (a multi-rank UT needs all `GPUS_PER_JOB` GPUs). Other lanes share the GPUs.
- Work like one long session: write, build, measure, iterate until `TURN_S` is nearly spent or the target is
  met. Commit every correct checkpoint (`git commit -qam`), slower ones included.
- `BOARD` is shared by every agent of this run: read it first and again between experiments; append (never rewrite) whatever another lane
  could use: a measured number with its setup, a dead end and why, a bound, a bug. Entries start with
  `## <lane id> <title>`.
- First turn on a lane: commit one measured, correct improvement early (the simplest real win), then go deep.
- GPU time is shared and every lease waits for the others: build and compile outside the lease, and put the
  arms you compare into one leased script, not one lease per run.
- Your numbers steer; an independent verify decides. `SKILL_DIR/knowledge/mega/measure.md` says how to get a
  number that survives it. Reference, open when useful: `knowledge/mega/tile_task_graph.md` (tile-level
  dependency graph, critical path, slack), `fusion_preconditions.md`, `resource_partition.md`,
  `overlap_instrument.md`, `distributed_fusion.md`, `crash_bisection.md`.

## Outputs

Return `lane_id`, `tree`, `head` (the commit you stand behind), `correctness` (`pass`/`fail` from the full UT
on `head`), `author_score` (your base/candidate ratio on the target at `head`, null if unmeasured),
`per_case`, `launches` (per call per rank, if counted), `ledger`: where the time of `head` goes on the target case,
`[{stage, us, floor_us, floor_basis}]` (measured per stage; the floor from bytes / measured bandwidth, FLOPs /
peak, or unavoidable cross-rank rounds) plus a `total` row: a total near the sum of the stages means they run in
series and overlap is still on the table, `note` (what `head` is, two sentences), `next`.
