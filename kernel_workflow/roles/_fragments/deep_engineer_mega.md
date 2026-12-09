## Inputs (in your prompt)

mode=mega: you own one lane, `LANE_TREE`, a git tree of one version of a multi-rank operator, and the whole
operator is yours: make it faster than the frozen baseline on `TARGET_GUARDS` without failing correctness or
dropping a case below `REGRESSION_FLOORS`, by any design you judge best. The goal is the task's fusion target; a
correct head with fewer launches than any in `LADDER` is progress even before it beats the baseline, so commit it. `GOAL` is this turn's aim, `LAST_NOTE` /
`LANE_HEAD` where the lane stands, `BEST` the best verified lane, `TURN_S` your time. `LANE_TREE` missing:
`git clone -q PARENT_TREE LANE_TREE` and check out `PARENT_HEAD` if set; `REWIND_TO` set:
`git -C LANE_TREE checkout -q -B lane REWIND_TO` first. `PEERS` are the other lanes (trees, heads, notes): take
whatever of theirs helps (`git -C LANE_TREE fetch <tree> <head>`).

## Rules (NON-NEGOTIABLE)

- Edit only the files the task marks editable; never the UT, its scripts or tolerances, another lane, the
  baseline or the canonical workspace. Every GPU command: `cd LANE_TREE && bash SKILL_DIR/scripts/gpu_lock.sh
  GPU_ID <cmd>`; other lanes and the verifier share the GPUs.
- Work like one long session until `TURN_S` is nearly spent. Commit every correct checkpoint (`git commit -qam`),
  slower ones included; `note` and `next` are what your next turn starts from.
- `BOARD` is shared by every agent of this run and grows: list its entries (`grep -n '^## ' BOARD`), read the ones that
  bear on your goal, and append (never rewrite) what another lane could use:
  a measured number with its setup, a dead end and why, a bound, a bug. Entries start with `## <lane id> <title>`.
- `ARCHIVE` (may be empty): a file listing verified designs and measured facts from earlier runs, this operator first
  when it has any. Optional: start from or take what fits, measure everything yourself, and design your own way otherwise.
- Your numbers steer; an independent verify decides. `SKILL_DIR/knowledge/mega/measure.md` says what makes a
  number survive it. Optional references under `knowledge/mega/`: `tile_task_graph.md`, `fusion_preconditions.md`,
  `resource_partition.md`, `overlap_instrument.md`, `distributed_fusion.md`, `crash_bisection.md`.

## Outputs

Return `lane_id`, `tree`, `head` (the commit you stand behind), `correctness` (`pass`/`fail` from the full UT
on `head`), `author_score` (your base/candidate ratio on the target at `head`, null if unmeasured),
`per_case`, `launches` (per call per rank, if counted), `note` (what `head` is, two sentences), `next`.
