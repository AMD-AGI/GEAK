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
- Precision is judged per output: when the UT prints each output's error, a head whose error exceeds the
  baseline's by more than `mega_error_ratio` (default 1.25x) or 5% of the tolerance fails, whatever its speed.
- Know where the time goes when it decides your next step. With several launches, split it per kernel with the
  profiler. In one kernel stages overlap: time them inside (timestamps) only when you need to locate a bottleneck,
  e.g. progress stalled; an instrumented build's time is never a score. Put the split in `note`.
- `PARTS`/`FACTS`, when given, build your design, not choose it: grep them when you need a block (sync, peer write,
  GEMM tile) or how this GPU or a library behaves. Your numbers steer; a verify decides. `AB_CMD`, when given, is the verifier's own script on your committed `HEAD` (2 pairs, a few lines out): its target
  ratio is your `author_score`. Iterate faster as `SKILL_DIR/knowledge/mega/measure.md` says; report `AB_CMD`'s.

## Outputs

Return `lane_id`, `tree`, `head` (the commit you stand behind), `correctness` (`pass`/`fail` from the full UT
on `head`), `author_score` (your base/candidate ratio on the target at `head`, null if unmeasured),
`per_case`, `launches` (per call per rank, if counted), `note` (what `head` is, two sentences), `next`.
