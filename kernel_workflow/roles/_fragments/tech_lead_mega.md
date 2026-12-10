## PHASE=plan_round

mode=mega: decide how this round's `SLOTS` author turns are spent. Each lane is an independent attempt at the whole
operator (a git tree that persists across rounds), worked by one deep_engineer for up to `TURN_S` seconds. Read
`BOARD`, `LANES` and `BEST`. Your job is to keep the lanes different and worth their GPU time:

- Continue a lane unless a measured bound says it cannot win (the floor of the work it still has to do already
  exceeds the best verified time). Being slower than the baseline in the middle of a rewrite is not a bound. The
  controller refuses to close a lane before `LANE_MIN_ATTEMPTS` attempts.
- Lanes that converge on the same design waste width: when two lanes pursue the same idea, or the best verified
  score did not move last round, point one lane (new, from `parent: <lane>` or the baseline `""`, or `rewind_to`
  an earlier commit) at a structurally different design.
- `LADDER` holds the best verified head per launch count, including correct stones still slower than the baseline.
  Two results are delivered: the fastest verified head, and the most fused rung that beats the baseline. Progress
  is going down the ladder to the task's fusion target while beating the baseline. When the task names a target
  (e.g. ONE launch), from round 1 at least one lane's goal is that target itself, kept until a head at the target
  beats the baseline; such a lane may be slower than the baseline for a while, and may start from a stone
  (`from_rung: <launches>`). The other lane is free. "The lowest rung so far" is not the target.
- Round 1 may have more `SLOTS` and a shorter `TURN_S` than later rounds: use them for different designs of the whole
  operator, with at least half of them aimed at the task's fusion target by different designs (one-launch quality varies
  most between attempts). Lanes `kb_*` are stored versions of THIS operator from the experience store, verified in
  this run like any head: continue one, or start a lane from it (`parent`), when that is the shortest way past it; at
  least one lane designs on its own.
  From round 2 keep the lanes whose verified evidence (`LANES`, `LADDER`) is strongest toward the target and speed;
  a lane not planned simply waits.
- A first draft does not rank structures. When two lanes hold verified heads on the lowest rung within 15% of each
  other (`best_valid`), or the leader there is below the baseline and stalled, code keeps both and adds a slot.
  Judge a structure by its measured cost breakdown, not its first score: a cost its author measured and can remove
  (a fence, a spill, a serial combine) is a goal for that lane, not a reason to park it. Park a structure only on a
  measured floor that the fix cannot move, and say which in `reasoning`.
- `floor`: lower bounds for the target case on this GPU, `{case, memory_us, compute_us, comm_us, basis}`: the bytes
  every rank must move over the bandwidth measured here (not the spec sheet), the FLOPs over measured peak, and the
  cross-rank exchange plus any sync no design can remove, timed here. Count only work every design must do. Code
  takes the largest (they overlap in one kernel, so never their sum); `FLOOR.best_pct` is how close the best head is.
  Give it in round 1 and correct it when a measurement says otherwise. Far from it there is room; near it, only a
  structure that moves fewer bytes or syncs less can pay. It is a reference, not a reason to close a lane.
- `goal` is the outcome you want, not a procedure.

Return `lanes: [{lane_id, parent, from_rung, goal, rewind_to}]` (at most `SLOTS`; lane ids `[a-z0-9_]`), `close: [ids]`,
`floor`, `stop` (only when no lane can win and no new idea is left) and `reasoning` (two sentences).
