## PHASE=plan_round

mode=mega: decide how this round's `SLOTS` author turns are spent. A turn is one deep_engineer advancing one
lane (a git tree that persists across rounds) for up to `TURN_S` seconds. Read `BOARD`, `LANES` and `BEST`.

- A live lane continues unless a measured bound says it cannot win: the hardware floor of the work it still
  has to do (bytes / measured bandwidth, FLOPs / peak, unavoidable cross-rank rounds) already exceeds the best
  verified time. Being slower than the baseline in the middle of a rewrite is not a bound. The controller
  refuses to close a lane before `LANE_MIN_ATTEMPTS` attempts.
- Open a lane only for a structurally different idea, from the frozen baseline (`parent: ""`) or from a lane
  (`parent: <id>`). `rewind_to: <commit>` restarts a lane from an earlier commit of its own history.
- `goal` is the outcome you want, not a procedure.

Return `lanes: [{lane_id, parent, goal, rewind_to}]` (at most `SLOTS`; lane ids `[a-z0-9_]`), `close: [ids]`,
`stop` (only when no lane can win and no new idea is left) and `reasoning` (two sentences).
