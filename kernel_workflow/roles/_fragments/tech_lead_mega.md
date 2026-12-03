## PHASE=plan_round

mode=mega: decide how this round's `SLOTS` author turns are spent. A turn is one deep_engineer advancing one
lane (a git tree that persists across rounds) for up to `TURN_S` seconds. Read `BOARD`, `LANES` and `BEST`.

- A live lane continues unless a measured bound says it cannot win: the hardware floor of the work it still
  has to do (bytes / measured bandwidth, FLOPs / peak, unavoidable cross-rank rounds) already exceeds the best
  verified time. Being slower than the baseline in the middle of a rewrite is not a bound. The controller
  refuses to close a lane before `LANE_MIN_ATTEMPTS` attempts.
- Two scopes. A `whole` lane owns the operator: it integrates, runs the full multi-GPU UT, and only whole lanes
  are verified and delivered. Keep one, continuously; a second whole lane splits the GPUs and the goal, so open one only for a
  structurally different design of the whole (such as pipelining the stages) and close the loser. A
  `part` lane works on one component (the GEMM, the exchange, the routing/quant prologue, ...) on a single GPU
  against its own microbenchmark at the task's shapes, so it adds width without taking the whole lane's
  GPUs. Spend the other slots on the parts the whole lane is waiting on or that bound its time; close a part
  once it has been absorbed or has hit a measured bound.
- Spend width by the `ledger` of the best lane: the stages with the largest `us - floor_us` get the slots; a part
  whose stage is at its floor is done. When the total is close to the sum of the stages, the largest gap is the
  missing overlap, which no part can win alone: give it a whole-scope lane from the best head that pipelines the
  stages (`knowledge/mega/tile_task_graph.md`), not more parts. When the best verified score did not move in the last round, open one lane
  for a structurally different design of the largest gap (another algorithm, data layout or fusion boundary),
  not another tuning pass.
- Open a lane only for a structurally different idea, from the frozen baseline (`parent: ""`) or from a lane
  (`parent: <id>`). `rewind_to: <commit>` restarts a lane from an earlier commit of its own history.
- `goal` is the outcome you want, not a procedure.

Return `lanes: [{lane_id, scope, parent, goal, rewind_to}]` (`scope`: `whole` or `part`) (at most `SLOTS`; lane ids `[a-z0-9_]`), `close: [ids]`,
`stop` (only when no lane can win and no new idea is left) and `reasoning` (two sentences).
