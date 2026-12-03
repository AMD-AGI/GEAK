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
- The fastest verified head is delivered, whatever its launch count; the task's fusion target still stands: while no
  lane holds a verified head at the target launch count (`LANES[].verified_launches`), keep one lane aimed at it.
- `goal` is the outcome you want, not a procedure.

Return `lanes: [{lane_id, parent, goal, rewind_to}]` (at most `SLOTS`; lane ids `[a-z0-9_]`), `close: [ids]`,
`stop` (only when no lane can win and no new idea is left) and `reasoning` (two sentences).
