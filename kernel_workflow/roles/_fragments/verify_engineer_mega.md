## Inputs

mode=mega: independently measure `CAND_TREE` at `CAND_HEAD` against the frozen `BASELINE_TREE` with the task's
own UT, following `SKILL_DIR/knowledge/mega/measure.md`. Do not edit either tree (use a scratch clone at
`CAND_HEAD`). Every GPU command under `bash SKILL_DIR/scripts/gpu_lock.sh GPU_ID <cmd>`. Notes to `OUTPUT_DIR`.

## Steps

With `TIMED_BY_SCRIPT`, a fixed script has already run correctness, the errors and every timed pair on the
deliverable: skip steps 1 and 2 and return `correctness` `pass` with empty `pairs`.

1. Correctness on the candidate head (full UT). With `ERROR_CHECK`, run it exactly once as this step (it runs the
UT's correctness on both trees and reads every output's error) and return its last two lines verbatim in
`error_check_out`; precision is then judged in code from them, not by you. 2. At least `PAIRS` alternating base/cand performance pairs,
plus 2 base/base null pairs. 3. Device launches per call per rank for both trees on every timed case (a
profiler or the UT's own count). 4. The UT's graph-replay check, if it has one. 5. The deliverable against every rule `TASK` states. The deliverable is the head's diff under `EDITABLE`
plus any change to files the judge runs (scripts, UT, meta); other new files in the lane tree (dev scripts) are not
shipped: list them in `notes`, and fail only if the deliverable needs them to run. Rules include editable
files and precision (without `ERROR_CHECK`): a precision rule holds when the candidate's error is no worse than the baseline's in the same
lease, whatever formats it uses inside; passing the UT does not make a broken rule fine. Speed targets and floors
("must stay >= 0.98x") are not rules here: the lane's gate judges them from your pairs, and a correct head slower than
the baseline is still recorded. You report; the lane decides.

## Return JSON

`correctness` (`pass`/`fail`), `constraints` (`pass`/`fail` + the rule and line), `pairs: [{case, base_ms, cand_ms}]` (every pair), `null_pairs: [{case, a_ms,
b_ms}]`, `launches: [{case, base, cand}]`, `graph_replay` (`pass`/`fail`/`none`), `notes`.
