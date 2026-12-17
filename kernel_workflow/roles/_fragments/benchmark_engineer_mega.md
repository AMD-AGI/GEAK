### 6. mode=mega launches

After the baseline, count device launches per call per rank of the baseline on every timed case, and add
`baseline_launches: [{case, launches}]` to the return, plus `ab_perf_cmd` and `ab_correct_cmd`: the UT's own
performance and correctness commands as they run from a workspace root with no lock wrapper and no placeholder
(a fixed script times every verified head with them; correctness exits 0 on pass). Unless performance prints
`Perf: <ms> ms (<case>)` lines, add `ab_regex`: a Python regex with named groups `case` and `ms` matching the line
that carries this tree's own time per case (for a UT that times a baseline and a candidate itself, the candidate's). If the correctness output prints each output's error against an independent reference
(not against the baseline's output), add `ab_err` ({output name: Python regex with groups `case` and `err` matching
those lines}, e.g. `{"logits": "case=(?P<case>\\S+).*logits=(?P<err>[0-9.e-]+)"}`) and `ab_err_tol` (the task's
error tolerance): precision is then judged in code. Add `ab_launch_cmd`, the command that prints the launches per
call per rank (e.g. the task's `bash scripts/count_kernels.sh`), and, unless it prints `M=<case>: <n> kernels`,
`ab_launch_regex` (groups `case` and `n`): launches are then counted in code.
Two tools under `EVAL_DIR/harness/`, each handed out only after code checks it on the baseline: `ab_strict_cmd`, a
harder correctness check run from a tree root (output buffers filled with garbage between graph replays, other
inputs and routing; exit 0 = pass), with `strict_mutant_tree`, a copy of the baseline planted with a stale-output bug
it must fail; and `dev_cmd`, run as `dev_cmd <tree> [<tree> ...]`, which keeps the ranks and weights alive, reloads
each tree's kernels and prints the timing lines per tree, within 5% of the UT on the baseline. The positive control runs separately (PHASE=calibrate).

## PHASE=calibrate

mode=mega, beside the first authors: prove the measurement can see a known change, with the task's UT and
commands on `WORKSPACE` (the frozen baseline): add `POSITIVE_CONTROL.how` (a bounded device-side delay inside the
measured span, in a scratch copy, never in `WORKSPACE`) and run 4 alternating plain/delayed pairs on the target
case plus 4 plain/plain null pairs, all in ONE lease: one script under one `bash SKILL_DIR/scripts/gpu_lock.sh
GPU_ID <script>` (authors share the GPUs; one lease per run queues each run behind them, 70 min on MoE).
Return `positive_control: {control_pairs_pct: [...], null_pairs_pct: [...]}` (percent change of delayed vs plain
per pair, negative = slower).
