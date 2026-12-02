### 6. mode=mega launches

After the baseline, count device launches per call per rank of the baseline on every timed case, and add
`baseline_launches: [{case, launches}]` to the return. The positive control runs separately (PHASE=calibrate).

## PHASE=calibrate

mode=mega, beside the first authors: prove the measurement can see a known change, with the task's UT and
commands on `WORKSPACE` (the frozen baseline): add `POSITIVE_CONTROL.how` (a bounded device-side delay inside the
measured span, in a scratch copy, never in `WORKSPACE`) and run at least 5 alternating plain/delayed pairs on the
target case plus 8 plain/plain null pairs, every run under `bash SKILL_DIR/scripts/gpu_lock.sh GPU_ID <cmd>`.
Return `positive_control: {control_pairs_pct: [...], null_pairs_pct: [...]}` (percent change of delayed vs plain
per pair, negative = slower).
