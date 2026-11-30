### 6. mode=mega calibration

After the baseline, prove the measurement can see a known change, with the same UT and commands: add
`POSITIVE_CONTROL.how` (a bounded device-side delay inside the measured span, in a scratch copy, never in the
workspace) and run at least 5 alternating plain/delayed pairs on the target case plus 8 plain/plain null
pairs. Also count device launches per call per rank of the baseline on every timed case.

Add to the return: `positive_control: {control_pairs_pct: [...], null_pairs_pct: [...]}` (percent change of
delayed vs plain per pair, negative = slower) and `baseline_launches: [{case, launches}]`.
