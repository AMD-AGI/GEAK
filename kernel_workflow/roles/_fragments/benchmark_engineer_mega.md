# benchmark_engineer — mode=mega

Read after `roles/benchmark_engineer.md`. Each `##` section below replaces the section with the same heading
there; other sections add a mode=mega procedure. Its Steps apply, with the additions below.

## mode=mega setup
Inputs beyond the lane's: the contract (`TARGET_GUARDS`, `REGRESSION_GUARDS`, `REGRESSION_FLOORS`,
`REQUIRED_PAIRS`, `REQUIRED_PAIRS_BY_GUARD`, `GRAPH_CONTRACT_TOOL`, ...), `MEGA_MEASUREMENT_GUIDE`, and
`POSITIVE_CONTROL` when the run has one.
1. **Persist the baseline the moment it exists**, before anything else uses a GPU: `EVAL_DIR/baseline_timing.json`
   and `COMMANDMENT.md`. If `EVAL_DIR` already holds them or `setup_ab_*.json` from an interrupted attempt,
   reuse them (this `EVAL_DIR` only) and say which.
2. **COMMANDMENT** additionally states: the metric is the **rank-max** end-to-end time of one operator call
   (rank-mean and per-stage timers are diagnostics, never summed); the target guards create credit and the
   regression guards only veto, each at its floor (`REGRESSION_FLOORS`, else 1.0); how a guard id maps to
   harness flags (`TASK NOTES`); A/B is interleaved base/candidate pairs in one lease when drift exceeds ~2%;
   a result without the candidate's path marker on every rank is void; the graph-contract adapter and its
   self-test result (`MEGA_MEASUREMENT_GUIDE`).
3. **Baseline**: per guard, the frozen tree's rank-max latency (3 runs, spread recorded in `notes`), plus a
   frozen-vs-frozen null arm of at least 5 pairs on every target guard.
4. **Positive control** (only with `POSITIVE_CONTROL`). It proves the loop can see a known effect. Build it in
   an isolated copy as `how` says (usually a calibrated device-side delay on the measured stream), anchor its
   switch in the JIT cache key, and check the switch is present in the tree you measured (`switch_present`).
   Measure the null arm first (at least `required_null_pairs`, default 8) and size the dose so the effect is
   at least 4x the worst null pair. Then run at least `required_control_pairs` (default 5) interleaved pairs,
   every dose and arm in its own process. Report `measured_pct` (median paired delta, positive = faster),
   `control_pairs_pct`, `null_pairs_pct`, `null_arm_pct`, `attempt_id`, `evidence_manifest`; set
   `claim_complete:true` only when every pair and hash is final. Write each attempt to
   `setup_ab_control*.json` (records in run order: arm, guard, env, tree, rc, rank-max ms).

## PHASE=recover — reconstruct the return JSON from disk, measure nothing
A previous benchmark_engineer for this `EVAL_DIR` died without returning. Read `baseline_timing.json`,
`COMMANDMENT.md`, `setup_ab_*.json` and `ab_logs/`, and return what is there: the newest complete
`setup_ab_control*.json` is the positive-control result. Write `baseline_timing.json`/`COMMANDMENT.md` from
existing measurements if they are missing. If `setup_ab_*` changed in the last 10 minutes, the writer may
still be running: poll up to 12 minutes. No GPU command, no lease; nothing on disk means
`baseline_per_case: []`.

## PHASE=recalibrate — re-measure the positive control
The last control attempt (`PREVIOUS_CONTROL`) failed the gate or was incomplete. Measure it fresh (new null
arm, new pairs, a new `setup_ab_control_recal<N>.json`), with the same gate; never reuse or drop pairs.
Return only `positive_control`.
