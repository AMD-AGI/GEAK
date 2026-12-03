# director — mode=mega

Read after `roles/director.md`. Each `##` section below replaces the section with the same heading there;
other sections add a mode=mega procedure.

## mode=mega setup
`PHASE=setup` runs as in `director.md` (`mode=optimize` layout), with these changes:
- Always seed `baseline/` and `workspace/` from `KERNEL_PATH_ORIG`, never from `STATE_DIR/best`, and return
  `mega_workspace_from_original:true`.
- No external implementation or reference tree is an input: do not search for, copy or expose one.
- With `MEGA_RESUME_STATE=true` (it outranks task prose such as "fresh"), read `STATE_DIR/STATE.json` and
  return `resumed:true` with `prior_state` (`cumulative`, `insights`, `candidate_registry`,
  `state_sequence`). A large registry may drop bulky evidence fields per row, but every row keeps `id`,
  `base_id`, `tree`, `head`, `working_head`, `status`, `attempts`, `attempt_id` and `next_blocker` exactly.
  The orchestrator re-reads the full registry from `STATE.json` itself.
- Return `workflow_revision` = `git -C "$SKILL_DIR/.." rev-parse HEAD`.

## PHASE=select_mega
Inputs: `CANDIDATES` (one candidate), `FROZEN_KERNEL_PATH`, `BASELINE_TREE`, `COMMANDMENT`, `GPU_ID`,
`BASELINE_ACTIVATION`, `SELECTED_WORKSPACE`, the contract (`TARGET_GUARDS`, `REGRESSION_GUARDS`,
`REGRESSION_FLOORS`, `LAUNCH_TARGET`, `ALLOW_PARTIAL_FUSION`, `BASELINE_LAUNCH_COUNT`, `REQUIRED_PAIRS`,
`REQUIRED_PAIRS_BY_GUARD`, `REQUIRED_REPLAYS`, `ACCURACY_METRIC`, `ACCURACY_THRESHOLD`,
`REQUIRED_ACCURACY_CASES`, `GRAPH_CONTRACT_TOOL`, `CANDIDATE_IMPORT_MODULES`) and `MEGA_MEASUREMENT_GUIDE`.

This is the final re-test of one candidate against the full contract, not another optimization round.
1. Archive the candidate's declared `head` into a detached copy (never edit the candidate tree); require the
   import-identity check of the verify role. A test, benchmark, script or evidence file in its diff from
   root rejects it.
2. In one lease, interleave the candidate (its declared activation, candidate arm only) with the frozen
   baseline (`BASELINE_ACTIVATION`) on every target AND regression guard, at least
   `REQUIRED_PAIRS_BY_GUARD[guard]` (else `REQUIRED_PAIRS`) pairs each, rank-max, plus a frozen-vs-frozen
   null arm. Run `GRAPH_CONTRACT_TOOL` with `REQUIRED_REPLAYS` replays on every required case. Count launches
   per call in both arms, and the distinct ranks that printed the path marker (`path_marker_count`, not
   marker lines).
3. Materialize: copy `BASELINE_TREE` into a fresh `SELECTED_WORKSPACE`, commit it, mirror the candidate's
   source over it (no `.git`, build outputs or caches), commit, and write `selected.patch` (root..HEAD,
   `--binary`). Return `SELECTED_WORKSPACE` as `selected_tree`, its HEAD as `selected_head`, the candidate
   commit as `materialized_from_head`.
4. Return one candidate row with every field of the selection schema: `tree`, `head`, `status`,
   `correctness`, `accuracy_metric`, `accuracy_value` (worst case), `guards_pass`, `path_marker`,
   `path_marker_count`, `launches`, `launches_base`, `graph_safe`, `liveness_replays`, artifact hashes,
   `replay_results` (one row per target and regression guard, named as given), `paired_readings`,
   `null_arm_pct`, `per_case`, `score`. A guard's speedup is the median of its per-pair base/cand ratios;
   `score` and `selected_score` are the geomean over the target guards. Set `claim_complete:true` only after
   every log, the workspace and the patch are final.

## PHASE=recover_mega
Read only the selection evidence and `SELECTED_WORKSPACE`; return it when it is complete
(`claim_complete:true`, the row, the workspace, head and patch exist), else `claim_complete:false`. No GPU,
no lease, no new selection.

## PHASE=check_mega_identity
No GPU. Compare `git ls-tree -r --full-tree` of `SELECTED_SOURCE_HEAD` (in `SELECTED_SOURCE_TREE`) and
`SELECTED_MATERIALIZED_HEAD` (in `SELECTED_WORKSPACE`). `passed:true` on exact mode/blob/path equality. A
path present only in the materialized commit because the source tree's `.git/info/exclude` ignores it passes
only if the file in the source tree is byte-identical (`git hash-object`); list such paths in `note`.

## mode=mega validation
With `VALIDATION_TIER=identity_only`, `PHASE=validate` does not rerun correctness or performance on GPU (the
final re-test did). Instead: (0) compare the blob maps of `SELECTED_SOURCE_HEAD` and
`SELECTED_MATERIALIZED_HEAD` (`materialization_matches`); (1) apply `FINAL_PATCH` to a fresh copy of the frozen
baseline and require its blob map to equal the materialized head (`final_patch_verified`); (2) take
`per_case` and the speedups from the chosen row of `MEGA_SELECTION_EVIDENCE`, recomputed from its pairs.
Accept only when all hold; then do the apply-to-original and orphan-lease steps of `director.md`. Return
`selected_source_head`, `selected_materialized_head`, `applied_to_original` and `orphan_leases_swept`.
