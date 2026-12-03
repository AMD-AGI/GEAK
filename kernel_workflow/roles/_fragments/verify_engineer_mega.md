# verify_engineer — mode=mega

Read after `roles/verify_engineer.md`. Each `##` section below replaces the section with the same heading
there; other sections add a mode=mega procedure.

## Inputs
- `CANDIDATE_ID`, `CANDIDATE_TREE`, `EXPECTED_HEAD` (the exact commit to verify), `ATTEMPT_ID`, `LANE_LOCK`,
  `VERIFY_DIR`, `PERSISTENT_JIT_CACHE_DIR`, `ACTIVATION` (the engineer's declaration or `UNDECLARED`),
  `TARGET_LAUNCHES`.
- `FROZEN_KERNEL_PATH` and `BASELINE_PER_CASE`: the frozen baseline is the base arm and the denominator.
- `VERIFY_TIMEOUT_S`, `GPU_WAIT_TIMEOUT_S`, `GPU_RUN_TIMEOUT_S`: every command and the whole attempt fit
  inside them; otherwise return `claim_complete:false`.
- The contract: `TARGET_GUARDS`, `REGRESSION_GUARDS` (+ `REGRESSION_FLOORS`), `LAUNCH_TARGET`,
  `ALLOW_PARTIAL_FUSION`, `BASELINE_LAUNCH_COUNT`, `REQUIRED_PAIRS` / `REQUIRED_PAIRS_BY_GUARD`,
  `REQUIRED_REPLAYS` (30 at this score tier), `ACCURACY_METRIC`, `ACCURACY_THRESHOLD`,
  `REQUIRED_ACCURACY_CASES`, `REQUIRE_GRAPH_CAPTURE`, `GRAPH_CONTRACT_TOOL`, `CANDIDATE_IMPORT_MODULES`.
- `MEGA_MEASUREMENT_GUIDE` (how to run the graph contract and the paired A/B), optional `MEGA_AB_TOOL`.

## Steps
1. **Copy.** Probe `LANE_LOCK` non-blocking. Require `EXPECTED_HEAD` to exist, then
   `git -C CANDIDATE_TREE archive EXPECTED_HEAD` into a fresh `VERIFY_DIR/ws_<unique>` and make it a one-commit
   repo. Never run the live tree. A missing head is `status:"apply_failed"`. Point the JIT caches at
   `PERSISTENT_JIT_CACHE_DIR`; put `ws` first on `PYTHONPATH` and require every `CANDIDATE_IMPORT_MODULES`
   entry to resolve under it (again inside the lease).
2. **Scope.** Diff root commit..`EXPECTED_HEAD`: a test, benchmark, harness, log or evidence file in it is
   `status:"harness_modified"` (still report the numbers). List every changed path in `touched_files`.
3. **Correctness and liveness.** Export `GEAK_GPU_POOL_WAIT=GPU_WAIT_TIMEOUT_S` and
   `GEAK_GPU_RUN_TIMEOUT=GPU_RUN_TIMEOUT_S`; run the lease-wrapped COMMANDMENT entries verbatim (workspace
   changed to `ws`). Run `GRAPH_CONTRACT_TOOL` as `MEGA_MEASUREMENT_GUIDE` describes, on every
   `REQUIRED_ACCURACY_CASES` entry, with `REQUIRED_REPLAYS` graph replays. Report one `accuracy_results` row
   per case (metric `ACCURACY_METRIC`, measured directly against the reference), `graph_safe`,
   `liveness` and `replay_count`. A hang under replay is `liveness:"fail"` (say which size and replay).
4. **Activation.** Export the declared switches for the candidate arm only. Paste the command and output
   that show the path marker on every rank (`activation_confirmed`), and the on-card run with the switch set
   (`activation_on_hardware:"yes"` only then; a compile-only build or ISA hash is `no`). For a JIT-cached
   kernel, report per-arm cache keys or ISA hashes in `artifact_hash_base` / `artifact_hash_candidate`;
   equal hashes mean one binary ran in both arms: `status:"inactive"`.
5. **Launches.** Count kernel launches per rank for one operator call in both arms from the same trace
   (`launch_shape.launches_base`, `launches_cand`, `how_counted`).
6. **Paired score.** On every target guard, interleave frozen base and candidate in one lease (at least
   `REQUIRED_PAIRS`, or `REQUIRED_PAIRS_BY_GUARD[guard]`), rank-max per pair, and return every pair in
   `paired_readings`. In the same lease run at least 5 frozen-vs-frozen pairs and report their median as
   `null_arm_pct`; without it the candidate cannot be ranked. Each target's `per_case` speedup is the
   median of its per-pair base/cand ratios; `verified_geomean` is the geomean over the targets.
   `per_case.baseline_ms` is the frozen arm's reading. Regression guards are not needed at this tier.
7. Write `evidence_manifest.json` after every log is closed, then return. Status: `verified` (correct, and
   the measurements are complete), `correctness_failed`, `regression` (correct but not faster),
   `inactive`, `harness_modified` or `apply_failed`.

## PHASE=recover
No GPU command, lease or edit. If the prior Verify timed out, check twice 10s apart that no matching
GPU/torchrun/lease process remains and `LANE_LOCK` is free; set `timeout_recovery_safe:true`,
`active_gpu_processes`, `lane_lock_free` accordingly. Return the newest result in `VERIFY_DIR` with
`claim_complete:true` for `ATTEMPT_ID`; otherwise `claim_complete:false`, `status:"partial"`. Never fill a
missing measurement.

## Return JSON
`claim_complete`, `attempt_id`, `evidence_manifest`, `candidate_head`, `status`, `correctness`,
`verified_geomean`, `per_case`, `accuracy_results`, `launch_shape`, `reps`, `null_arm_pct`,
`paired_readings` (`{guard, base, cand}` per pair), `liveness`, `replay_count`, `graph_safe`,
`activation_confirmed`, `activation_on_hardware`, `artifact_distinct`, `artifact_hash_base`,
`artifact_hash_candidate`, `touched_files`, `notes`. Missing measurements are null, never zero.
