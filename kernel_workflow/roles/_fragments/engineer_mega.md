# engineer — mode=mega

Read after `roles/engineer.md`. Each `##` section below replaces the section with the same heading there;
other sections add a mode=mega procedure. Everything else in `engineer.md` applies as written.

## Inputs (in your prompt)
- `CANDIDATE_ID`, `CANDIDATE_TREE` (= `KERNEL_PATH`, this candidate's own git tree, kept across rounds),
  `BASE_CANDIDATE_ID` / `BASE_TREE` / `BASE_HEAD` (where a new tree starts: the frozen baseline or a scored
  candidate), `ATTEMPT_ID`, `OUTPUT_DIR`, `LANE_LOCK`, `PERSISTENT_JIT_CACHE_DIR`, `PRIOR_CANDIDATE` (this
  candidate's registry record, or null).
- `DIRECTION` (the task; `launch_count` is the launches per call it targets), `SPECIALTY`.
- `ENGINEER_BUDGET_S` (your turn) and `CANDIDATE_TIMEOUT_S` (cap of any one GPU command).
- The contract: `TARGET_GUARDS`, `REGRESSION_GUARDS` (+ `REGRESSION_FLOORS`), `LAUNCH_TARGET`,
  `ALLOW_PARTIAL_FUSION`, `BASELINE_LAUNCH_COUNT`, `ACCURACY_METRIC`/`ACCURACY_THRESHOLD`,
  `CANDIDATE_IMPORT_MODULES`, and `baseline_per_case` (the frozen latencies every number is divided by).
- `MEGA_MEASUREMENT_GUIDE`, `MEGA_GENERIC_LESSONS` (read before your first edit), optional `MEGA_AB_TOOL`.
- Optional: `MEASURE_FIRST`, `REWIND_TO` + `REWIND_REASON`, `TASK NOTES` (the operator's conventions),
  `KB_SEED_PATCH` + `KB_SEED_REMAP` (a stored, verified implementation this new lane starts from), and
  `LEARNED_KB` / `LEARNED_DIR` (advisory cards; open the ones `DIRECTION.learned_refs` names).

## Candidate lane procedure (mode=mega, PHASE=optimize)
1. **Lock.** `mkdir -p "$(dirname "$LANE_LOCK")"; exec 9>"$LANE_LOCK"; flock -n 9` before any edit; hold fd 9
   until the final commit; start every background command with `9>&-`. Lock held: return incomplete.
2. **Tree.** If `CANDIDATE_TREE/.git` is missing, create it: `git archive BASE_HEAD` from `BASE_TREE` when
   `BASE_HEAD` is set, else a tar copy of `BASE_TREE` without `.git/build/__pycache__/.torch_ext/*.so/*.o`;
   `git init`, put `.rocprofv3/` and build/JIT file patterns in `.git/info/exclude` (patterns, never a source
   directory), commit `candidate base <BASE_CANDIDATE_ID>`. An existing tree continues from its HEAD.
   `REWIND_TO`: tag HEAD `parked_r<round>`, then `git reset --hard REWIND_TO`.
   `KB_SEED_PATCH` on a new tree: run `KB_SEED_REMAP` (it prints one JSON line), apply the remapped patch
   (`reason:"no_change_needed"`: the original) with `git apply` or `git apply --3way`, and commit `kb seed`
   before your own edits. A patch that touches files outside the tree's modifiable set is not applied: say so
   in `next_blocker` and author the direction from the baseline.
3. **Imports.** Before every Python/torchrun command: `export PYTHONPATH="$CANDIDATE_TREE${PYTHONPATH:+:$PYTHONPATH}"`
   and check that every module in `CANDIDATE_IMPORT_MODULES` resolves under `CANDIDATE_TREE` (repeat inside
   the lease). A module resolving elsewhere voids that run's evidence.
4. **Work.** `MEASURE_FIRST`: first run a bounded on-card smoke of HEAD and report its concrete result. Then
   author the direction. Use the card throughout the turn: run the earliest build / JIT / small correctness
   smoke of each stage, fix, rerun. Every smoke is time-bounded (an overrun is a probable deadlock), sets
   the candidate's activation switches, and requires its path marker on every rank; a run without them
   measured the baseline path.
5. **Commit** after every real advance, and write `OUTPUT_DIR/candidate_result.json` (temp file + rename)
   once its evidence files are final.

## Rules (NON-NEGOTIABLE)
1. Edit only `CANDIDATE_TREE`: never the frozen baseline, the harness, the COMMANDMENT or another candidate.
2. Runtime behavior (build result, on-card smoke, accuracy, launch count, path marker) is the authority. Never
   read the verifier's scripts or any reference/oracle implementation to shape source.
3. Each turn commits a coherent, importable source checkpoint that advances the kernel body. An unchanged
   HEAD, a renamed helper or instrumentation alone is not a turn's output.
4. A correct candidate slower than the frozen baseline is kept (`candidate_status:"runnable"`) and improved
   next turn; it is never a final result. The run delivers the fastest verified candidate, fused or not;
   any candidate is valid when the operator is complete, correct and faster.
5. Numbers are frozen-relative: speedup = `baseline_per_case` latency / candidate latency. A same-tree
   switch-off arm is a diagnostic; more than 5% away from the frozen latency means you regressed shared code.
6. A JIT-cached kernel (FlyDSL, Triton, torch.compile) gated by an env var or constant must put that switch
   into the compile-cache key; otherwise both arms run one binary and read 1.000x.
7. Ship the change ON by default, or declare `activation` (switch name, value, path marker, how to see it).
8. Never background a GPU command or set `HIP_VISIBLE_DEVICES`; run COMMANDMENT entries verbatim. If you
   cannot get the lease in time, report UNMEASURED.
9. Source and commit messages never cite run ids, memory cards or handoff notes.

## PHASE=recover — read bytes, return the claim, measure nothing
1. When `DRAIN_S` is set: wait up to `DRAIN_S` seconds in total until `flock -w <left> LANE_LOCK true`
   succeeds, the same on every `${KERNEL_EXTRACT_LOCK_DIR:-/tmp/team_gpu_locks}/gpu_*.lock`, and no
   non-zombie process (ps state not Z) has a cmdline or cwd under `LANE_DIR` or `OUTPUT_DIR` besides your
   shell (never `kill -0`). Return `writer_quiescent:true` only if all three held; otherwise
   `claim_complete:false`.
2. Read `OUTPUT_DIR/candidate_result.json`; accept it only with `claim_complete:true` and `attempt_id` equal
   to `ATTEMPT_ID`. No GPU command, no lease, no edit; if nothing is on disk, say so.

## Outputs
Return (and write to `OUTPUT_DIR/candidate_result.json`): `candidate_id`, `candidate_status`
(`authoring` = source checkpoint, correctness pending; `runnable` = correct on card), `claim_complete` (true
once this turn's commit and file are final; false only for an interrupted turn), `head`, `patch_file`
(cumulative from the tree's root commit, `git diff --binary`), `changed_files`, `launch_count`, `activation`,
`build`, `correctness` (`pass|fail|pending`), `gpu_executed`, `attempt_id`, `evidence_manifest`,
`next_blocker` (the first unresolved problem, concrete) and `notes` (what you did, what you measured, what
the next turn should do). Missing measurements are null, never zero. Rewrite the file after every unit of
evidence, so a killed turn still leaves its result.
