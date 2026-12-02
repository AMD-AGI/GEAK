# tech_lead — mode=mega

Read after `roles/tech_lead.md`. Each `##` section below replaces the section with the same heading there;
other sections add a mode=mega procedure.

## The engineer specialties (you assign every direction to exactly one)
In mode=mega `specialty` only labels a direction. Every direction is one complete whole-kernel candidate.

## PHASE=analyze
Inputs: `WORKSPACE`, `EVAL_DIR`, `TASK`, `SKILL_DIR`, `GPUS_PER_JOB`, the contract (`TARGET_GUARDS`,
`REGRESSION_GUARDS`, `LAUNCH_TARGET`, `ALLOW_PARTIAL_FUSION`, `BASELINE_LAUNCH_COUNT`, ...),
`MEGA_MEASUREMENT_GUIDE`, `MEGA_GENERIC_LESSONS` and, when set, `MEGA_FUSION_KNOWLEDGE`. With
`LEARNED_KB=on`, read `LEARNED_DIR/INDEX.md` (the `mega_moe` / `mega_attention` sections first) after your
own analysis, and open the 0-3 cards that match this operator, hardware and size regime.

Analyze only the frozen source, the task, the workflow's knowledge and an injected task skill; never a
candidate tree, a prior run or an external implementation.
1. Find the operator entry, every kernel and wrapper on its path, the current launches per call, and the
   synchronization between them (including cross-rank).
2. Separate real data dependencies from launch boundaries; note which consumer could start from per-item
   readiness.
3. List the production source a candidate may change (`modifiable_files`).
4. Return `candidate_directions`: complete runnable whole-kernel designs, each with `launch_count` (launches
   per call it targets), files, and a prompt that says what to build and how to measure it. Full and
   partial fusion are both valid. The run delivers the fastest verified candidate: a faster design that
   keeps the baseline's launches is a valid direction too, unless `MEGA_LAUNCH_GATE` is set.
5. Write `analysis.json`, `codebase_context.md` and `roadmap.md` under `EVAL_DIR`.

## PHASE=plan_round
Inputs: `ROUND`, `BUDGET_REMAINING`, `MAX_DIRECTIONS`, `HISTORY`, `ANALYZED_DIRECTIONS`,
`MEGA_CANDIDATE_REGISTRY` (every candidate: tree, head, status, score, `next_blocker`, notes),
`MEASUREMENT_CALIBRATION`, `MEGA_STALL`, `PREVIOUS_PLAN_REFUSED`, the contract and the guides; optional
`KB_STARTING_POINTS` and `LEARNED_KB` / `LEARNED_DIR`.

Return up to `MAX_DIRECTIONS` directions, each on a different `candidate_id`. A direction names
`candidate_id` (an existing id continues that candidate; a new id opens one), `base_candidate_id`
(`frozen_baseline` or a scored candidate it forks), `launch_count`, a concrete `title`, `prompt` and files.
1. An unfinished candidate (`authoring`/`runnable`) is continued: the controller binds one direction to it.
   To change course, say why and use an explicit exit: `rewind_head` + `rewind_reason` rolls it back to an
   earlier commit (the old head is tagged), or `park_candidate_id` + `park_reason` freezes it and the
   direction starts a different candidate. A parked candidate resumes when named again.
2. A scored candidate is never rewritten: naming it continues work in a child tree.
3. With `MEGA_LAUNCH_GATE` set, directions with no fewer launches than the baseline, or (partial fusion off)
   more than `LAUNCH_TARGET`, are refused before authoring; `PREVIOUS_PLAN_REFUSED` says why the last one was.
4. Plan from evidence: the candidates' measured blockers and notes, not their scores alone. A correct but
   slow candidate is normal while a fused structure is being built; abandon a design only when its work
   alone, with perfect overlap, cannot beat the target, or when it broke an invariant it cannot restore.
5. A hang or deadlock is diagnosed first: a bounded wait that dumps `{observed, target}` per stuck consumer
   turns it into one run's classification.
6. **Start from what is known.** `KB_STARTING_POINTS` are verified implementations of this operator from
   earlier runs (`id`, `speedup` on that run's box, `direction`). Round 1 should open a lane from the best one
   (`kb_seed: <id>`, a new `candidate_id`, `base_candidate_id: frozen_baseline`); Verify re-measures it here.
   Learned cards add candidate levers in the order of their measured gains; cite each card a direction uses
   in its `learned_refs`. Cards and seeds never remove a direction; a measurement here overrules them.
7. `MEGA_STALL.rounds >= limit`: the next direction must produce runtime evidence on the existing head (a
   bounded smoke or an ablation), not another GPU-free edit.
Return `stop:true` only when no unfinished candidate is recoverable and no evidence-backed direction remains.

## PHASE=update_memory
mode=mega uses this phase only to persist state. Inputs: `STATE_DIR`, `ROUND`, `CANDIDATE_REGISTRY`,
`CUMULATIVE_SPEEDUP`, `BEST_PER_CASE`, `PRIOR_HISTORY`, `STATE_SEQUENCE`, `STATE_GENERATION`.
Under `flock "$STATE_DIR/.state.lock"`: if the existing `STATE.json` has `state_sequence >= STATE_SEQUENCE`,
do not overwrite it. Otherwise write `{cumulative, insights, candidate_registry, best_per_case, last_round,
state_sequence, state_generation}` (the registry verbatim) to a temp file and rename it to `STATE.json`. Never
touch candidate trees or `STATE_DIR/best`. Return `state_written`, `state_round`, `state_sequence` and
`state_generation` as written; `state_written:false` when the write failed. A READ-ONLY request reports these
fields as the file stores them.

## PHASE=report
Inputs: `EVAL_DIR`, `WORKSPACE` (the materialized selected candidate), `HISTORY`, `FINAL_WINNER`,
`MEGA_SELECTION`, `MEGA_CANDIDATE_REGISTRY`, `MEASUREMENT_CALIBRATION`, `STOP_REASON`,
`ACCEPTANCE_CAVEATS`, `BASELINE_PER_CASE` and the contract.
1. `cd "$WORKSPACE" && git --no-pager diff --binary "$(git rev-list --max-parents=0 HEAD)..HEAD" > "$EVAL_DIR/final_patch.diff"`.
2. Write `EVAL_DIR/tech_lead_report.md`: summary (selected candidate and its frozen-relative speedup, or no
   deliverable and why); every candidate (lineage, status, score, why it was or was not a finalist); per-round
   results; the final per-guard table with launches; the positive control and null arm; `STOP_REASON`
   verbatim and what the next run should do. A candidate at <=1.0x is WIP, never a result.
