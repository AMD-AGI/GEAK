# mode=mega

## Principle

A bare Claude Code session already writes, builds, measures and decides how to split a problem. mode=mega must not
do any of that for it. It adds only what one session cannot give itself, and adds each with one mechanism:

| A session lacks | Seen on MoE EP8 (MI300X) | mode=mega adds |
|---|---|---|
| Persistence | it stops once it judges the work done: 6-56% of an 8-16 h budget used | a lane is resumed from its own notes until the deadline |
| Trusted numbers | its readings run 1-2% optimistic and single runs are noisy | one gate in code, on new bests only, beside the work |
| A second opinion | one trajectory: the same structure ended at 1.58x and at 1.38x | independent full trajectories, a shared board, a lead that keeps them different |
| Memory past its context | a new turn rereads everything | a lane registry (tree, head, note, next) and the board |

The binding resource is the 8-GPU measurement: a UT launch costs ~33 s fixed and holds all GPUs, and one full lane
already keeps them busy for more than half the time. Width is therefore sized to that capacity, not to ideas.

## Mechanisms

```
Setup, Benchmark (baseline only)  ->  round loop: plan -> lanes (each: turns until its window ends; a new best or a
new lowest launch count is verified beside the next turn) -> registry + state  ->  final re-measure (fixed script)
-> install (code) -> patches exported by code -> Report / Validate
                                      positive control runs beside round 1; nothing is accepted until it passes
```

- **Lanes**: each an independent attempt at the whole operator on its own git tree, persisting across rounds;
  continue, open from a lane, a rung or the baseline, rewind to a commit. Authors see their peers and may take
  their code; a shared append-only board carries measurements, dead ends and bugs.
- **Width**: `mega_directions` lanes per round (default 2). Round 1 may be wider and shorter
  (`mega_directions_r1`, `mega_turn_s_r1`): several whole designs, then the lead keeps the lanes with the strongest
  verified evidence. When the task names a fusion target, at least one lane aims at that target from round 1.
- **Persistence**: a lane owns a window (`mega_turn_s`, default 3 h); an author that stops early takes another turn
  from its notes while 30 min remain; a quick turn with no new commit ends the window. Only `deadline_epoch` ends a
  run; 45 min are kept for the final re-measure.
- **Gate** (`megaGate`, code): correctness, the task's stated rules judged on the deliverable (a precision rule
  holds when end-to-end error is no worse than the baseline's), graph replay, paired A/B against the frozen
  baseline beyond 3x the median null deviation with at most one losing pair in five, regression floors, launches.
  Speed targets and floors are the gate's, never a rule for verify to fail. `megaCalibrated`: a positive control
  inside its band and above the same noise; a failed calibration pools up to three leases.
- **Fusion ladder**: the best verified head per launch count, including correct heads still slower than the
  baseline (a head with fewer launches than any rung is verified at any speed). Lanes can start from any rung
  (`from_rung`).
- **Delivery, decided in code end to end**: the fixed script `scripts/mega_ab.py` re-measures up to three
  finalists (the task's own UT, one lease, ABBA and null pairs, a checksum; a relay that fails the checksum is read
  again from the file, never re-measured); the first that holds is installed by code, and the final patch is
  exported by code (empty when nothing holds). Two results ship: the fastest (`final_patch.diff`) and the most fused
  rung that beats the baseline (`final_fused_patch.diff`). The deliverable is the diff under the editable paths;
  dev scripts elsewhere are noted, not shipped.
- **Cross-run memory** (optional, `mega_memory=<store>`, `scripts/mega_memory.py`): what one Claude Code session cannot
  keep, kept by code. Per workload (`mega_workload`, default the case name) the store holds a cross-run fusion ladder
  (only the fastest version per launch count, and only while it beats every more fused one; the rest is evicted to
  `history.jsonl`) and a bounded FACTS.md. At round 1 the store is recalled into the run (INDEX.md: this operator
  first, then the other workloads, same family first; TOP.md: where to start), given per lane in turn (one place to
  start / the index / nothing, against anchoring), and this operator's kept versions become seed lanes `mem_*`
  verified in the run like any head, so the ladder and the final candidates start at the best known version (a
  ratchet: a repeated workload does not go back). At the end the shipped heads, with the fixed script's numbers, are
  offered back, and one turn curates the run's board into FACTS.md. The older `mega_archive` (a directory copied
  as is) still works.
- **Lead** (tech_lead): keeps lanes different, worth their GPU time, and moving toward the fusion target; no
  procedure. Knowledge under `knowledge/mega/` is optional reference; `measure.md` states the facts a number must
  survive.

## Evidence (MoE EP8, Qwen3-235B-A22B layer, 8x MI300X, t64, 13 h, same-time rescore)

| | t64 | launches/rank | note |
|---|---|---|---|
| #649 (old mode=mega) | 1.17x | 3 | 13.9 h; first author at 52 min; 4.1 h verifying slower-than-baseline WIP |
| v2.4 (lean, whole + part lanes) | 1.60x | 3 | fastest; int8 combine, end-to-end error 0.0377 < stock 0.0435 |
| v4 (whole lanes only) | 1.47x | 4 | a 1-launch 0.97x head was lost (-> ladder) |
| v7 | **1.52x** | **1** | first one-launch head at 2.4 h (0.59x), 1.24x at 3.1 h |
| v7 repeat / v8 | 1.42x / 1.39x | 1 | same structure, different first designs |
| bare Claude Code | 1.45-1.50x | 1 | stopped by itself at 9 h |

One-launch MoE beat the bare session once in three runs; the spread comes from the first one-launch design,
which is why round 1 can now try several whole designs and keep the strongest verified evidence.

## Evidence (attn TP2 decode block, 13 stock launches, m64, 8 h, same-time rescore, 8 samples each)

| | m64 | launches/rank |
|---|---|---|
| #649 (old mode=mega) | 1.31x | 4-5 (no one-launch candidate in 10 rounds) |
| v4 fastest | **1.41x** | 5-6 |
| one-launch deliveries (v5b, v6a, v6b, v6d) | 1.12x, 1.19x, 1.10x, 1.17x | **1** |
| bare Claude Code | 1.01x | 1 (stopped by itself at 2.7 h) |

At one launch mode=mega beat the bare session in every delivered run. All runs passed an isolation audit (no read
of earlier runs, notes or sibling runs).

Splitting the task into part lanes was the framework deciding the decomposition; a component that only pays once
overlapped with its neighbours cannot win alone. Lanes are now whole and independent.

## Proving it

Two measures against the bare session on the same cases and budget: the time to reach its score (at most ~1.2x its
time) and the score at fixed times (2.7 h, 5 h, 9 h, budget). Repeat runs to see variance. Then switch each
mechanism off (`mega_directions` 1 vs 2, board, verify) and drop what does not pay.
