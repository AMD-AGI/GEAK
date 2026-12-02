# mode=mega

A bare Claude Code session is already strong. mode=mega amplifies it with the four things one session cannot
give itself, and nothing else:

1. **Trusted measurement and acceptance.** A session reports its own numbers, can tune to the tested shape,
   and can trade speed for fusion. The lane measures independently (verify_engineer: paired A/B, null pairs,
   launches per case, graph replay) and decides in code (`megaGate`); a positive control, run beside the first
   authors, must land in its band above every null pair before anything is accepted (`megaCalibrated`); a head
   is verified as soon as its author measures it above the best, beside the next turn; the best heads are
   measured again before delivery.
2. **Memory outside the context.** A lane registry (tree, head, parent, attempts, author and verified score,
   note, next step) is the only state passed between turns, and is written to `STATE_DIR` for resume.
3. **Environment.** Frozen baseline, multi-GPU leases, the UT (the lane's own Setup/Benchmark, UT_MR).
4. **Width without splitting depth.** Up to `mega_directions` (3) lane turns per round on their own git trees.
   One `whole` lane owns the operator, its full multi-GPU UT, verification and delivery; `part` lanes each
   work on one component on a single GPU against a microbenchmark at the task's shapes, and the whole lane
   pulls their results in. Continue, open, or rewind to an earlier commit; a whole lane cannot be closed
   before `mega_lane_min_attempts`.

Agents share one board file (`EVAL_DIR/board.md`): every author reads it and appends findings, dead ends,
bounds and numbers.

## Structure

```
lane phases (Setup, Benchmark + calibration)  ->  round loop: plan -> parallel author turns -> verify -> gate -> registry
                                               ->  finalist re-measure -> install -> lane Report / Validate
```

It is a search strategy on the lane's one round loop (`MEGA_STRATEGY`); the roles are the lane's own
(tech_lead, deep_engineer, verify_engineer, benchmark_engineer) with a short `_fragments/<role>_mega.md` each.
An author works like one long session (`mega_turn_s`): write, build, measure, iterate; the framework only
steps in at checkpoints. Knowledge under `knowledge/mega/` is reference, not a reading list.

## Why this shape (MI300X, kf cases, 2026-11/12)

- On EP8 MoE a bare session reached 1.48x (8 -> 1 launch) in 9 h by staying on one hard rewrite. The previous
  mode=mega gave authors 31-58 min turns, parked that rewrite after 4 attempts because its current GEMM was
  slow, and finished at 1.17x after 13.9 h, 4.1 h of it serial verification of slower-than-baseline WIP.
- In lane runs most of the gain came in the first rounds; later rounds rarely paid.
- A bare session reached 1.40x at 2.7 h (its own readings); two parallel lanes reached 1.10x verified at
  2.9 h: they split the GPUs and the goal. Width therefore goes to parts on single GPUs, not to rival
  whole lanes; every lane owns a 3 h window.
- The earlier, larger mode=mega beat a bare session on the attention block (1.31x vs 1.00x) with parallel
  lanes and a shared board: width finds structures one session does not.
- Telling an author to use its whole turn does not make it: turns ran 29-67 min against a 2 h allowance.
  Time, not the direction budget, should end a run (`deadline_epoch`, a large `budget`).
- Authors that judge a lane exhausted return in seconds with the same head; restarting them on every return
  made ~600 empty turns in one run, while ending the window on any turn without a commit idled a whole lane
  1.4 h after a 35 min re-measure. Only a quick (<10 min) turn without a commit ends a window.
- One odd slow 8-rank run, or one null pair off by 54%, failed a 1.40x head under an every-pair rule. Noise is
  3x the median null deviation, and one pair in five may lose.
- Before the first author the positive control took 25 of 34 min, and a serial verify idled the whole lane
  15-25 min at every round end. The control runs beside round 1 and a head is verified beside the next turn.
- A UT pass does not check the task's own rules; verify reads the diff against them. A precision rule holds
  when end-to-end error is no worse than the baseline's (an int8 combine: 0.0371 -> 0.0377, stock 0.0435).
- Together AI's agent-compiler ablations point the same way: a mandatory knowledge hub (-25-31%),
  expert-written strategies (-26%) and bookkeeping (43% of calls) hurt; high-fidelity measurement, fast
  experiments, direct source edits and continuous agent communication help.

## Proving it

Same cases and budget as the bare sessions, two measures: the time to reach the bare session's score (at most
~1.2x its time) and the score at fixed times (2.7 h, 5 h, 9 h, the budget). Then switch each mechanism off in
turn and drop the ones that do not pay.

MoE EP8 (t64, same-session rescore): old mode=mega 1.17x in 13.9 h; v2.3 1.40x in 12.6 h; v2.4 1.58x in 12.7 h
(bare session 1.43-1.48x in 9 h). v2.4 reached 1.4x at ~6 h against the bare session's 2.7 h.
