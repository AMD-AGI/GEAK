---
title: L3 mega fusion on MI300X — GEAK against a bare Claude Code session
kind: case_study
gens: [gfx942]
dtypes: [bf16, fp8_e4m3]
regimes: [decode]
status: experimental
updated: 2026-12-09
sources:
  - bare Claude Code runs on 8x MI300X, 2026-11-28 (Opus, adaptive thinking, minimal prompt, no skill)
  - GEAK kernel_workflow / mode=mega runs on the same cases, 2026-11
---

# L3 mega fusion: GEAK against a bare Claude Code session (MI300X)

> **Measured-by-us.** Each bare-session patch was re-scored on a clean copy with the case's own verify script, the
> baseline measured before and after on the same GPUs (denominator = their mean). The GEAK column was measured in a
> different session, so small differences are within drift. Bare sessions had 8 h (16 h for the EP8 MoE case) and
> no resume.

| case | bare session: score, launches, time used | GEAK: score, launches |
|---|---|---|
| attention block (13 stock launches), target m64 | 1.01x (1.20x at m8), 13 -> 1, 160 min | 1.32x, 13 -> 4-5 (earlier mode=mega) |
| MoE EP8, target t64 | 1.45x (1.51x t32, 1.50x t128), 8 -> 1, 9.0 h | 1.16x, 8 -> 3 (earlier mode=mega, 13.9 h) |

## What it shows
- **On the attention block the bare session fused to one launch but gained nothing at the target size** (it stopped
  by itself after 2.7 h); the workflow's measured search found a 1.32x multi-launch design.
- **On the EP8 MoE the bare session won**: one launch at 1.45x against 1.16x from the earlier mode=mega, which spent
  hours verifying slower intermediate candidates and never tried a one-launch design. This result drove the lean
  redesign of mode=mega (whole-operator lanes, verification only of new bests, a fusion ladder). On the same case
  and box the redesigned mode reached 1.52x at one launch in one run of three (1.42x and 1.39x in the others), and
  1.60x at three launches; on the attention block 1.09-1.14x at one launch and 1.34-1.42x at 5-7 launches (4 runs).
- Both bare sessions stopped on their own judgement well inside their budget (2.7 h of 8 h, 9 h of 16 h).

## Sources
- Bare Claude Code runs on 8x MI300X (gfx942), 2026-11-28: the attention block (8 h budget) and the EP8 MoE (16 h budget);
  re-scored with each case's verify script. GEAK numbers from the KF-vs-CC progress log
  of the same cases, 2026-11. Measured-by-us.
