# Principles (kernel_workflow/layer_author)

A change to this module is read against this file. Sources: the design of the skills-based monokernel branch §2,
V5 PRINCIPLES R1 R5 R5a R6 R8 R10, signed user decisions (route=direct only, stage smoke removed) and the standing
authorization in `$S/AUTONOMY.md` (decisions recorded in `$S/design/DECISIONS.md`).

**P1 — Method free, judge fixed and cold.** Everything an agent writes (hooks, references, cuts, derivations,
kernels, helpers) is method: free, and repaired by the agent. What counts as passing is the judge (`judge/`), pinned
by sha in `judge/manifest.json`. At the end of each stage the judge re-computes the verdict in a fresh process on a
locked snapshot of the inputs (`cold_verify lock` → `verify`) and writes `verdict/<stage>.json`; nothing else is
evidence. Process state (running jobs, logs, agent claims) never enters a verdict.

**P2 — Never lower a standard.** Every criterion traces to an OLD rule (feat/geak_monokernel_pr 044c6464,
`# from:` tags in `judge/`) or to a recorded decision. A change of a criterion — stricter, looser or moved — is a
decision row and a re-pin of the manifest; looser is never chosen. The tol rule, its multipliers, the control margin,
the gate list and the probe settings are in `judge/CONSTANTS.md`, written once; prose points there (V5 R6).

**P3 — Where prose will do, do not write code** (V5 R1). A lesson is a `pitfalls.md` line first; only the second
occurrence of the same incident may become a judge check, and the commit names both (V5 R5a). Judge code grows only
by a recorded decision.

**P4 — The frozen task is read-only to this module.** Copies carry exactly two differences: the candidate
`kernel_src/` and the contract verdict's `meta_patch`. The judge checks both.

**P5 — Route=direct only.** Stages exist as references and probe points, not as work units: no stage tasks, no stage
smoke, no stage-by-stage authoring, no hybrid fallback.

**P6 — Honest labels** (V5 R8). `ok`, `blocked`, `failed` are distinct; a completed call is not a speed win; the
reported speedup is the walkback's, against native, on the original frozen task and its frozen GPU group.

**P7 — Judge bugs are reported, not fixed in place.** `JUDGE_BUG: <file>:<line> <what>` stops the stage; a human
(or the session that owns the judge) fixes it, re-runs the judge tests and re-pins.

**P8 — Never delete measurement data** (V5 R10). Superseded verdicts move to `verdict/superseded/<iso>-<pid>/`.

**P9 — The orchestration stays thin.** `layer_author.js` passes paths, runs commands and reads verdict files. If the
driver starts to know about a model, a framework version or a family, that knowledge belongs in a family JSON, a
hook or a skill.

Before a change: the diff is as small as the rule allows; no hardcoded model / path / threshold outside
`judge/CONSTANTS.md` and family JSON; `python3 -B judge/cold_verify.py selfcheck` passes (or the manifest is re-pinned
with its decision row); the CPU tests under `tests/` are green.
