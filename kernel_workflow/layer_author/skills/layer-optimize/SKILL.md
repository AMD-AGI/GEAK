---
name: layer-optimize
description: Optimize an accepted direct monokernel with the unchanged GEAK kernel_lane against the seed, accept a result only through the walkback on the original frozen task, and pack / check the handback.
---

# Layer optimize, walkback, handback

`CV` = `python3 -B $LA/judge/cold_verify.py`; `T` = the frozen task; `W` = the work dir. Tools under
`skills/layer-optimize/tools/` (unpinned).

## 1. Optimize task

    python3 -B $LA/skills/layer-optimize/tools/optimize_task.py --task-snapshot $T/verdict/ut.snapshot \
        --seed $W/direct/installed/kernel_src --meta-patch $W/verdict/contract.json --out $W/optimize/task

builds the lane's task: links to the frozen snapshot's large dirs (`reference_io`, `layer_weights`, `cache`), copies of
the vendored files and `baseline_overlay` / `baseline_ref`, `kernel_src/` and a read-only `seed_src/` = the accepted
direct seed (`W/direct/installed/kernel_src`, the bytes the accepted direct verdict judged), and `meta.json` = frozen
meta + the contract's `meta_patch` + `perf_baseline: {kind: "kernel_src", dir: "seed_src", sha256}`. It refuses when
the result fails the frozen integrity pins. The lane times candidates against the seed; correctness stays against
native. Details: `references/optimize_task.md`.

## 2. The lane

`kernel_workflow/kernel_lane.js` (GEAK, unchanged), `mode=optimize`, `budget` rounds, one TP group per command
(`job_gpu_ids` = the run's group), `harness_addendum = roles/optimize.md`, `target_language: flydsl`,
`warm_start=off`, `candidate_floor` relative to the seed passed explicitly, `apply_to_original=false`. The lane's own
`validation_status` and speedups decide nothing for the layer. Its rewrites keep two invariants that L1 alone may catch
only on some draws: activation quantisers keep the native instruction form (layer-direct D-12) and the kernel keeps
the native output form (no extra in-kernel all-reduce on a layer whose native returns a TP partial, D-13). Candidate
self-check: `bash $GPU_LOCK group:$GPU_IDS -- $CV dry optimize-candidate --task <optimize task> --kernel-src <dir>
--out <json> --gpu-ids $GPU_IDS` (writes `<json>`).

Levers: `knowledge/mk_skills/INDEX.md`, op template resource notes, `knowledge/persistent_kernel_primitives.md`.

## 3. Walkback (the acceptance)

    $CV lock optimize --work $W --task $T --gpu-ids $GPU_IDS --lane-ws <lane eval dir>/workspace --max <optimize_walkback>
    bash $GPU_LOCK group:$GPU_IDS -- $CV verify optimize --work $W

The lock exports the lane workspace's working tree and its newest commits (at most `--max`, which the judge caps at
`OPTIMIZE_WALKBACK_MAX` in `judge/CONSTANTS.md`); the verify judges each candidate's `kernel_src` with the optimize
gate (L1 at the calibrated tol, hollow, census, backend refusal; resources and probe too when the task's
`judge_options.optimize_full_gate` asks) on a workspace built from the **original frozen task** + `meta_patch`,
newest first (the working tree, then the newest commits); the first that passes wins, with no speed criterion (a
correct but slower working tree beats a faster older commit), so the lane ends with its working tree equal to its
best commit; a candidate whose tree equals the direct seed (`verdict/direct.json` `kernel_src_sha`) stops
the walk (`reached_seed`); a no-verdict stops it with no winner. The reported speedup is the winner's L1 speedup
**against native**, measured on the task's frozen TP group only (a speed measured on another group is not a result;
contended timing is `no_verdict`, re-run on a quiet group). `rejected` / `no_verdict` / a lane crash keep the direct
seed as the deliverable (status recorded, Handback still runs).

**Which speed number is which.** Lane numbers (`GEAK_*_SPEEDUP` in the lane) are **vs the seed** (`perf_baseline`): the
only ones a lane decides with. The verdict's `winner.speedup` is **vs native in the run regime** (deterministic
`meta.regime`, the gates' regime). `verdict/optimize.json` `prod_timing.speedup_vs_native_prod` is **vs native in the
production regime** (MKPROD: the winner and native timed once more under `handback.json` `deploy_regime`): the number
comparable to a deployment, report-only (never ok / problems / walkback choice). `final` carries the accepting
verdict's record; `ut_result.json`, `notes.md` and the final report show both vs-native numbers.

## 4. Handback

    python3 -B $LA/skills/layer-optimize/tools/pack_handback.py --task-snapshot $T/verdict/ut.snapshot --work $W --out $W/handback
    $CV lock final --work $W --task $T --gpu-ids $GPU_IDS
    bash $GPU_LOCK group:$GPU_IDS -- $CV verify final --work $W
    $CV explain final --work $W           # the readable verdict (any stage)

`pack_handback.py` (template `knowledge/handback_template/`): `kernel_src/` (the accepted bytes: the optimize winner,
else the direct seed), `init.py` (locator + flat import), `support.json` = recomputed from the freeze parameters +
the judged Contract snapshot's refusals (`W/verdict/contract.snapshot/contract/`), `ut_result.json` bound to the accepting verdict's `kernel_src_sha` and verdict file sha,
`notes.md`, `handback.json` (sha manifest). `CV verify final` re-checks it on the CPU (files + shas, adapter / locator /
flat import rules, `support.json` recomputed, the accepting verdict bound) and on the GPU (a width outside support
reproduces native at the fallback tol; boundary widths pass the quick optimize gate with one launch per layer; with
target_verify cases the same per verify Q: a Q / R outside support native, the extreme supported R gated). Hand
`W/verdict/final.json` to the caller; a caller applies the kernel only after re-computing that verdict itself.
Details: `references/handback.md`.

## 5. Report

    python3 -B $LA/skills/layer-optimize/tools/final_report.py --work $W --task $T --out $W/final_report.md

writes `W/final_report.md` / `.json` from verdict files only: label, per-stage verdict paths and shas, `layer_tol`,
launches per layer, speedup vs native in the run regime and in the production regime (`## Speed`; direct seed and
optimize winner), walkback trail, blocked / failed reasons,
judge bugs, cost (wall, GPU verify seconds, agent turns).

## References / pitfalls

| file | content |
|---|---|
| `references/optimize_task.md` | layout of the optimize task, `perf_baseline` semantics, what the lane may touch |
| `references/handback.md` | handback layout, `support.json`, `init.py`, the regimes, what `verify final` checks |

Pitfalls: `pitfalls.md`.
