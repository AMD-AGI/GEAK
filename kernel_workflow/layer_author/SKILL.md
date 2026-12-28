---
name: scratch-to-monokernel
description: Turn one decoder layer kind of a served vLLM / SGLang model into ONE persistent FlyDSL kernel launch per layer call (route=direct): freeze the layer (kernel-ut), write the float64 contract with probe points, write and gate the whole-layer kernel, optimize it, hand it back. Every stage ends with a cold verdict computed by a pinned judge.
---

# Scratch to monokernel (one layer, route=direct)

Paths used below: `LA` = this directory (`kernel_workflow/layer_author`), `KUT` =
`e2e_workflow/knowledge/kernel_extraction_skills/kernel-ut`, `CV` = `python3 -B $LA/judge/cold_verify.py`,
`MKUT` = `python3 -B $KUT/layer/mkut.py`, `GPU_LOCK` = `kernel_workflow/scripts/gpu_lock.sh`,
`W` = `<eval dir>/mk/<layer kind>[_<run tag>]/` (all of this module's output), `TASK` = the frozen task. The driver
gives the roles `LA`, `W` and `TASK` (absolute; also as `WORK_DIR` / `LAYER_TASK_DIR`).

## What this is, and when not to use it

Input: a served model (checkpoint, serve flags, image) and one **layer kind** (the layer indices that run the same
code path with the same shapes), or an already frozen layer task. Output: a persistent FlyDSL monokernel that
replaces that layer's forward through a class-rebind adapter, one launch per layer call per rank, plus the evidence
that it is correct: the verdict files `W/verdict/{contract,direct,optimize,final}.json`.

Do not use it when the layer is not decode-bound in serving, when the framework is not vLLM or SGLang, or when the
frozen task's hook has no probe sequences for a phase you need (the direct gate then reports `blocked`, not `fail`).

## The stages

| # | stage | method (yours) | verdict (the judge's) | skill |
|---|---|---|---|---|
| 1 | **UT / Freeze** | find the layer forward, write `layer_hooks.py` (capture, replay, KV, declared state, `probe_sequences`), cases, controls | `MKUT verify ut` → `<task>/verdict/ut.json` | `$KUT/SKILL.md` §5 + `$KUT/references/layer-ut.md` |
| 2 | **Contract** | cut the layer into stages whose boundaries are probe points; float64 references; derived bounds; resource plan; refusals | `CV verify contract` → `W/verdict/contract.json` (check-refs + calibrate + finish; `layer_tol`, `meta_patch`) | `skills/layer-contract/SKILL.md` |
| 3 | **Direct** | the whole layer as one persistent kernel on `mk_runtime`: D1 correct → D2 resources → D3 seed; the `MK_PROBE` build | `CV verify direct` (oracle, phase, shape, static, L1, resources, hollow, census, probe) → `W/verdict/direct.json` | `skills/layer-direct/SKILL.md` |
| 4 | **Optimize** | GEAK `kernel_lane.js` (unchanged) on an optimize task timed against the seed | `CV verify optimize` (walkback on the ORIGINAL frozen task) → `W/verdict/optimize.json` | `skills/layer-optimize/SKILL.md` |
| 5 | **Handback** | pack kernel_src + adapter + support.json | `CV verify final` → `W/verdict/final.json` | `skills/layer-optimize/SKILL.md` |

A stage starts only when the previous stage's verdict is `ok: true`; its lock records that verdict's sha, so a changed
upstream (a re-frozen task, a new contract) invalidates everything after it (exit 5). The judge accepts a frozen task
only when its `verdict/ut.json` is ok and was computed under a UT judge manifest listed in `judge/manifest.json`
`accepts_ut_manifest` (`CV verify ut-upstream --task <task>` tells you before you start).

## Drivers

- `layer_author.js` (Workflow tool): `args.workflow_dir` = this directory, `args.task_dir` (frozen task) or
  `args.freeze_spec` (scratch), `args.gpu_ids` = ONE TP group, optional `stop_after`, `budget`, `start_from`. It runs
  the agents (`roles/`), the tools and every `CV lock` / `CV verify`, and routes only on verdict files. Resume is by
  verdict files: a stage with an ok verdict whose `CV verify <stage> --work W --check-only` still holds is skipped;
  the first re-run stage and everything downstream of it are superseded. Its result label `ok` is confirmed from the
  verdict files (`final_report.py` runs the judge's check-only for the reached stage: `confirmed`).
- `kernel_workflow.js mode=layer` nests it with `nested: true`: Contract + Direct (+ speed rounds), no Optimize.
  Optimize runs from a top-level `layer_author.js` with `start_from=optimize`.
- By hand (one session): follow this file stage by stage and run each
  `CV lock <stage> --work W --task TASK --gpu-ids $GPU_IDS [...]` / `bash $GPU_LOCK group:$GPU_IDS -- CV verify <stage>
  --work W` yourself (the "By hand" blocks of layer-contract §8, layer-direct §9, layer-optimize §3-§4);
  `CV explain <stage> --work W` prints the verdict's category, problems and feedback. A caller that accepts your result must run `CV verify final --work W` itself; nothing you
  write is trusted, only verdict files.

## Freedom and its boundary

- **Yours**: the task's hooks until it is frozen, `W/contract/`, the direct workspace's `kernel_src/`, your scratch
  dirs; any method and any helper. Fix method bugs (a hook, a reference, a kernel, a crashing helper copied into your
  scratch) yourself.
- **Not yours**: the locked inputs of a passed stage (`W/verdict/<stage>.inputs.json` + snapshot), the frozen task
  after `verdict/ut.json` (re-freeze through kernel-ut instead), `judge/`, the kernel-ut `layer/judge/`,
  `runtime/mk_runtime/`, `knowledge/`. A judge defect: write `JUDGE_BUG: <file>:<line> <what>` in your `notes` and
  `W/<stage>/REPORT.md` and stop that stage; it is fixed and re-pinned outside the run.
- The criterion is written once, in `judge/CONSTANTS.md` (tol rule, control margin, resource limits, probe settings,
  census counts, fallback tol). No skill restates its numbers and no argument changes them.
- Self-checks: `CV dry <stage> ... --gpu-ids $GPU_IDS` (`--gpu-ids` is required for every `dry` and `lock`, also
  `--static-only`; `dry` takes the GPU lease itself when you do not) runs exactly the verdict's computation on your
  live files and writes `W/contract/dry_contract.json`, `W/direct/dry_direct.json` (`--only probe`:
  `dry_direct_probe.json`, `--static-only`: `dry_direct_static.json`), `W/dry_final.json`, or for
  `optimize-candidate` its `--out` — never a verdict. Run it before you return.

## What a probe point is

The Contract's stage boundaries are probe points, not work units (route=direct only: no stage tasks, no stage smoke).
Each boundary port must be (judge rules J-P1..J-P6, `skills/layer-contract/references/probe_points.md`): computable in
float64 from its stage's inputs and weights; anchored to a value captured from the native layer; exportable by the
kernel's probe build; covered by a derived bound; a state write is always a port; and the frozen task's hook must
build the probe sequences (single / cached / fresh; verify tasks also tv_*) that write state step by step. Module B
never adds probe sequences: a phase without them is `blocked` until the task is re-frozen with them (kernel-ut).

## GPU discipline

One TP group per command: `bash $GPU_LOCK group:<ids> -- <cmd>` (`<ids>` = the run's `GPU_IDS`). Never choose GPU ids
yourself, never set `HIP_VISIBLE_DEVICES`, never `pkill` / `killall`; long jobs detached with `setsid -w` and their pid
recorded; never kill a running measurement or a job you did not start. Speed is only judged on the task's frozen TP
group (decision G-9; `CV lock direct|optimize|final` refuses another group, exit 5): a speedup measured elsewhere is not
a result. Every direct / optimize verdict also times native and the kernel once under the task's production regime on
that group (`prod_timing`, MKPROD; report-only, never a criterion): report `speedup` (vs native, run regime) and
`prod_timing.speedup_vs_native_prod` (vs native, production regime) side by side.

## Reporting

`ok`, `blocked` and `failed` are different labels: `blocked` = a precondition is missing (no probe sequences for a
phase; a framework the hook cannot capture), never written as `failed` and never as `ok`. Never write a result before
its verdict file exists. Report wall time, GPU time and agent turns per stage; the final report
(`skills/layer-optimize/tools/final_report.py`) is built from verdict files only.

## Pitfalls (process) — `pitfalls.md` in each skill, plus these

| id | symptom → cause → do |
|---|---|
| P-E1 | a stage "finished" but the verdict disagrees → the verdict is the cold re-run on the locked snapshot; killing or finishing a leg early buys nothing |
| P-E2 | orphan jobs after a turn → `setsid -w`; your jobs, your cleanup; never another's |
| P-E3 | stale artefacts picked up → only `verdict/*.json` and the locked snapshot count |
| P-E4 | tempted to patch a pinned file → `JUDGE_BUG`, stop |
| P-E5 | a result written before its run → write results only from verdict files |
| P-E6 | GPU contention / lock timeouts / timing contended → exit 3 `no_verdict` is a re-run of the same lock, not a fix round |
| P-E7 | detached process mistakes (nohup without setsid; waiting on the wrong pid) → `setsid -w`, record the pid |
| P-E8 | container drift between freeze and verify → image digest and launch env are in `inputs.json.env`; mismatch = exit 5, re-lock in the task's container (or re-freeze) |
