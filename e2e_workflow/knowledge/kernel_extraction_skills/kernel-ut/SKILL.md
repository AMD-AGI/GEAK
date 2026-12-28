---
name: kernel-ut
description: Build and qualify standalone GPU kernel UTs from a kernel-profile handoff -- declare task boundaries, extract actual kernel source, author seeded-input UTs and qualify their correctness, then deliver them for optimization. Correctness only; timing belongs to optimization. Never profiles or captures numerical oracles.
---

> Branch note (feat/mk_skills, based on GEAK v4.3.0): the per-kernel path below expects
> `kernel-profile` (`profile_handoff.json`), which this branch does not carry; on this branch use
> [kernel-extract](../kernel-extract/SKILL.md) for per-kernel tasks. The layer path (§5) does not
> depend on kernel-profile.

# Kernel UT generation

The input is `profile_handoff.json` from [kernel-profile](../kernel-profile/SKILL.md) and
the artifacts it hashes. This skill declares task boundaries, extracts source and writes
and qualifies UTs. It does not launch serving, profile, rediscover shapes or select
kernels; missing evidence is a task blocker reported with what would unblock it (a
bounded profile capture, not a capture inside the UT).

Set `SKILL_ROOT` to this directory, `SHARED_TOOLS` to `e2e_workflow/scripts` and
`EVAL_DIR` to the profile's output directory. Read [setup](references/setup.md) first.
When invoked by GEAK, also read [workflow handoff](references/workflow-handoff.md).

```bash
python3 "$SKILL_ROOT/../kernel-profile/scripts/profile_handoff.py" verify \
  --handoff "$EVAL_DIR/profile_handoff.json"
```

A failing `verify` means the profile evidence changed after export: re-export from
profile, never edit the handoff.

A whole decoder layer (`level=L4`, one monokernel per layer call) is one task built by the
**layer path** of §5 and [layer UT](references/layer-ut.md), not by the per-kernel steps below:
the candidate is new code bound by rebinding the layer class (`source_delivery_required=false`),
the oracle is the native layer of the installed framework, and the verdict is computed by the
pinned layer judge in `layer/` on a locked snapshot. Its author is `kernel_workflow/layer_author/`.

## 1. Declare complete task boundaries

Read [delivery contract](references/delivery-contract.md) before authoring.
Save `task_plan.json` with one owner per complete math boundary. For each task,
save the original declaration as `run/requested_kernel.json` (called `KERNEL`
in the delivery contract), including exact selected identities, callable
candidates, phases and `source_delivery_required=true`. Every handoff kernel needs a
task or an explicit blocker.

Keep required companions even when below the selection threshold. Use
`joint_ut.phases` for mandatory chains, including split-K plus reduce; use
`dispatch_ut.phases` for mutually exclusive selected branches of one whole op.
Never demand mutually exclusive kernels in every invocation. Whole fused MoE
tasks preserve routing and the complete operation, not a synthetic dense GEMM.

For selected indexer score/top-k, deliver one unified task covering both served
prefill and decode branches. Read [joint indexer UT](references/joint-indexer-ut.md).
For collectives read [multi-rank UT](references/collective-ut.md). Consult the
[GLM example](references/glm-agentx-example.md) only for matching features;
it supplies no default shapes, layer multipliers or kernel identities.

Verify the live callable with `$SHARED_TOOLS/seam_trace.py` and
`python3 "$SHARED_TOOLS/kernel_selection.py" --strict-launch` (`--help` for its inputs)
on the profile's diagnostic traces; preserve complete raw verdicts and deeper-candidate
evidence. Names alone cannot prove a binding or that the requested whole chain executes.
If the declared boundary is wrong, repair the saved task plan with evidence before
extracting; do not edit a failed verdict into a pass or rerun an unchanged UT to repair
JSON fields.

## 2. Extract source and build the standalone UT

Read [source extraction](references/source-extraction.md) and
[task authoring](references/task-authoring.md). Generate inputs from fixed seeds at the
shapes/dtypes/layouts the handoff records. Run one such baseline case per phase, then
expand cases and editable leaves. The UT reads its frozen case manifest; it never
launches serving, profiles, or captures shapes. Each `tasks/<name>/` contains its own
`kernel_src/`, `cases.py`, `meta.json`, `unittest.py`, baseline manifest/overlay and
`run/` evidence. Copy the shared harness/leg/overlay helpers into the task; freeze them
once authored.

Deliver actual native/JIT/generated computation source for every claimed leaf,
with build resources and version/hash provenance. A copied dispatcher that
imports installed computation is not extraction of those leaves. Prove actual
leaf invocation through the candidate overlay, independently of correct output
or import location. Preserve deployed signatures, layouts, quantization,
routing semantics, cache/page state and complete outputs.

Run every GPU command from its task directory under the lease tools in
[setup](references/setup.md) — `gpu_lock.sh` for one device, `gpu_lock_set.py` for the
whole allocated set. Never run a GPU command outside a lease.

Correctness references come from the frozen baseline, run in a separate process on the
same seeds; never use the candidate to generate its own expected output, and never use a
serving-captured output. Nothing persists a golden file: the baseline's outputs are a
temporary per-run artifact.

Randomize ordinary numerical payloads, not the workload definition. Keep observed
shape/layout/quantization, phase and call weights. Routing, indices, page tables and
sequence metadata must retain valid semantics and the observed work/access pattern:
reuse or reconstruct them from handoff metadata, or report the gap. Synthetic
structural cases may extend correctness coverage, but do not claim they reproduce serving
performance without evidence.

## 3. Qualify correctness

`unittest.py` takes `--validation-mode correctness|performance`; the bare entry is
`performance`. UT qualification runs `--validation-mode correctness` and must cover
baseline/candidate binding, seeded random-value correctness at served shapes against the
frozen baseline, phase-specific graph/compile behavior and input refresh, each editable
leaf's numerical negative control and restored-source integrity. Compilation failure is
not a successful numerical negative control. It does not measure timing: record
`performance_measured: false`, keep every weighted signature and its `timing_specs`, and
report performance as unmeasured. Report missing cases and mass; do not renormalize
survivors into full coverage.

The UT is also the optimizer's oracle: optimization runs it on every candidate
edit of `kernel_src/`. Leaf invocation and the per-leaf controls prove the
pristine snapshot. On a candidate, bind and control the kernels it launches, so a
candidate that fuses or re-dispatches leaves is judged on its own code rather
than failed for leaving the extracted leaf list. Follow
[candidate gates](references/candidate-gates.md) and declare `meta.candidate_gates`.

Before reporting a verdict, verify deterministic input construction, baseline
self-noise (repeated baseline outputs on one fixed set of inputs) and that numerical
bad-source controls actually fail by a wide margin. See
[task authoring](references/task-authoring.md).

Optimization later runs `unittest.py --validation-mode performance`, which adds
`h.measure_legs()` and `h.serving_weighted_speedup()` from the shared harness. Set
`workload.kind="agentx_trace_replay"`, `weighting="observed"`, and
`serving_weight_model.source="observed_workload"` with the handoff as evidence path.
Each case has a unique `sig`, observed `regime` and finite nonnegative
`effective_calls` on one consistent basis. Aggregate as
`sum(baseline_ms * calls) / sum(candidate_ms * calls)`; no fixed-load fallback
or weighted geometric mean.

## 4. Validate and deliver

Read [source records](references/source-delivery-records.md), freeze the task
snapshot before GPU validation and generate records from actual outcomes.
After real GPU tests, preflight the exact return with the shared delivery gate:

```bash
node "$SHARED_TOOLS/kernel_extraction_delivery.mjs" \
  --kernel "$TASK_DIR/run/requested_kernel.json" \
  --result "$TASK_DIR/run/draft_return.json" --phase extract \
  --out "$TASK_DIR/run/RETURN.json"
```

Use `extract_op` for the whole-op return form defined in the contract. Both
forms require actual source delivery in this skill. The gate reads workflow
schemas and hashed evidence; it does not execute or independently certify GPU
tests. Keep failures visible and continue independent tasks when possible.

Write the UT section of `REPORT.md` and `results.json` with all handoff identities,
task/source locations, actual commands and devices, per-gate status, declared and achieved
coverage, uncovered mass and limitations. Separate inventory completion, task completion,
GPU UT status and delivery consistency. A CPU-only check or a subset of passing tasks is
not full acceptance. Do not report E2E improvement without a separately authorized and
measured E2E result.

## 5. Layer tasks (L4, one decoder layer)

Read [layer UT](references/layer-ut.md) first; it is the method. This section is the contract.

**What you build.** One task per layer kind under `$EVAL_DIR/layers/<model>_<kind>_tp<TP>_task/`,
frozen from the in-process truncated model (`ut_mode=lite`, `input_source=prefix`): the checkpoint
is pruned to layers `0..L`, seeded token streams run through the prefix, layer `L` is recorded live,
and every leg rebuilds the layer from the pruned checkpoint. No server, no activation dump.

**What is yours and what is fixed.**

| yours (write it, fix it, rewrite it) | fixed (pinned, sha-checked; never edit) |
|---|---|
| `layer_hooks.py` (+ `hooks/`): the rank protocol (`setup`, `call`, `compare_call`, case lists, `kv_written`, `kv_format`) plus `kv_rows`, `split_out`/`join_out`, `locate`, `probe_sequences`, `control_body` | `layer/judge/` and the task's vendored copy `mk_ut/` |
| the live reference and `facts/*.json` (capture), `meta.compare` / `meta.io`, `cases.json` (case manifest), task controls under `controls/` | `layer/families/*.json` (the task's `run/family.json`) |
| `meta.json` `judge_options` (stricter-only) and `agent` notes | `unittest.py` (template launcher), `layer/mkut.py` |
| harness bugs in your hook; framework-version quirks | gates, tolerances, bands, control rules (`layer/judge/CONSTANTS.json`) |

A defect in the judge is never patched: write `JUDGE_BUG: <file>:<line> <what>` in the task's
`REPORT.md` and stop; a human fixes and re-signs it. A tool defect outside `judge/` is `TOOL_BUG:`.

**Steps.**

1. Pick the family whose interface matches the layer (`layer/families/README.md`; one JSON per
   interface shape). None fits → stop and report a new family is needed (a reviewed JSON, never
   code); never force a near family.
2. `python3 -B layer/mkut.py scaffold --task T --family F ... -- <deployed serve flags>`.
3. Write `layer_hooks.py` (layer UT §4); `mkut.py lint --task T` until clean. Implement
   `probe_sequences` for every phase you freeze: the author cannot add it later.
4. Capture and generate (layer UT §5-§6, yours): the live reference through the pruned prefix
   (your `setup` in generation mode), `facts/`, `meta.compare` / router tie samples, `cases.json`,
   task controls covering the family's required categories.
5. `mkut.py run --task T --gpu-ids G` (detached; poll `run/freeze_status.json`): `capture`
   drives your hook, `generate` checks and pins your files, then the judge-owned `smoke`,
   `controls`, `static`. Fix and resume with `--from STEP`. This PASS is advisory.
6. `mkut.py lock ut --task T --gpu-ids G`, then `mkut.py verify ut --task T --gpu-ids G`. Only
   `verdict/ut.json` with `ok: true`, written by that command, is a frozen task. Read it with
   `mkut.py explain --task T`.

**Never.** Loosen a tol, band, noise ratio or control; drop a control, context, width or phase to
get past a failure; re-run a judged FAIL until it passes (only a `no_verdict` is re-run, and it is
recorded); edit anything after `lock ut` except by re-locking a deliberately changed task; run GPU
work outside `kernel_workflow/scripts/gpu_lock.sh group:<ids> -- ...`.

**Return.** The task dir with `verdict/ut.json` ok, `run/requested_kernel.json` (`level: L4`,
`op_kind: decoder_layer_monokernel`, `entity_kind: decoder_layer`, `required_gpu_count` = TP,
`target_callable`, `source_delivery_required: false`), `run/RETURN.json`, `run/ut_result.json`,
`meta.required_gpus`, and the UT section of `REPORT.md`: per kind the task dir, verdict path, tol
and native noise, controls added, the probe sequences implemented per phase, uncovered buckets
or phases (`blocked` with the reason, never `fail`), and the framework caveats you hit. The
per-kernel delivery gate (`kernel_extraction_delivery.mjs`) does not apply to L4 tasks.

The frozen task is immutable. Hand it to `kernel_workflow/layer_author/` (its README.md), which
reads it and never writes it.
