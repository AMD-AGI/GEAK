---
name: layer-direct
description: Write a whole decoder layer as ONE persistent FlyDSL kernel on mk_runtime from a passed Contract (D1 correct, D2 resources, D3 seed), with its MK_PROBE build, and get it through the cold direct gate (oracle, phase, shape, static, L1, resources, hollow, census, probe).
---

# Layer direct (whole layer on mk_runtime)

`CV` = `python3 -B $LA/judge/cold_verify.py`; `W` = the work dir (`FUSE_DIR` = `W/direct/`, `FUSE_WORKSPACE` =
`W/direct/workspace/`); `LA`, `W`, `TASK` are role inputs. Tools under `skills/layer-direct/tools/` (unpinned).
Every `CV dry` / `CV lock` takes `--gpu-ids $GPU_IDS` (required).

## 1. Inputs and workspace

- The frozen task (read only) and its snapshot `<task>/verdict/ut.snapshot`; the Contract as the contract verdict
  judged it, `W/verdict/contract.snapshot/contract/` (`stages.json`, `ref_stages.py`, `native_sources.json`,
  `cu_plan.json`; read only: never edit it or the live `W/contract/`; a Contract defect is reported, category
  `contract`) and its verdict `W/verdict/contract.json` (`layer_tol`, `meta_patch`, `probe_points`).
- The workspace, made by the workflow with

      python3 -B $LA/skills/layer-direct/tools/prepare_direct.py --task-snapshot <task>/verdict/ut.snapshot \
          --contract-verdict $W/verdict/contract.json --contract $W/verdict/contract.snapshot/contract \
          --runtime $LA/runtime/mk_runtime \
          --out $W/direct --force

  a git copy of the task snapshot with `meta.json` patched by the contract verdict's `meta_patch` (and nothing else),
  the shared `mk_runtime/` in `kernel_src/`, `kernel_src/mk_kv_layout.json` (the KV layout the kernel addresses),
  `kernel_src/mk_guard.json` (the guard spec, `GUARD_JSON`), and for every template stage
  `kernel_src/stage_<id>.py` + `kernel_src/mk_stage_<id>.py` filled from `stages.json` `template.op_params`;
  `template_fills.json` says which stages start from a template and why the others do not (`references/op_templates.md`);
`prepare.json` records it. The launchers read KV handle roles only as `kv.mk_fields` declares them (an undeclared
  role is refused; `references/op_templates.md` "Roles"; `kernel_src/mk_fields.json` when prepare wrote one).
  A stage with no fill (no template, no backend table, a deploy fact the template needs not recorded) is written by
  hand from `ref_stages.py` and the native source (`NATIVE_SOURCES`); an unfilled stage is never a reason to stop
  before D1 (name the missing fact as a FINDING in `notes`). There is no skeleton generator: you write `mk_<kind>.py`
  on `mk_runtime/` (`persistent_kernel_primitives.md`). The OLD names `docs/skeleton.md` / `skeleton_fused` in the
  byte-copied templates and runtime are not shipped: the stage-scratch protocol is `mk_runtime/scratch.py`'s docstring.
- Reference sources: only what `tools/reference_filter.py --role optimize` allows (other models' finished
  monokernels as structure references; never the target model's own).

## 2. Conventions (the gate's shape rule)

One `stage_<id>` device function per contract stage, defined once, outside `mk_runtime/`, called by `mk_<kind>.py`;
the layer kernel schedules, hands off and synchronises. State writes are stage outputs. Template stages start from the
fill. `kernel_src/mk_runtime/` stays byte-identical to the shared runtime (only the files listed as optional in
`judge/CONSTANTS.md` `RUNTIME_OPTIONAL` may be absent). The adapter `Mk<LayerClass>` in `mk_adapter.py` calls the
kernel; it computes nothing itself (no `self.<submodule>(...)`), uses `guard.admit` against `mk_guard.json`, and keeps
every frozen `(phase, T, Q)` in `MK_CASES`. Details: `references/adapter.md`.

**Output form.** The kernel returns exactly the native layer's output form recorded in `run/layer_iface.json`
(`outputs`, `compare.hidden_partial`): a layer whose native defers its TP all-reduce into the next layer's fused
all-reduce + norm returns the per-rank partial, and the kernel must not reduce it. Reduce in the kernel only where the
native layer itself reduces. Same dtype, same layout, contiguous (the census compares the harness's own ops on both
legs).

## 3. Milestones

**D1 correct.** One `@flyc.kernel` runs the whole layer: a simple parallelisation (every workgroup does each stage in
turn, a grid barrier between stages) is fine; the adapter wired. Every activation quantiser follows the native
instruction form (scale op, divide vs multiply by a reciprocal, approximate vs exact reciprocal, format max, eps,
group): a different form flips codes at exact midpoints and reshuffles downstream selections on random draws while
each port looks within tol. Self-check: the workspace's `unittest.py --correctness` prints `CORRECTNESS: PASS` on every
rank, then `bash $GPU_LOCK group:$GPU_IDS -- $CV dry direct --work $W --task $TASK --workspace $FUSE_WORKSPACE
--gpu-ids $GPU_IDS --only probe` passes on single, cached and fresh sequences (`W/direct/dry_direct_probe.json`). Commit "D1 correct". A one-launch-per-stage intermediate is
allowed on the way; only one launch per layer goes to the gate.

**D2 resources.** No scratch; VGPR / LDS within `judge/CONSTANTS.md` `DIRECT_LIMITS`; every wait through `mk_runtime`
with a deadline. Self-check: correctness with `FLYDSL_DUMP_IR=1 FLYDSL_DUMP_DIR=<fresh dir>`, then
`python3 -B $ISA_RESOURCES <FLYDSL_DUMP_DIR>` (= `$LA/skills/layer-direct/tools/isa_resources.py`; JSON per kernel,
non-zero exit on an empty dump; the gate finds your kernel by the `@flyc.kernel` function's name, a literal `name=`
prefix, or `mk_<kind>...`); `bash $GPU_LOCK group:$GPU_IDS -- $CV dry direct --work $W --task $TASK --workspace
$FUSE_WORKSPACE --gpu-ids $GPU_IDS --static-only` (`W/direct/dry_direct_static.json`). Commit
"D2 resources". A seed that fails resources or the static rules is not a seed.

**D3 seed.** Per-stage timeline (`knowledge/mk_skills/stage_timeline.md`: a `_prof` build variant), the largest stage
first (typically MoE and long-context attention); re-run the D1 self-check after every change; commit each kept step
"D3 <what>"; stop at `DIRECT_MINUTES` with the last commit that passed D1 and D2.

## 4. The probe build (`MK_PROBE=1`)

A separate build (own kernel / launcher name) selected by `mk_runtime.probe.enabled()`: `probe.put(stage, port,
tensor)` for every input and output port of every stage after a synchronise; `probe.requested_blocks()` workgroups
when set + `probe.note(blocks=n)`; `probe.error(word, table)` with one deadline site per hand-off port
(`mk_runtime.sites.port_sites` / `table`); after a timeout `probe.note(unpublished=sites.unpublished(...))`. The judge
builds the multi-step sequences through the frozen task's hook (`probe_sequences`: single, cached, fresh; verify:
tv_*), poisons the KV pools at the current slots before each step, runs them for the configured steps, block counts
and repeats (`judge/CONSTANTS.md`), and judges every stage locally on the inputs your kernel gave it. A missing port =
`probe_ports`; a reference that needs a value no port carries = `contract` (report); a declared phase without hook
sequences = `blocked` (report; the fix is a re-freeze with `probe_sequences`, kernel-ut). The probe legs rebuild the
layer through the hook on the TP group: helpers you write for them use host fences only at teardown (no device
collective); a leg lost at teardown is `no_verdict`. Details: `references/probe_build.md`.

## 5. ISA / CU budget

One persistent workgroup per CU; `cu_plan.json` assigns CUs to stages; the physical CU count is an input. Per kernel:
no scratch, VGPR and LDS within `DIRECT_LIMITS`. CDNA3/4 sum arch VGPR and AGPR for occupancy. Use the op templates'
`template.md` resource notes before shrinking tiles; wide widths may need fewer K steps in flight.

## 6. mk_runtime primitives (`runtime/mk_runtime/`, API in `knowledge/persistent_kernel_primitives.md`)

| need | primitive | lever doc (`knowledge/mk_skills/`) |
|---|---|---|
| one launch per step, epochs | launch epoch in the control region, `step.py` admission of `(phase, T, Q)` | `persistent_kernel_primitives.md` |
| hand-off between stages | flags, tagged pairs, tiles | `flydsl_flag_handoff.md`, `tagged_pair_sync.md`, `tile_handoff.md` |
| work distribution | task tables, XCD placement, CU rebalance | `task_table_placement.md`, `xcd_placement.md` |
| TP all-reduce in kernel | peer group + in-kernel reduce: `allreduce_sum(..., rounding=, order=)` from the stage's `stages.json` `allreduce: {round, order}` (no gate checks the order) | `allreduce_fusion.md` |
| deadlines and blame | `sites.py` site tables, error word, `unpublished` | runtime docstrings |
| admission / fallback | `guard.admit` against `mk_guard.json`; a refused call runs native — on a gated case that fails L1 / census | `guard.py` |
| scratch buffers | `scratch.py` | runtime docstrings |
| descriptor launch | `desc.py` + `mk_desc.json` (no tool of this module writes it) | `references/adapter.md` |

## 7. What the gate checks (by pointer; numbers in `judge/CONSTANTS.md`)

Oracle (pinned files = frozen task + `meta_patch`; no new `.py` outside `kernel_src/`) → phase (+ hook sequences for
every declared phase) → shape (stage functions, shared runtime, a flydsl kernel) → static (forbidden imports / calls,
including the harness, `mk_ut`, `layer_hooks` and `importlib`) → L1 (the workspace's own unittest at the calibrated
tol, every rank, ISA dumped) → resources → [L1 failed: probe only, stop] → hollow (kernel bodies emptied must FAIL,
each declared phase) → census (exactly one kernel per replay beyond the harness's own ops, no native kernel, no
surface rebinding) → probe. A backend refusal by the runtime guard is a problem. Speed is reported; below
`SLOW_SPEEDUP` it is a warning. Two speed numbers, never a criterion beyond that warning: `speedup` / `weighted_speedup`
= vs native **in the run regime** (`meta.regime`, deterministic: what every leg ran); `prod_timing` (MKPROD) = native
and this kernel timed once more under the task's **production regime** (`handback.json` `deploy_regime`, e.g. AITER on)
on the same group, cases and pairs: `speedup_vs_native_prod` is the comparable deployment number, report-only (it
never changes ok / problems / routing; `status` ok / contended / no_regime / same_as_run_regime / error / skipped /
not_run says why a number is missing). `CV dry direct` skips that leg unless given `--prod-timing` (or
`MK_PROD_TIMING_DRY=1`); every verdict times it once. Self-checks: `CV dry direct ...` (all of it, `W/direct/dry_direct.json`),
`--only probe`, `--static-only`.

## 8. Failure categories → first step

`roles/fusion_engineer.md` "Failure categories" (`blocked`, `oracle`, `compile`, `resources`, `hang`, `probe_ports`,
`contract`, `stage_numerics`, `handoff_race`, `state_write`, `error_accumulation`, `census`, `hollow`).
`error_accumulation` is a category only when L1 fails (otherwise a warning). The `stage_numerics` feedback names "its
AUTHORING.md numerics rules": that is the Contract's `ref_stages.py` (float64 reference + rounding points) and
`native_sources.json` entry of that stage.

## 9. Speed rounds

After a passing verdict below the speed target the workflow gives you speed rounds from the best commit. A round is
kept only if its cold verdict passes and is faster (`speedup`, vs native in the run regime; `prod_timing` is
reported, never compared); otherwise the workflow restores the workspace to the best commit
itself (`prepare_direct.py keep --workspace <ws> --sha <tree sha> [--restore <commit>]`; not yours to run). The
installed kernel (`W/direct/installed/kernel_src`, written by `CV accept direct --work $W --tag <t>`) is always the
bytes the accepted verdict judged. Speed counts only on the task's frozen TP group.

**By hand** (no driver): lock, verify and install one tag (`r0`, `speed1`, ...):

    $CV lock direct --work $W --task $TASK --gpu-ids $GPU_IDS --workspace $FUSE_WORKSPACE --tag r0
    bash $GPU_LOCK group:$GPU_IDS -- $CV verify direct --work $W --tag r0
    $CV explain direct --work $W --tag r0          # category, first failure, problems, feedback
    $CV accept direct --work $W --tag r0           # only for the passing tag you deliver

## 10. Knowledge as reference

`knowledge/mk_skills/INDEX.md` (levers), `knowledge/op_templates/<op>/template.md` (fit, resources, verify notes),
`knowledge/backends/<fw>/*.json` (native rounding points per backend), `knowledge/contract_recipes/` (how the
Contract was drafted), finished monokernels of other models through `reference_filter` (structure only).

## Tools (`tools/`, unpinned, never imported by `judge/`)

| tool | does |
|---|---|
| `tools/prepare_direct.py` | build the workspace (§1); `keep --workspace --sha [--restore <commit>]` for speed rounds |
| `tools/isa_resources.py` | `python3 -B tools/isa_resources.py <FLYDSL_DUMP_DIR>`: per kernel vgpr / lds / scratch (JSON; non-zero exit on an empty dump) |
| `tools/reference_filter.py` | allowed reference sources by role (`knowledge/reference_sources.json`) |

## References (`references/`)

| file | content |
|---|---|
| `references/adapter.md` | class rebind, `MK_CASES`, step admission, guard admit / call, locator, descriptor launch |
| `references/step_view.md` | the framework batch -> `mk.step_view/1` reader (`kernel_src/mk_step_view.py`), adapting it to the installed version |
| `references/probe_build.md` | the `MK_PROBE` contract and how the probe judges |
| `references/census.md` | what the census counts; output dtype / layout; tamper checks |
| `references/kv_layout.md` | `mk_kv_layout.json`, K/V-outermost layouts, SGLang token-row pools |
| `references/topk_out.md` | layers returning their own top-k |
| `references/op_templates.md` | the op template library (generated table), template interface, how fills are made, extending a template |

Pitfalls: `pitfalls.md`.
