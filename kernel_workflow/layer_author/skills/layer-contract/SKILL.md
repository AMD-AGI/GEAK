---
name: layer-contract
description: Write the Contract of a frozen decoder layer for a direct monokernel - float64 stage references whose boundaries are probe points, derived error bounds, fitted template params, a resource plan and refusals - and get it through the cold contract verdict (check-refs + calibrate + finish).
---

# Layer contract (references + probe points + derivation + calibrate)

You write files in `W/contract/` (`CONTRACT_DIR`). The judge reads them in a fresh process and decides. Its dry
mode (`--gpu-ids` is required, also when nothing needs a GPU):

    bash $GPU_LOCK group:$GPU_IDS -- python3 -B $LA/judge/cold_verify.py dry contract --work $W --task $TASK \
        --gpu-ids $GPU_IDS

It runs check-refs on **all** captured steps, calibrate (without writing anything; it may re-run the controls on the
GPU) and the finish list, and writes `W/contract/dry_contract.json`: tens of minutes. Run it after the references are
settled (§8 order of work) and after a change a verdict problem names, detached (`setsid -w`, poll the file), never
two at once on one `W`; iterate references with the few-step CPU check-refs (§8). A failed cold verdict
(`CONTRACT_VERDICT`) has the same form. `LA`, `W` (= `WORK_DIR`) and `TASK` (= `LAYER_TASK_DIR`, the frozen task)
are inputs; you read the task (and its snapshot `TASK/verdict/ut.snapshot`, which is what the judge reads) and never
write it.
Tools below are under `$CONTRACT_TOOLS` (= `skills/layer-contract/tools/`, unpinned method code; a crashing tool may
be copied into `W/contract/_work/` and fixed there).

## 1. Draft from recipes

`python3 -B $CONTRACT_TOOLS/contract_draft.py --task $TASK --out $W/contract` selects recipes from
`knowledge/contract_recipes/` (the family's `contract_hints.recipes` first), fills shapes and template `deploy` from
the task and the model config, resolves op templates through the backend table of the deployed framework
(`knowledge/backends/<fw>/`), writes `native_sources.json`, and leaves `draft_report.json`:
- `ref_emit`: per stage runnable / stub. A runnable draft you **proofread** (run the dry contract; review every
  rounding point, scalar and derivation of a passing stage against its native sources; fix failing ones); a stub you
  **author** (its docstring names the native ops to read and the `ref_stage_lib` helpers to compose).
- `table_unresolved.json`: a stage the recipe wants tabled but the table did not map (alias / symbol / tensor /
  structure). Run `python3 -B $CONTRACT_TOOLS/contract_tool.py identify --task $TASK --contract $W/contract
  [--framework-src $FRAMEWORK_SRC]` (writes only `run_aliases.json` + `identify_report.json` in the contract dir),
  then the draft again. Never copy an alias into `knowledge/`.
- MoE is cut `router` + `experts_ar`; a GQA layer with fused `qkv_proj` is drafted runnable end to end when every
  stage is (emitter `contract_ref_emit_gqa.py`); MLA / linear attention / tables without `ref` parameters stay stubs.
Leave `draft_ref_stages.py` as written; the verdict records your diff against it.
A backend table is a cache read at one framework commit: a `version_mismatch` in `draft_report.json`, or a table
`backend_table.py recheck` reports `needs_rederive` at the task's source, means re-read its facts there and give
changed values in `op_params` with the source line, never by editing `knowledge/` (`references/backend_tables.md`).
`python3 -B $CONTRACT_TOOLS/contract_tool.py inspect --task $TASK/verdict/ut.snapshot` lists what Freeze captured (args, boundaries, loaded
formats, regime, noise, controls) and the framework `source_roots` to read; search only under those roots, never
from `/`. Details: `references/draft_and_identify.md`. The tools are framework-neutral; framework internals
(backend selection, KV layout, version differences) are labelled examples you adapt: `references/framework_internals.md`.

## 2. Choose probe points (the cut)

The cut is yours. Each stage boundary is a **probe point**: the kernel's probe build exports it, and the direct gate
compares the kernel's value there against your float64 reference computed from the kernel's own inputs to that stage.
Every boundary port must satisfy the judge's probe-point rules J-P1..J-P6 (`references/probe_points.md`):

| rule | what it means for your cut |
|---|---|
| J-P1 float64-computable | `STAGE_IO[sid].ref(inputs)` returns exactly the stage's output ports, finite float64, from the stage's input ports + weights only — never a captured value of its own output |
| J-P2 anchored | some CHECK compares the stage (alone, or a group up to the next captured boundary, with its own numerics) against a value captured from the native layer |
| J-P3 readable | every port has a name, dtype and shape the kernel can `probe.put`; a declared carried state (`FAMILY.probe_hints[].carries`) is an input port of every stage downstream of its entry |
| J-P4 bound derivable | every output port has `numerics` (tol with derivation, `exact(...)`, or index_set), and the derivations compose into `layer_derived` |
| J-P5 state writes are ports | a stage writing KV / recurrent / deferred state declares the write (`kv_write` / `state_write`) as an output |
| J-P6 sequenceable | checked at Direct on the task's hook sequences — a cut that needs a state no sequence produces is a wrong cut |

Practical rules: cut where the native forward exposes a value (free golden); cut around every discrete decision
(router top-k, index top-k) so the local reference recomputes the selection from the kernel's own scores; one
GEMM-like op, one reduction or one hand-off per stage; ports named after the data (an input reads the nearest earlier
output of the same name; a second reader of an updated layer input reads the nearest output whose name contains it).
A module called several times per step is captured per call (`S.boundary(r, i, name, call=k)`).
Op templates: `python3 -B $CONTRACT_TOOLS/stage_templates.py list`; where a stage is one, cut at the template's boundary
and record `template: {op, backend, deploy, op_params}`. A stage no template covers: first look for the template it
is a variant of (`skills/layer-direct/references/op_templates.md`) and keep that request where `derive` accepts it;
`template_skip` is the last resort and states its reason (the missing variant, also a FINDING in `notes`). Details:
`references/stage_graph.md`.

## 3. Write the float64 references (`ref_stages.py`)

One function per stage built from `$CONTRACT_TOOLS/ref_stage_lib.py` (`rmsnorm`, `add_rmsnorm`, `dequant_block`,
`fp8_block_linear`, `act_quant_fp8`, `linear`, `rope`, `gather_paged_kv`, `decode_attention`, `topk_route`,
`dequant_mxfp4`, `moe`, `allreduce`, ...). Plain torch float64 math; never the framework's kernels. Dequantise from
the **loaded** formats (`meta.json` `loaded_formats`). Reproduce every rounding point of the native op inside the
stage (dynamic activation quant per group, bf16 stage outputs, the all-reduce's rounding of every rank's partial and
of the sum). `CHECKS` anchor stages to captured boundaries; `STAGE_IO[sid] = {inputs, ref, native}`.

- **`LAYER` from the layer inputs only.** `LAYER` composes your stage references from the captured layer inputs to
  the captured layer output; it may not start from (or read) a captured intermediate boundary — the judge refuses it
  (decision N-4), because the measured error would silently leave out the part it did not chain.
- **Discrete numeric parameters are facts, not fits.** Scale op, quant op (divide vs multiply by the reciprocal),
  format max, eps, group size and tie rule of every quantise / select step come from the source of the provider the
  deployment actually runs (the backend table's branch for it; if it has none, read the source and add a run-local
  alias). Confirm them on random inputs over the **whole** combination grid against the native op. Zero error on one
  captured input is not evidence.
- **Native stage on judge-drawn inputs (mandatory, decision N-5; recorded in `native_check.json`).** For every
  stage with a discrete numeric step (quantise / select): your own script in `W/contract/_work/` runs
  `STAGE_IO[sid]['native']` (the layer's own module, graph-capturable, integer index writes) and, inside
  `with L.drawn_inputs(seed):`, `STAGE_IO[sid]['ref']` on random draws (the captured inputs' shapes and dtypes,
  several seeds), on the GPU under `bash $GPU_LOCK group:$GPU_IDS -- ...`, and measures the error the way the stage
  is judged (index sets as sets). Record each stage, then check:

      python3 -B $CONTRACT_TOOLS/native_check.py record --contract $W/contract --stage <id> --draws <n> \
          --max-err <e> --tol <stage tol> [--residual "<why the disagreement is accepted>"]
      python3 -B $CONTRACT_TOOLS/native_check.py check --contract $W/contract

  The judge (finish) validates `native_check.json`: missing is a warning; a record of another `ref_stages.py`, a
  non-stage id, an inconsistent entry, or a stage over its tol without a residual is a problem. Every change of
  `ref_stages.py` stales it: re-run and re-record.
- **Selections on the native grid.** Native score dtype, native order of bias addition, native tie rule (top-k ties
  to the lower id). Adopt a captured id only where the gap is below the derived tie bound and only on the step it was
  captured from (`L.topk_ties(..., native_ids=)`); count adoptions. Never widen a tol to absorb a flip. Index sets a
  layer writes into a parent buffer are compared as sets.
- **Constants** state their dtype (`torch.tensor(x)` without a dtype is float32).
Details: `references/references_f64.md`.

## 4. Derive the bounds

For every stage output and the layer output derive the bound with the bound algebra (`gemm_bound`, `rmsnorm_bound`,
`allreduce_bound`, `dot`, `rounding`, `compose`, `Bound.as_tol(safety=...)`) and write the derivation next to the
number. Outputs that go through the framework's own rounding path (the KV write) are `exact(...)`.
`numerics.layer_derived` = the composition along the longest chain — an upper envelope from the stage bounds alone.

- **Never from measurement**: never chosen, pruned or rescaled from `measured`, control peaks or a counterfactual; no
  "empirical" factor = measured / unit multiplied back in.
- **Not above your own composition** (decision N-7): the verdict computes the mechanical composition of your port
  bounds (`derived_mech`); a `layer_derived` above it is a problem, not a weakness label. If you need a larger
  envelope, a port bound is missing a term — add it there.
- **Flip terms have a range** (decision N-6): a `requant_flip_bound` term bounds one rounding step and is valid only
  while the upstream perturbation (delta) stays inside the library's one-step range; beyond it the finish reports an
  N-6 problem. Fix the derivation: carry delta itself through `compose` (elements move by about delta), or feed the
  flip the RMS upstream bound, then re-derive (`python3 -B $CONTRACT_TOOLS/derivation_hint.py diagnose --contract
  $W/contract` shows the offending term). Use the library's `requant_flip_bound` line as written (a hand-written flip
  term escapes the N-6 check and is a review defect). Refuse the configuration only when neither bound covers what
  check-refs measures. A rounding the reference itself repeats at the same point is not added a second time.
- **Ties at exact midpoints** (narrow mantissas, hardware reciprocal approximations): put the flip in the derivation
  or cut after the scores; never widen.
The judge turns `layer_derived`, the measured `LAYER` error over all captured steps and the Freeze noise into the
layer tolerance, applies the fresh-sequence tol rule, and checks every Freeze control at the control margin. The rule
and its multipliers are in `$LA/judge/CONSTANTS.md`; they are fixed. Details: `references/numerics.md`.

## 5. fit-params

`FIT_PARAMS=auto`: after a dry check-refs, fit only the template stages whose check fails
(`python3 -B $CONTRACT_TOOLS/contract_tool.py fit-params --task $TASK/verdict/ut.snapshot --contract $W/contract`); `all` refits every
template stage; `off` never. Never writes `knowledge/`. Details: `references/fit_params.md`.

## 6. Resource plan

From `DEVICE_GFX` and `PHYSICAL_CU_COUNT` (the device's LDS per workgroup and CU / XCD layout; the direct gate's
per-kernel limits are `DIRECT_LIMITS` in `judge/CONSTANTS.md`): one persistent workgroup per CU, CUs to stages in
proportion to bytes moved, hand-off partners on one XCD where possible; per width (with `CASES`: per `(phase, T, Q)`)
check working sets; write `widths_feasible`, `cases_feasible` (also in `stages.json`) and `cu_plan.json`. The direct
gate judges every frozen case of every declared phase regardless; drop a case only when it cannot run, and say so.
Details: `references/resource_plan.md`.

## 7. Refusals and native sources

`refusals.json` (`mk_refusals/1`, `fallback: "native"`, required even when empty): EP, LoRA, other quant formats,
widths / cases outside the feasible set, tree / ragged verify, draft-model layers, a flip configuration that neither
carried delta nor an RMS upstream bound covers (§4). target_verify cases are handed back with their own fallback /
boundary legs (`references/resource_plan.md`).
A drafter task (`mk.mt/2`, `MK_SKILLS/draft_rows.md`): the callable is entry + draft layer, LAYER from `(e, h,
positions[, seed])` (never from the eh_proj output), probe points x_entry / router / index scores (extend) / seed
(exact index set) / draft kv_write; the entry's bound is derived (two RMSNorms + the K = 2H GEMM), never an upstream
cosine. Its hand-back GPU legs are drafter variants (`handback_check.gpu_draft_legs`): they run only when the task's
harness can run them (`MK_SKILLS/draft_rows.md` "Hand-back"), else the hand-back is refused, never passed. `native_sources.json`: per stage the framework / library files and kernel symbols that do the
work; never another run's monokernel. Lint: `python3 -B $CONTRACT_TOOLS/contract_tool.py native-sources --contract
$W/contract`.

## 8. Finish

The cold verdict re-computes: check-refs (coverage, captured identity, `LAYER` ≤ `layer_derived` on every step,
`STAGE_IO` on the first steps, edges), calibrate, and the finish list (native sources, template keep incl. KV-write
ports, refusals, `native_check.json`). There are no stage task dirs and no stage smoke (removed, signed).

- **Order of work**: (1) fix the cut and port names with CPU checks; (2) iterate references on a few captured steps
  with the advisory CPU check-refs: `python3 -B $CONTRACT_TOOLS/contract_tool.py check-refs --task
  $TASK/verdict/ut.snapshot --contract $W/contract --steps 2` (with `MK_CONTRACT_STRICT_LINT=1` a dtype-less constant
  is a problem); (3) the native check (§3), then one full dry run; (4) after a full PASS change nothing unless a
  verdict problem names it. Every change to `ref_stages.py` / `stages.json` invalidates check-refs, calibrate and the
  native check.
- **Read which threshold bound a miss.** For each weak control the verdict states the threshold it missed (the
  control margin × layer_tol, or the fresh-sequence tol, which is capped by `layer_derived`) and which term of
  `layer_tol` is binding (`derived`, `measured`, `noise`). Act on that term; lowering `measured` does nothing when the
  miss was at the fresh tol.
- **Weak controls end the Contract.** The controls belong to the frozen task; you never strengthen them. Propose the
  stronger control (same bug, larger magnitude, which check should catch it) in `notes`; the run ends
  `failed: contract (weak_controls)` and the task is re-frozen through kernel-ut.
Return when your dry run passes.

**By hand** (no driver; the driver runs these itself): `CV` = `python3 -B $LA/judge/cold_verify.py`,

    $CV lock contract --work $W --task $TASK --gpu-ids $GPU_IDS
    bash $GPU_LOCK group:$GPU_IDS -- $CV verify contract --work $W
    $CV explain contract --work $W        # the verdict's category, problems, feedback

then `W/verdict/contract.json` decides.

## References (`references/`)

| file | content |
|---|---|
| `references/draft_and_identify.md` | recipe selection, emitters, `table_unresolved`, identify, run-local aliases, inspect |
| `references/stage_graph.md` | cut rules, port naming, multi-call boundaries, op templates request / skip, KV write declaration |
| `references/references_f64.md` | `ref_stage_lib` catalogue, rounding points, tie / index-set rules, `STAGE_IO`, `CHECKS`, `LAYER` |
| `references/numerics.md` | bound algebra, derivation entries, `exact`, all-reduce bounds, what calibrate measures |
| `references/fit_params.md` | auto / all / off, hints, all-reduce rounding evidence |
| `references/resource_plan.md` | cu_plan, widths / cases feasibility |
| `references/probe_points.md` | J-P1..J-P6 with examples |
| `references/backend_tables.md` | what a backend table caches, `recheck` against the installed source, re-deriving a table; `knowledge_recheck.py` for deploy_map, recipes and reference sources |
| `references/framework_internals.md` | the labelled framework examples, where to look per concept, adapting one to the installed build |

Pitfalls: `pitfalls.md`.
