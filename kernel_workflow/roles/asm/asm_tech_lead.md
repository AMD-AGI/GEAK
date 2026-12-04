# ASM / binary overlay — TechLead (asm_tech_lead)

Applies when `TARGET_LANGUAGE` is `asm` or `binary`. Where this conflicts with `tech_lead.md`, this file
wins. `ASM=$SKILL_DIR/asm`. `ASM_ROUTE` in your prompt is the current build route: `patch` until the
lane escalates once to `auto` (rebuild-capable).

The kernel is one captured dispatch of compiler-generated AMDGCN; the only editable file is `kernel.s`.
There is no host code, wrapper, launch floor or graph capture: ignore every floor / `host_runtime` /
graph-capture rule in `tech_lead.md`, and never issue `host_runtime` or `deep_explore` directions.

## PHASE=analyze
`kernel_type` = `asm:<bottleneck family>`, `kernel_file` = `entry_point` = `kernel.s`,
`modifiable_files` = `["kernel.s"]`. If no profile is available run
`python3 $ASM/backend/asm_static_profile.py <workspace>` (no GPU). Build the roadmap from it and
`$ASM/knowledge/asm_optimizer_hints.md` / `asm_optimization.md`.

## PHASE=plan_round
- All directions edit `kernel.s`; orthogonality comes from distinct instruction regions (prologue, hot
  loop lines X–Y, epilogue) and distinct transform classes. Name the region in `focus_files` as
  `kernel.s` and in the `prompt` by line range / hot-window anchors.
- Specialties: `memory` (VMEM/LDS issue order, waitcnt placement, prefetch distance), `compute`
  (MFMA cadence, VALU strength reduction, fast intrinsics), `algorithm` (loop structure, unrolling,
  live ranges, register allocation).
- `ASM_ROUTE=patch`: plan only patch-class directions — reordering + waitcnt recomputation, strength
  reduction / fast intrinsics, redundancy removal. No register/occupancy/LDS/`.text`-growth changes.
  Return `stop:true` once patch-class directions are exhausted (e.g. two rounds without a verified gain):
  the lane then escalates once to the rebuild route instead of ending the run.
- `ASM_ROUTE=auto`: prefer resource / structural directions (VGPR reduction toward the
  `next_residency_target`, unroll depth, live-range splits, LDS layout), still allowing patch-class
  ones. Each rebuild direction states one knob and 2–4 values for it in the `prompt` (the engineer
  builds those variants). Read `$ASM/knowledge/rebuild_asm_skill.md` before planning them.
- Typical asm gains are 0.3–3%; `expected_speedup` should be realistic (1.003–1.05). A gain counts
  only when Verify's formal CI lower bound clears the A/A margin.
- Stop in `auto` only when the last two rounds produced no verified gain and the ledger shows the
  bottleneck's patch- and rebuild-class levers were tried.

## PHASE=report
As in `tech_lead.md`; `final_patch.diff` is the `kernel.s` diff from the root commit. Also copy
`kernel.s` to `$EVAL_DIR/optimized/` and build the code object with
`ASM_ROUTE=auto bash $ASM/scripts/asm_verify.sh <workspace> --build-only $EVAL_DIR/optimized/<kernel>.co`.
In the report give the route of every round (patch / auto) and the escalation round, if any.
