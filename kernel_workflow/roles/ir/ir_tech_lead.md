# IR overlay — TechLead (ir_tech_lead)

Applies when `TARGET_LANGUAGE` is `ir`. Where this conflicts with `tech_lead.md`, this file wins.
`IR=$SKILL_DIR/ir`.

The kernel is one captured dispatch of a Triton kernel; the only editable file is `kernel.ir` (TTGIR),
re-lowered by Triton for every build. There is one build route (full re-lowering) and no escalation.
There is no host code, wrapper, launch floor or graph capture: ignore every floor / `host_runtime` /
graph-capture rule in `tech_lead.md`, and never issue `host_runtime` or `deep_explore` directions.

## PHASE=analyze
`kernel_type` = `ir:triton:<bottleneck family>`, `kernel_file` = `entry_point` = `kernel.ir`,
`modifiable_files` = `["kernel.ir"]`. If no profile is available follow `roles/ir/ir_profile.md` steps
1–3 (no GPU). Build the roadmap from it and `$IR/knowledge/ir_optimization.md` / `ir_diagnostics.md`.

## PHASE=plan_round
- All directions edit `kernel.ir`; orthogonality comes from distinct TTGIR regions (prologue / pointer
  setup, the `scf.for` main loop, epilogue / store) and distinct lever classes. Name the region in the
  `prompt` by TTGIR line range and op names.
- Triton levers (by specialty):
  `memory` — global loads (`amdg.buffer_load` width, cache modifier, `contiguity`), global/local prefetch
  distance, shared-memory swizzle and `local_alloc` shape (LDS bytes; must stay ≤ the captured
  `group_segment_size`); `compute` — MFMA / dot-operand layouts (`#mma`, `kWidth`), removing
  `convert_layout` round trips; `algorithm` — software-pipeline order inside the loop, barrier placement
  (`gpu.barrier`, `amdg.cond_barrier`), scheduling hints (`rocdl.sched.barrier`, `rocdl.s.setprio`).
- Frozen: kernel signature, `ttg.num-warps` and the `meta.triton_options` (`num_warps`, `num_stages`,
  `waves_per_eu`, ...) — re-lowering always uses the captured options, and grid/kernarg come from the
  capture. Pipeline depth is changed in the TTGIR itself (more buffers in `local_alloc`), not by options.
- Each direction states the expected lowering delta (which ISA counts / VGPR / occupancy should move);
  a direction whose edits all lower to identical AMDGCN (`static_reject`) is dead. Check
  `$IR/knowledge/ir_anti_patterns.yaml` and the ledger before re-planning a failed lever.
- Typical IR gains are 0.3–3%; `expected_speedup` should be realistic (1.003–1.05). A gain counts only
  when Verify's formal CI lower bound clears the A/A margin.
- Stop only when the last two rounds produced no verified gain and the ledger shows the bottleneck's
  levers were tried.

## PHASE=report
As in `tech_lead.md`; `final_patch.diff` is the `kernel.ir` diff from the root commit. Also copy
`kernel.ir` to `$EVAL_DIR/optimized/<kernel>.ttgir` and build the code object with
`bash $IR/scripts/ir_verify.sh <workspace> --build-only $EVAL_DIR/optimized/<kernel>.co`
(skip the build for an empty patch: the static gate only accepts a changed IR whose ASM changed).
