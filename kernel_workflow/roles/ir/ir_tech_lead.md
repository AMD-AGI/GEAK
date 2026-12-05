# IR overlay — TechLead (ir_tech_lead)

Applies when `TARGET_LANGUAGE` is `ir`. Where this conflicts with `tech_lead.md`, this file wins.
`IR=$SKILL_DIR/ir`.

The kernel is one captured dispatch; the only editable file is `kernel.ir` (Triton/Gluon TTGIR, HIP device
LLVM IR, FlyDSL LLVM-dialect MLIR — `meta.json` `ir_lang`), rebuilt by that language's compiler for every
build. There is one build route (full re-lowering) and no escalation.
There is no host code, wrapper, launch floor or graph capture: ignore every floor / `host_runtime` /
graph-capture rule in `tech_lead.md`, and never issue `host_runtime` or `deep_explore` directions.

## PHASE=analyze
`kernel_type` = `ir:<ir_lang>:<bottleneck family>`, `kernel_file` = `entry_point` = `kernel.ir`,
`modifiable_files` = `["kernel.ir"]`. If no profile is available follow `roles/ir/ir_profile.md` steps
1–3 (no GPU). Build the roadmap from it and `$IR/knowledge/ir_optimization.md` / `ir_diagnostics.md`.

## PHASE=plan_round
- All directions edit `kernel.ir`; orthogonality comes from distinct TTGIR regions (prologue / pointer
  setup, the `scf.for` main loop, epilogue / store) and distinct lever classes. Name the region in the
  `prompt` by TTGIR line range and op names.
- Triton / Gluon levers (by specialty; levers for HIP / FlyDSL below):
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
`kernel.ir` to `$EVAL_DIR/optimized/<kernel>.<ext>` (`ttgir` Triton/Gluon, `ll` HIP, `mlir` FlyDSL) and build the code object with
`bash $IR/scripts/ir_verify.sh <workspace> --build-only $EVAL_DIR/optimized/<kernel>.co`
(skip the build for an empty patch: the static gate only accepts a changed IR whose ASM changed).

## Language levers (`ir_lang`)
- **gluon**: as Triton; `num_stages` has no effect (pipelining is authored in the TTGIR); no BlockPingpong;
  on gfx942 `async_copy` does not lower — overlap via sync LDS staging and scheduling hints.
- **hip**: only the captured kernel (`meta.kernel`, lines `meta.kernel_ir_lines`) is timed — every
  direction names that function's region. `memory`: explicit vector loads/stores and alignment, LDS
  staging, `!llvm.loop` unroll metadata on the hot loop; `compute`: fast-math flags (`contract`,
  `reassoc`, `afn` — only where the byte-exact oracle can hold), MFMA/dot intrinsics; `algorithm`:
  function attributes (`amdgpu-waves-per-eu`, `amdgpu-flat-work-group-size`), `sched.barrier` /
  `s.setprio` / `s.waitcnt` placement. Directions touching other kernels of the TU are dead by construction.
- **flydsl**: LLVM-dialect ops only — `rocdl.raw.ptr.buffer.load/store` width / count, MFMA intrinsics,
  loop structure and unrolling in the `llvm.func` CFG, vectorized `llvm.load/store`, `rocdl.sched.barrier`.
  Fixed: kernel signature, launcher, dynamic LDS ≤ captured `group_segment_size`. Small kernels
  (≈10–20 µs) are certifiable, but the formal margin has an absolute floor (≈0.2 µs, i.e. ≈1.1–1.5 % of a
  13–19 µs kernel): plan levers whose expected gain clears it; smaller gains end `no_significant_gain`.

