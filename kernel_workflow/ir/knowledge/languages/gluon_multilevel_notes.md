<!-- Ported from PerfSkills-avo@35193b4 kernel_knowledge/languages/gluon/multilevel_notes.md for the GEAK
     IR lane (target_language=ir); multilevel-engine / deploy parts trimmed, commands adapted. -->
---
title: Gluon in the multi-level (Source/IR/ASM) AVO loop — contract and measured lessons
kind: language
gens: [gfx942]
status: measured
---

# Gluon in multi-level AVO

## Contract (what every Source round must keep)

- The hot kernel stays a `@gluon.jit` function (the deliverable is Gluon). A plain `@triton.jit`
  fallback for the hot path is a regression of the deliverable even if it is faster.
- `warmup()` compiles exactly the specialization the task launcher dispatches (same constexprs,
  `num_warps`, `waves_per_eu`, same argument divisibility). The IR level lowers the source through
  `warmup()` and kerncap then checks that the captured HSACO equals it; a mismatch fails IR lowering.
- If the module exposes a launcher object instead of the raw kernel (e.g. to keep a plain
  `@triton.heuristics` call surface), give it a `warmup(*args, grid=..., **meta)` that forwards to
  `GluonJITFunction.warmup`; the IR preprocessor records every `JITFunction.warmup` compile.
- Do not request AMDGPU BlockPingpong scheduling (non-deterministic on gfx942).

## IR / ASM levels

- Gluon compiles through Triton's backend, so the IR level reuses the TTGIR route
  (`ir_preprocess.sh --lang gluon`, or `ir_capture.json` `"ir_lang": "gluon"` → `meta.lang=triton`,
  `meta.source_lang=gluon`); TTGIR edits are re-lowered with `IRSource` exactly like Triton.
  GEAK measured (`_gemm_a16_w16_gluon` c2): warmup specialization `aligned` with the kerncap capture,
  rebuild ISA-identical, `metadata.shared` 49152 B = captured `group_segment_size`.
- Feedback from IR/ASM comes back to Source as findings (e.g. "the MFMA loop waits on vmcnt(0)
  before the LDS write; issue the next tile's buffer_load earlier"), never as reverse-compiled code.

## Measured lessons (gfx942, `_gemm_a16_w16_kernel` port, bf16 64x128x128, 4 warps)

- **Transcribe the compiled TTGIR, not the source.** The plain kernel's TTGIR gives the exact
  layouts: A `Blocked([1,8],[4,16],[4,1],[1,0])`, B (K-contiguous) `Blocked([8,1],[16,4],[1,4],[0,1])`,
  `AMDMFMALayout(3,[16,16,16],transposed=True,[1,4])`, dot operands `k_width=4`, swizzled LDS
  `(vec=4, per_phase=1, max_phase=16)` with order matching the operand's contiguous dim.
- **Masked `buffer_load`: do not pass `other=0.0`.** Plain `tl.load(mask, other=0.0)` compiled to a
  buffer load with a mask only (buffer OOB returns zero on CDNA). Adding `other=` in Gluon emitted
  2x the `v_cndmask` (92 → 184) and cost ~7%; dropping it closed the gap to 96–99% of plain.
- `num_stages` has no effect on Gluon: author the overlap. The faithful port of the plain
  `num_stages=2` loop is: LDS-read tile k → issue global loads of tile k+1 → MFMA → LDS-write tile k+1.
- On gfx942 `cdna4.async_copy` imports but does not lower; the authored-overlap surface is sync LDS
  staging (+ `gl.amd.warp_pipeline_stage` hints).
