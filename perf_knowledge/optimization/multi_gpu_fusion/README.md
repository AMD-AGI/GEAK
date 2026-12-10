---
title: multi-GPU operator fusion (persistent / mega kernels) — index
kind: technique
gens: [gfx942, gfx950]
regimes: [prefill, decode, both]
updated: 2026-12-01
sources:
  - GEAK kernel_workflow mode=mega runs, EP8 MoE on 8x MI355X (gfx950), 2026-09..2026-11
  - https://github.com/mirage-project/mirage
  - https://llvm.org/docs/AMDGPUUsage.html#memory-model
---

# multi-GPU operator fusion — index

Collapsing a multi-launch, multi-rank operator (e.g. EP MoE: dispatch → GEMM1 → GEMM2 → combine) into
one or two persistent kernels per rank. These cards are **method and pitfalls**, distilled from
GEAK `mode=mega` runs on 8x MI355X and from public megakernel work. They contain no operator's answer;
the one operator that was measured end to end is a separate case study
(`[[case_studies/by_kernel/megamoe_ep8_mi355x.md]]`).

Single-GPU fusion (epilogue/prologue, norm+quant) is `[[optimization/kernel_fusion_strategy.md]]`.

## Read in this order

| card | question it answers |
|---|---|
| `[[optimization/multi_gpu_fusion/when_to_fuse.md]]` | does a fused form pay here at all; what to try first; how a fused result gets accepted for the wrong reason |
| `[[optimization/multi_gpu_fusion/dependency_and_resources.md]]` | the tile-level dependency graph, which engine is idle, who gets the CUs once stages overlap |
| `[[optimization/multi_gpu_fusion/persistent_kernel_sync.md]]` | readiness counters, memory scope, residency, replay safety; what gfx950 emits and what fences cost on gfx942 |
| `[[optimization/multi_gpu_fusion/debugging_fused_kernels.md]]` | localizing a fault or hang inside one launch |
| `[[optimization/multi_gpu_fusion/measuring_fused_kernels.md]]` | timing an 8-rank operator, proving the A/B ran two binaries, measuring overlap |
| `[[optimization/multi_gpu_fusion/l3_regions_by_model.md]]` | where L3 mega fusion applies per model and serving config: DeepSeek-V4-Pro, GLM-5.x |
| `[[optimization/multi_gpu_fusion/mi355x_stack_notes.md]]` | MI355X toolchain, communication and box issues that cost runs |

Hardware numbers and lowerings name the gfx they were measured on; a rule measured on one gfx is a hypothesis on
another.

## Five rules that cost the most to learn

1. Fusion pays when it removes a **wait**, not a launch. A captured-graph launch boundary costs
   ~0.3–15 µs; an exposed cross-rank wait can cost hundreds of µs. Measure both.
2. A grid-wide barrier between stages keeps the **unfused order** in one launch; whether that pays is
   decided by **what the barrier costs**, mostly its fences. On a gfx950 attention block (1 CTA/CU)
   barriers lost to per-phase readiness counters; on gfx942 a fence-free barrier (write-through stores +
   `vmcnt(0)`, relaxed spin) was cheap and the phase-by-phase kernel was the better one-launch structure.
   Measure the barrier's cost breakdown before choosing between barriers and per-item readiness.
3. Everything you wait on must be **resident**, and every counter must be correct on **replay N** of
   a captured graph, not only on the first call.
4. The metric is **rank-max**, base and candidate **interleaved in one lease**, with a null arm.
   Sequential runs drift more than the effects being hunted.
5. A JIT cache is per machine, not per tree. Every arm runs in its **own process**, and the switch
   must enter the **cache key**; otherwise both arms run one binary and read 1.000x.

## Sources
- GEAK `mode=mega` runs (EP8 MegaMoE on 8x MI355X, gfx950, ROCm 7, aiter/FlyDSL), 2026-09..2026-11:
  the measured numbers in these cards are from those runs unless labelled otherwise.
- Mirage Persistent Kernel (task graph, event fusion, normalization, linearization).
- LLVM AMDGPU memory model (scopes, release/acquire lowering).
