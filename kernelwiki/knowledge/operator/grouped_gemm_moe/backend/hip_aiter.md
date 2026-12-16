---
title: "Grouped GEMM and MoE expert computation: AITER hip"
kind: implementation_knowledge
operator: grouped_gemm_moe
backend: hip
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Grouped GEMM and MoE expert computation — AITER hip

MoE execution couples token/expert sorting with gate/up projection, activation and down projection. The row distribution per expert, top-k, padded block count and placement of routing weights affect both work and correctness.

HIP implementations are reached through JIT bindings or native wrappers. Track compile-time templates and dispatch conditions as well as launch dimensions; changing a source file requires confirming that the rebuilt module is loaded.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-12-01 — [Triton/Gluon] [HIP] [Perf] gfx1250: wave32 register top-k for MoE routing ([#7733](https://github.com/ROCm/aiter/pull/7733))
- 2026-11-17 — [HIP] [JIT] Fix/gfx1201 bf16 g1u1 small m moe ([#4740](https://github.com/ROCm/aiter/pull/4740))
- 2026-11-11 — [HIP] [CK] [JIT] Enable swiglu_limit for FP8 per_1x128 blockscale MoE ([#7019](https://github.com/ROCm/aiter/pull/7019))
- 2026-10-29 — [HIP] fix(moe): bound scatter-reduce staging reads ([#6519](https://github.com/ROCm/aiter/pull/6519))
- 2026-10-28 — [HIP] [MoE] MXFP4 inline-sort: accept num_local_tokens, skip ids outside [0, E) ([#7020](https://github.com/ROCm/aiter/pull/7020))
- 2026-10-26 — feat: pad-row routing count, custom all_gatherv, MoE quant-sort race fix ([#6916](https://github.com/ROCm/aiter/pull/6916))
- 2026-10-22 — [Triton/Gluon] [HIP] [FlyDSL] fix(topk): graph-safe end=None; tgemm.mm(out=); one amax floor ([#6833](https://github.com/ROCm/aiter/pull/6833))

## Files and entry points

- [`csrc/include/moe_mxfp4_aux.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/moe_mxfp4_aux.h) · *changed*
  `mxfp4_moe_sort_internal_is_supported`, `mxfp4_moe_sort_quant_kernel`, `mxfp4_moe_sort_kernel`, `mxfp4_moe_quant_kernel`, `mxfp4_moe_sort_scales_kernel`, `mxfp4_moe_scatter_reduce_kernel`, `mxfp4_moe_scatter_reduce_q_kernel`
- [`csrc/include/moe_op.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/moe_op.h) · *changed*
  `biased_grouped_topk`, `grouped_topk`, `topk_reg_mw_supports`, `moe_fused_gate`, `topk_softmax`, `topk_softmax_fused_shared_gate`, `moe_align_block_size`
- [`csrc/include/moe_topk_op.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/moe_topk_op.h) · *changed*
  `topk_gating`
- [`csrc/kernels/iq2r/iq2r_moe_aux_gfx950.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/iq2r/iq2r_moe_aux_gfx950.cu) · *changed*
  `glm53_sort_histogram`, `glm53_sort_chunk_prefix`, `glm53_sort_expert_prefix`, `glm53_sort_scatter`, `glm53_quant_kernel`, `glm53_m1_route_quant_kernel`, `glm53_sort_quant_kernel`, `glm53_route_reduce_kernel`
- [`csrc/kernels/mxfp4_moe/moe_mxfp4_aux.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mxfp4_moe/moe_mxfp4_aux.cu) · *changed*
  `aux_find`, `mxfp4_moe_sort_internal_is_supported`, `mxfp4_moe_sort_quant_kernel`, `mxfp4_moe_sort_kernel`, `mxfp4_moe_quant_kernel`, `mxfp4_moe_sort_scales_kernel`, `mxfp4_moe_scatter_reduce_kernel`, `mxfp4_moe_scatter_reduce_q_kernel`
- [`csrc/include/moe_ck.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/moe_ck.h) · *changed*
  `ck_moe_stage1`, `ck_moe_stage2`
- [`csrc/kernels/mxfp4_moe/common/arithmetic.hpp`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mxfp4_moe/common/arithmetic.hpp)
  `round_up`, `round_down`
- [`csrc/kernels/mxfp4_moe/moe_aux/codegen/mxfp4_moe_aux_dispatch.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mxfp4_moe/moe_aux/codegen/mxfp4_moe_aux_dispatch.h) · *changed*
- [`csrc/kernels/fmoe_g1u1_bf16_small_m.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/fmoe_g1u1_bf16_small_m.cu) · **new**
  `fmoe_g1u1_bf16_small_m_stage1_kernel`, `fmoe_g1u1_bf16_small_m_stage2_kernel`

## Tests and benchmarks

- [`op_tests/test_flydsl_moe_aux.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_moe_aux.py)
- [`op_tests/test_moe_a16w16_default_dispatch.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_moe_a16w16_default_dispatch.py)
- [`op_tests/test_moe_glm5_fp4_ep_dispatch.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_moe_glm5_fp4_ep_dispatch.py)
- [`op_tests/test_moe_mxfp4_inter_dim_dispatch.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_moe_mxfp4_inter_dim_dispatch.py)
- [`op_tests/test_mxfp4_moe_aux_codegen.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mxfp4_moe_aux_codegen.py)

## Older notes

[GEAK implementation notes](hip.md) — dated; check their source revision before reusing a claim.
