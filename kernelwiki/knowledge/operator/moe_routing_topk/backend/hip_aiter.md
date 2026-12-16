---
title: "MoE routing, sorting and token assignment: AITER hip"
kind: implementation_knowledge
operator: moe_routing_topk
backend: hip
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# MoE routing, sorting and token assignment — AITER hip

Routing selects experts and constructs the token order consumed by expert GEMMs. Softmax/sigmoid, grouped selection, padding and expert-id conventions vary across entry points.

HIP implementations are reached through JIT bindings or native wrappers. Track compile-time templates and dispatch conditions as well as launch dimensions; changing a source file requires confirming that the rebuilt module is loaded.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files (4 more in `git log e9995854a..3d4c106a1` on these files):

- 2026-12-09 — [HIP][Bugfix] grouped_topk: score and mask every expert of a group ([#8855](https://github.com/ROCm/aiter/pull/8855))
- 2026-12-07 — [HIP] [MoE] topk_gating, topk_softmax: keep ids distinct when a row runs out of valid experts ([#8385](https://github.com/ROCm/aiter/pull/8385))
- 2026-12-04 — [HIP] [Perf] Route large gfx942 MoE sorts to multi-phase ([#7337](https://github.com/ROCm/aiter/pull/7337))
- 2026-11-30 — [HIP] [Perf] MoE routing top-k: readlane/DPP instead of ds_bpermute ([#7338](https://github.com/ROCm/aiter/pull/7338))
- 2026-11-30 — [HIP] Perf/opus moe sort latency ([#8316](https://github.com/ROCm/aiter/pull/8316))
- 2026-11-19 — fix(moe_sorting): pad ids name the tensor's height, not num_local_tokens ([#7640](https://github.com/ROCm/aiter/pull/7640))
- 2026-11-06 — [HIP] [Bugfix] Skip grouped top-k launches with zero tokens ([#7376](https://github.com/ROCm/aiter/pull/7376))
- 2026-11-04 — [HIP] [Perf] Route gfx950 Opus MoE sort auto dispatch to multi-phase for E=384 decode ([#7359](https://github.com/ROCm/aiter/pull/7359))
- 2026-11-03 — [HIP] [OPUS] [Perf] Route gfx950 E=128..255 decode at M>=17 to multi-phase MoE sorting ([#7134](https://github.com/ROCm/aiter/pull/7134))
- 2026-10-28 — [HIP] [Bugfix] Keep MX quant-sort and multi-phase MoE sort in bounds under num_local_tokens ([#7085](https://github.com/ROCm/aiter/pull/7085))
- 2026-10-28 — [HIP] [FlyDSL] Register top-k for E % 4 and mixed-dtype bias, a16w4 stage2 reduce mode, tuned tables ([#7067](https://github.com/ROCm/aiter/pull/7067))
- 2026-10-26 — feat: pad-row routing count, custom all_gatherv, MoE quant-sort race fix ([#6916](https://github.com/ROCm/aiter/pull/6916))

## Files and entry points

- [`csrc/include/moe_sorting_opus.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/moe_sorting_opus.h) · *changed*
  `__launch_bounds__`
- [`csrc/kernels/moe_align_block_size_kernels.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/moe_align_block_size_kernels.cu)
  `moe_align_block_size_kernel`
- [`csrc/kernels/moe_fused_gate.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/moe_fused_gate.cu) · *changed*
  `moe_fused_gate_kernel`, `moe_fused_gate_kernel_dynamic`
- [`csrc/kernels/topk_gating/topk_sigmoid.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/topk_gating/topk_sigmoid.cu)
- [`csrc/kernels/topk_gating/topk_softmax.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/topk_gating/topk_softmax.cu)
- [`csrc/kernels/topk_gating/topk_sqrtsoftplus.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/topk_gating/topk_sqrtsoftplus.cu)
- [`csrc/kernels/topk_gating_kernels.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/topk_gating_kernels.cu) · *changed*
  `parse_score_func`, `topk_gating`
- [`csrc/kernels/topk_softmax_kernels.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/topk_softmax_kernels.cu) · *changed*
  `moeSoftmax`, `moeTopK`, `topkGatingSoftmax`, `applySharedExpertSigmoid`, `moe_sum_kernel`, `topkGatingSoftmaxFusedGate`
- [`csrc/kernels/topk_softmax_kernels_group.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/topk_softmax_kernels_group.cu) · *changed* — @Script: topk_softmax_kernels_group.cu @Author: valarLip @Email: lingpeng.jin@amd.com @Create At: 2025-03-01 12:16:14 @Last Modified By: valarLip @Last Modified At: 2025-09-15 15:08:25 @Description: This is description.
  `grouped_topk_kernel`, `topk_reg_kernel`, `topk_reg_mw_kernel`, `grouped_topk_opt_sort_kernel`, `biased_grouped_topk_w32_kernel`
- [`csrc/include/moe_sorting.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/moe_sorting.h)
  `moe_sorting_fwd`
- [`csrc/kernels/fused_moe_router.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/fused_moe_router.cu) · **new**
  `__launch_bounds__`

## Tests and benchmarks

- [`op_tests/test_moe_sorting.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_moe_sorting.py)
- [`op_tests/test_moe_sorting_mxfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_moe_sorting_mxfp4.py)
- [`op_tests/test_moe_topk_gating.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_moe_topk_gating.py)
- [`op_tests/test_topk_softmax.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_topk_softmax.py)
- [`op_tests/test_topk_softmax_shared_gate.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_topk_softmax_shared_gate.py)
- [`op_tests/triton_tests/moe/moe_routing/test_topk_gating.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/moe/moe_routing/test_topk_gating.py)

## Older notes

[GEAK implementation notes](hip.md) — dated; check their source revision before reusing a claim.
