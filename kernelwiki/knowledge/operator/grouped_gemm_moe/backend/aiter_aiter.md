---
title: "Grouped GEMM and MoE expert computation: AITER aiter"
kind: implementation_knowledge
operator: grouped_gemm_moe
backend: aiter
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Grouped GEMM and MoE expert computation — AITER aiter

MoE execution couples token/expert sorting with gate/up projection, activation and down projection. The row distribution per expert, top-k, padded block count and placement of routing weights affect both work and correctness.

This page describes AITER public wrappers and dispatch. AITER is the implementation provider; inspect the called Triton, Gluon, FlyDSL, HIP, CK, ASM or OPUS path before attributing performance to a backend.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files (54 more in `git log e9995854a..3d4c106a1` on these files):

- 2026-12-10 — [Bugfix] Break the fused MoE metadata resolver reference cycle ([#9471](https://github.com/ROCm/aiter/pull/9471))
- 2026-12-09 — [HIP] [Perf] Add Qwen4-35B-A3B MXFP4 aux sort instance (E256, H2048, I512, top-8) and gfx950 decode fMoE rows ([#9276](https://github.com/ROCm/aiter/pull/9276))
- 2026-12-08 — [FlyDSL] [MoE][Perf] MXMOE: skip the BM16 sort on tuned 1-8 token rows (`_unsorted`), up to 1.35x ([#9360](https://github.com/ROCm/aiter/pull/9360))
- 2026-11-25 — [Triton/Gluon] [Feature] Fused MoE top-k combine + reduce-scatter for gfx950 ([#7771](https://github.com/ROCm/aiter/pull/7771))
- 2026-11-17 — [FlyDSL] [Perf] A16W4 MoE: optional fused bf16 shared expert ([#7773](https://github.com/ROCm/aiter/pull/7773))
- 2026-11-14 — [FlyDSL] [Perf] A4W4 MoE stage 2: LDS-staged scatter epilogue (_ldspa) and tune for M3.1 ([#7769](https://github.com/ROCm/aiter/pull/7769))
- 2026-11-10 — [MoE] [Bugfix] Zero the a2 buffer before dynamic per-tensor quant ([#6926](https://github.com/ROCm/aiter/pull/6926))
- 2026-11-06 — [Feature][MoE] fused_moe: skip moe_sorting when the caller registers a BM=16 presort ([#6484](https://github.com/ROCm/aiter/pull/6484))
- 2026-11-05 — [FLYDSL] Fea/mxfp4 flydsl a8w4 opt & replace ([#6464](https://github.com/ROCm/aiter/pull/6464))
- 2026-11-05 — [FlyDSL] [MoE] Reuse stage2 scatter/reduce scratch in _flydsl_v2_stage2_wrapper ([#7363](https://github.com/ROCm/aiter/pull/7363))
- 2026-10-28 — [HIP] [FlyDSL] Register top-k for E % 4 and mixed-dtype bias, a16w4 stage2 reduce mode, tuned tables ([#7067](https://github.com/ROCm/aiter/pull/7067))
- 2026-10-27 — [OPUS] [FlyDSL] [JIT] [Feature] Build the MoE and MegaMoE AOT caches by replaying the runtime on CPU ([#6362](https://github.com/ROCm/aiter/pull/6362))

## Files and entry points

- [`aiter/fhmoe.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/fhmoe.py) · *changed* — Fused heterogeneous MoE (FHMoE) MXFP4/FP8 and MXFP8/FP8 dispatch.
  `supports_dsv4_i384_fhmoe`, `supports_mxfp8_fhmoe_config`, `fhmoe_fake`, `fhmoe_`, `_use_fhmoe_wrappers`, `_fhmoe_config_file`, `_dsv4_i384_fhmoe_config_file`, `_default_fhmoe_bucket` +7
- [`aiter/fhmoe_contract.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/fhmoe_contract.py) — Lightweight FHMoE safety helpers shared by runtime, AOT, and tuners.
  `fhmoe_reduce_output_nbytes`, `max_fhmoe_reduce_tokens`
- [`aiter/fused_moe.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/fused_moe.py) · *changed* — `aiter.moev2.segments.sort.moe_sorting`.
  `moe_sorting`, `swiglu_limit_tag`, `flydsl_fallback_tag`, `get_topk_valid_mask`, `fused_moe`, `fused_moe_fake`, `fused_moe_g1u1_bf16_small_m_direct`, `fused_moe_` +42
- [`aiter/fused_moe_bf16_asm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/fused_moe_bf16_asm.py) · *changed*
  `moe_sorting_ck`, `asm_moe`, `asm_moe_tkw1`, `get_block_size`, `ck_moe_2stages`, `torch_moe`, `torch_moe_tkw1`, `fused_topk`
- [`aiter/fused_moe_dp_shared_expert.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/fused_moe_dp_shared_expert.py) · *changed* — user API
  `get_dp_shared_expert_token_range`, `get_dp_shared_expert_stage1_moe_sorting_result`, `get_dp_shared_expert_stage2_moe_sorting_result`, `get_inter_dim`, `nextPow2`, `get_padded_M`, `fused_moe_dp_share_expert`, `fused_moe_1stage` +7
- [`aiter/fused_moe_registry.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/fused_moe_registry.py) · *changed* — An implementation together with the tuned configuration it was resolved for.
  `FusedMoeRequest`, `ResolvedFusedMoeImpl`, `FusedMoeImplResolutionError`, `register_fused_moe_impl`, `make_fused_moe_impl_kernel_name`, `resolve_fused_moe_impl`
- [`aiter/ops/moe_mxfp4_aux.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/moe_mxfp4_aux.py) · *changed* — Static generated scatter/scatterq support, independent of expert/inter_dim.
  `is_mxfp4_moe_scatter_supported`, `is_mxfp4_moe_shape_supported`, `prepare_mxfp4_moe_aux`, `mxfp4_moe_sort_quant`, `mxfp4_moe_sort`, `mxfp4_moe_quant`, `mxfp4_moe_sort_scales`, `mxfp4_moe_scatter_reduce` +3
- [`aiter/ops/moe_op.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/moe_op.py) · *changed* — `num_valid_rows`: optional int32 device tensor whose first element is the count of real rows.
  `topk_softmax`, `topk_softmax_fused_shared_gate`, `topk_softmax_asm`, `topk_sigmoid`, `moe_sum`, `moe_align_block_size`, `fmoe`, `fmoe_g1u1_bf16_small_m` +22

## Tuned configs

Tuning choices read by the matching wrapper, not proof of a gain. Per-shape files override DEFAULT.

- [`aiter/configs`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/configs) — 413 files
- [`aiter/configs/model_configs`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/configs/model_configs) — 351 files

## Tests and benchmarks

- [`op_tests/test_fhmoe.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_fhmoe.py)
- [`op_tests/test_flydsl_moe_aux.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_moe_aux.py)
- [`op_tests/test_moe_dp_share_expert.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_moe_dp_share_expert.py)
- [`op_tests/test_moe_local_expert_ids.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_moe_local_expert_ids.py)
- [`op_tests/test_mxfp4_moe_aux_codegen.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mxfp4_moe_aux_codegen.py)
- [`op_tests/tuners/tune_fhmoe.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/tuners/tune_fhmoe.py)
- [`op_tests/tuning_tests/test_fhmoe_tuner.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/tuning_tests/test_fhmoe_tuner.py)

## Older notes

[GEAK implementation notes](aiter.md) — dated; check their source revision before reusing a claim.
