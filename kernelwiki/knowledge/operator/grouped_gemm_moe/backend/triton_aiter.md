---
title: "Grouped GEMM and MoE expert computation: AITER triton"
kind: implementation_knowledge
operator: grouped_gemm_moe
backend: triton
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Grouped GEMM and MoE expert computation — AITER triton

MoE execution couples token/expert sorting with gate/up projection, activation and down projection. The row distribution per expert, top-k, padded block count and placement of routing weights affect both work and correctness.

Follow the public Python wrapper into the launchable Triton function. Tune only parameters that reach that launch; architecture-specific JSON and wrapper-derived split counts can override apparent defaults.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-11-20 — [Triton/Gluon] [gfx1250] Add a16w16 MoE GEMM ([#7403](https://github.com/ROCm/aiter/pull/7403))
- 2026-11-16 — [Triton/Gluon] (TDM/WMMA) grouped GEMM for gfx1250 ([#7362](https://github.com/ROCm/aiter/pull/7362))
- 2026-11-05 — Fix the hardcoded die and CU counts in the Triton kernels ([#5505](https://github.com/ROCm/aiter/pull/5505))
- 2026-11-03 — [Triton/Gluon] [HIP] [OPUS] [AITERKER-209] Add gfx1250-strict architecture plumbing ([#6767](https://github.com/ROCm/aiter/pull/6767))
- 2026-10-30 — [Triton/Gluon] moe_gemm_a8w8: fnuz FP8 and MXFP8 on gfx942 ([#6219](https://github.com/ROCm/aiter/pull/6219))
- 2026-10-27 — [Triton/Gluon] Retune gfx942 a16w4 DSv4.1 tiles for Triton 3.8 ([#6286](https://github.com/ROCm/aiter/pull/6286))
- 2026-10-22 — [Triton/Gluon] [FlyDSL] fix cuda and dtype assignments in triton UTs ([#6783](https://github.com/ROCm/aiter/pull/6783))

Moved: `op_tests/op_benchmarks/triton/bench_moe_gemm_a8w4_cudagraph.py` → `op_tests/op_benchmarks/triton/bench_moe_gemm_a8w4.py`

## Files and entry points

- [`aiter/ops/triton/gemm/grouped/gmm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gemm/grouped/gmm.py) · *changed* — Perform Group Matrix Multiplication (GMM): out = lhs @ rhs + bias backend="gluon" (gfx1250 only, no work stealing, no grid_dim) runs a TDM/WMMA Gluon kernel; `config` then takes BLOCK_M/BLOCK_N/BLOCK_K/NUM_BUFFERS/num_w…
  `gmm`, `ptgmm`, `nptgmm`, `_is_gluon_available`, `_get_gmm_tile_counter`, `_cap_grid_dim_to_device`, `_gmm_grid`, `_get_gluon_gmm_config` +3
- [`aiter/ops/triton/moe/moe_op_gemm_a16w4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/moe/moe_op_gemm_a16w4.py) · *changed* — Computes MoE GEMM with 16-bit activations and MxFP4 weights Y[:, :] = 0.
  `can_overflow_int32`, `should_upcast_indices`, `allocate_output`, `get_kernel_config_triton`, `get_kernel_config_gluon_gfx950_pipelined`, `get_kernel_config_gluon_gfx950`, `get_kernel_config_gluon_gfx1250`, `moe_gemm_a16w4` +4
- [`aiter/ops/triton/moe/moe_op_gemm_a4w4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/moe/moe_op_gemm_a4w4.py) · *changed* — Returns: - A packed MXFP4 tensor `x_fp4` of shape [M, N // 2] (stored as uint8), where each byte stores two 4-bit values.
  `can_overflow_int32`, `should_upcast_indices`, `allocate_output`, `get_kernel_config_triton`, `m2bucket`, `get_kernel_config_gluon`, `mxfp4_quant`, `moe_gemm_a4w4` +5
- [`aiter/ops/triton/moe/moe_op_gemm_a8w4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/moe/moe_op_gemm_a8w4.py) · *changed* — Y[:, :] = 0.
  `can_overflow_int32`, `should_upcast_indices`, `allocate_output`, `get_kernel_config_triton`, `m2bucket`, `get_gluon_a8w4_ctas_per_cga`, `get_kernel_config_gluon`, `moe_gemm_a8w4` +2
- [`aiter/ops/triton/moe/moe_op_gemm_a8w8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/moe/moe_op_gemm_a8w8.py) · *changed* — Y[:, :] = 0.
  `can_overflow_int32`, `should_upcast_indices`, `allocate_output`, `get_kernel_config`, `moe_gemm_a8w8`, `swiglu_torch`, `moe_gemm_torch`
- [`aiter/ops/triton/moe/moe_op_gemm_a8w8_blockscale.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/moe/moe_op_gemm_a8w8_blockscale.py) · *changed* — Y[:, :] = 0.
  `can_overflow_int32`, `should_upcast_indices`, `allocate_output`, `get_kernel_config`, `moe_gemm_a8w8_blockscale`, `swiglu_torch`, `moe_gemm_torch`
- [`aiter/ops/triton/moe/moe_op_gemm_int8_smoothquant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/moe/moe_op_gemm_int8_smoothquant.py) — Preshuffle int8 weight from (E, K, N) to the MFMA-friendly tile layout (E, K*16, N//16).
  `can_overflow_int32`, `should_upcast_indices`, `preshuffle_weights`, `allocate_output`, `get_kernel_config`, `moe_gemm_int8_smoothquant`, `swiglu_torch`, `moe_gemm_smoothquant_torch` +1
- [`aiter/ops/triton/moe/moe_situ_epilogue.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/moe/moe_situ_epilogue.py) — Public wrapper for a merged MoE SiTU epilogue.
  `moe_situ_epilogue`
- [`aiter/ops/triton/moe/quant_moe.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/moe/quant_moe.py) — Convert the src weights to mx format.
  `downcast_to_static_fp8_3d`, `downcast_to_static_fp8`, `DequantScaleRoundingMode`, `downcast_to_mxfp`, `dequant_x_blockscale`, `dequant_w_blockscale`, `smoothquant_quantize`, `quantize_weights_int8`
- [`aiter/ops/triton/moe/reduce.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/moe/reduce.py) — Where a grouped GEMM's un-reduced rows go, in place of a local reduce.
  `EpCombineScatter`, `scatter_grouped`, `validate_reduce_out`, `reduce_grouped`
- [`aiter/ops/triton/moe/sonicmoe.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/moe/sonicmoe.py) — Run grouped GEMM, optionally with 1x128 activation and 128x128 weight scales.
  `grouped_gemm`, `token_gather_and_sum_varlen_K_triton`, `activation_fwd`, `activation_bwd`, `TC_topk_router_metadata_triton`, `general_routing_router_metadata_triton`, `ActivationType`, `is_glu` +17
- [`aiter/ops/triton/_triton_kernels/common/moe_common.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/common/moe_common.py)
  `_write_zeros_to_output`
- [`aiter/ops/triton/_triton_kernels/gemm/grouped/gmm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gemm/grouped/gmm.py) · *changed*
  `get_config`, `gmm_kernel`, `tgmm_persistent_kernel`, `tgmm_non_persistent_kernel`, `_remap_xcd_tile_grid`, `_total_gmm_tiles`, `_resolve_gmm_tile`, `_process_gmm_tile` +2
- [`aiter/ops/triton/_triton_kernels/moe/activations.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/moe/activations.py)
  `clip`, `silu`, `silu_grad`, `gelu_tanh`, `gelu_tanh_grad`, `relu`, `relu_grad`, `relu_sq` +6
- [`aiter/ops/triton/_triton_kernels/moe/moe_op_gemm_a16w4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/moe/moe_op_gemm_a16w4.py) — Swizzle the program id based on integer XCD_SWIZZLE.
  `matmul_launch_metadata`, `xcd_swizzle`, `unswizzle_mx_scale_cdna4`, `_moe_gemm_a16w4`
- [`aiter/ops/triton/_triton_kernels/moe/moe_op_gemm_a4w4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/moe/moe_op_gemm_a4w4.py) — Swizzle the program id based on integer XCD_SWIZZLE.
  `matmul_launch_metadata`, `xcd_swizzle`, `unswizzle_mx_scale_cdna4`, `unswizzle_mx_scale_gfx1250`, `_moe_gemm_a4w4`
- [`aiter/ops/triton/_triton_kernels/moe/moe_op_gemm_a8w4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/moe/moe_op_gemm_a8w4.py) — Swizzle the program id based on integer XCD_SWIZZLE.
  `matmul_launch_metadata`, `xcd_swizzle`, `unswizzle_mx_scale_cdna4`, `unswizzle_mx_scale_gfx1250`, `_moe_gemm_a8w4`
- [`aiter/ops/triton/_triton_kernels/moe/moe_op_gemm_a8w8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/moe/moe_op_gemm_a8w8.py) · *changed* — Swizzle the program id based on integer XCD_SWIZZLE.
  `matmul_launch_metadata`, `xcd_swizzle`, `unswizzle_mx_scale_cdna4`, `_halve_k`, `_fnuz_mx_dot`, `_moe_gemm_a8w8`
- [`aiter/ops/triton/_triton_kernels/moe/moe_op_gemm_a8w8_blockscale.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/moe/moe_op_gemm_a8w8_blockscale.py) — Swizzle the program id based on integer XCD_SWIZZLE.
  `matmul_launch_metadata`, `xcd_swizzle`, `_moe_gemm_a8w8_blockscale`
- [`aiter/ops/triton/_triton_kernels/moe/moe_op_gemm_int8_smoothquant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/moe/moe_op_gemm_int8_smoothquant.py)
  `matmul_launch_metadata`, `unshuffle_weights`, `_moe_gemm_int8_smoothquant`
- [`aiter/ops/triton/_triton_kernels/moe/moe_situ_epilogue.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/moe/moe_situ_epilogue.py) — Triton kernel for a merged MoE SiTU epilogue.
  `_moe_situ_epilogue_kernel`
- [`aiter/ops/triton/_triton_kernels/moe/quant_moe.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/moe/quant_moe.py)
  `_compute_static_fp8_quant`, `_get_max_quant_val`, `_compute_mx_quant_and_scale`, `_downcast_to_mxfp`, `_smoothquant_fuse_quant_kernel`, `_smoothquant_fuse_quant_kernel_single_pass`
- [`aiter/ops/triton/_triton_kernels/moe/reduce.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/moe/reduce.py)
  `_scatter_grouped`, `_reduce_grouped`
- [`aiter/ops/triton/_triton_kernels/moe/sonicmoe/grouped_gemm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/moe/sonicmoe/grouped_gemm.py)
  `_grouped_gemm_kernel`, `_grouped_gemm_dw_kernel`
- [`aiter/ops/triton/_triton_kernels/moe/sonicmoe/token_gather.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/moe/sonicmoe/token_gather.py)
  `token_gather_sum_kernel`
- [`aiter/ops/triton/moe/moe_op_gemm_a16w16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/moe/moe_op_gemm_a16w16.py) · **new** — MoE GEMM with 16-bit activations and 16-bit weights (gfx1250 Gluon).
  `is_gluon_available`, `can_overflow_int32`, `should_upcast_indices`, `m2bucket`, `allocate_output`, `get_kernel_config_gluon`, `moe_gemm_a16w16`

## Tuned configs

Tuning choices read by the matching wrapper, not proof of a gain. Per-shape files override DEFAULT.

- [`aiter/ops/triton/configs/gfx1250/triton/moe/a8w4`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/moe/a8w4)
- [`aiter/ops/triton/configs/gfx942/triton/moe/a16w4`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/moe/a16w4)
- [`aiter/ops/triton/configs/gfx942/triton/moe/mxfp8_fnuz`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/moe/mxfp8_fnuz)
- [`aiter/ops/triton/configs/gfx942/triton/moe/sonicmoe_bf16`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/moe/sonicmoe_bf16)
- [`aiter/ops/triton/configs/gfx950/triton/moe/a8w4`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/moe/a8w4)
- [`aiter/ops/triton/configs/gfx950/triton/moe/mxfp8_fnuz`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/moe/mxfp8_fnuz)

## Tests and benchmarks

- [`op_tests/flydsl_tests/test_flydsl_grouped_gemm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/flydsl_tests/test_flydsl_grouped_gemm.py)
- [`op_tests/op_benchmarks/triton/bench_moe_gemm_a16w4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_moe_gemm_a16w4.py)
- [`op_tests/op_benchmarks/triton/bench_moe_gemm_a8w4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_moe_gemm_a8w4.py)
- [`op_tests/op_benchmarks/triton/bench_moe_gemm_int8_smoothquant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_moe_gemm_int8_smoothquant.py)
- [`op_tests/op_benchmarks/triton/bench_moe_situ_epilogue.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_moe_situ_epilogue.py)
- [`op_tests/test_moe_blockscale.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_moe_blockscale.py)
- [`op_tests/triton_tests/moe/test_moe_gemm_a16w4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/moe/test_moe_gemm_a16w4.py)
- [`op_tests/triton_tests/moe/test_moe_gemm_a8w4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/moe/test_moe_gemm_a8w4.py)
- [`op_tests/triton_tests/moe/test_moe_gemm_a8w8_blockscale.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/moe/test_moe_gemm_a8w8_blockscale.py)
- [`op_tests/triton_tests/moe/test_moe_gemm_int8_smoothquant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/moe/test_moe_gemm_int8_smoothquant.py)
- [`op_tests/triton_tests/moe/test_moe_situ_epilogue.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/moe/test_moe_situ_epilogue.py)
- [`op_tests/triton_tests/moe/test_sonicmoe.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/moe/test_sonicmoe.py)

## Older notes

[GEAK implementation notes](triton.md) — dated; check their source revision before reusing a claim.
