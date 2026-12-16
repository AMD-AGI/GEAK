---
title: "Scaled and mixed-precision GEMM: AITER flydsl"
kind: implementation_knowledge
operator: scaled_quant_gemm
backend: flydsl
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Scaled and mixed-precision GEMM — AITER flydsl

The quantization format, scale granularity and scale layout are part of the operator contract. Follow the wrapper from logical K to packed storage K and from source weights to the kernel-specific preshuffle.

FlyDSL wrappers compile and cache specialized builders. The builder, layout helpers and wrapper arguments jointly define the implementation. Separate first-use compilation from steady-state timing.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files (31 more in `git log e9995854a..3d4c106a1` on these files):

- 2026-12-10 — [FlyDSL] [Perf] gfx950: K-wave MXFP8 decode GEMM and persistent bmm for DSv4.1 decode ([#9221](https://github.com/ROCm/aiter/pull/9221))
- 2026-12-08 — [FlyDSL] [MoE][Perf] MXMOE: skip the BM16 sort on tuned 1-8 token rows (`_unsorted`), up to 1.35x ([#9360](https://github.com/ROCm/aiter/pull/9360))
- 2026-12-07 — [FlyDSL] [MoE][Perf] MXMOE GEMM1 K split for BM16 inline quant ([#9123](https://github.com/ROCm/aiter/pull/9123))
- 2026-12-03 — [HIP] [FlyDSL] [Perf] gfx950: 4-wave MXFP8 for DSv4.1 32x32 dense and batched wo_a GEMMs ([#8975](https://github.com/ROCm/aiter/pull/8975))
- 2026-12-01 — [FlyDSL] [Bugfix] MoE: re-base each expert's MXFP4 weights past 4 GiB ([#8297](https://github.com/ROCm/aiter/pull/8297))
- 2026-11-30 — [FlyDSL] [Perf] MiniMax-M3.1 TP4 decode QKV front as one op: one-launch (1-64 rows) + split-K (65-128 rows) GEMM / norm / RoPE / NVFP4 insert ([#8607](https://github.com/ROCm/aiter/pull/8607))
- 2026-11-26 — [FlyDSL] [Perf] gfx950: persistent 4-wave MXFP8 GEMM kernel, tuner backend and MiniMax-M3.1 o_proj_full rows ([#8582](https://github.com/ROCm/aiter/pull/8582))
- 2026-11-17 — [CK] [FlyDSL] [JIT] [Kernel] Add gfx950 4-wave INT8 bpreshuffle GEMM ([#6828](https://github.com/ROCm/aiter/pull/6828))
- 2026-11-02 — [CK] [FlyDSL] Introduce FP8 a8w8 gemm kernel with fp32 blockscale to uplift the MI355 blockwise gemm perf ([#5969](https://github.com/ROCm/aiter/pull/5969))
- 2026-10-28 — [FlyDSL] Fix/flydsl a8w8 tuner gfx942 no async copy ([#6704](https://github.com/ROCm/aiter/pull/6704))
- 2026-10-27 — [FlyDSL] Tdm new interface refactor: make_tdm_atom -> make_tile_tdm_atom ([#6718](https://github.com/ROCm/aiter/pull/6718))
- 2026-10-26 — [FlyDSL] [gfx950] Fix 8-wave a8w8 GEMM reading LDS before the last tile lands ([#6368](https://github.com/ROCm/aiter/pull/6368))

## Files and entry points

- [`aiter/ops/flydsl/gemm_a16wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/gemm_a16wfp4.py) — High-level gfx950 dense BF16 x MXFP4 FlyDSL API.
  `DenseGemmConfig`, `PreshuffledA16WFP4Weight`, `a16wfp4_shape_supported`, `a16wfp4_config_legal`, `prepare_gemm_a16wfp4_weight`, `flydsl_gemm_a16wfp4`, `_require_gfx950`, `_select_tile_n` +5
- [`aiter/ops/flydsl/gemm_a8w8_bpreshuffle_8wave.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/gemm_a8w8_bpreshuffle_8wave.py) · *changed* — 8-wave CDNA4 (gfx950) backend for the FlyDSL a8w8 ptpc bpreshuffle GEMM.
  `lds_bytes`, `compile_8wave_gemm`, `flydsl_8wave_gemm_a8`, `parse_8wave_kernel_name`, `run_gemm_a8w8_bpreshuffle_8wave`, `_lazy_import`, `_validate`, `_as_1d_fp32` +1
- [`aiter/ops/flydsl/gemm_a8w8_mxfp8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/gemm_a8w8_mxfp8.py) — FlyDSL mxfp8 GEMM on a (16, 16)-preshuffled weight, on whichever arch has a kernel for the operands' w_scale block and scale layouts -- the 2-D counterpart of batched_gemm_a8w8.
  `gemm_a8w8_mxfp8_supported`, `run_gemm_a8w8_mxfp8`, `_runner`, `_scale_layout`
- [`aiter/ops/flydsl/gemm_a8w8_mxfp8_8wave.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/gemm_a8w8_mxfp8_8wave.py) · *changed* — 8-wave CDNA4 (gfx950) backend for the FlyDSL mxfp8 (1x32 e8m0) bpreshuffle GEMM.
  `lds_bytes`, `fits_shape`, `compile_mxfp8_8wave_gemm`, `flydsl_mxfp8_8wave_gemm`, `tail_split_n1`, `make_mxfp8_8wave_kernel_name`, `parse_mxfp8_8wave_kernel_name`, `run_gemm_a8w8_mxfp8_8wave` +4
- [`aiter/ops/flydsl/gemm_tune/flydsl_gemm_a8w8_bpreshuffle_common.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/gemm_tune/flydsl_gemm_a8w8_bpreshuffle_common.py) · *changed* — Tune spaces for every FlyDSL a8w8 (ptpc) bpreshuffle pipeline on CDNA.
  `kernelInstance`, `kernel_name_for_quant_dtype`, `preshuffle_gemm_estimated_lds_bytes`, `kernel_instance_estimated_lds_bytes`, `max_lds_bytes_for_tune`, `kernel_fits_shape`, `k_split_candidates`, `EightWaveKernelInstance` +16
- [`aiter/ops/flydsl/gemm_tune/flydsl_gemm_a8w8_bpreshuffle_wmma_common.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/gemm_tune/flydsl_gemm_a8w8_bpreshuffle_wmma_common.py) · *changed* — Full-style gfx1250 WMMA candidates for a8w8 (ptpc) bpreshuffle GEMM.
  `WmmaKernelInstance`, `kernel_instance_estimated_lds_bytes`, `kernel_fits_shape`, `_align_up`, `_ceil_div`, `_tile_valid`, `_cluster_valid`, `_build_kernels_list`
- [`aiter/ops/flydsl/gemm_tune/flydsl_gemm_mxfp8_128_bpreshuffle_wmma_common.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/gemm_tune/flydsl_gemm_mxfp8_128_bpreshuffle_wmma_common.py) · *changed* — Full-style gfx1250 WMMA candidates for mxfp8_128 bpreshuffle GEMM.
  `WmmaKernelInstance`, `kernel_instance_estimated_lds_bytes`, `kernel_fits_shape`, `compute_grid_ctas`, `is_compute_kernel`, `_align_up`, `_ceil_div`, `_tile_valid` +3
- [`aiter/ops/flydsl/gemm_tune/flydsl_gemm_mxscale_preshuffle_common.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/gemm_tune/flydsl_gemm_mxscale_preshuffle_common.py) · *changed* — Tune catalog for the FlyDSL MXFP4/MXFP6/MXFP8 preshuffle GEMM (gfx950 MFMA).
  `make_kernel_name`, `kernelInstance`, `parse_kernel_name`, `row_scale_panel`, `col_scale_panel`, `prefetch_depth`, `estimated_lds_bytes`, `instance_valid` +22
- [`aiter/ops/flydsl/mxfp4_gemm1_kernels.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/mxfp4_gemm1_kernels.py) · *changed* — Launch GEMM1; v2 output keeps payload rows in expert-sorted order.
  `flydsl_mxfp4_gemm1`, `_get_compiled_mxfp4_gemm1_port`, `_assert_supported`
- [`aiter/ops/flydsl/mxfp8_bpreshuffle_gemm_gfx1250.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/mxfp8_bpreshuffle_gemm_gfx1250.py) · *changed* — gfx1250 FlyDSL backend for mxfp8_128 / mxfp8_32 bpreshuffle GEMM.
  `gemm_a8w8_launcher`, `splitk_reduce_launcher`, `check_persistent_n_tiles`, `parse_wmma_kernel_name`, `parse_mxfp8_32_wmma_kernel_name`, `compute_kernel_k_pair`, `compute_kernel_k_tiles_class`, `cluster_m_grid_ok` +11
- [`aiter/ops/flydsl/kernels/gemm/mxscale_preshuffle.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/gemm/mxscale_preshuffle.py) · *changed* — MXFP4/MXFP6/MXFP8 A x MXFP4/MXFP8 B preshuffle GEMM (gfx950): per-32 E8M0 scales folded into a scaled 16x16x128 fx.gemm; A streams global->LDS via double-buffered async DMA.
  `launch_gemm`, `launch_gemm_fused`, `launch_splitk_reduce`, `_load_partial`, `_make_dma_layouts`, `_scale_mma_atoms`, `_bq_view`, `_launch_gemm_impl`
- [`aiter/ops/flydsl/kernels/gemm_a16wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/gemm_a16wfp4.py) · *changed* — gfx950 dense BF16 x MXFP4 GEMM kernel.
  `compile_gemm_a16wfp4`
- [`aiter/ops/flydsl/kernels/gemm_a16wfp4_helpers.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/gemm_a16wfp4_helpers.py) · *changed* — Components for the gfx950 dense BF16 x MXFP4 GEMM.
  `DenseGemmTraits`, `make_dense_operand_loaders`, `make_dense_accumulators`, `load_b_tile`, `advance_k_tile`, `load_a_frags`, `compute_dense_tile`, `reduce_dense_k_wave` +3
- [`aiter/ops/flydsl/kernels/gemm_a8w8_256x256_gfx1250.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/gemm_a8w8_256x256_gfx1250.py) · *changed* — A8W8 (FP8 E4M3 activation x FP8 E4M3 weight) 256x256 / 128x256 MXscale GEMM for gfx1250.
  `launch_gemm_a8w8_256x256`
- [`aiter/ops/flydsl/kernels/gemm_a8w8_8wave.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/gemm_a8w8_8wave.py) · *changed* — 8-wave FP8 matmul with row-wise scaling for AMD CDNA4 (gfx950 only).
  `make_fp8_buffer_tensor`, `swizzle_128`, `compute_global_swizzle`, `pack_i32x4_i32x8`, `wait_barrier`, `G2SLoader`, `S2RLoader`, `StoreC` +4
- [`aiter/ops/flydsl/kernels/gemm_a8w8_gfx1250.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/gemm_a8w8_gfx1250.py) · *changed* — FP8xFP8 preshuffle GEMM kernels for gfx1250.
  `launch_gemm_a8w8`
- [`aiter/ops/flydsl/kernels/mxfp4_gemm1.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mxfp4_gemm1.py) · *changed* — Pick the deepest K pipeline that still fits two workgroups per CU.
  `gemm1_grid`, `default_k_stages`, `default_epi_splits`, `compile_gemm1_a4w4_port`, `_gemm1_body`, `_bm_constants`
- [`aiter/ops/flydsl/kernels/mxfp4_gemm2.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mxfp4_gemm2.py) · *changed*
  `aq_bytes_for`, `saq_slot_bytes`, `tiling`, `compile_gemm2_a4w4_port`, `_issue_a_load_lds`, `_gemm2_body`, `_flat_bf16_epilog`, `_cshuffle_flat_bf16_epilog` +2
- [`aiter/ops/flydsl/kernels/mxfp4_gemm_common.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mxfp4_gemm_common.py) · *changed* — XOR16 swizzle for an FP8 LDS row whose width is 128 or 256 bytes.
  `lds_swizzle_mask_f8`, `lds_dma_dst`, `global_typed_ptr`, `lds_typed_ptr`, `lds_vec_load`, `lds_dma_atom_128`, `flat_buffer_view`, `k_half_for` +50
- [`aiter/ops/flydsl/kernels/mxfp8_gemm_8wave.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mxfp8_gemm_8wave.py) · *changed* — 8-wave MXFP8 matmul (per-1x32 E8M0 scales) for AMD CDNA4 (gfx950 only).
  `barrier_if_zero`, `ScalePreshuffledS2R`, `ScaleRawLds`, `MxMfma`, `StoreBf16`, `StoreF32Slab`, `compile_mxfp8_gemm_8w`
- [`aiter/ops/flydsl/mxfp4_gemm2_kernels.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/mxfp4_gemm2_kernels.py) · *changed*
  `flydsl_mxfp4_gemm2`, `_epilog_of`, `_get_compiled_mxfp4_gemm2_port`, `_dummy_out_scale`, `_assert_supported`
- [`aiter/ops/flydsl/gemm_tune/flydsl_gemm_a4w4_mxscale_bpreshuffle_wmma_common.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/gemm_tune/flydsl_gemm_a4w4_mxscale_bpreshuffle_wmma_common.py) · **new** — gfx1250 FlyDSL candidates for the MXFP4 (a4w4) bpreshuffle GEMM.
  `A4W4KernelInstance`, `general_lds_bytes`, `compute_lds_bytes`, `kernel_lds_bytes`, `kernel_fits_shape`, `candidates_for_shape`, `_ceil_div`, `_align_up` +3
- [`aiter/ops/flydsl/gemm_a8w8_blockscale.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/gemm_a8w8_blockscale.py) · **new** — Aiter adapter for the rebased half-M, raw-DMA FP8 blockscale kernel.
  `is_supported`, `run_gemm_a8w8_blockscale`, `_prepare_scales`, `_compile_gemm`
- [`aiter/ops/flydsl/gemm_a8w8_bpreshuffle_4wave.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/gemm_a8w8_bpreshuffle_4wave.py) · **new** — Runtime wrapper for the gfx950 4-wave signed-INT8 bpreshuffle GEMM.
  `is_4wave_kernel_name`, `make_4wave_kernel_name`, `parse_4wave_kernel_name`, `validate_4wave_config`, `compile_4wave_gemm`, `default_4wave_kernel_name`, `supports_4wave_int8_shape`, `check_bias` +6
- [`aiter/ops/flydsl/gemm_a8w8_mxfp8_4wave.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/gemm_a8w8_mxfp8_4wave.py) · **new** — 4-wave CDNA4 (gfx950) backend for the FlyDSL mxfp8 (1x32 / 32x32 e8m0) bpreshuffle GEMM.
  `make_mxfp8_4wave_kernel_name`, `parse_mxfp8_4wave_kernel_name`, `fits_shape`, `compile_mxfp8_4wave_gemm`, `launch_plan`, `flydsl_mxfp8_4wave_gemm`, `launch_mxfp8_4wave_shuffled`, `run_gemm_a8w8_mxfp8_4wave` +8
- [`aiter/ops/flydsl/gemm_a8w8_mxfp8_kwave.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/gemm_a8w8_mxfp8_kwave.py) · **new** — K-wave decode backend for the FlyDSL mxfp8 (1x32 / 32x32 e8m0) bpreshuffle GEMM on gfx950.
  `make_mxfp8_kwave_kernel_name`, `parse_mxfp8_kwave_kernel_name`, `fits_shape`, `compile_mxfp8_kwave_gemm`, `kwave_plan`, `run_gemm_a8w8_mxfp8_kwave`, `_tile_ok`, `_nk_plan` +1
- [`aiter/ops/flydsl/kernels/gemm_a8w8_blockscale_8wave.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/gemm_a8w8_blockscale_8wave.py) · **new** — gfx950 FP8 GEMM: C = A @ B.T, FP32 accumulation and BF16/FP16 output.
  `compile_gemm_fp8_8wave`, `_buffer_resource`, `_lds_byte_ptr`
- [`aiter/ops/flydsl/kernels/gemm_a8w8_int8_4wave.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/gemm_a8w8_int8_4wave.py) · **new** — 4-wave true-INT8 matmul with row-wise scaling for AMD CDNA4 (gfx950 only).
  `G2SGlobal`, `compile_int8_gemm_4w`, `_a_chunk_swizzle`, `_a_lds_read_base`, `_b_lds_read_base`, `_lane_offset`, `_mfma_i8`
- [`aiter/ops/flydsl/kernels/mxfp8_gemm_4wave.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mxfp8_gemm_4wave.py) · **new** — 4-wave MXFP8 GEMM for gfx950: C[M, N] = A[M, K] @ W[N, K]^T with per-32 e8m0 scales on both operands (the scaled MFMA applies them), bf16 out.
  `row_stationary_order`, `wait_barrier`, `G2SLoaderAsm`, `S2RLoader`, `MfmaRowStationary`, `ScaleGatherLDS`, `ScaleLoaderLDS`, `StoreCLds` +17
- [`aiter/ops/flydsl/kernels/mxfp8_gemm_kwave_decode.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mxfp8_gemm_kwave_decode.py) · **new** — K-wave MXFP8 decode GEMM for gfx950: C[M, N] = A[M, K] @ W[N, K]^T, per-32 e8m0 scales on both operands, bf16 out, one launch (no split-K workspace or reduce kernel).
  `lookahead`, `panel_layout`, `lds_bytes`, `config_ok`, `compile_mxfp8_gemm_kwave`, `_buffer_view`, `_lds_ptr`, `_global_ptr` +1
- [`aiter/ops/flydsl/kernels/mxfp8_gemm_decode_splitk.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mxfp8_gemm_decode_splitk.py) · **new** — gfx950 MXFP8 x MXFP8 split-K decode GEMM on the public row-major activation, fp32 partial slabs out.
  `supported`, `row_config`, `compile_mxfp8_gemm_decode_splitk`, `mxfp8_gemm_decode_splitk`
- [`aiter/ops/flydsl/gemm_a6w6_4wave.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/gemm_a6w6_4wave.py) · **new** — Runtime wrapper for the gfx950 4-wave MXFP6 (A6W6) GEMM.
  `make_kernel_name`, `parse_kernel_name`, `compile_a6w6_gemm`, `run_gemm_a6w6_4wave`, `run_named_gemm_a6w6_4wave`, `_lazy_import`, `_launcher_key`, `_compile_a6w6_gemm`
- [`aiter/ops/flydsl/kernels/gemm_a6w6_4wave.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/gemm_a6w6_4wave.py) · **new** — 4-wave MXFP6 (A6W6) GEMM for AMD CDNA4 (gfx950 only): C = A * B^T in BF16.
  `G2SOperand`, `G2SScales`, `Schedule`, `compile_a6w6_gemm_4w`, `_readfirstlane`, `_set_m0`, `_lds_dma`, `_lds_load` +4

## Tests and benchmarks

- [`op_tests/flydsl_tests/bench_flydsl_gemm_a16wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/flydsl_tests/bench_flydsl_gemm_a16wfp4.py)
- [`op_tests/flydsl_tests/test_flydsl_gemm_a16wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/flydsl_tests/test_flydsl_gemm_a16wfp4.py)
- [`op_tests/test_gemm_a8w8_bpreshuffle_pad_k.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_gemm_a8w8_bpreshuffle_pad_k.py)
- [`op_tests/test_gemm_a8w8_mxfp8_bpreshuffle.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_gemm_a8w8_mxfp8_bpreshuffle.py)
- [`op_tests/triton_tests/gemm/basic/test_gemm_a16wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/basic/test_gemm_a16wfp4.py)

## Older notes

[GEAK implementation notes](flydsl.md) — dated; check their source revision before reusing a claim.
