---
title: "Grouped GEMM and MoE expert computation: AITER flydsl"
kind: implementation_knowledge
operator: grouped_gemm_moe
backend: flydsl
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Grouped GEMM and MoE expert computation — AITER flydsl

MoE execution couples token/expert sorting with gate/up projection, activation and down projection. The row distribution per expert, top-k, padded block count and placement of routing weights affect both work and correctness.

FlyDSL wrappers compile and cache specialized builders. The builder, layout helpers and wrapper arguments jointly define the implementation. Separate first-use compilation from steady-state timing.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files (50 more in `git log e9995854a..3d4c106a1` on these files):

- 2026-12-01 — [FlyDSL] [Bugfix] MoE: re-base each expert's MXFP4 weights past 4 GiB ([#8297](https://github.com/ROCm/aiter/pull/8297))
- 2026-11-30 — [FlyDSL] [Bugfix] MoE stage 1: wait for the A LDS-DMA before the half-step barrier ([#8550](https://github.com/ROCm/aiter/pull/8550))
- 2026-11-17 — [FlyDSL] [Perf] A16W4 MoE: optional fused bf16 shared expert ([#7773](https://github.com/ROCm/aiter/pull/7773))
- 2026-11-14 — [FlyDSL] [Perf] A4W4 MoE stage 2: LDS-staged scatter epilogue (_ldspa) and tune for M3.1 ([#7769](https://github.com/ROCm/aiter/pull/7769))
- 2026-11-05 — [FlyDSL] [AMD][DSV4] fix: drop expert -1 pad routes in the fused TP route/psumkernel ([#7365](https://github.com/ROCm/aiter/pull/7365))
- 2026-11-05 — [FlyDSL] Add flyc.compile to skills. and cache HERD host launches ([#7271](https://github.com/ROCm/aiter/pull/7271))
- 2026-11-03 — [FlyDSL] Fix grouped GEMM C ABI overflow for large EP buffers ([#7299](https://github.com/ROCm/aiter/pull/7299))
- 2026-11-02 — [Perf] Avoid torch Stream construction across grouped MoE launches ([#7219](https://github.com/ROCm/aiter/pull/7219))
- 2026-10-28 — [CK] [FlyDSL] [Feature] Add staged search to MXFP4 MoE tuner ([#6461](https://github.com/ROCm/aiter/pull/6461))
- 2026-10-28 — [HIP] [FlyDSL] Register top-k for E % 4 and mixed-dtype bias, a16w4 stage2 reduce mode, tuned tables ([#7067](https://github.com/ROCm/aiter/pull/7067))
- 2026-10-27 — [OPUS] [FlyDSL] [JIT] [Feature] Build the MoE and MegaMoE AOT caches by replaying the runtime on CPU ([#6362](https://github.com/ROCm/aiter/pull/6362))
- 2026-10-27 — [FlyDSL] Cache compiled FlyDSL launchers on host paths ([#6946](https://github.com/ROCm/aiter/pull/6946))

## Files and entry points

- [`aiter/ops/flydsl/fhmoe.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/fhmoe.py) · *changed* — FlyDSL runtime support for fused heterogeneous MoE (FHMoE).
  `compile_flydsl_fhmoe_stage1`, `compile_flydsl_fhmoe_stage2`, `flydsl_fhmoe_stage1`, `flydsl_fhmoe_stage2`, `_s1_args_fhmoe`, `_s2_args_fhmoe`
- [`aiter/ops/flydsl/fused_moe_gfx942.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/fused_moe_gfx942.py) · *changed* — The Config of a tuned row's ``impl__flydsl_gfx942__<config>`` kernel name, for dispatch code that asks what the row's pipeline can run.
  `Config`, `row_config`, `runs_clamped_silu`, `config_runs`, `default_config`, `get_tune_space`, `run_flydsl_moe_gfx942`, `run_flydsl_moe_gfx942_impl` +18
- [`aiter/ops/flydsl/grouped_gemm_mxfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/grouped_gemm_mxfp4.py) · *changed* — Grouped MXFP4 GEMM launchers.
  `resolve_persistent_workers`, `flydsl_grouped_gemm_a8w4_masked`, `_select_bool_env`, `_select_tdm_b_th`, `_select_cluster_n`, `_select_cluster_m`, `_select_num_waves_per_tensor_tdm`
- [`aiter/ops/flydsl/grouped_moe_gfx1250.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/grouped_moe_gfx1250.py) · *changed* — gfx1250 grouped MoE GEMM (a8w4 / a4w4) via FlyDSL.
  `MoeOutputEpilogue`, `moe_output_epilogue`, `set_flydsl_dispatch_context`, `grouped_config_path`, `route_counter_buffer`, `route_fused_workspace`, `get_wmma_m_rep`, `resolve_strict_q_dtype_a` +52
- [`aiter/ops/flydsl/moe_common.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/moe_common.py) · *changed* — Shared types and activation configuration for MoE FlyDSL modules.
  `resolve_swiglu_limit`, `get_flydsl_activation_name`, `GateMode`, `apply_gate_up`, `_flydsl_stage2_fp8_enabled`, `_mxfp4_intermediate_enabled`
- [`aiter/ops/flydsl/moe_kernels.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/moe_kernels.py) · *changed* — FlyDSL MOE kernel management: naming, compilation, and high-level API.
  `flydsl_kernel_name`, `pick_flydsl_stage2_tile_k`, `pick_flydsl_stage1_tile_n`, `resolve_flydsl_grid_y_persist_m`, `requires_flydsl_stage2_reduce`, `resolve_flydsl_stage2_mode`, `requires_flydsl_stage2_global_a`, `resolve_flydsl_stage2_tile_k` +67
- [`aiter/ops/flydsl/kernels/fhmoe.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/fhmoe.py) · *changed* — Heterogeneous MoE facades for MXFP4/MXFP8 routed and FP8 shared weights.
  `compile_mixed_fhmoe_gemm1`, `compile_mixed_fhmoe_gemm2`
- [`aiter/ops/flydsl/kernels/mixed_moe_gemm_2stage.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mixed_moe_gemm_2stage.py) · *changed* — Ordinary MoE facades for the shared MXFP4/MXFP8 kernel builders.
  `compile_mixed_moe_gemm1`, `compile_mixed_moe_gemm2`
- [`aiter/ops/flydsl/kernels/mixed_moe_gemm_2stage_common.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mixed_moe_gemm_2stage_common.py) · *changed* — Shared MXFP4/MXFP8 MoE and heterogeneous MoE kernel builders.
  `validate_moe_dtypes`, `compile_mixed_moe_gemm1_common`, `compile_mixed_moe_gemm2_common`, `_barrier`, `_idx_to_fly_ptr`, `_expert_w_rsrc`
- [`aiter/ops/flydsl/kernels/moe_2stage_a16wmix/gemm1.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/moe_2stage_a16wmix/gemm1.py) · *changed* — Flattened grid for a16w4 gemm1: (m-blocks) x (inter/tile_n) n-blocks.
  `gemm1_a16w4_grid`, `a16w4_shared_tiles`, `a16w4_default_shared_tile_n`, `compile_gemm1_a16w4_port`, `_gemm1_body_a16w4`
- [`aiter/ops/flydsl/kernels/moe_2stage_a16wmix/gemm2.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/moe_2stage_a16wmix/gemm2.py) · *changed* — Flattened launch grid for a16w4 gemm2.
  `gemm2_a16w4_grid`, `compile_gemm2_a16w4_port`, `_atomic_bf16_epilog`, `_reduce_bf16_epilog`, `_gemm2_body_a16w4`
- [`aiter/ops/flydsl/kernels/moe_2stage_a16wmix/utils.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/moe_2stage_a16wmix/utils.py) · *changed* — Shared operand paths and low-level helpers for the a16w4/a16wi4/a16w16 MoE kernels.
  `gemm1_grid`, `xcd_tile_map`, `make_a_loader`, `make_b_loader`, `_udiv`, `_umod`, `_global_i32_at`, `_buffer_i32_scalar_read` +17
- [`aiter/ops/flydsl/kernels/moe_contiguous_psum.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/moe_contiguous_psum.py) · *changed* — DeepGEMM-contiguous M-tile prefix sum (FlyDSL).
  `build_moe_contiguous_psum_module`, `build_moe_contiguous_psum_remap_module`, `build_moe_contiguous_psum_remap_ep_module`, `build_moe_route_psum_fused_module`, `_PsumStorage`, `_RoutePsumStorage`, `_PsumRemapEpStorage`, `_PsumRemapStorage`
- [`aiter/ops/flydsl/kernels/moe_fused_route_quant_scatter.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/moe_fused_route_quant_scatter.py) · *changed* — Fused MoE route-map + MX quant + scatter-copy + scale-preshuffle (FlyDSL).
  `build_moe_fused_route_quant_scatter_module`, `build_moe_fused_route_quant_scatter_st_ksplit_module`, `build_moe_fused_quant_preshuffle_module`, `build_moe_fused_quant_preshuffle_route_ksplit_module`, `token_multidest_ksplit`, `token_multidest_tdm_chunks`, `build_moe_token_multidest_quant_module`, `fused_quant_preshuffle_supported` +22
- [`aiter/ops/flydsl/kernels/moe_gemm_2stage/gfx9_fp8/common.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/moe_gemm_2stage/gfx9_fp8/common.py) · *changed* — Shared numerics, layout helpers, and host specialization support.
  `launch_compiled`, `get_down_device_config`, `BufferTensor`, `LdsTensor`, `validate_gemm_options`, `div_up`, `div_e`, `split_works` +30
- [`aiter/ops/flydsl/kernels/moe_gemm_2stage/gfx9_fp8/gemm1.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/moe_gemm_2stage/gfx9_fp8/gemm1.py) · *changed* — Baseline Gate/Up kernels for split-K, batch1, and prefill.
  `compile_moe_gemm1`
- [`aiter/ops/flydsl/kernels/moe_gemm_2stage/gfx9_fp8/gemm2.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/moe_gemm_2stage/gfx9_fp8/gemm2.py) · *changed* — Baseline Down kernels for split-K, batch1, and prefill.
  `compile_moe_gemm2`
- [`aiter/ops/flydsl/kernels/moe_gemm_2stage/gfx9_fp8/gemm2_1x4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/moe_gemm_2stage/gfx9_fp8/gemm2_1x4.py) · *changed* — MoE stage2 1x4 down-projection kernel for N256 tiles.
  `_flatten_rows`, `_gather_sorted_rows`, `_act_scale_tensor`, `_apply_token_scales`, `_set_priority`, `_pack_scaled_bf16_pairs`, `_store_scaled_bf16`, `_write_cshuffle_vector` +2
- [`aiter/ops/flydsl/kernels/moe_gemm_2stage/gfx9_fp8/gemm2_8x1.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/moe_gemm_2stage/gfx9_fp8/gemm2_8x1.py) — 8x1 Down kernels: shared primitives, task setup and N schedule, the entry point, then K128n and K192.
  `stage_end`, `priority`, `cshuffle_plane_offset`, `read_a_g2r`, `read_8x1_scale_g2r`, `pack_8x1_record`, `store_8x1_c_r2g`, `store_8x1_c_tile_r2g` +26
- [`aiter/ops/flydsl/kernels/moe_gemm_2stage/gfx9_fp8/gemm2_8x1_compact.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/moe_gemm_2stage/gfx9_fp8/gemm2_8x1_compact.py) — Split M64 sorted metadata into M256 full and M64 tail tasks [row_begin, expert_id].
  `task_capacities`, `allocate_task_buffers`, `build_task_table`, `_build_moe_gemm2_8x1_compact`
- [`aiter/ops/flydsl/kernels/moe_gemm_2stage/gfx9_fp8/quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/moe_gemm_2stage/gfx9_fp8/quant.py) · *changed* — Baseline per-tensor FP8 quantization with cached launchers.
  `absmax_workgroups`, `flydsl_absmax`, `flydsl_quant_per_tensor`, `_device_workgroups`, `_wave_reduce_max`
- [`aiter/ops/flydsl/kernels/mxmoe_dispatcher.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mxmoe_dispatcher.py) · *changed* — Compile + launch dispatch for the layout-API MXFP4 MoE gemm (BM32, opus-sort); a4w4/a8w4 entry point.
  `compile_gemm2_a4w4_port`, `get_g2`, `mxfp4_moe_gemm2`, `_norm_sbm`, `_active_m_blocks_upper_bound`, `_validate_v2_gemm2_dtypes`, `_spart_output_tile_index`, `_flat_persistent_tile` +1
- [`aiter/ops/flydsl/kernels/mxmoe_gemm_v2.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mxmoe_gemm_v2.py) · *changed* — Layout-API MXFP4 MoE GEMM device body (BM32): gemm2 down.
  `bq_view`, `bq_view_fp8`, `scale_view`, `scale_mma_atoms`, `mma_one_j`, `issue_a_load_lds_dt`, `gemm2_body_v2`, `atomic_bf16_epilog` +4
- [`aiter/ops/flydsl/kernels/moe_herd_route_psum.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/moe_herd_route_psum.py) · **new** — HERD finalize fused with the grouped-MoE route and tile-aligned psum (FlyDSL).
  `build_herd_route_psum_module`, `_sort_network`

## Tests and benchmarks

- [`op_tests/flydsl_tests/test_flydsl_grouped_gemm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/flydsl_tests/test_flydsl_grouped_gemm.py)
- [`op_tests/test_fhmoe.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_fhmoe.py)
- [`op_tests/test_moe_2stage.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_moe_2stage.py)
- [`op_tests/tuners/tune_fhmoe.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/tuners/tune_fhmoe.py)
- [`op_tests/tuning_tests/test_fhmoe_tuner.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/tuning_tests/test_fhmoe_tuner.py)

## Older notes

[GEAK implementation notes](flydsl.md) — dated; check their source revision before reusing a claim.
