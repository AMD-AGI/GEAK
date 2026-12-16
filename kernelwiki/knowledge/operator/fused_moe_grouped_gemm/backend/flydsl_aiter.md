---
title: "Fused MoE compute and communication: AITER flydsl"
kind: implementation_knowledge
operator: fused_moe_grouped_gemm
backend: flydsl
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Fused MoE compute and communication — AITER flydsl

These paths fuse several stages of MoE, sometimes including inter-GPU communication. Their synchronization and buffer ownership are part of correctness, alongside local GEMM arithmetic.

FlyDSL wrappers compile and cache specialized builders. The builder, layout helpers and wrapper arguments jointly define the implementation. Separate first-use compilation from steady-state timing.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files (33 more in `git log e9995854a..3d4c106a1` on these files):

- 2026-12-15 — [FlyDSL] [Perf] MegaMoEV2 DeepSeek-V4.1-Flash EP8 A4W4 MTPR 1024: earlier GEMM2 hand-over (early_p 4, early_p_base 4) ([#9640](https://github.com/ROCm/aiter/pull/9640))
- 2026-12-15 — [FlyDSL] [Perf] MegaMoEV2 DeepSeek-V4.1-Flash EP8 draft MoE: opt-in large-input route (combine_wire="fp8") with the EP8 target tune ([#9639](https://github.com/ROCm/aiter/pull/9639))
- 2026-12-06 — [FlyDSL] [Perf] MegaMoeTP small-M entry: MiniMax-M3.1 TP4 decode-size MoE chain (8-128 rows) ([#9250](https://github.com/ROCm/aiter/pull/9250))
- 2026-11-25 — [FlyDSL] MegaMoE: fix the large-input launch cache on weight rebinding and the MegaMoEV2 op test import ([#8547](https://github.com/ROCm/aiter/pull/8547))
- 2026-11-17 — [FlyDSL] [Perf] MegaMoE: shorten EP8 prepare chain, coalesce MXFP8 quant (gfx950) ([#6900](https://github.com/ROCm/aiter/pull/6900))
- 2026-11-11 — [FlyDSL] [MoE] comm-fused MoE: launch clear_missing_routes over the whole route scratch ([#7572](https://github.com/ROCm/aiter/pull/7572))
- 2026-11-11 — [FlyDSL] QuickAllReduce INT5/INT6 and all-reduce cleanup ([#5555](https://github.com/ROCm/aiter/pull/5555))
- 2026-11-03 — [FlyDSL] Tdm new interface refactor: make_tdm_atom -> make_tiled_tdm_atom ([#7213](https://github.com/ROCm/aiter/pull/7213))
- 2026-11-03 — [FlyDSL] Tune DSv4.1 EP8 A8W4 MegaMoE ([#7127](https://github.com/ROCm/aiter/pull/7127))
- 2026-10-27 — [FlyDSL] Tdm new interface refactor: make_tdm_atom -> make_tile_tdm_atom ([#6718](https://github.com/ROCm/aiter/pull/6718))
- 2026-10-27 — [FlyDSL] Cache compiled FlyDSL launchers on host paths ([#6946](https://github.com/ROCm/aiter/pull/6946))
- 2026-10-27 — [FlyDSL] Skip redundant MORI counter reset- #6966

Removed upstream (no longer listed): `aiter/ops/flydsl/kernels/mega_moe/envs.py`

## Files and entry points

- [`aiter/ops/flydsl/comm_fused_moe_host.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/comm_fused_moe_host.py) · *changed* — Production host runtime for communication-fused FlyDSL MoE.
  `ShapeKey`, `get_gpu_model`, `is_flydsl_comm_fused_moe_available`, `config_name`, `config_record`, `winners_for`, `create_runner`, `runner_arena_bytes` +36
- [`aiter/ops/flydsl/mega_moe_tp.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/mega_moe_tp.py) · *changed* — Tensor-parallel MoE layer as one kernel (MegaMoE TP), gfx950.
  `shuffle_weight_mega_fp8`, `mega_moe_tp_supported`, `MegaMoeTPConfig`, `MegaMoeTP`, `_shared`
- [`aiter/ops/flydsl/kernels/comm_fused_moe/gfx950/a8w4/collectives.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/comm_fused_moe/gfx950/a8w4/collectives.py) — Communication and synchronization primitives for comm-fused MoE.
  `peer_base`, `spin_until_epoch_i32_system`, `spin_until_epoch_i32_agent`, `buffer_tensor_from_addr`, `load_buffer`, `store_buffer`, `load_bf16`, `store_bf16` +17
- [`aiter/ops/flydsl/kernels/comm_fused_moe/gfx950/a8w4/config.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/comm_fused_moe/gfx950/a8w4/config.py) — Configuration and workspace layouts for gfx950 A8W4 comm-fused MoE.
  `Shape`, `MegakernelConfig`, `WindowConfig`, `DirectConfig`, `_align_up`, `_mxfp8_scale_bytes`
- [`aiter/ops/flydsl/kernels/comm_fused_moe/gfx950/a8w4/direct.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/comm_fused_moe/gfx950/a8w4/direct.py) — Direct BF16 reduce-scatter and shared-expert addition.
  `compile_reduce_scatter_add`, `_reduce`
- [`aiter/ops/flydsl/kernels/comm_fused_moe/gfx950/a8w4/megakernel.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/comm_fused_moe/gfx950/a8w4/megakernel.py) — Single-launch Stage2 producer/consumer kernel.
  `emit_service_tile`, `compile_megakernel`, `_decode_scaled_fp8_bf16`, `_mxfp8_scale`, `_store_mxfp8_scale`, `_load_mxfp8_scale`
- [`aiter/ops/flydsl/kernels/comm_fused_moe/gfx950/a8w4/producer.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/comm_fused_moe/gfx950/a8w4/producer.py) · *changed* — Prepare route storage and adapt its ABI to the MXMoE GEMM2 producer.
  `compile_mark_written_routes`, `compile_clear_missing_routes`, `resolve_route_input_row`, `compile_megakernel_producer`, `compile_window_producer`, `_input_row_resolver_for`
- [`aiter/ops/flydsl/kernels/comm_fused_moe/gfx950/a8w4/window.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/comm_fused_moe/gfx950/a8w4/window.py) — Windowed GEMM2 and TP communication family.
  `compile_compute`, `compile_cycle`, `compile_drain`, `_producer_spatial_tag`, `_payload_tags`, `_producer_tile_index`, `_compose_compute`, `_compile_compute` +2
- [`aiter/ops/flydsl/kernels/mega_moe/dispatch.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe/dispatch.py) · *changed* — Compact dispatch path for MegaMoE v2 stage1.
  `DispatchSlot`, `emit_direct_fixed_slot_payload`, `emit_direct_fixed_slot_finalize`, `emit_dispatch_plan`, `emit_dispatch_group`, `emit_dispatch_payload`, `_load_fanout_pair`, `_wave_inclusive_scan_i32` +9
- [`aiter/ops/flydsl/kernels/mega_moe/gemm1.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe/gemm1.py) · *changed* — GEMM1 compute shared by fused MegaMoE v2 stage1 and its standalone interface.
  `do_tile`, `build_fused_gemm1`, `compile_gemm1`, `gemm1_kernel`, `_LdsF32View`, `_FoldEpilogue`
- [`aiter/ops/flydsl/kernels/mega_moe/gemm2.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe/gemm2.py) · *changed* — GEMM2 compute for fused MegaMoE v2 stage2.
  `scale_view`, `scale_mma_atoms`, `mma_one_j`, `issue_a_load_lds_dt`, `a_scale_lds_rounds`, `issue_a_fold_rows_dt`, `issue_a_scale_lds_dt`, `gemm2_compute_v2` +11
- [`aiter/ops/flydsl/kernels/mega_moe/gemm_util.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe/gemm_util.py) · *changed* — A8W4/A4W4 GEMM utilities for MegaMoE v2 Stage1.
  `wait_lds_barrier`, `TileScheduler`, `ATileLoader`, `AS2RLoader`, `BWeightLoader`, `BScaleLoader`, `AScaleLoader`, `MfmaScaleGU` +8
- [`aiter/ops/flydsl/kernels/mega_moe/mega_moe_config.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe/mega_moe_config.py) · *changed* — Static MegaMoEV2 configuration rules for MI355X.
  `small_m_max_mtpr`, `default_small_m_mtprs`, `instance_small_m_mtprs`, `fused_quant`, `fixed_stage1_epoch_slot`, `fixed_stage1_epoch_slot_count`, `Stage1Config`, `stage1_bundle_identity` +73
- [`aiter/ops/flydsl/kernels/mega_moe/mega_moe_prepare.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe/mega_moe_prepare.py) · *changed* — Low-resource compact-dispatch prepare kernel for MegaMoE Stage1.
  `compile_mega_moe_prepare`, `run_mega_moe_prepare`, `preload_mega_moe_prepare`, `_emit_mx_fp8_quad_chunk`, `_mx_fp8_quad_convert`, `_row_scale_word`, `_idx_bytes`, `_sload_table_i64` +70
- [`aiter/ops/flydsl/kernels/mega_moe/mega_moe_stage1.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe/mega_moe_stage1.py) · *changed* — Fused Stage1 dispatch with FP8/FP4 activation and FP4-weight GEMM1.
  `stage1_output_nbytes`, `stage1_output_buffers`, `compile_mega_moe_stage1`, `compile_mega_moe_stage1_bundle`, `run_mega_moe_stage1`, `run_mega_moe_stage1_bundle`, `preload_mega_moe_stage1_bundle`, `_Stage1KernelSpec` +6
- [`aiter/ops/flydsl/kernels/mega_moe/mega_moe_stage2.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe/mega_moe_stage2.py) · *changed* — Fused GEMM2 and weighted cross-rank P2P scatter.
  `Stage2Meta`, `p2p_scatter_epilog`, `stage2_p2p_row_nbytes`, `compile_mega_moe_stage2`, `run_mega_moe_stage2`, `preload_mega_moe_stage2`, `_fp8_scale_for_leader`, `_inv_e8m0_scale` +11
- [`aiter/ops/flydsl/kernels/mega_moe/mega_moe_stage2_aligned_pair.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe/mega_moe_stage2_aligned_pair.py) · *changed* — Aligned common-row fusion for MegaMoE Stage2.
  `compile_mega_moe_stage2_aligned_pair`, `run_mega_moe_stage2_aligned_pair`, `preload_mega_moe_stage2_aligned_pair`, `_store_accumulator_tile`, `_pair_routewise_half_scatter`
- [`aiter/ops/flydsl/kernels/mega_moe/mega_moe_v2.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe/mega_moe_v2.py) · *changed* — MegaMoE v2 fused dispatch, GEMM1, GEMM2, and combine implementation.
  `MegaMoEV2`
- [`aiter/ops/flydsl/kernels/mega_moe/quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe/quant.py) · *changed* — FlyDSL 1x32 MXFP4/MXFP8 quantization with E8M0 scales.
  `pack_mx_fp4_words`, `emit_per_1x32_mx_fp8_group`, `emit_per_1x32_mx_fp4_group`, `build_per_1x32_mx_quant_module`, `per_1x32_mx_quant`, `build_mxfp4_moe_scale_sort_module`, `mxfp4_moe_scale_sort`, `_load_i32x4` +3
- [`aiter/ops/flydsl/kernels/mega_moe_gfx1250/combine.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe_gfx1250/combine.py) · *changed* — Barrier-wait and top-k reduce kernel for gfx1250 Stage2-fused MegaMoE.
  `combine_direct_reduce_blocks`, `combine_reduce_lds_bytes`, `_make_combine_fused_sync`, `_make_combine_direct_reduce`, `_chunk_bytes`, `_make_combine_fused_reduce`
- [`aiter/ops/flydsl/kernels/mega_moe_gfx1250/compact_plan.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe_gfx1250/compact_plan.py) · *changed* — Send-side compact route plan for gfx1250 TDM dispatch.
  `compact_plan_blocks`, `compact_plan_lds_limit`, `compact_plan_lds_bytes`, `compact_plan_waves`, `compact_hist_layout`, `compact_hist_stride`, `compact_done_nbytes`, `compact_row_capacity` +11
- [`aiter/ops/flydsl/kernels/mega_moe_gfx1250/config.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe_gfx1250/config.py) · *changed* — gfx1250-only launch geometry for Stage2-fused MegaMoE.
  `_compact_dispatch_schedule`, `_select_dispatch_config`
- [`aiter/ops/flydsl/kernels/mega_moe_gfx1250/dispatch_tdm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe_gfx1250/dispatch_tdm.py) · *changed* — FlyDSL intranode EP dispatch driven by the gfx1250 Tensor Data Mover.
  `tdm_tokens_per_wave`, `tdm_stage_capacity`, `tdm_lds_bytes`, `tdm_max_warps`, `_align`, `_tile_bytes`, `_make_dispatch_tdm`
- [`aiter/ops/flydsl/kernels/mega_moe_gfx1250/mega_moe.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe_gfx1250/mega_moe.py) · *changed* — gfx1250 MegaMoE: dispatch, the grouped expert GEMM, and combine, built from a recipe by ``MegaMoEGfx1250.from_recipe``.
  `MegaMoEGfx1250`, `_require_gfx1250`, `_alias`
- [`aiter/ops/flydsl/kernels/mega_moe_gfx1250/tdm_gather_shim.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe_gfx1250/tdm_gather_shim.py) — Vendored TDM gather-mode API for gfx1250 (self-contained, no FlyDSL patch).
  `compute_padding_encoding`, `TDMGatherDescriptor`, `make_tensor_gather_descriptor`, `make_tensor_gather_dgroup0`, `tensor_store_gather`, `_byte_offset_to_i64`, `_zero_dgroup_v8i32`
- [`aiter/ops/flydsl/kernels/mega_moe_gfx1250/tdm_prims.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe_gfx1250/tdm_prims.py) — gfx1250 TDM (Tensor Data Mover) descriptors over RAW 64-bit addresses.
  `tdm_group1`, `tdm_group1_rows_4b`, `tdm_plan_xfer_4b`, `tdm_group0`, `tdm_load`, `tdm_store`, `tdm_wait`, `_i32`
- [`aiter/ops/flydsl/kernels/mega_moe_gfx1250/types.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe_gfx1250/types.py) · *changed* — Private host-side types for the gfx1250 MegaMoE pipeline.
  `combine_chunk_bytes`, `GpuPointerView`, `Stage2ScatterContext`, `_from_gpu_ptr`
- [`aiter/ops/flydsl/kernels/mega_moe_tp/bigm_compute.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe_tp/bigm_compute.py) · *changed* — Host side of the big-M path of MegaMoeTP.forward (the kernel: compile_bigm_kernel in mega_moe_tp_kernel.py): MegaMoeTPBigM (the SDMA queues and hipIpc arena, buffers, per-batch plans, launches), the bf16 row gather of t…
  `MegaMoeTPBigM`, `_bigm_cached`, `_hip`, `_hip_check`, `_kcopy`, `_CudaBuf`
- [`aiter/ops/flydsl/kernels/mega_moe_tp/common.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe_tp/common.py) · *changed* — Device helpers shared by the MegaMoE TP and SpRsNorm kernels.
  `i32`, `lds_ptr`, `lds_ld`, `lds_ld_i32`, `lds_st`, `lds_p`, `gptr`, `lds_atomic_add` +63
- [`aiter/ops/flydsl/kernels/mega_moe_tp/communication.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe_tp/communication.py) · *changed* — Per-instance device helpers (ctrl / peer addressing, LL packets, barriers, error reports, route gather) and the communication: the input all-gather, and the ReduceScatter of the GEMM2 partials (ar: plus the all-gather o…
  `build_communication`
- [`aiter/ops/flydsl/kernels/mega_moe_tp/gemm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe_tp/gemm.py) · *changed* — GEMM1 (gate / up + activation + quant of the intermediate into LDS) with its A loader wave, and GEMM2 (down projection) of a unit into the route regions.
  `build_gemm`, `bigm_lds`, `build_bigm_unit`, `_i8x4_fast`
- [`aiter/ops/flydsl/kernels/mega_moe_tp/mega_moe_tp.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe_tp/mega_moe_tp.py) · *changed* — Host side of the single-kernel TP MegaMoE (launch configs, buffers, launches).
  `LaunchCfg`, `SymmetricArena`, `MegaMoeTPLDSError`, `MegaMoeTPEngine`, `_allocation_base`, `_ipc_open`, `_ipc_close`, `_no_expandable_segments` +2
- [`aiter/ops/flydsl/kernels/mega_moe_tp/mega_moe_tp_config.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe_tp/mega_moe_tp_config.py) · *changed* — Compile-time layout (flag / ctrl / LDS slots), shape limits and the per-instance KernelCtx shared by the parts of the fused TP MegaMoE kernel.
  `mega_moe_tp_shape_supported`, `gemm2_group_step`, `gemm2_chunk_groups`, `mega_moe_tp_consts`, `KernelCtx`, `kernel_config`, `i8_row_bytes`, `unit_cap` +2
- [`aiter/ops/flydsl/kernels/mega_moe_tp/mega_moe_tp_kernel.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe_tp/mega_moe_tp_kernel.py) · *changed* — Fused TP MegaMoE kernel (a4w4, gfx950): the fused tail norm, the wave roles, the kernel entry and its launcher.
  `compile_mega_moe_tp`, `compile_bigm_kernel`
- [`aiter/ops/flydsl/kernels/mega_moe_tp/schedule.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe_tp/schedule.py) · *changed* — Unit scheduling: dynamic (active-expert row-chunk plan) and LB (two-phase GEMM1 / GEMM2 units claimed by whichever CTA is free).
  `build_schedule`
- [`aiter/ops/flydsl/kernels/mega_moe_tp/sp_rs_norm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe_tp/sp_rs_norm.py) — Sequence-parallel int8 reduce-scatter + residual add + RMSNorm (+ MoE router), one kernel.
  `compile_sp_rs_norm`, `SpRsNorm`
- [`aiter/ops/flydsl/comm_collectives_host_shared.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/comm_collectives_host_shared.py) · **new** — Shared assets for the FlyDSL communication host wrappers.
  `resolve_inbox_flags`, `check_fused_aliasing`, `require_arch`, `check_world_size`, `check_payload`, `eligible_payload_bytes`, `probe_xgmi_peer_links`, `kernel_symbol` +9
- [`aiter/ops/flydsl/kernels/mega_moe/mega_moe_fused_gemm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe/mega_moe_fused_gemm.py) · **new** — Buffer helpers of the MegaMoEV2 small- and large-input kernels' dispatch and combine code.
  `AddrBuffer`, `load_at`, `store_at`, `_addr_view`
- [`aiter/ops/flydsl/kernels/mega_moe/mega_moe_large_m.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe/mega_moe_large_m.py) · **new** — MegaMoEV2 large-input path: dispatch, GEMM1, GEMM2 and combine fused into one persistent kernel.
  `DispatchSlot`, `emit_early_counts`, `emit_dispatch_plan`, `emit_dispatch_hist`, `emit_lds_counts`, `emit_dispatch_group`, `emit_presend`, `emit_presend_ordered` +29
- [`aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py) · **new** — MegaMoEV2 small-input path: quant, dispatch, GEMM1, GEMM2 and combine fused into one kernel.
  `DispatchSlot`, `prefetch_direct_fixed_slot_token`, `emit_direct_fixed_slot_payload`, `emit_direct_fixed_slot_finalize`, `make_fused_combine_tail`, `g2_lds_layout`, `compile_mega_moe_stage1`, `SmallMRuntime` +12
- [`aiter/ops/flydsl/kernels/mega_moe/v41_shared_expert.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe/v41_shared_expert.py) · **new** — DeepSeek-V4.1-Flash shared expert on the ring GEMM cores (``shared_in``).
  `v41_shared_enabled`, `v41_shared_plan_enabled`, `v41_shared_in_layout`, `v41_shared_units`, `v41_shared_tile`, `v41_shared_variants`, `kernel_name_ksplit`, `dense_kernel_ksplit` +17
- [`aiter/ops/flydsl/kernels/mega_moe/gemm_ring.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe/gemm_ring.py) · **new** — Ring-core GEMM1 / GEMM2 tiles of the fused small-input MegaMoE kernel.
  `load_all`, `gemm1_ring_lds_bytes`, `gemm2_ring_lds_bytes`, `make_ring_gemm1`, `make_ring_gemm2`, `_load_w`, `_dma_view`, `_dma` +6
- [`aiter/ops/flydsl/kernels/mega_moe_tp/chain.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe_tp/chain.py) · **new** — MegaMoeTP's chain of launches for decode-size steps (host side): 8-128 rows of the E128 top-4, H6144 / I768 MoE with MXFP4 routed experts and an MXFP8 shared expert (MiniMax-M3.1 at TP4), gfx950.
  `ExpertCfg`, `RouterCfg`, `small_cfg`, `small_ok`, `on_supported_device`, `router_line_layout`, `routed_w13_scale_layout`, `small_weights` +19
- [`aiter/ops/flydsl/kernels/mega_moe_tp/chain_gemm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe_tp/chain_gemm.py) · **new** — Expert GEMM kernels of MegaMoeTP's chain of launches (``chain.py``; E128 top-4, H6144 / I768, MXFP4 routed experts + MXFP8 shared expert, gfx950), FlyDSL.
  `wave_expert`, `wave_block_rows`, `id_pairs_for`, `compile_shared_gemm1`, `compile_shared_gemm2`, `compile_routed_gemm1_id_rows`, `compile_routed_gemm2_id_rows`, `compile_gemm1_shared_first` +9
- [`aiter/ops/flydsl/kernels/mega_moe_tp/chain_router.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe_tp/chain_router.py) · **new** — Router kernels of MegaMoeTP's chain of launches (``chain.py``; E128 top-4, H6144, gfx950), FlyDSL.
  `load_valid_rows`, `compile_router_direct`, `compile_router_nblocks`, `compile_topk`, `_buf`, `_masked`, `_buf_load`, `_buf_store` +13
- [`aiter/ops/flydsl/kernels/mega_moe_tp/smallm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe_tp/smallm.py) · **new** — Small-M schedule of the fused TP MegaMoE kernel (sm, up to DYN_MAX global tokens).
  `build_smallm`
- [`aiter/ops/flydsl/kernels/moe_apreshuffled_quant_scatter.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/moe_apreshuffled_quant_scatter.py) · **new** — Separate MXFP4 quantization and A-preshuffle scatter kernels for gfx1250.
  `validate_apre_k`, `build_moe_apre_quant_module`, `build_moe_apre_scatter_module`
- [`aiter/ops/flydsl/kernels/moe_slots_shared_reduce.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/moe_slots_shared_reduce.py) · **new** — MoE routed-slot reduction plus the shared expert, in one pass (FlyDSL).
  `compile_moe_slots_shared_reduce`, `moe_slots_shared_reduce`
- [`aiter/ops/flydsl/moe_a16w4_policy.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/moe_a16w4_policy.py) · **new** — Validated paired tiles for the explicit clamped A16W4 MoE path.
  `A16W4Tiles`, `get_a16w4_tuned_tiles`, `_load_tuned_tiles`
- [`aiter/ops/flydsl/fused_moe_fp8_blockscale_gfx942.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/fused_moe_fp8_blockscale_gfx942.py) · **new** — gfx942 FP8 block-scale whole-MoE backend: FlyDSL GateUp + Down.
  `Config`, `default_config`, `get_tune_space`, `max_sorted_blocks`, `shape_unsupported_reason`, `dispatch_unsupported_reason`, `call_unsupported_reason`, `fused_moe_a8w8_blockscale_gfx942` +2

## Tests and benchmarks

- [`op_tests/multigpu_tests/test_comm_fused_moe.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/multigpu_tests/test_comm_fused_moe.py)
- [`op_tests/multigpu_tests/test_mega_moe_tp.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/multigpu_tests/test_mega_moe_tp.py)
- [`op_tests/tuners/tune_comm_fused_moe.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/tuners/tune_comm_fused_moe.py)

## Older notes

[GEAK implementation notes](flydsl.md) — dated; check their source revision before reusing a claim.
