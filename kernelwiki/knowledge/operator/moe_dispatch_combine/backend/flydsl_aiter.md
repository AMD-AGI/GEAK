---
title: "MoE dispatch and combine: AITER flydsl"
kind: implementation_knowledge
operator: moe_dispatch_combine
backend: flydsl
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# MoE dispatch and combine — AITER flydsl

Dispatch moves tokens into expert-local order; combine reverses that mapping and applies routing weights. Gather/scatter locality, atomics and reduction ordering determine the useful optimization space.

FlyDSL wrappers compile and cache specialized builders. The builder, layout helpers and wrapper arguments jointly define the implementation. Separate first-use compilation from steady-state timing.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files (10 more in `git log e9995854a..3d4c106a1` on these files):

- 2026-12-07 — [FlyDSL] MegaMoEInternode.required_vmm_bytes: size a caller's CCO communicator before construction ([#9294](https://github.com/ROCm/aiter/pull/9294))
- 2026-12-02 — [FlyDSL] MegaMoEInternode.prepare_weights: lay raw MXFP4 expert weights out for the op ([#8583](https://github.com/ROCm/aiter/pull/8583))
- 2026-12-01 — [FlyDSL] [AOT] Port the remaining AOT-replayed launchers to export_to_c ([#8911](https://github.com/ROCm/aiter/pull/8911))
- 2026-11-26 — [FlyDSL] Launch the planner, GDN, conv3d, FP8 attention and MegaMoE launchers through the AOT cache ([#8600](https://github.com/ROCm/aiter/pull/8600))
- 2026-11-25 — [FlyDSL] [Perf] Extend MegaMoE internode to EP32 A8W4 and tune the single-kernel pipeline ([#8082](https://github.com/ROCm/aiter/pull/8082))
- 2026-11-21 — [FlyDSL] EP intranode dispatch: skip negative / out-of-range expert ids ([#7496](https://github.com/ROCm/aiter/pull/7496))
- 2026-11-20 — [FlyDSL] [Feature] Add quantized attention-output intranode all-to-all for Ulysses sequence-parallel attention ([#7648](https://github.com/ROCm/aiter/pull/7648))
- 2026-11-16 — [FlyDSL] MoE stage2: MXFP4 route-output reduction next to the FP8 one ([#7706](https://github.com/ROCm/aiter/pull/7706))
- 2026-11-14 — [FlyDSL] [MoE] fused_moe: add a deterministic mode for MXFP4 MoE ([#6583](https://github.com/ROCm/aiter/pull/6583))
- 2026-11-11 — [FlyDSL] Fix attention A2A MX Q-scale backing for mha_v4 query-tile gather ([#7804](https://github.com/ROCm/aiter/pull/7804))
- 2026-11-06 — [FlyDSL] moe_reduce: guard against -1 topk_ids padding sentinel ([#7104](https://github.com/ROCm/aiter/pull/7104))
- 2026-11-03 — [FlyDSL] Tune DSv4.1 EP8 A8W4 MegaMoE ([#7127](https://github.com/ROCm/aiter/pull/7127))

## Files and entry points

- [`aiter/ops/flydsl/kernels/flydsl_dispatch_combine_intranode_kernel.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/flydsl_dispatch_combine_intranode_kernel.py) · *changed* — FlyDSL intranode dispatch/combine kernels for EP MoE.
  `make_dispatch_kernel`, `make_combine_kernel`, `make_dispatch_jit`, `make_combine_jit`, `_pack_f32x4_to_fp8`
- [`aiter/ops/flydsl/kernels/flydsl_dispatch_combine_intranode_op.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/flydsl_dispatch_combine_intranode_op.py) · *changed* — Resolved tuned CSV path (``kernel_type`` / ``ep_size`` kept for API compat).
  `dtype_to_tuning_name`, `resolve_tuning_config_path`, `build_geometry_tuning_table_for_config`, `FlyDSLDispatchCombineConfig`, `group_major_capacity`, `GroupMajorPayloadArena`, `FlyDSLDispatchGroupMajorOp`, `FlyDSLDispatchCombineIntraNodeOp` +11
- [`aiter/ops/flydsl/kernels/moe_g2l_lut.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/moe_g2l_lut.py) — EP global->local expert LUT build (FlyDSL), single-block parallel scan.
  `build_moe_g2l_lut_module`
- [`aiter/ops/flydsl/kernels/moe_gather_reduce.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/moe_gather_reduce.py) · *changed* — One-pass MoE gather-reduce (weighted) epilogue kernel (FlyDSL).
  `build_moe_gather_reduce_module`, `_GatherRouteLds`, `_lds_li32`, `_lds_si32`, `_unpack_pair_to_f32`, `_pack_pair_from_f32`
- [`aiter/ops/flydsl/kernels/moe_gemm_2stage/gfx9_fp8/moe_reduce.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/moe_gemm_2stage/gfx9_fp8/moe_reduce.py) · *changed* — Routing reductions with cached JIT launchers.
  `sorted_sum`
- [`aiter/ops/flydsl/kernels/moe_reduce.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/moe_reduce.py) · *changed* — MoE topk-reduction kernel (FlyDSL, layout API).
  `compile_moe_reduction`, `_moe_reduction_body`, `_pick_reduce_block`
- [`aiter/ops/flydsl/kernels/moe_scatter_copy_preshuffle_scale.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/moe_scatter_copy_preshuffle_scale.py) · *changed* — Fused MoE route-gather + e8m0-scale preshuffle kernel (FlyDSL).
  `build_moe_scatter_copy_preshuffle_scale_module`, `_emit_preshuffle_dword`
- [`aiter/ops/flydsl/kernels/moe_scatter_copy_token.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/moe_scatter_copy_token.py) · *changed* — One-pass MoE route-gather (scatter-copy) kernel (FlyDSL).
  `build_moe_scatter_copy_token_module`, `build_moe_scatter_copy_compact_module`, `build_moe_scatter_copy_compact_pair_module`
- [`aiter/ops/flydsl/kernels/mega_moe_internode/mega_moe_internode.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe_internode/mega_moe_internode.py) · **new** — MegaMoE across two MI355 nodes (EP16, A4W4 or A8W4).
  `build_window_layout`, `MegaMoEInternode`, `_CudaArrayView`, `_window_view`, `_CcoRuntime`, `_close_cco_resources`, `_as_bytes`
- [`aiter/ops/flydsl/kernels/mega_moe_internode/single_kernel.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe_internode/single_kernel.py) · **new** — Single fused MegaMoEInternode kernel: Stage1 and the fused Stage2 in one launch.
  `compile_single_kernel`
- [`aiter/ops/flydsl/kernels/mega_moe_internode/communication.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe_internode/communication.py) · **new** — Device-side communication of MegaMoEInternode.
  `load_i32_global_system`, `load_i64_global_system`, `publish_uncached`, `load_i32_global_system_relaxed`, `load_i64_global_agent_relaxed`, `load_i64_global_system_relaxed`, `store_i64_global_relaxed`, `store_i64_global_system_relaxed` +19
- [`aiter/ops/flydsl/kernels/mega_moe_internode/stage2_pipeline.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe_internode/stage2_pipeline.py) · **new** — Shared GEMM2/reduce/RAIL pipeline for one- and two-kernel launches.
  `compile_stage2_pipeline`
- [`aiter/ops/flydsl/kernels/mega_moe/dispatch.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mega_moe/dispatch.py) · *changed* — Compact dispatch path for MegaMoE v2 stage1.
  `DispatchSlot`, `emit_direct_fixed_slot_payload`, `emit_direct_fixed_slot_finalize`, `emit_dispatch_plan`, `emit_dispatch_group`, `emit_dispatch_payload`, `_load_fanout_pair`, `_wave_inclusive_scan_i32` +9
- [`aiter/ops/flydsl/attention_a2a_intranode.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/attention_a2a_intranode.py) · **new** — Host wrapper for the FlyDSL single-tensor intranode push all-to-all.
  `PackedRoleResult`, `AttentionA2AIntraNodeOp`, `_resolve_n_xcd`, `_payload_size`, `_scale_size`, `_scale_padding_size`, `_role_format`, `_require_raw_buffer_extent`
- [`aiter/ops/flydsl/kernels/attention_output_a2a_intranode_kernel.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/attention_output_a2a_intranode_kernel.py) · **new** — Quantized inverse-Ulysses output all-to-all over MoRI peer writes.
  `mxfp6_pack_extents`, `make_attention_output_a2a_kernel`, `make_attention_output_packed_copy_kernel`, `make_attention_output_packed_copy_jit`, `make_attention_output_a2a_jit`, `_ceil`, `_check_compile_target`, `_a4w4_scale_index`

## Tests and benchmarks

- [`op_tests/multigpu_tests/test_dispatch_combine.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/multigpu_tests/test_dispatch_combine.py)
