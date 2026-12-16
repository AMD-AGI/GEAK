---
title: "MoE routing, sorting and token assignment: AITER flydsl"
kind: implementation_knowledge
operator: moe_routing_topk
backend: flydsl
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# MoE routing, sorting and token assignment — AITER flydsl

Routing selects experts and constructs the token order consumed by expert GEMMs. Softmax/sigmoid, grouped selection, padding and expert-id conventions vary across entry points.

FlyDSL wrappers compile and cache specialized builders. The builder, layout helpers and wrapper arguments jointly define the implementation. Separate first-use compilation from steady-state timing.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-12-15 — [FlyDSL] [AOT] Move the AOT runtime modules from aiter/ops/flydsl to aiter/aot/flydsl ([#9671](https://github.com/ROCm/aiter/pull/9671))
- 2026-12-08 — [FlyDSL] [MoE] sqrtsoftplus_topk: an exhausted lane bids TAKEN, ids stay distinct ([#9425](https://github.com/ROCm/aiter/pull/9425))
- 2026-12-02 — [FlyDSL] Fix LDS race in MoE sorting p23 kernel ([#7349](https://github.com/ROCm/aiter/pull/7349))
- 2026-12-01 — [FlyDSL] [AOT] Port the remaining AOT-replayed launchers to export_to_c ([#8911](https://github.com/ROCm/aiter/pull/8911))
- 2026-12-01 — [HIP] [FlyDSL] DSV4.1 decode: FlyDSL sqrtsoftplus router (E384 top-6 / E128 top-3) and Mega-MHC small-M launch, bit-exact ([#8840](https://github.com/ROCm/aiter/pull/8840))
- 2026-11-27 — [FlyDSL] MoE: one-workgroup E128 expert sort and routed-slots + shared-expert reduce ([#8556](https://github.com/ROCm/aiter/pull/8556))
- 2026-11-23 — grouped_moe_gfx1250: fold two launches into the MegaMoE A-preshuffle route ([#8157](https://github.com/ROCm/aiter/pull/8157))
- 2026-10-29 — [FlyDSL] Generalize gfx1250 TP MoE route histograms for wide expert sets ([#7095](https://github.com/ROCm/aiter/pull/7095))
- 2026-10-28 — [FlyDSL] [MoE] Handle -1 routes (pad rows) in the gfx1250 TP grouped MoE ([#7004](https://github.com/ROCm/aiter/pull/7004))

## Files and entry points

- [`aiter/ops/flydsl/kernels/moe_route_maps.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/moe_route_maps.py) · *changed* — One-pass MoE route -> grouped-row map kernel (FlyDSL), atomic-scatter argsort.
  `tp_route_bucket_capacity`, `tp_route_min_routes`, `build_moe_route_maps_module`, `build_moe_topids_to_rows_module`, `build_moe_topids_to_rows_lds_module`, `build_moe_topids_to_rows_g2l_module`, `build_moe_route_g2l_lds_module`, `build_moe_route_g2l_fused_module` +3
- [`aiter/ops/flydsl/kernels/moe_sorting_kernel.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/moe_sorting_kernel.py) · *changed* — MoE token sorting kernel (FlyDSL).
  `moe_sorting_get_workspace_size`, `compile_moe_sorting`, `moe_sorting_flydsl`, `_unwrap_val`, `_dpp_intra_wave_prefix_sum`, `_allwave_inclusive_prefix_sum`, `_zero_moe_buf_grid_stride`, `_extend_prefix_sum_serial` +12
- [`aiter/ops/flydsl/moe_sorting.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/moe_sorting.py) · *changed* — FlyDSL MoE sorting kernel — drop-in replacement for CK/Opus moe_sorting_fwd.
  `flydsl_moe_sorting_herd`, `flydsl_moe_sorting_fwd`
- [`aiter/ops/flydsl/sqrtsoftplus_topk.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/sqrtsoftplus_topk.py) · **new** — ``topk_gating(score_func="sqrtsoftplus")`` on gfx950 for the DeepSeek-V4 / V4.1 router shapes (384 experts top-6, 128 experts top-3), through the FlyDSL kernel in ``kernels/topk/sqrtsoftplus_topk.py``.
  `sqrtsoftplus_topk_supported`, `sqrtsoftplus_topk`
- [`aiter/ops/flydsl/kernels/topk/sqrtsoftplus_topk.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/topk/sqrtsoftplus_topk.py) · **new** — FlyDSL sqrtsoftplus top-k router for the DeepSeek-V4 / V4.1 MoE gates (gfx950).
  `build_sqrtsoftplus_topk_module`, `_hw`, `_dpp_reduce_max`, `_writelane`, `_sqrt_normal_nonnegative`, `_select`, `_flush_fp32_denormals`
- [`aiter/ops/flydsl/kernels/moe_sorting_herd.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/moe_sorting_herd.py) · **new**
  `build_moe_sorting_herd_module`
- [`aiter/ops/flydsl/kernels/moe_sorting_onewg.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/moe_sorting_onewg.py) · **new** — One-workgroup MoE expert sort for E == 128 experts and up to 512 tokens (FlyDSL).
  `max_sorted_rows`, `onewg_supported`, `compile_moe_sorting_onewg`, `moe_sorting_onewg`, `_raw`, `_lds_atomic_add_i32`, `_wave_incl_scan_i32`, `_fits`

## Tests and benchmarks

- [`op_tests/test_moe_sorting.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_moe_sorting.py)
- [`op_tests/test_moe_sorting_mxfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_moe_sorting_mxfp4.py)
