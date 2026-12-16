---
title: "MoE routing, sorting and token assignment: AITER triton"
kind: implementation_knowledge
operator: moe_routing_topk
backend: triton
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# MoE routing, sorting and token assignment — AITER triton

Routing selects experts and constructs the token order consumed by expert GEMMs. Softmax/sigmoid, grouped selection, padding and expert-id conventions vary across entry points.

Follow the public Python wrapper into the launchable Triton function. Tune only parameters that reach that launch; architecture-specific JSON and wrapper-derived split counts can override apparent defaults.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-11-06 — [Triton/Gluon] [FlyDSL] [MoE] Kimi-K3 HERD on gfx1250: K+1 sigmoid top-k and one route+psum kernel ([#7494](https://github.com/ROCm/aiter/pull/7494))
- 2026-10-26 — feat: pad-row count for HERD, gfx1250 sigmoid top-k and MXFP4 sort+quant ([#6938](https://github.com/ROCm/aiter/pull/6938))
- 2026-10-22 — [Triton/Gluon] [FlyDSL] fix cuda and dtype assignments in triton UTs ([#6783](https://github.com/ROCm/aiter/pull/6783))

## Files and entry points

- [`aiter/ops/triton/fusions/fused_routing_from_topk.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/fusions/fused_routing_from_topk.py) — Sort (token, slot) pairs by their expert id via a single Triton kernel.
  `fused_routing_from_topk`
- [`aiter/ops/triton/moe/moe_routing/bitmatrix.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/moe/moe_routing/bitmatrix.py) — Represents a boolean matrix in a packed format where each element occupies a single bit of memory.
  `Bitmatrix`, `clear_sums`, `sum_bitmatrix_rows`
- [`aiter/ops/triton/moe/moe_routing/minunique.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/moe/moe_routing/minunique.py) — Fusion-2 driver: (k+1) candidates + popularity -> kept-k (Vout/Iout) + post-drop histogram + cross-block prefix offsets.
  `keepk_sort0`, `routing_minunique`, `routing_minunique_fused`, `_minunique_common`
- [`aiter/ops/triton/moe/moe_routing/routing.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/moe/moe_routing/routing.py) · *changed* — Routing entry point.
  `ExptData`, `RoutingData`, `sort_tokens`, `sort_tokens_fused`, `log2_power_of_two`, `routing`, `routing_from_hash`, `EpScatterGeometry` +5
- [`aiter/ops/triton/moe/moe_routing/topk.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/moe/moe_routing/topk.py) — Triton grouped top-k expert selection.
  `grouped_topk`, `topk`, `hash_routing`
- [`aiter/ops/triton/moe/moe_routing/topk_gating.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/moe/moe_routing/topk_gating.py) · *changed* — Caller-owned MoE gating launchers without bitmatrix routing metadata.
  `exact_sigmoid_biased_topk`
- [`aiter/ops/triton/_triton_kernels/fusions/fused_routing_from_topk.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/fusions/fused_routing_from_topk.py)
  `_fused_routing_from_topk_hist_kernel`, `_fused_routing_from_topk_offset_kernel`, `_fused_routing_from_topk_place_kernel`
- [`aiter/ops/triton/_triton_kernels/moe/moe_routing/bitmatrix.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/moe/moe_routing/bitmatrix.py) — Vertical popcount Input x : uint32[..., N] Output y : uint32[..., 32] semantics : y[..., i] = sum_j((x[..., j] >> i) & 1) credits: @apgoucher
  `vpopc`, `_sum_bitmatrix_memset`, `_sum_bitmatrix_rows`, `_sum_bitmatrix_rows_fused`
- [`aiter/ops/triton/_triton_kernels/moe/moe_routing/bitmatrix_sonicmoe.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/moe/moe_routing/bitmatrix_sonicmoe.py)
  `_sonicmoe_bitmatrix_metadata_compute_stage1`, `_sonicmoe_bitmatrix_metadata_compute_stage2`
- [`aiter/ops/triton/_triton_kernels/moe/moe_routing/expt_data.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/moe/moe_routing/expt_data.py)
  `_cdiv_pow2`, `_expt_data_compute_stage1`, `_expt_data_compute_stage2`, `_expt_data_compute_stage2_fused`
- [`aiter/ops/triton/_triton_kernels/moe/moe_routing/minunique.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/moe/moe_routing/minunique.py)
  `_keepk_sort0`
- [`aiter/ops/triton/_triton_kernels/moe/moe_routing/routing.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/moe/moe_routing/routing.py)
  `_routing_compute_indx`, `_routing_compute_indx_fused`, `_combined_routing`, `_combined_routing_fused`, `_ep_gate_prep_scan_kernel`, `_ep_scatter_atomic_expt_data_kernel`
- [`aiter/ops/triton/_triton_kernels/moe/moe_routing/routing_sonicmoe.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/moe/moe_routing/routing_sonicmoe.py)
  `_sonicmoe_compute_col_partial_sum_kernel`, `_sonicmoe_general_compute_col_partial_sum_kernel`, `_sonicmoe_general_metadata_compute_stage2`, `_sonicmoe_token_offset_searchsorted_kernel`
- [`aiter/ops/triton/_triton_kernels/moe/moe_routing/topk.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/moe/moe_routing/topk.py)
  `get_topmask_and_fullmask`, `fpval_to_key`, `key_to_fpval`, `streaming_topk`, `_apply_score_mode`, `_topk`, `_hash_routing`, `_grouped_topk`
- [`aiter/ops/triton/_triton_kernels/moe/moe_routing/topk_gating.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/moe/moe_routing/topk_gating.py) · *changed* — Caller-owned MoE gating kernels without bitmatrix routing metadata.
  `_exact_sigmoid_biased_topk`
- [`aiter/ops/triton/_triton_kernels/moe/moe_routing/utils.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/moe/moe_routing/utils.py) — Add packed ``[16-bit key | 16-bit count]`` values by equal-key runs.
  `keyed_add`

## Tests and benchmarks

- [`op_tests/test_moe_topk_gating.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_moe_topk_gating.py)
- [`op_tests/test_topk_softmax.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_topk_softmax.py)
- [`op_tests/test_topk_softmax_shared_gate.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_topk_softmax_shared_gate.py)
- [`op_tests/triton_tests/moe/moe_routing/test_moe_routing.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/moe/moe_routing/test_moe_routing.py)
- [`op_tests/triton_tests/moe/moe_routing/test_moe_routing_herd.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/moe/moe_routing/test_moe_routing_herd.py)
- [`op_tests/triton_tests/moe/moe_routing/test_topk_gating.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/moe/moe_routing/test_topk_gating.py)
- [`op_tests/triton_tests/torch_compile/test_compile_moe_routing.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/torch_compile/test_compile_moe_routing.py)

## Older notes

[GEAK implementation notes](triton.md) — dated; check their source revision before reusing a claim.
