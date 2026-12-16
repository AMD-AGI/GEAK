---
title: "Linear attention and gated delta rules: AITER gluon"
kind: implementation_knowledge
operator: linear_attention_gated_delta
backend: gluon
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Linear attention and gated delta rules — AITER gluon

Prefill commonly uses chunked state updates while decode applies a recurrent update. State layout, gate transforms, convolution state and in-place update order must match the wrapper.

Gluon code exposes layouts and asynchronous data movement explicitly. Keep architecture-specific layouts, buffer counts and synchronization tied to the selected implementation; a similarly named Triton wrapper may select Gluon only for particular conditions.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-12-01 — [Triton/Gluon] KDA packed decode: accept the fused conv1d weight ([#7225](https://github.com/ROCm/aiter/pull/7225))
- 2026-12-01 — [Triton/Gluon] [gfx950/1250] FlashKDA updates ([#8043](https://github.com/ROCm/aiter/pull/8043))
- 2026-11-24 — [Triton/Gluon] Move fast_launch to utils and key what Triton specializes on ([#8061](https://github.com/ROCm/aiter/pull/8061))
- 2026-11-13 — [Triton/Gluon] Pipelining for fused GDN decode kernel, add ba partials reduction ([#7239](https://github.com/ROCm/aiter/pull/7239))
- 2026-11-03 — [Gluon] Support a bf16 recurrent state in the fused GDN decode kernel ([#6884](https://github.com/ROCm/aiter/pull/6884))
- 2026-10-27 — [Triton/Gluon] KDA: faster FlashKDA and token-parallel intra forward on gfx950 ([#6177](https://github.com/ROCm/aiter/pull/6177))
- 2026-10-22 — [Triton/Gluon] Support BF16 state storage in gfx950 KDA ([#6672](https://github.com/ROCm/aiter/pull/6672))
- 2026-10-21 — [Triton/Gluon] Fused GDN decode kernel for any value/key head ratio (Qwen3.5/3.8) ([#6488](https://github.com/ROCm/aiter/pull/6488))

## Files and entry points

- [`aiter/ops/triton/_gluon_kernels/gfx1250/attention/chunk_kda/prepare.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx1250/attention/chunk_kda/prepare.py) — One (chunk, head) per program: l2norm, gate cumsum, the intra-chunk products and the (I + L)^-1 solve, written as the walk's workspace (qg, w, u, aqk, kg_t, decay).
  `chunk_kda_prepare_kernel`, `_get_config`
- [`aiter/ops/triton/_gluon_kernels/gfx1250/attention/chunk_kda/walk.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx1250/attention/chunk_kda/walk.py) — One (sequence, head, BV rows of V) per program: the [BV, K] state stays in WMMA accumulators across the chunks, fed by a NUM_STAGES-deep TDM ring.
  `chunk_kda_walk_kernel`, `_get_config`, `_load_chunk`, `_chunk`, `_step`, `_store_o`
- [`aiter/ops/triton/_gluon_kernels/gfx1250/attention/kda_decode.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx1250/attention/kda_decode.py) · *changed*
  `fused_recurrent_kda_packed_decode_kernel`, `get_kda_config`, `_state_layout`, `_smem_layout`, `_k_row_layout`, `_v_row_layout`, `_state_row`, `_fetch_token` +6
- [`aiter/ops/triton/_gluon_kernels/gfx950/attention/chunk_kda/prepare.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx950/attention/chunk_kda/prepare.py) — One (chunk, head) per program: l2norm, gate cumsum, the intra-chunk products and the (I + L)^-1 solve, written as the walk's workspace (qg, w, u, aqk, kg_t, decay).
  `chunk_kda_prepare_kernel`, `_get_config`
- [`aiter/ops/triton/_gluon_kernels/gfx950/attention/chunk_kda/walk.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx950/attention/chunk_kda/walk.py) · *changed* — One (sequence, head, V slice[, group]) per program, the state in MFMA accumulators.
  `chunk_kda_walk_kernel`, `chunk_kda_scan_kernel`, `_get_config`, `_fetch`, `_stash`, `_chunk`, `_split_a`, `_split_b` +8
- [`aiter/ops/triton/_gluon_kernels/gfx950/attention/kda_decode.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx950/attention/kda_decode.py) · *changed*
  `fused_recurrent_kda_packed_decode_kernel`, `get_kda_config`, `_conv_load`, `_token`, `_finish`
- [`aiter/ops/triton/_gluon_kernels/gfx950/gated_delta_net/fused_gdn_decode_qkvz.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx950/gated_delta_net/fused_gdn_decode_qkvz.py) — Gluon kernels for the fused Qwen3-Next GDN decode step (gfx950/CDNA4).
  `_exp`, `_sigmoid`, `_quantization_scale`, `_convolve`, `_head_dynamics`, `_load_epilogue_inputs`, `_wave_maximum_pair`, `_wave_sum_pair` +11
- [`aiter/ops/triton/_gluon_kernels/gfx950/gated_delta_net/fused_gdn_prefill_qkvz.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx950/gated_delta_net/fused_gdn_prefill_qkvz.py) — Gluon kernels for the fused Qwen3-Next GDN *prefill* step (gfx950/CDNA4).
  `_add`, `_packed_channel`, `_prepare_inputs_tiled`, `_update_conv_state`, `_matrix_product`, `_store_packed_operand`, `_load_packed_operand`, `_inverse16` +79
- [`aiter/ops/triton/_gluon_kernels/gfx950/kimi_delta_attn/flash_kda_k1.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx950/kimi_delta_attn/flash_kda_k1.py) · *changed* — FlashKDA K1 on gfx950, for the Gluon K2 only: the inverse carries diag(beta), and the contraction indices of kd, qd, kr, inv and Mqk are in perm32 order.
  `k1_prepare_gluon`, `gluon_k1_prepare`, `_join_halves`, `_k1_half`, `_mm`, `_blockdiag_inv`, `_store_cc_perm`
- [`aiter/ops/triton/_gluon_kernels/gfx950/kimi_delta_attn/flash_kda_k2.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx950/kimi_delta_attn/flash_kda_k2.py) · *changed* — Pass C: one segment's recurrence from its incoming state, writing outputs.
  `k2_ab_fused_gluon`, `k2_c_gluon`, `gluon_k2_ab_fused`, `gluon_k2_c`, `_sl`, `_offs`, `_cp`, `_prow` +22
- [`aiter/ops/triton/_gluon_kernels/gfx950/gated_delta_net/fused_gdn_decode_qkvz_ratio.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx950/gated_delta_net/fused_gdn_decode_qkvz_ratio.py) · **new** — Fused GDN decode step (conv1d + delta rule + gated RMSNorm) for any value/key head ratio, gfx950.
  `_conv_loads`, `_conv_finish`, `_gating`, `_dynamics`, `_epilogue_layout`, `_gate_loads`, `_epilogue`, `_decode_group_ratio`

## Tuned configs

Tuning choices read by the matching wrapper, not proof of a gain. Per-shape files override DEFAULT.

- [`aiter/ops/triton/configs/gfx1250/gluon/attention/chunk_kda`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/gluon/attention/chunk_kda)
- [`aiter/ops/triton/configs/gfx1250/gluon/attention/kda_decode`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/gluon/attention/kda_decode)
- [`aiter/ops/triton/configs/gfx950/gluon/attention/chunk_kda`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/gluon/attention/chunk_kda)
- [`aiter/ops/triton/configs/gfx950/gluon/attention/kda_decode`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/gluon/attention/kda_decode)

## Tests and benchmarks

- [`op_tests/op_benchmarks/triton/bench_flash_kda.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_flash_kda.py)
- [`op_tests/op_benchmarks/triton/bench_fused_gdn_decode_qkvz.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_fused_gdn_decode_qkvz.py)
- [`op_tests/op_benchmarks/triton/bench_fused_gdn_prefill_qkvz.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_fused_gdn_prefill_qkvz.py)
- [`op_tests/test_gdn_prepare.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_gdn_prepare.py)
- [`op_tests/triton_tests/attention/test_chunk_kda.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_chunk_kda.py)
- [`op_tests/triton_tests/attention/test_kda.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_kda.py)
- [`op_tests/triton_tests/gated_delta_net/test_fused_gdn_decode_qkvz.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gated_delta_net/test_fused_gdn_decode_qkvz.py)
- [`op_tests/triton_tests/gated_delta_net/test_fused_gdn_prefill_qkvz.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gated_delta_net/test_fused_gdn_prefill_qkvz.py)
- [`op_tests/triton_tests/gated_delta_net/test_fused_kda_decode.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gated_delta_net/test_fused_kda_decode.py)
- [`op_tests/triton_tests/gated_delta_net/test_fused_kda_decode_unified.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gated_delta_net/test_fused_kda_decode_unified.py)
- [`op_tests/triton_tests/kimi_delta_attn/test_flash_kda.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/kimi_delta_attn/test_flash_kda.py)
- [`op_tests/triton_tests/utils/kda_ref.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/utils/kda_ref.py)
