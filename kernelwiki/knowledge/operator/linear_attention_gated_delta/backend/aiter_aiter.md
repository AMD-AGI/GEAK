---
title: "Linear attention and gated delta rules: AITER aiter"
kind: implementation_knowledge
operator: linear_attention_gated_delta
backend: aiter
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Linear attention and gated delta rules — AITER aiter

Prefill commonly uses chunked state updates while decode applies a recurrent update. State layout, gate transforms, convolution state and in-place update order must match the wrapper.

This page describes AITER public wrappers and dispatch. AITER is the implementation provider; inspect the called Triton, Gluon, FlyDSL, HIP, CK, ASM or OPUS path before attributing performance to a backend.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-12-02 — Reject NaN scale in packed BF16 GDR decode ([#8612](https://github.com/ROCm/aiter/pull/8612))

## Files and entry points

- [`aiter/ops/chunk_gated_delta_rule_fwd_h.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/chunk_gated_delta_rule_fwd_h.py) — HIP hidden-state forward with h layout [V, K] (K=128, V=128), always returning ``(h, v_new, final_state)``.
  `chunk_gated_delta_rule_fwd_h_hip`, `chunk_gated_delta_rule_fwd_h_hip_fn`, `_device_idx`, `_get_shared_memory_per_cu`, `_compute_bv`, `_select_bv`, `_get_varlen_host_metadata`, `_StateArgs` +3
- [`aiter/ops/fused_split_gdr_update.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/fused_split_gdr_update.py) — HIP fused split GDR decode update (ksplit4_db backend).
  `fused_split_gdr_update`, `_fused_split_gdr_update`
- [`aiter/ops/gdr_decode_packed_bf16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/gdr_decode_packed_bf16.py) · *changed* — Decode one token from packed QKV and update BF16 V-major state in place.
  `gdr_decode_packed_bf16`, `_gdr_decode_packed_bf16`

## Tuned configs

Tuning choices read by the matching wrapper, not proof of a gain. Per-shape files override DEFAULT.

- [`aiter/configs`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/configs) — 413 files
- [`aiter/configs/model_configs`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/configs/model_configs) — 351 files

## Tests and benchmarks

- [`op_tests/op_benchmarks/triton/bench_chunk_kda.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_chunk_kda.py)
- [`op_tests/op_benchmarks/triton/bench_gated_delta_rule_block.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_gated_delta_rule_block.py)
- [`op_tests/op_benchmarks/triton/bench_gated_delta_rule_snapshot_dtype.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_gated_delta_rule_snapshot_dtype.py)
- [`op_tests/test_flydsl_gdr_mtp.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_gdr_mtp.py)
- [`op_tests/test_gated_delta_rule.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_gated_delta_rule.py)
- [`op_tests/test_gdr_decode_packed_bf16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_gdr_decode_packed_bf16.py)
- [`op_tests/test_split_gdr_update.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_split_gdr_update.py)
- [`op_tests/triton_tests/attention/test_chunk_kda.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_chunk_kda.py)
- [`op_tests/triton_tests/gated_delta_net/test_fused_rearrange_sigmoid_gdr.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gated_delta_net/test_fused_rearrange_sigmoid_gdr.py)
- [`op_tests/triton_tests/gated_delta_net/test_gated_delta_rule_strided_qk.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gated_delta_net/test_gated_delta_rule_strided_qk.py)
- [`op_tests/triton_tests/kimi_delta_attn/test_chunk_delta_attn_fwd.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/kimi_delta_attn/test_chunk_delta_attn_fwd.py)
- [`op_tests/triton_tests/utils/gdr_mtp_refs.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/utils/gdr_mtp_refs.py)
