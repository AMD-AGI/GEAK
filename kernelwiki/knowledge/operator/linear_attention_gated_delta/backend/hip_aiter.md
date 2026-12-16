---
title: "Linear attention and gated delta rules: AITER hip"
kind: implementation_knowledge
operator: linear_attention_gated_delta
backend: hip
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Linear attention and gated delta rules — AITER hip

Prefill commonly uses chunked state updates while decode applies a recurrent update. State layout, gate transforms, convolution state and in-place update order must match the wrapper.

HIP implementations are reached through JIT bindings or native wrappers. Track compile-time templates and dispatch conditions as well as launch dimensions; changing a source file requires confirming that the rebuilt module is loaded.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-12-14 — [HIP] fix(gdr): fix BK=256 uninitialized LDS, K<BK OOB reads, and BK=256 LDS bank conflicts ([#9318](https://github.com/ROCm/aiter/pull/9318))

## Files and entry points

- [`csrc/include/gdr_decode_packed_bf16.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/gdr_decode_packed_bf16.h)
  `gdr_decode_packed_bf16`
- [`csrc/kernels/chunk_gated_delta_rule_fwd_h.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/chunk_gated_delta_rule_fwd_h.cu)
  `chunk_gated_delta_rule_fwd_h_hip_kernel`
- [`csrc/kernels/gdr_decode_packed_bf16.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/gdr_decode_packed_bf16.cu)
  `gdr_decode_packed_bf16_kernel`
- [`csrc/include/chunk_gated_delta_rule_fwd_h.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/chunk_gated_delta_rule_fwd_h.h)
  `chunk_gated_delta_rule_fwd_h_hip`
- [`csrc/include/fused_split_gdr_update.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/fused_split_gdr_update.h)
  `fused_split_gdr_update`
- [`csrc/kernels/fused_split_gdr_update.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/fused_split_gdr_update.cu) · *changed*
  `fused_split_gdr_update_kernel`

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

## Older notes

[GEAK implementation notes](hip.md) — dated; check their source revision before reusing a claim.
