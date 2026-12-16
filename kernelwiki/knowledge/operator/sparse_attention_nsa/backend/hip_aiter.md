---
title: "Sparse attention: AITER hip"
kind: implementation_knowledge
operator: sparse_attention_nsa
backend: hip
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Sparse attention — AITER hip

Sparse kernels consume selected pages, blocks or token indices. Selection granularity, duplicates, padding and causal masking affect the logical work independently of dense attention shapes.

HIP implementations are reached through JIT bindings or native wrappers. Track compile-time templates and dispatch conditions as well as launch dimensions; changing a source file requires confirming that the rebuilt module is loaded.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Removed upstream (no longer listed): `op_tests/test_pa_sparse_prefill.py`

## Files and entry points

- [`csrc/include/vsa_sparse_attention.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/vsa_sparse_attention.h)
  `vsa_sparse_attention_fwd`

## Tests and benchmarks

- [`op_tests/op_benchmarks/triton/bench_sparse_attention_dsv4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_sparse_attention_dsv4.py)
- [`op_tests/op_benchmarks/triton/bench_sparse_mla.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_sparse_mla.py)
- [`op_tests/op_benchmarks/triton/bench_sparse_mla_dsv4_train.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_sparse_mla_dsv4_train.py)
- [`op_tests/test_vsa_sparse_attention.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_vsa_sparse_attention.py)
- [`op_tests/triton_tests/attention/test_pa_decode_sparse.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_pa_decode_sparse.py)
- [`op_tests/triton_tests/attention/test_pa_prefill_sparse.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_pa_prefill_sparse.py)
- [`op_tests/triton_tests/attention/test_sparse_mla.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_sparse_mla.py)
- [`op_tests/triton_tests/attention/test_sparse_mla_dsv4_train.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_sparse_mla_dsv4_train.py)
- [`op_tests/triton_tests/attention/test_unified_attention_sparse_mla.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_unified_attention_sparse_mla.py)

## Older notes

[GEAK implementation notes](hip.md) — dated; check their source revision before reusing a claim.
