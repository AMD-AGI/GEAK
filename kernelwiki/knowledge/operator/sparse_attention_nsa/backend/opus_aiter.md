---
title: "Sparse attention: AITER opus"
kind: implementation_knowledge
operator: sparse_attention_nsa
backend: opus
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Sparse attention — AITER opus

Sparse kernels consume selected pages, blocks or token indices. Selection granularity, duplicates, padding and causal masking affect the logical work independently of dense attention shapes.

OPUS implementations combine architecture-aware policies and native kernel instances. Follow policy and dispatch code to the launched entry and verify that the intended instance engages.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-12-10 — [Triton/Gluon] [OPUS] Register sp_qkv_fused, mla_sparse_prefill_v4, causal_conv1d_split_qkv with kernel provider interface ([#9205](https://github.com/ROCm/aiter/pull/9205))
- 2026-11-18 — [Triton/Gluon] [OPUS] [FlyDSL] Route seventeen more ops through the kernel plugin interface ([#8075](https://github.com/ROCm/aiter/pull/8075))
- 2026-11-12 — [OPUS] [RFC #7240] Route MLA sparse prefill where its two public spellings converge ([#7791](https://github.com/ROCm/aiter/pull/7791))
- 2026-10-26 — [ASM] [HIP] [OPUS] Add gfx950 MLA v4.1 and split-K for the opus MLA sparse prefill and move it to ctypes ([#6675](https://github.com/ROCm/aiter/pull/6675))

Removed upstream (no longer listed): `op_tests/test_pa_sparse_prefill.py`

## Files and entry points

- [`aiter/ops/pa_sparse_prefill_opus.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/pa_sparse_prefill_opus.py) · *changed* — Opus-pinned MLA sparse prefill entries, kept for existing callers.
  `pa_sparse_prefill_gfx950_opus_split_fwd`, `pa_sparse_prefill_opus`, `pa_sparse_prefill_fp8_opus`, `_pa_sparse_prefill_opus_fake`, `_pa_sparse_prefill_fp8_opus_fake`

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
