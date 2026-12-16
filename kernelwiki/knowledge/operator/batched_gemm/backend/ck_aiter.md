---
title: "Batched matrix multiplication: AITER ck"
kind: implementation_knowledge
operator: batched_gemm
backend: ck
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Batched matrix multiplication — AITER ck

Batch strides and batch size affect dispatch as well as M/N/K. A batch axis can expose parallelism that a single small GEMM lacks. Quantized variants add per-batch, per-token or block scale layouts.

CK implementations select generated/template instances. The selected instance, layout and specialization determine behavior; compare through the same public wrapper and include required packing or reduction.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Files and entry points

- [`csrc/ck_batched_gemm_a8w8/batched_gemm_a8w8.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/ck_batched_gemm_a8w8/batched_gemm_a8w8.cu) — } else if (((M < 512 && K < 8192) || (N <= 2048 && K <= 8192) || (K <= 2048 && N <= 8192)) && K >= 1024) { // Kernel that is optimized for larger batch sizes but otherwise small // tensors.
  `batched_rowwise_heuristic_dispatch`, `batched_rowwise_dispatch`, `batched_gemm_a8w8`
- [`csrc/ck_batched_gemm_a8w8/batched_gemm_a8w8_tune.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/ck_batched_gemm_a8w8/batched_gemm_a8w8_tune.cu)
  `batched_rowwise_dispatch`, `batched_gemm_a8w8_tune`
- [`csrc/ck_batched_gemm_a8w8/include/batched_gemm_a8w8.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/ck_batched_gemm_a8w8/include/batched_gemm_a8w8.h)
  `batched_gemm_a8w8`, `batched_gemm_a8w8_tune`
- [`csrc/ck_batched_gemm_bf16/batched_gemm_bf16.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/ck_batched_gemm_bf16/batched_gemm_bf16.cu) — } else if (((M < 512 && K < 8192) || (N <= 2048 && K <= 8192) || (K <= 2048 && N <= 8192)) && K >= 1024) { // Kernel that is optimized for larger batch sizes but otherwise small // tensors.
  `batched_heuristic_dispatch`, `batched_dispatch`, `batched_gemm_bf16`
- [`csrc/ck_batched_gemm_bf16/batched_gemm_bf16_tune.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/ck_batched_gemm_bf16/batched_gemm_bf16_tune.cu)
  `batched_dispatch`, `batched_gemm_bf16_tune`
- [`csrc/ck_batched_gemm_bf16/include/batched_gemm_bf16.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/ck_batched_gemm_bf16/include/batched_gemm_bf16.h)
  `batched_gemm_bf16`, `batched_gemm_bf16_tune`

## Tests and benchmarks

- [`op_tests/op_benchmarks/triton/bench_batched_gemm_a16wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_batched_gemm_a16wfp4.py)
- [`op_tests/op_benchmarks/triton/bench_batched_gemm_a8w8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_batched_gemm_a8w8.py)
- [`op_tests/test_batched_gemm_a8w8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_batched_gemm_a8w8.py)
- [`op_tests/test_batched_gemm_a8w8_mxscale_bpreshuffle.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_batched_gemm_a8w8_mxscale_bpreshuffle.py)
- [`op_tests/test_batched_gemm_bf16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_batched_gemm_bf16.py)
- [`op_tests/test_flydsl_batched_gemm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_batched_gemm.py)
- [`op_tests/triton_tests/gemm/batched/test_batched_gemm_a16w8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/batched/test_batched_gemm_a16w8.py)
- [`op_tests/triton_tests/gemm/batched/test_batched_gemm_a16wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/batched/test_batched_gemm_a16wfp4.py)
- [`op_tests/triton_tests/gemm/batched/test_batched_gemm_a8w8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/batched/test_batched_gemm_a8w8.py)
- [`op_tests/triton_tests/gemm/batched/test_batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/batched/test_batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant.py)
- [`op_tests/triton_tests/gemm/batched/test_batched_gemm_afp4wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/batched/test_batched_gemm_afp4wfp4.py)
- [`op_tests/triton_tests/gemm/batched/test_batched_gemm_bf16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/batched/test_batched_gemm_bf16.py)

## Older notes

[GEAK implementation notes](ck.md) — dated; check their source revision before reusing a claim.
