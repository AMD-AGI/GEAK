---
title: "Batched matrix multiplication: AITER gluon"
kind: implementation_knowledge
operator: batched_gemm
backend: gluon
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Batched matrix multiplication — AITER gluon

Batch strides and batch size affect dispatch as well as M/N/K. A batch axis can expose parallelism that a single small GEMM lacks. Quantized variants add per-batch, per-token or block scale layouts.

Gluon code exposes layouts and asynchronous data movement explicitly. Keep architecture-specific layouts, buffer counts and synchronization tied to the selected implementation; a similarly named Triton wrapper may select Gluon only for particular conditions.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Files and entry points

- [`aiter/ops/triton/_gluon_kernels/gfx1250/gemm/batched/batched_gemm_a16w8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx1250/gemm/batched/batched_gemm_a16w8.py)
  `_tile_coords`, `_issue_load`, `_batched_gemm_a16w8_gfx1250_persistent_kernel`
- [`aiter/ops/triton/_gluon_kernels/gfx1250/gemm/batched/batched_gemm_bf16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx1250/gemm/batched/batched_gemm_bf16.py)
  `_batched_gemm_bf16_bandwidth_bound_kernel`, `_batched_gemm_bf16_compute_bound_kernel`

## Tuned configs

Tuning choices read by the matching wrapper, not proof of a gain. Per-shape files override DEFAULT.

- [`aiter/ops/triton/configs/gfx1250/gluon/gemm/batched_gemm_a16w16`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/gluon/gemm/batched_gemm_a16w16) — 6 files
- [`aiter/ops/triton/configs/gfx1250/gluon/gemm/batched_gemm_a16w8`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/gluon/gemm/batched_gemm_a16w8) — 5 files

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
