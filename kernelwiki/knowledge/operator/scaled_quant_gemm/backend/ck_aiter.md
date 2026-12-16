---
title: "Scaled and mixed-precision GEMM: AITER ck"
kind: implementation_knowledge
operator: scaled_quant_gemm
backend: ck
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Scaled and mixed-precision GEMM — AITER ck

The quantization format, scale granularity and scale layout are part of the operator contract. Follow the wrapper from logical K to packed storage K and from source weights to the kernel-specific preshuffle.

CK implementations select generated/template instances. The selected instance, layout and specialization determine behavior; compare through the same public wrapper and include required packing or reduction.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-12-03 — [CK] [Bugfix] Filter oversized CK-Tile bpreshuffle tuning candidates ([#8990](https://github.com/ROCm/aiter/pull/8990))

## Files and entry points

- [`csrc/ck_gemm_a4w4_blockscale/gemm_a4w4_blockscale.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/ck_gemm_a4w4_blockscale/gemm_a4w4_blockscale.cu)
  `blockscale_dispatch`, `gemm_a4w4_blockscale`
- [`csrc/ck_gemm_a4w4_blockscale/gemm_a4w4_blockscale_tune.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/ck_gemm_a4w4_blockscale/gemm_a4w4_blockscale_tune.cu)
  `blockwise_dispatch`, `gemm_a4w4_blockscale_tune`
- [`csrc/ck_gemm_a4w4_blockscale/include/gemm_a4w4_blockscale.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/ck_gemm_a4w4_blockscale/include/gemm_a4w4_blockscale.h)
  `gemm_a4w4_blockscale`, `gemm_a4w4_blockscale_tune`
- [`csrc/cktile_gemm_a8w8_bpreshuffle/gemm_a8w8_bpreshuffle_cktile.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/cktile_gemm_a8w8_bpreshuffle/gemm_a8w8_bpreshuffle_cktile.cu)
  `rowwise_heuristic_dispatch`, `rowwise_dispatch`, `gemm_a8w8_bpreshuffle_cktile`
- [`csrc/ck_gemm_a8w8/gemm_a8w8.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/ck_gemm_a8w8/gemm_a8w8.cu) — } else if (((M < 512 && K < 8192) || (N <= 2048 && K <= 8192) || (K <= 2048 && N <= 8192)) && K >= 1024) { // Kernel that is optimized for larger batch sizes but otherwise small // tensors.
  `rowwise_heuristic_dispatch`, `rowwise_dispatch`, `gemm_a8w8`
- [`csrc/ck_gemm_a8w8/gemm_a8w8_tune.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/ck_gemm_a8w8/gemm_a8w8_tune.cu)
  `rowwise_dispatch`, `gemm_a8w8_tune`
- [`csrc/ck_gemm_a8w8/include/gemm_a8w8.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/ck_gemm_a8w8/include/gemm_a8w8.h)
  `gemm_a8w8`, `gemm_a8w8_tune`
- [`csrc/ck_gemm_a8w8_blockscale/gemm_a8w8_blockscale.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/ck_gemm_a8w8_blockscale/gemm_a8w8_blockscale.cu)
  `blockscale_dispatch`, `gemm_a8w8_blockscale`
- [`csrc/ck_gemm_a8w8_blockscale/gemm_a8w8_blockscale_cktile.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/ck_gemm_a8w8_blockscale/gemm_a8w8_blockscale_cktile.cu)
  `blockscale_dispatch`, `gemm_a8w8_blockscale_cktile`, `gemm_a8w8_blockscale_bpreshuffle_cktile`
- [`csrc/ck_gemm_a8w8_blockscale/gemm_a8w8_blockscale_cktile_tune.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/ck_gemm_a8w8_blockscale/gemm_a8w8_blockscale_cktile_tune.cu)
  `blockwise_dispatch_cktile`, `gemm_a8w8_blockscale_cktile_tune`, `gemm_a8w8_blockscale_bpreshuffle_cktile_tune`
- [`csrc/ck_gemm_a8w8_blockscale/gemm_a8w8_blockscale_lookup_bf16.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/ck_gemm_a8w8_blockscale/gemm_a8w8_blockscale_lookup_bf16.cu)
- [`csrc/ck_gemm_a8w8_blockscale/gemm_a8w8_blockscale_lookup_fp16.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/ck_gemm_a8w8_blockscale/gemm_a8w8_blockscale_lookup_fp16.cu)
- [`csrc/ck_gemm_a8w8_blockscale/gemm_a8w8_blockscale_tune.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/ck_gemm_a8w8_blockscale/gemm_a8w8_blockscale_tune.cu)
  `blockwise_dispatch`, `gemm_a8w8_blockscale_tune`
- [`csrc/ck_gemm_a8w8_blockscale/include/gemm_a8w8_blockscale.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/ck_gemm_a8w8_blockscale/include/gemm_a8w8_blockscale.h)
  `gemm_a8w8_blockscale`, `gemm_a8w8_blockscale_tune`
- [`csrc/ck_gemm_a8w8_blockscale/include/gemm_a8w8_blockscale_bpreshuffle_cktile.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/ck_gemm_a8w8_blockscale/include/gemm_a8w8_blockscale_bpreshuffle_cktile.h)
  `gemm_a8w8_blockscale_bpreshuffle_cktile`, `gemm_a8w8_blockscale_bpreshuffle_cktile_tune`
- [`csrc/ck_gemm_a8w8_blockscale/include/gemm_a8w8_blockscale_cktile.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/ck_gemm_a8w8_blockscale/include/gemm_a8w8_blockscale_cktile.h)
  `gemm_a8w8_blockscale_cktile`, `gemm_a8w8_blockscale_cktile_tune`
- [`csrc/ck_gemm_a8w8_blockscale_bpreshuffle/gemm_a8w8_blockscale_bpreshuffle.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/ck_gemm_a8w8_blockscale_bpreshuffle/gemm_a8w8_blockscale_bpreshuffle.cu)
  `blockscale_bpreshuffle_dispatch`, `gemm_a8w8_blockscale_bpreshuffle`
- [`csrc/ck_gemm_a8w8_blockscale_bpreshuffle/gemm_a8w8_blockscale_bpreshuffle_tune.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/ck_gemm_a8w8_blockscale_bpreshuffle/gemm_a8w8_blockscale_bpreshuffle_tune.cu)
  `blockwise_dispatch`, `gemm_a8w8_blockscale_bpreshuffle_tune`
- [`csrc/ck_gemm_a8w8_blockscale_bpreshuffle/include/gemm_a8w8_blockscale_bpreshuffle.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/ck_gemm_a8w8_blockscale_bpreshuffle/include/gemm_a8w8_blockscale_bpreshuffle.h)
  `gemm_a8w8_blockscale_bpreshuffle`, `gemm_a8w8_blockscale_bpreshuffle_tune`
- [`csrc/ck_gemm_a8w8_bpreshuffle/gemm_a8w8_bpreshuffle.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/ck_gemm_a8w8_bpreshuffle/gemm_a8w8_bpreshuffle.cu)
  `rowwise_heuristic_dispatch`, `rowwise_dispatch`, `gemm_a8w8_bpreshuffle`
- [`csrc/ck_gemm_a8w8_bpreshuffle/gemm_a8w8_bpreshuffle_tune.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/ck_gemm_a8w8_bpreshuffle/gemm_a8w8_bpreshuffle_tune.cu)
  `blockwise_dispatch`, `gemm_a8w8_bpreshuffle_tune`
- [`csrc/ck_gemm_a8w8_bpreshuffle/include/gemm_a8w8_bpreshuffle.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/ck_gemm_a8w8_bpreshuffle/include/gemm_a8w8_bpreshuffle.h)
  `gemm_a8w8_bpreshuffle`, `gemm_a8w8_bpreshuffle_tune`
- [`csrc/cktile_gemm_a8w8_bpreshuffle/gemm_a8w8_bpreshuffle_cktile_tune.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/cktile_gemm_a8w8_bpreshuffle/gemm_a8w8_bpreshuffle_cktile_tune.cu) · *changed*
  `rowwise_dispatch`, `gemm_a8w8_bpreshuffle_cktile_tune`
- [`csrc/cktile_gemm_a8w8_bpreshuffle/include/gemm_a8w8_bpreshuffle_cktile.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/cktile_gemm_a8w8_bpreshuffle/include/gemm_a8w8_bpreshuffle_cktile.h)
  `gemm_a8w8_bpreshuffle_cktile`, `gemm_a8w8_bpreshuffle_cktile_tune`

## Tests and benchmarks

- [`op_tests/op_benchmarks/triton/bench_gemm_a16w8_blockscale.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_gemm_a16w8_blockscale.py)
- [`op_tests/op_benchmarks/triton/bench_gemm_a8w8_blockscale.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_gemm_a8w8_blockscale.py)
- [`op_tests/test_gemm_a8w8_blockscale.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_gemm_a8w8_blockscale.py)
- [`op_tests/test_gemm_a8w8_blockscale_cktile_aq_rowmajor.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_gemm_a8w8_blockscale_cktile_aq_rowmajor.py)
- [`op_tests/test_gemm_a8w8_blockscale_fallback.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_gemm_a8w8_blockscale_fallback.py)
- [`op_tests/test_gemm_a8w8_bpreshuffle_pad_k.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_gemm_a8w8_bpreshuffle_pad_k.py)
- [`op_tests/test_gemm_a8w8_mxfp8_bpreshuffle.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_gemm_a8w8_mxfp8_bpreshuffle.py)
- [`op_tests/triton_tests/gemm/basic/test_gemm_a16w8_blockscale.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/basic/test_gemm_a16w8_blockscale.py)
- [`op_tests/triton_tests/gemm/basic/test_gemm_a8w8_blockscale.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/basic/test_gemm_a8w8_blockscale.py)
- [`op_tests/tuning_tests/test_gemm_a8w8_blockscale_cktile_instances.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/tuning_tests/test_gemm_a8w8_blockscale_cktile_instances.py)

## Older notes

[GEAK implementation notes](ck.md) — dated; check their source revision before reusing a claim.
