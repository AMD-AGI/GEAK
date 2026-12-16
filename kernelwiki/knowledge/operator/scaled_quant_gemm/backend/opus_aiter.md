---
title: "Scaled and mixed-precision GEMM: AITER opus"
kind: implementation_knowledge
operator: scaled_quant_gemm
backend: opus
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Scaled and mixed-precision GEMM — AITER opus

The quantization format, scale granularity and scale layout are part of the operator contract. Follow the wrapper from logical K to packed storage K and from source weights to the kernel-specific preshuffle.

OPUS implementations combine architecture-aware policies and native kernel instances. Follow policy and dispatch code to the launched entry and verify that the intended instance engages.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-11-20 — [HIP] [OPUS] Add OPUS GEMM BlockScale_Mxfp8 GEMM for M <=1024 Shape. ([#7387](https://github.com/ROCm/aiter/pull/7387))
- 2026-10-27 — [HIP] [CK] [OPUS] OPUS global kid to local kid ([#6937](https://github.com/ROCm/aiter/pull/6937))

## Files and entry points

- [`aiter/ops/opus/gemm_op_a8w8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/opus/gemm_op_a8w8.py) · *changed* — Private OPUS A8W8 exact-kid launch APIs.
  `opus_gemm_a8w8_blockscale_bpreshuffle_tune`, `bmm_a8w8_mxscale_opus`, `bmm_a8w8_mxscale_opus_bpreshuffle`, `_gen_opus_gemm_a8w8_launch_fake_tensors`, `_opus_gemm_a8w8_launch_raw`, `_gen_opus_gemm_a8w8_blockscale_launch_fake_tensors`, `_opus_gemm_a8w8_blockscale_launch_raw`, `_gen_opus_gemm_a8w8_blockscale_bpreshuffle_launch_fake_tensors` +11

## Tests and benchmarks

- [`op_tests/flydsl_tests/bench_flydsl_gemm_a16wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/flydsl_tests/bench_flydsl_gemm_a16wfp4.py)
- [`op_tests/flydsl_tests/test_flydsl_gemm_a16wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/flydsl_tests/test_flydsl_gemm_a16wfp4.py)
- [`op_tests/test_gemm_a16w8_asm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_gemm_a16w8_asm.py)
- [`op_tests/test_gemm_a4w4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_gemm_a4w4.py)
