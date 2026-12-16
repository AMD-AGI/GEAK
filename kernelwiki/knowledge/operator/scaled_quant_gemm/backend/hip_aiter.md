---
title: "Scaled and mixed-precision GEMM: AITER hip"
kind: implementation_knowledge
operator: scaled_quant_gemm
backend: hip
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Scaled and mixed-precision GEMM — AITER hip

The quantization format, scale granularity and scale layout are part of the operator contract. Follow the wrapper from logical K to packed storage K and from source weights to the kernel-specific preshuffle.

HIP implementations are reached through JIT bindings or native wrappers. Track compile-time templates and dispatch conditions as well as launch dimensions; changing a source file requires confirming that the rebuilt module is loaded.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-10-22 — [Triton/Gluon] [HIP] [FlyDSL] fix(topk): graph-safe end=None; tgemm.mm(out=); one amax floor ([#6833](https://github.com/ROCm/aiter/pull/6833))

## Files and entry points

- [`csrc/kernels/quant_mxfp4_gemm.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/quant_mxfp4_gemm.cu) · *changed*
  `quant_mxfp4_gemm_kernel`
- [`csrc/kernels/quant_mxfp6_gemm.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/quant_mxfp6_gemm.cu)
  `quant_mxfp6_gemm_kernel`

## Tests and benchmarks

- [`op_tests/test_quant_mxfp6_gemm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_quant_mxfp6_gemm.py)

## Older notes

[GEAK implementation notes](hip.md) — dated; check their source revision before reusing a claim.
