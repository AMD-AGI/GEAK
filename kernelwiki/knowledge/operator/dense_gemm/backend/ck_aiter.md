---
title: "Dense matrix multiplication: AITER ck"
kind: implementation_knowledge
operator: dense_gemm
backend: ck
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Dense matrix multiplication — AITER ck

Separate the arithmetic kernel from weight preparation and dispatch. Compare tiles at the actual M/N/K, strides, output type and weight layout. Small M often needs a different grid or split-K policy from prefill.

CK implementations select generated/template instances. The selected instance, layout and specialization determine behavior; compare through the same public wrapper and include required packing or reduction.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Files and entry points

- [`csrc/ck_deepgemm/deepgemm.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/ck_deepgemm/deepgemm.cu)
  `rowwise_heuristic_dispatch`, `rowwise_dispatch`, `deepgemm`
- [`csrc/ck_deepgemm/include/deepgemm.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/ck_deepgemm/include/deepgemm.h)
  `deepgemm`

## Tests and benchmarks

- [`op_tests/test_deepgemm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_deepgemm.py)

## Older notes

[GEAK implementation notes](ck.md) — dated; check their source revision before reusing a claim.
