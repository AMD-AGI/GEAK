---
title: "Dense matrix multiplication: AITER asm"
kind: implementation_knowledge
operator: dense_gemm
backend: asm
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Dense matrix multiplication — AITER asm

Separate the arithmetic kernel from weight preparation and dispatch. Compare tiles at the actual M/N/K, strides, output type and weight layout. Small M often needs a different grid or split-K policy from prefill.

AITER ships architecture-specific code objects and dispatch metadata. Binary family names identify candidates, but do not prove supported shapes or performance; follow the wrapper and metadata that select an object.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-11-25 — [ASM] [Bugfix] Make the bf16 and a4w4 ASM GEMMs exact past 4 GiB ([#7883](https://github.com/ROCm/aiter/pull/7883))

## Assembly code objects

Shipped binaries; tile and dispatch metadata sit beside them (CSV/JSON). Count = files at the pin.

- [`hsa/gfx1250/f4gemm`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx1250/f4gemm) — 10 files
- [`hsa/gfx942/bf16gemm`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx942/bf16gemm) — 23 files
- [`hsa/gfx942/i8gemm`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx942/i8gemm) — 10 files
- [`hsa/gfx950/bf16gemm`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx950/bf16gemm) — 25 files
- [`hsa/gfx950/i8gemm`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx950/i8gemm) — 9 files

## Tests and benchmarks

- [`op_tests/flydsl_tests/test_gemm_a16w16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/flydsl_tests/test_gemm_a16w16.py)
- [`op_tests/test_deepgemm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_deepgemm.py)
- [`op_tests/test_f4gemm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_f4gemm.py)
- [`op_tests/test_flydsl_hgemm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_hgemm.py)

## Older notes

[GEAK implementation notes](asm.md) — dated; check their source revision before reusing a claim.
