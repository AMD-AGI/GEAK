---
title: "Scaled and mixed-precision GEMM: AITER asm"
kind: implementation_knowledge
operator: scaled_quant_gemm
backend: asm
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Scaled and mixed-precision GEMM — AITER asm

The quantization format, scale granularity and scale layout are part of the operator contract. Follow the wrapper from logical K to packed storage K and from source weights to the kernel-specific preshuffle.

AITER ships architecture-specific code objects and dispatch metadata. Binary family names identify candidates, but do not prove supported shapes or performance; follow the wrapper and metadata that select an object.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files (56 more in `git log e9995854a..3d4c106a1` on these files):

- 2026-12-15 — [ASM] [Bugfix] Order the LDS reloads and Q reads before KV loads in asm MLA a8w8 qseqlen4 decode ([#9329](https://github.com/ROCm/aiter/pull/9329))
- 2026-12-11 — [ASM] [Bugfix] gfx950 MLA a16w16 qh8 qseqlen2: synchronize the exchange tile, Q copy and output staging in LDS ([#9487](https://github.com/ROCm/aiter/pull/9487))
- 2026-12-10 — [ASM] [Bugfix] gfx950 MLA a8w8 qh32 qseqlen1 ps: barriers around LDS reuse in the main loop and epilogue ([#9518](https://github.com/ROCm/aiter/pull/9518))
- 2026-12-03 — [ASM] [Bugfix] Guard MoE stage1 LDS reuse and short-K prefetch ([#9042](https://github.com/ROCm/aiter/pull/9042))
- 2026-11-25 — [ASM] [Bugfix] Make the bf16 and a4w4 ASM GEMMs exact past 4 GiB ([#7883](https://github.com/ROCm/aiter/pull/7883))
- 2026-11-02 — [ASM] [HIP] [JIT] [Perf] [Hardware][MI300X] Delayed mHC seam for gfx942 (mhc_fused_post_pre_delayed) ([#6171](https://github.com/ROCm/aiter/pull/6171))
- 2026-10-27 — [ASM] [HIP] [CK] Tune Qwen3.8 mxfp4 con 32 and 64 with emsort asm ([#6025](https://github.com/ROCm/aiter/pull/6025))
- 2026-10-26 — [ASM] [HIP] [OPUS] Add gfx950 MLA v4.1 and split-K for the opus MLA sparse prefill and move it to ctypes ([#6675](https://github.com/ROCm/aiter/pull/6675))
- 2026-10-23 — [ASM] [HIP] Align persistent workgroup count for fmoe kernels that remap across XCDs ([#6694](https://github.com/ROCm/aiter/pull/6694))
- 2026-10-23 — [ASM] Check model_dim for gfx950 fp8 blockscale fused-MoE 1-stage kernels ([#6691](https://github.com/ROCm/aiter/pull/6691))
- 2026-10-22 — [ASM] Restore gfx950 PA 2TG vector loads ([#6826](https://github.com/ROCm/aiter/pull/6826))
- 2026-10-22 — [ASM] [HIP] Fix wrong results in gfx942 fp8 persistent / blockscale fused-MoE dispatch ([#6639](https://github.com/ROCm/aiter/pull/6639))

## Assembly code objects

Shipped binaries; tile and dispatch metadata sit beside them (CSV/JSON). Count = files at the pin.

- [`hsa/gfx1250/f4gemm`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx1250/f4gemm) — 10 files
- [`hsa/gfx1250/mxfp8fp4gemm`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx1250/mxfp8fp4gemm) — 13 files
- [`hsa/gfx942`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx942) — 1555 files
- [`hsa/gfx942/f4gemm`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx942/f4gemm) — 1 files
- [`hsa/gfx942/fp8gemm_blockscale`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx942/fp8gemm_blockscale) — 7 files
- [`hsa/gfx950`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx950) — 1782 files
- [`hsa/gfx950/a16w8gemm`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx950/a16w8gemm) — 17 files
- [`hsa/gfx950/f4f6gemm`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx950/f4f6gemm) — 31 files
- [`hsa/gfx950/f4gemm`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx950/f4gemm) — 37 files
- [`hsa/gfx950/f6f4gemm`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx950/f6f4gemm) — 40 files
- [`hsa/gfx950/f6gemm`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx950/f6gemm) — 46 files
- [`hsa/gfx950/fp8gemm_blockscale`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx950/fp8gemm_blockscale) — 7 files

## Tests and benchmarks

- [`op_tests/flydsl_tests/bench_flydsl_gemm_a16wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/flydsl_tests/bench_flydsl_gemm_a16wfp4.py)
- [`op_tests/flydsl_tests/test_flydsl_gemm_a16wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/flydsl_tests/test_flydsl_gemm_a16wfp4.py)
- [`op_tests/test_gemm_a16w8_asm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_gemm_a16w8_asm.py)
- [`op_tests/test_gemm_a4w4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_gemm_a4w4.py)

## Older notes

[GEAK implementation notes](asm.md) — dated; check their source revision before reusing a claim.
