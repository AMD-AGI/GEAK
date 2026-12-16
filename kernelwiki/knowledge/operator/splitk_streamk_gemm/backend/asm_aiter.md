---
title: "Splitk streamk gemm: AITER asm"
kind: implementation_knowledge
operator: splitk_streamk_gemm
backend: asm
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Splitk streamk gemm — AITER asm

Entry points in this family have distinct input, layout and numerical contracts. Read the wrapper and its reference before choosing a replacement.

AITER ships architecture-specific code objects and dispatch metadata. Binary family names identify candidates, but do not prove supported shapes or performance; follow the wrapper and metadata that select an object.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files (5 more in `git log e9995854a..3d4c106a1` on these files):

- 2026-12-15 — [ASM] [Bugfix] Order the LDS reloads and Q reads before KV loads in asm MLA a8w8 qseqlen4 decode ([#9329](https://github.com/ROCm/aiter/pull/9329))
- 2026-12-03 — [ASM] [Bugfix] Guard MoE stage1 LDS reuse and short-K prefetch ([#9042](https://github.com/ROCm/aiter/pull/9042))
- 2026-11-25 — [ASM] [Bugfix] Make the bf16 and a4w4 ASM GEMMs exact past 4 GiB ([#7883](https://github.com/ROCm/aiter/pull/7883))
- 2026-11-20 — [ASM] [HIP] gfx942 mha bwd: hd192 / hd192_128 pssk kernels (fp16 / bf16, batch / varlen), 64-bit odo addressing ([#7399](https://github.com/ROCm/aiter/pull/7399))
- 2026-11-19 — [ASM] [HIP] fmha_v4: gfx950 BF16 hd256 THD forward (cu_seqlens), causal and non-causal ([#8067](https://github.com/ROCm/aiter/pull/8067))
- 2026-11-13 — [ASM] [HIP] Sol-Attn: gfx950 kernels ([#7794](https://github.com/ROCm/aiter/pull/7794))
- 2026-11-06 — [Triton/Gluon] [ASM] [HIP] MHAv4 per-row block-sparse geometry, LSE and ragged KV on gfx950 ([#6575](https://github.com/ROCm/aiter/pull/6575))
- 2026-11-02 — [ASM] [HIP] [JIT] [Perf] [Hardware][MI300X] Delayed mHC seam for gfx942 (mhc_fused_post_pre_delayed) ([#6171](https://github.com/ROCm/aiter/pull/6171))
- 2026-10-30 — [ASM] Fix for num_local_tokens ([#7110](https://github.com/ROCm/aiter/pull/7110))
- 2026-10-27 — [ASM] [HIP] [CK] Tune Qwen3.8 mxfp4 con 32 and 64 with emsort asm ([#6025](https://github.com/ROCm/aiter/pull/6025))
- 2026-10-23 — [ASM] [HIP] Align persistent workgroup count for fmoe kernels that remap across XCDs ([#6694](https://github.com/ROCm/aiter/pull/6694))
- 2026-10-22 — [ASM] [HIP] Fix wrong results in gfx942 fp8 persistent / blockscale fused-MoE dispatch ([#6639](https://github.com/ROCm/aiter/pull/6639))

## Assembly code objects

Shipped binaries; tile and dispatch metadata sit beside them (CSV/JSON). Count = files at the pin.

- [`hsa/gfx942`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx942) — 1555 files
- [`hsa/gfx942/bf16gemm`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx942/bf16gemm) — 23 files
- [`hsa/gfx950/bf16gemm`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx950/bf16gemm) — 25 files

## Tests and benchmarks

- [`op_tests/tuning_tests/test_asm_splitk_guard.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/tuning_tests/test_asm_splitk_guard.py)

## Older notes

[GEAK implementation notes](asm.md) — dated; check their source revision before reusing a claim.
