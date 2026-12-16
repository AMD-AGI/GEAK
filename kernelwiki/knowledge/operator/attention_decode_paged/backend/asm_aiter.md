---
title: "Paged and unified attention decode: AITER asm"
kind: implementation_knowledge
operator: attention_decode_paged
backend: asm
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Paged and unified attention decode — AITER asm

Paged attention must preserve the block table, sequence lengths, causal mask, query-head to KV-head mapping and cache dtype. Split-KV exposes parallelism at the cost of partial buffers and a reduction pass.

AITER ships architecture-specific code objects and dispatch metadata. Binary family names identify candidates, but do not prove supported shapes or performance; follow the wrapper and metadata that select an object.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files (10 more in `git log e9995854a..3d4c106a1` on these files):

- 2026-12-15 — [ASM] [Bugfix] Order the LDS reloads and Q reads before KV loads in asm MLA a8w8 qseqlen4 decode ([#9329](https://github.com/ROCm/aiter/pull/9329))
- 2026-12-03 — [ASM] [Bugfix] Guard MoE stage1 LDS reuse and short-K prefetch ([#9042](https://github.com/ROCm/aiter/pull/9042))
- 2026-11-25 — [ASM] [Bugfix] Make the bf16 and a4w4 ASM GEMMs exact past 4 GiB ([#7883](https://github.com/ROCm/aiter/pull/7883))
- 2026-11-09 — [ASM] [HIP] perf(pa): update gfx950 unified MTP code objects ([#7371](https://github.com/ROCm/aiter/pull/7371))
- 2026-11-06 — [Triton/Gluon] [ASM] [HIP] MHAv4 per-row block-sparse geometry, LSE and ragged KV on gfx950 ([#6575](https://github.com/ROCm/aiter/pull/6575))
- 2026-11-02 — [ASM] [HIP] [JIT] [Perf] [Hardware][MI300X] Delayed mHC seam for gfx942 (mhc_fused_post_pre_delayed) ([#6171](https://github.com/ROCm/aiter/pull/6171))
- 2026-10-30 — [ASM] Fix for num_local_tokens ([#7110](https://github.com/ROCm/aiter/pull/7110))
- 2026-10-29 — [ASM] [HIP] feat(pa): add opt-in prefix-budget metadata planner ([#6815](https://github.com/ROCm/aiter/pull/6815))
- 2026-10-27 — [ASM] [HIP] [CK] Tune Qwen3.8 mxfp4 con 32 and 64 with emsort asm ([#6025](https://github.com/ROCm/aiter/pull/6025))
- 2026-10-23 — [ASM] [HIP] Align persistent workgroup count for fmoe kernels that remap across XCDs ([#6694](https://github.com/ROCm/aiter/pull/6694))
- 2026-10-22 — [ASM] Restore gfx950 PA 2TG vector loads ([#6826](https://github.com/ROCm/aiter/pull/6826))
- 2026-10-22 — [ASM] [HIP] Fix wrong results in gfx942 fp8 persistent / blockscale fused-MoE dispatch ([#6639](https://github.com/ROCm/aiter/pull/6639))

## Assembly code objects

Shipped binaries; tile and dispatch metadata sit beside them (CSV/JSON). Count = files at the pin.

- [`hsa/gfx1250/pa_decode_bf16`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx1250/pa_decode_bf16) — 8 files
- [`hsa/gfx942`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx942) — 1555 files
- [`hsa/gfx942/pa`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx942/pa) — 57 files
- [`hsa/gfx950/pa`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx950/pa) — 88 files

## Tests and benchmarks

- [`op_tests/cpp/test_pa_decode_gluon_aot.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/cpp/test_pa_decode_gluon_aot.py)
- [`op_tests/test_flydsl_pa_decode.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_pa_decode.py)
- [`op_tests/test_pa_decode_bf16_asm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_pa_decode_bf16_asm.py)
- [`op_tests/triton_tests/attention/test_pa_decode.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_pa_decode.py)
