---
title: "Prefill and full attention: AITER asm"
kind: implementation_knowledge
operator: attention_prefill_fmha
backend: asm
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Prefill and full attention — AITER asm

Tiled attention interleaves QK products, online softmax and probability-value products. Inference paths require the correct causal or variable-length mask, head layout and KV-cache contract. Use forward entry points with dropout disabled.

AITER ships architecture-specific code objects and dispatch metadata. Binary family names identify candidates, but do not prove supported shapes or performance; follow the wrapper and metadata that select an object.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files (14 more in `git log e9995854a..3d4c106a1` on these files):

- 2026-11-26 — [ASM] MHAv4 gfx942 parity ([#7394](https://github.com/ROCm/aiter/pull/7394))
- 2026-11-25 — [ASM] mha_v4: hd128 FP6-P kernels keep the largest weight of a P block ([#8445](https://github.com/ROCm/aiter/pull/8445))
- 2026-11-24 — [ASM] mha_v4: hd128 BF16 and BF16-FP8 kernels relabel work-groups per XCD ([#8434](https://github.com/ROCm/aiter/pull/8434))
- 2026-11-19 — [ASM] [HIP] fmha_v4: gfx950 BF16 hd256 THD forward (cu_seqlens), causal and non-causal ([#8067](https://github.com/ROCm/aiter/pull/8067))
- 2026-11-17 — [ASM] Mha v4: gfx950 hd256 BF16 kernel ([#7939](https://github.com/ROCm/aiter/pull/7939))
- 2026-11-16 — [ASM] [HIP] Mha v4: gfx950 hd256 MXFP8 kernel ([#7756](https://github.com/ROCm/aiter/pull/7756))
- 2026-11-13 — [ASM] [HIP] Sol-Attn: gfx950 kernels ([#7794](https://github.com/ROCm/aiter/pull/7794))
- 2026-11-13 — [ASM] Mha v4: shorter gfx950 hd128/hd256 prologue ([#7758](https://github.com/ROCm/aiter/pull/7758))
- 2026-11-09 — [ASM] [HIP] perf(pa): update gfx950 unified MTP code objects ([#7371](https://github.com/ROCm/aiter/pull/7371))
- 2026-11-06 — [Triton/Gluon] [ASM] [HIP] MHAv4 per-row block-sparse geometry, LSE and ragged KV on gfx950 ([#6575](https://github.com/ROCm/aiter/pull/6575))
- 2026-11-03 — [ASM] [HIP] Mha v4: gfx950 hd256 mxfp4/6 kernels with per-batch seqlens_k ([#7173](https://github.com/ROCm/aiter/pull/7173))
- 2026-10-28 — [ASM] [HIP] Mha v4: LSE on sorted-sparse, kernel race fixes, gfx950 refresh ([#6841](https://github.com/ROCm/aiter/pull/6841))

## Assembly code objects

Shipped binaries; tile and dispatch metadata sit beside them (CSV/JSON). Count = files at the pin.

- [`hsa/gfx1250/fmha_fwd_bf16`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx1250/fmha_fwd_bf16) — 7 files
- [`hsa/gfx1250/fmha_fwd_bf16_varlen`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx1250/fmha_fwd_bf16_varlen) — 9 files
- [`hsa/gfx1250/fmha_fwd_mxfp8`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx1250/fmha_fwd_mxfp8) — 3 files
- [`hsa/gfx942/fmha_v3_fwd`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx942/fmha_v3_fwd) — 57 files
- [`hsa/gfx942/fmha_v3_fwd/MI300`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx942/fmha_v3_fwd/MI300) — 28 files
- [`hsa/gfx942/fmha_v3_fwd/MI308`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx942/fmha_v3_fwd/MI308) — 28 files
- [`hsa/gfx942/fmha_v4_fwd`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx942/fmha_v4_fwd) — 21 files
- [`hsa/gfx942/fmha_v4_fwd/MI300`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx942/fmha_v4_fwd/MI300) — 20 files
- [`hsa/gfx950/fmha_v3_fwd`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx950/fmha_v3_fwd) — 22 files
- [`hsa/gfx950/fmha_v4_fwd`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx950/fmha_v4_fwd) — 60 files
- [`hsa/gfx950/reduce`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx950/reduce) — 5 files

## Tests and benchmarks

- [`op_tests/cpp/mha/compile.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/cpp/mha/compile.py)
- [`op_tests/test_flydsl_fmha.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_fmha.py)
- [`op_tests/test_fmha_fwd_mxfp8_asm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_fmha_fwd_mxfp8_asm.py)
- [`op_tests/test_fmha_fwd_with_sink_asm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_fmha_fwd_with_sink_asm.py)

## Older notes

[GEAK implementation notes](asm.md) — dated; check their source revision before reusing a claim.
