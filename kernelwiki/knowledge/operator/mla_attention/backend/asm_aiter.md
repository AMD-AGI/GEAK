---
title: "Multi-head latent attention: AITER asm"
kind: implementation_knowledge
operator: mla_attention
backend: asm
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Multi-head latent attention — AITER asm

MLA combines latent KV storage with non-positional and positional query/key components. Cache representation and projection placement can move substantial work between GEMM and attention.

AITER ships architecture-specific code objects and dispatch metadata. Binary family names identify candidates, but do not prove supported shapes or performance; follow the wrapper and metadata that select an object.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files (6 more in `git log e9995854a..3d4c106a1` on these files):

- 2026-12-15 — [ASM] [Bugfix] Order the LDS reloads and Q reads before KV loads in asm MLA a8w8 qseqlen4 decode ([#9329](https://github.com/ROCm/aiter/pull/9329))
- 2026-12-11 — [ASM] [Bugfix] gfx950 MLA a16w16 qh8 qseqlen2: synchronize the exchange tile, Q copy and output staging in LDS ([#9487](https://github.com/ROCm/aiter/pull/9487))
- 2026-12-10 — [ASM] [Bugfix] gfx950 MLA a8w8 qh32 qseqlen1 ps: barriers around LDS reuse in the main loop and epilogue ([#9518](https://github.com/ROCm/aiter/pull/9518))
- 2026-11-15 — [ASM] Fix MLA PS mode nan error for kv page0 has nan data and the LTD OOB read page0 data ([#7872](https://github.com/ROCm/aiter/pull/7872))
- 2026-11-13 — [ASM] [HIP] Walk prefix and extend as one tile stream in gfx950 MLA sparse prefill ([#7897](https://github.com/ROCm/aiter/pull/7897))
- 2026-11-10 — [ASM] Fix LDS race in gfx950 FP8 QH16 qseqlen1 MLA decode ([#7617](https://github.com/ROCm/aiter/pull/7617))
- 2026-11-10 — [ASM] Fix LDS races in gfx950 FP8 QH16 qseqlen1 persistent MLA decode ([#7622](https://github.com/ROCm/aiter/pull/7622))
- 2026-11-07 — [ASM] Fix LDS race between V reads and R re-layout in gfx950 BF16 QH3… ([#7574](https://github.com/ROCm/aiter/pull/7574))
- 2026-11-05 — [ASM] Fix KV addressing, mask scratch and empty splits in gfx950 BF16 32-head MLA ([#6578](https://github.com/ROCm/aiter/pull/6578))
- 2026-11-04 — [ASM] [HIP] [JIT] Clamp bf16 MLA decode kv_indices and move gfx950 kernels to opus/gfx950/ ([#7395](https://github.com/ROCm/aiter/pull/7395))
- 2026-11-02 — [ASM] [HIP] [OPUS] Add gfx950 MLA v4.1 a8w4 prefill kernels for an NVFP4 prefix KV ([#7124](https://github.com/ROCm/aiter/pull/7124))
- 2026-10-26 — [ASM] [HIP] [OPUS] Add gfx950 MLA v4.1 and split-K for the opus MLA sparse prefill and move it to ctypes ([#6675](https://github.com/ROCm/aiter/pull/6675))

## Files and entry points

- [`aiter/ops/asm/mla_decode_v4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/asm/mla_decode_v4.py) · *changed* — Pure-Python launcher for the v4 MLA decode ``.co`` kernels.
  `MlaV4KernelArgsPreload`, `MlaV4KernelArgsLegacy`, `MlaV4PsKernelArgs`, `mla_decode_v4_asm_eager`, `mla_decode_v4_ps_asm_eager`, `mla_v4_fused_slot_f32`, `is_mla_v4_fused_eligible`, `mla_decode_v4_fused_asm_gfx1250_eager` +10

## Assembly code objects

Shipped binaries; tile and dispatch metadata sit beside them (CSV/JSON). Count = files at the pin.

- [`hsa/gfx1250/mla`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx1250/mla) — 14 files
- [`hsa/gfx1250/mla_dsl`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx1250/mla_dsl) — 13 files
- [`hsa/gfx1250/mla_v4`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx1250/mla_v4) — 7 files
- [`hsa/gfx942/mla`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx942/mla) — 29 files
- [`hsa/gfx950/mla`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx950/mla) — 92 files
- [`hsa/gfx950/mla_opus`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx950/mla_opus) — 9 files
- [`hsa/gfx950/mla_v4`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/hsa/gfx950/mla_v4) — 3 files

## Tests and benchmarks

- [`op_tests/test_concat_cache_mla.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_concat_cache_mla.py)
- [`op_tests/test_concat_cache_mla_seg.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_concat_cache_mla_seg.py)
- [`op_tests/test_flydsl_mla_reduce.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_mla_reduce.py)
- [`op_tests/test_mla.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla.py)
- [`op_tests/test_mla_decode_gate.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_decode_gate.py)
- [`op_tests/test_mla_decode_pagesize64.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_decode_pagesize64.py)
- [`op_tests/test_mla_flydsl.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_flydsl.py)
- [`op_tests/test_mla_ltx.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_ltx.py)
- [`op_tests/test_mla_persistent.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_persistent.py)
- [`op_tests/test_mla_persistent_round_robin.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_persistent_round_robin.py)
- [`op_tests/test_mla_prefill_ps.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_prefill_ps.py)
- [`op_tests/test_mla_reduce.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_reduce.py)
