---
title: "Splitk streamk gemm: AITER flydsl"
kind: implementation_knowledge
operator: splitk_streamk_gemm
backend: flydsl
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Splitk streamk gemm — AITER flydsl

Entry points in this family have distinct input, layout and numerical contracts. Read the wrapper and its reference before choosing a replacement.

FlyDSL wrappers compile and cache specialized builders. The builder, layout helpers and wrapper arguments jointly define the implementation. Separate first-use compilation from steady-state timing.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-11-22 — [FlyDSL] [gfx1250] Compute GEMMs: cluster_m as a launch argument, DSv4.1 Flash prefill rows ([#7868](https://github.com/ROCm/aiter/pull/7868))
- 2026-10-27 — [FlyDSL] Tdm new interface refactor: make_tdm_atom -> make_tile_tdm_atom ([#6718](https://github.com/ROCm/aiter/pull/6718))
- 2026-10-25 — [HIP] [FlyDSL] [JIT] [gfx1250] Add MXFP4 a4w4 GEMM with tuned DSR1 configs ([#6621](https://github.com/ROCm/aiter/pull/6621))

## Files and entry points

- [`aiter/ops/flydsl/kernels/gemm_a8w8_splitk_reduce_gfx1250.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/gemm_a8w8_splitk_reduce_gfx1250.py) — Split-K partial reduction epilogue for the gfx1250 a8w8 preshuffle GEMM.
  `compile_gemm_a8w8_splitk_reduce`
- [`aiter/ops/flydsl/kernels/splitk_epilogue.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/splitk_epilogue.py) — One-stage split-K epilogue: last arriving split reduces the fp32 partials.
  `pairwise_sum`, `reduce_thread_split`, `splitk_reduce_epilogue`, `_semaphore_addr`
- [`aiter/ops/flydsl/kernels/splitk_fused_epilogue_gfx1250.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/splitk_fused_epilogue_gfx1250.py) · *changed* — Fused split-K reduction shared by the K-split workgroups in one cluster.
  `emit_fused_splitk_epilogue`

## Tests and benchmarks

- [`op_tests/tuning_tests/test_asm_splitk_guard.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/tuning_tests/test_asm_splitk_guard.py)

## Older notes

[GEAK implementation notes](flydsl.md) — dated; check their source revision before reusing a claim.
