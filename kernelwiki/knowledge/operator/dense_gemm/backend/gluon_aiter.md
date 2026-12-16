---
title: "Dense matrix multiplication: AITER gluon"
kind: implementation_knowledge
operator: dense_gemm
backend: gluon
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Dense matrix multiplication — AITER gluon

Separate the arithmetic kernel from weight preparation and dispatch. Compare tiles at the actual M/N/K, strides, output type and weight layout. Small M often needs a different grid or split-K policy from prefill.

Gluon code exposes layouts and asynchronous data movement explicitly. Keep architecture-specific layouts, buffer counts and synchronization tied to the selected implementation; a similarly named Triton wrapper may select Gluon only for particular conditions.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-11-27 — [Triton/Gluon] [gfx1250] Add fused BF16 BMM with NVFP4 MLA query quan… ([#8480](https://github.com/ROCm/aiter/pull/8480))
- 2026-11-11 — [Triton/Gluon] [gfx1250] gemm_a16w16: GPT-OSS decode buckets retuned with rotating weights; LM-head files ([#7289](https://github.com/ROCm/aiter/pull/7289))
- 2026-11-05 — Fix the hardcoded die and CU counts in the Triton kernels ([#5505](https://github.com/ROCm/aiter/pull/5505))

## Files and entry points

- [`aiter/ops/triton/_gluon_kernels/gfx1250/gemm/basic/gemm_a16w16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx1250/gemm/basic/gemm_a16w16.py) · *changed* — Blocked layout for the compute_bound kernel's coalesced register store: 16-byte vectors along N.
  `create_store_layout`, `create_shared_layouts`, `create_wmma_layouts`, `_pad_interval`, `_gemm_a16w16_bandwidth_bound_kernel`, `_store_tile_from_registers`, `_gemm_a16w16_compute_bound_kernel`
- [`aiter/ops/triton/_gluon_kernels/gfx1250/gemm/basic/gemm_a16w16_persistent.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx1250/gemm/basic/gemm_a16w16_persistent.py) · *changed* — Gluon persistent Triton GEMM.
  `gemm_a16w16_persistent_kernel_`, `gemm_a16w16_persistent_compute_bound_kernel_`

## Tuned configs

Tuning choices read by the matching wrapper, not proof of a gain. Per-shape files override DEFAULT.

- [`aiter/ops/triton/configs/gfx1250/gluon/gemm/gemm_a16w16`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/gluon/gemm/gemm_a16w16) — 70 files
- [`aiter/ops/triton/configs/gfx1250/gluon/gemm/gemm_a16w16_persistent`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/gluon/gemm/gemm_a16w16_persistent) — 10 files

## Tests and benchmarks

- [`op_tests/flydsl_tests/test_gemm_a16w16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/flydsl_tests/test_gemm_a16w16.py)
- [`op_tests/test_deepgemm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_deepgemm.py)
- [`op_tests/test_f4gemm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_f4gemm.py)
- [`op_tests/test_flydsl_hgemm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_hgemm.py)

## Older notes

[GEAK implementation notes](gluon.md) — dated; check their source revision before reusing a claim.
