---
title: "Scaled and mixed-precision GEMM: AITER gluon"
kind: implementation_knowledge
operator: scaled_quant_gemm
backend: gluon
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Scaled and mixed-precision GEMM — AITER gluon

The quantization format, scale granularity and scale layout are part of the operator contract. Follow the wrapper from logical K to packed storage K and from source weights to the kernel-specific preshuffle.

Gluon code exposes layouts and asynchronous data movement explicitly. Keep architecture-specific layouts, buffer counts and synchronization tied to the selected implementation; a similarly named Triton wrapper may select Gluon only for particular conditions.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-11-23 — [Triton/Gluon] [JIT] gfx1250-strict enablment fixes ([#7767](https://github.com/ROCm/aiter/pull/7767))
- 2026-11-13 — [Triton/Gluon] GEMM: compute GRID_MN at runtime instead of as a constexpr ([#7591](https://github.com/ROCm/aiter/pull/7591))
- 2026-11-05 — Fix the hardcoded die and CU counts in the Triton kernels ([#5505](https://github.com/ROCm/aiter/pull/5505))

## Files and entry points

- [`aiter/ops/triton/_gluon_kernels/gfx1250/gemm/basic/gemm_a8w8_blockscale.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx1250/gemm/basic/gemm_a8w8_blockscale.py) — Unshuffle preshuffled weight tile in shared memory.
  `depreshuffle_b`, `_gemm_a8w8_blockscale_bandwidth_bound_kernel`, `_gemm_a8w8_blockscale_compute_bound_kernel`, `_gemm_a8w8_blockscale_preshuffle_bandwidth_bound_kernel`, `_gemm_a8w8_blockscale_preshuffle_compute_bound_kernel`
- [`aiter/ops/triton/_gluon_kernels/gfx1250/gemm/basic/gemm_mxfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx1250/gemm/basic/gemm_mxfp4.py) · *changed*
  `cluster_shape`, `get_gemm_afp4wfp4_preshuffle_layouts`, `depreshuffle_scales`, `depreshuffle_b_raw_to_kn`, `gemm_mxfp4_preshuffle_gfx1250`, `_fp4_wmma_m`, `_build_gemm_afp4wfp4_preshuffle_layouts`, `_issue_tdm_stage`
- [`aiter/ops/triton/_gluon_kernels/gfx1250/gemm/basic/gemm_mxfp8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx1250/gemm/basic/gemm_mxfp8.py) — Pure-python ``make_cga_layout([m, n], [m, n], [0, 1])``.
  `cga_bases`, `cga_drop_k`, `cga_swap`, `cga_bcast`, `cga_flat`, `make_wmma_layout`, `depreshuffle_b`, `_load_scale_tile` +5
- [`aiter/ops/triton/_gluon_kernels/gfx950/gemm/basic/gemm_a8w8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx950/gemm/basic/gemm_a8w8.py) · *changed* — Gluon INT8/FP8 GEMM kernels for gfx950.
  `_gemm_a8w8_kernel`, `_gemm_a8w8_preshuffled_kernel`
- [`aiter/ops/triton/_gluon_kernels/gfx950/gemm/basic/gemm_a8w8_blockscale.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx950/gemm/basic/gemm_a8w8_blockscale.py) · *changed* — Gluon FP8 block-scale GEMM kernels for gfx950.
  `_is_supported_tile`, `_linear_a_reg`, `_linear_a_lane`, `_linear_a_warp`, `_linear_b_reg`, `_linear_b_lane`, `_linear_b_warp`, `_shared_a_bases` +6
- [`aiter/ops/triton/_gluon_kernels/gfx950/gemm/basic/gemm_afp4wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx950/gemm/basic/gemm_afp4wfp4.py) · *changed* — Gluon MXFP4 GEMM kernel for gfx950.
  `_gemm_afp4wfp4_kernel`

## Tuned configs

Tuning choices read by the matching wrapper, not proof of a gain. Per-shape files override DEFAULT.

- [`aiter/ops/triton/configs/gfx1250/gluon/gemm/gemm_a8w8_blockscale`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/gluon/gemm/gemm_a8w8_blockscale) — 21 files
- [`aiter/ops/triton/configs/gfx1250/gluon/gemm/gemm_a8w8_blockscale_preshuffled`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/gluon/gemm/gemm_a8w8_blockscale_preshuffled) — 35 files
- [`aiter/ops/triton/configs/gfx1250/gluon/gemm/gemm_afp4wfp4_preshuffled`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/gluon/gemm/gemm_afp4wfp4_preshuffled) — 44 files
- [`aiter/ops/triton/configs/gfx1250/gluon/gemm/gemm_afp8wfp8_preshuffled`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/gluon/gemm/gemm_afp8wfp8_preshuffled) — 11 files
- [`aiter/ops/triton/configs/gfx950/gluon/gemm/gemm_a8w8`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/gluon/gemm/gemm_a8w8)
- [`aiter/ops/triton/configs/gfx950/gluon/gemm/gemm_a8w8_blockscale`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/gluon/gemm/gemm_a8w8_blockscale) — 7 files
- [`aiter/ops/triton/configs/gfx950/gluon/gemm/gemm_afp4wfp4`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/gluon/gemm/gemm_afp4wfp4)

## Tests and benchmarks

- [`op_tests/op_benchmarks/triton/bench_gemm_a16w8_blockscale.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_gemm_a16w8_blockscale.py)
- [`op_tests/op_benchmarks/triton/bench_gemm_a8w8_blockscale.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_gemm_a8w8_blockscale.py)
- [`op_tests/op_benchmarks/triton/bench_gemm_afp4wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_gemm_afp4wfp4.py)
- [`op_tests/test_gemm_a8w8_blockscale.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_gemm_a8w8_blockscale.py)
- [`op_tests/test_gemm_a8w8_blockscale_cktile_aq_rowmajor.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_gemm_a8w8_blockscale_cktile_aq_rowmajor.py)
- [`op_tests/test_gemm_a8w8_blockscale_fallback.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_gemm_a8w8_blockscale_fallback.py)
- [`op_tests/triton_tests/gemm/basic/test_gemm_a16w8_blockscale.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/basic/test_gemm_a16w8_blockscale.py)
- [`op_tests/triton_tests/gemm/basic/test_gemm_a8w8_blockscale.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/basic/test_gemm_a8w8_blockscale.py)
- [`op_tests/triton_tests/gemm/basic/test_gemm_afp4wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/basic/test_gemm_afp4wfp4.py)
- [`op_tests/tuning_tests/test_gemm_a8w8_blockscale_cktile_instances.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/tuning_tests/test_gemm_a8w8_blockscale_cktile_instances.py)

## Older notes

[GEAK implementation notes](gluon.md) — dated; check their source revision before reusing a claim.
