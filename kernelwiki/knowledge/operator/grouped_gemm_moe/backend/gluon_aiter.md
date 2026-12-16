---
title: "Grouped GEMM and MoE expert computation: AITER gluon"
kind: implementation_knowledge
operator: grouped_gemm_moe
backend: gluon
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Grouped GEMM and MoE expert computation — AITER gluon

MoE execution couples token/expert sorting with gate/up projection, activation and down projection. The row distribution per expert, top-k, padded block count and placement of routing weights affect both work and correctness.

Gluon code exposes layouts and asynchronous data movement explicitly. Keep architecture-specific layouts, buffer counts and synchronization tied to the selected implementation; a similarly named Triton wrapper may select Gluon only for particular conditions.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-11-23 — [Triton/Gluon] [JIT] gfx1250-strict enablment fixes ([#7767](https://github.com/ROCm/aiter/pull/7767))
- 2026-11-16 — [Triton/Gluon] [Bugfix] gfx1250 a8w4 MoE decode: store the output tile from registers, not LDS + TDM store ([#7202](https://github.com/ROCm/aiter/pull/7202))
- 2026-10-22 — [Triton/Gluon] [FlyDSL] fix cuda and dtype assignments in triton UTs ([#6783](https://github.com/ROCm/aiter/pull/6783))
- 2026-10-22 — [Triton/Gluon] fix(gfx950): add compat shim for get_scaled_upcast_fp4_scale_layout on upstream Triton ([#6773](https://github.com/ROCm/aiter/pull/6773))

Moved: `op_tests/op_benchmarks/triton/bench_moe_gemm_a8w4_cudagraph.py` → `op_tests/op_benchmarks/triton/bench_moe_gemm_a8w4.py`

Removed upstream (no longer listed): `op_tests/op_benchmarks/triton/bench_moe_gemm_a8w4_proton.py`

## Files and entry points

- [`aiter/ops/triton/_gluon_kernels/gfx1250/moe/moe_op_gemm_a16w4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx1250/moe/moe_op_gemm_a16w4.py) · *changed* — Swizzle the program id based on integer XCD_SWIZZLE.
  `matmul_launch_metadata`, `xcd_swizzle`, `unswizzle_mx_scale_gfx1250`, `_moe_gemm_a16w4`
- [`aiter/ops/triton/_gluon_kernels/gfx1250/moe/moe_op_gemm_a4w4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx1250/moe/moe_op_gemm_a4w4.py) · *changed*
  `matmul_launch_metadata`, `get_moe_a4w4_layouts_prefill`, `get_moe_a4w4_layouts_decode`, `unswizzle_scales_gfx1250`, `unshuffle_weights_gfx1250`, `_fp4_wmma_m`, `_moe_gemm_a4w4_prefill`, `_moe_gemm_a4w4_decode`
- [`aiter/ops/triton/_gluon_kernels/gfx1250/moe/moe_op_gemm_a8w4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx1250/moe/moe_op_gemm_a8w4.py) · *changed*
  `matmul_launch_metadata`, `unswizzle_mx_scale_gfx1250`, `unshuffle_weight_gfx1250`, `get_moe_a8w4_layouts`, `_moe_gemm_a8w4_decode_persistent`, `_moe_gemm_a8w4_decode`, `_gather_idx_dtype`, `_build_moe_a8w4_layouts` +1
- [`aiter/ops/triton/_gluon_kernels/gfx1250/moe/reduce.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx1250/moe/reduce.py) — Gluon grouped row-reduce for the gfx1250 MoE scatter-combine (replaces the Triton ``_reduce_grouped``).
  `reduce_grouped_gluon`, `reduce_grouped_gluon_num_warps`
- [`aiter/ops/triton/_gluon_kernels/gfx942/moe/moe_op_gemm_int8_smoothquant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx942/moe/moe_op_gemm_int8_smoothquant.py)
  `_gluon_moe_gemm_int8_smoothquant`
- [`aiter/ops/triton/_gluon_kernels/gfx950/moe/moe_op_gemm_a16w4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx950/moe/moe_op_gemm_a16w4.py) · *changed*
  `matmul_launch_metadata`, `unswizzle_mx_scale_cdna4`, `_moe_gemm_a16w4_swizzle`, `_moe_gemm_a16w4_swizzle_pipelined`

## Tuned configs

Tuning choices read by the matching wrapper, not proof of a gain. Per-shape files override DEFAULT.

- [`aiter/ops/triton/configs/gfx1250/gluon/moe/a4w4`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/gluon/moe/a4w4)
- [`aiter/ops/triton/configs/gfx1250/gluon/moe/a8w4`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/gluon/moe/a8w4)

## Tests and benchmarks

- [`op_tests/op_benchmarks/triton/bench_moe_gemm_a16w4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_moe_gemm_a16w4.py)
- [`op_tests/op_benchmarks/triton/bench_moe_gemm_a8w4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_moe_gemm_a8w4.py)
- [`op_tests/op_benchmarks/triton/bench_moe_gemm_int8_smoothquant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_moe_gemm_int8_smoothquant.py)
- [`op_tests/triton_tests/moe/test_moe_gemm_a16w4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/moe/test_moe_gemm_a16w4.py)
- [`op_tests/triton_tests/moe/test_moe_gemm_a8w4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/moe/test_moe_gemm_a8w4.py)
- [`op_tests/triton_tests/moe/test_moe_gemm_int8_smoothquant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/moe/test_moe_gemm_int8_smoothquant.py)
