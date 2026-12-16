---
title: "Batched matrix multiplication: AITER flydsl"
kind: implementation_knowledge
operator: batched_gemm
backend: flydsl
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Batched matrix multiplication — AITER flydsl

Batch strides and batch size affect dispatch as well as M/N/K. A batch axis can expose parallelism that a single small GEMM lacks. Quantized variants add per-batch, per-token or block scale layouts.

FlyDSL wrappers compile and cache specialized builders. The builder, layout helpers and wrapper arguments jointly define the implementation. Separate first-use compilation from steady-state timing.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files (9 more in `git log e9995854a..3d4c106a1` on these files):

- 2026-12-15 — [FlyDSL] [AOT] Move the AOT runtime modules from aiter/ops/flydsl to aiter/aot/flydsl ([#9671](https://github.com/ROCm/aiter/pull/9671))
- 2026-12-10 — [FlyDSL] [Perf] gfx950: K-wave MXFP8 decode GEMM and persistent bmm for DSv4.1 decode ([#9221](https://github.com/ROCm/aiter/pull/9221))
- 2026-12-03 — [HIP] [FlyDSL] [Perf] gfx950: 4-wave MXFP8 for DSv4.1 32x32 dense and batched wo_a GEMMs ([#8975](https://github.com/ROCm/aiter/pull/8975))
- 2026-11-26 — [FlyDSL] Launch the planner, GDN, conv3d, FP8 attention and MegaMoE launchers through the AOT cache ([#8600](https://github.com/ROCm/aiter/pull/8600))
- 2026-11-25 — [FlyDSL] Fix issue 7967:mm_a8w8_mxscale_gfx950: support a K of 32 mod 64 (DeepSeek-V4.1 shared-expert down projection at TP8, K = 288) ([#8636](https://github.com/ROCm/aiter/pull/8636))
- 2026-11-20 — [FlyDSL] Gfx950/dsv41 flydsl mxfp8 perf optimization ([#8296](https://github.com/ROCm/aiter/pull/8296))
- 2026-11-19 — [FlyDSL] [gfx950] flydsl batched mxfp8 GEMM: optional fused mxfp8 quant epilogue ([#8101](https://github.com/ROCm/aiter/pull/8101))
- 2026-11-05 — [FlyDSL] Add flyc.compile to skills. and cache HERD host launches ([#7271](https://github.com/ROCm/aiter/pull/7271))
- 2026-10-27 — [HIP] [OPUS] [FlyDSL] gfx950 MXFP8 bmm: 1x32 weight scales, grouped XCD order, MiniMax-M3 configs ([#6060](https://github.com/ROCm/aiter/pull/6060))
- 2026-10-27 — [FlyDSL] Tdm new interface refactor: make_tdm_atom -> make_tile_tdm_atom ([#6718](https://github.com/ROCm/aiter/pull/6718))
- 2026-10-27 — [FlyDSL] Cache compiled FlyDSL launchers on host paths ([#6946](https://github.com/ROCm/aiter/pull/6946))
- 2026-10-25 — [FlyDSL] [gfx1250] Batched mxfp8_32 GEMM with 32x32 weight scales and K tails ([#6864](https://github.com/ROCm/aiter/pull/6864))

## Files and entry points

- [`aiter/ops/flydsl/batched_gemm_a8w8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/batched_gemm_a8w8.py) · *changed* — FlyDSL batched mxfp8 GEMM on a (16, 16)-preshuffled weight, on whichever arch has a kernel for the operands' w_scale block.
  `bmm_a8w8_mxfp8_supported`, `bmm_a8w8_mxfp8_fused_quant_supported`, `run_bmm_a8w8_mxfp8`, `_runner`
- [`aiter/ops/flydsl/batched_gemm_a8w8_gfx1250.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/batched_gemm_a8w8_gfx1250.py) · *changed* — gfx1250 strided-batched mxfp8 GEMMs: mxfp8_128 and mxfp8_32.
  `parse_bmm_kernel_name`, `parse_bmm_mx32_kernel_name`, `bmm_kernel_name`, `preload_lds_bytes`, `bmm_mx32_kernel_name`, `mx32_lds_bytes`, `bmm_candidates`, `pick_bmm_kernel_name` +12
- [`aiter/ops/flydsl/batched_gemm_a8w8_gfx950.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/batched_gemm_a8w8_gfx950.py) · *changed* — gfx950 strided-batched mxfp8 GEMM with 32- or 128-wide e8m0 blocks.
  `kernarg_preload`, `parse_bmm_kernel_name`, `bmm_kernel_name`, `bmm_config_runs`, `pick_bmm_kernel_name`, `bmm_candidate_names`, `compile_bmm_a8w8_mxfp8_gfx950`, `run_bmm_a8w8_mxfp8_gfx950` +16
- [`aiter/ops/flydsl/batched_gemm_mxfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/batched_gemm_mxfp4.py) · *changed* — Strided-batched a8w4 (MXFP8 A x MXFP4 B) preshuffle GEMM on gfx1250: out[b] = dequant(x[b]) @ dequant(w[b]).T, per-1x32 e8m0 scales folded into the wave32 WMMA.
  `preshuffle_a8w4_weight_mbn`, `quant_act_mxfp8_mbn`, `flydsl_batched_gemm_a8w4_v2`
- [`aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/bmm_a8w8_mxscale_gfx950.py) · *changed* — MXFP8 strided-batched GEMM on gfx950 with E8M0 block scales.
  `bmm_config_name`, `xcd_swizzle_runs`, `check_bmm_config`, `launch_bmm_a8w8_mxscale`, `_LdsLayout`, `_lds_layout`, `_padded_k`, `_persist_c_off` +2
- [`aiter/ops/flydsl/kernels/mxfp4_preshuffle_batched_gemm_gfx1250_tdm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mxfp4_preshuffle_batched_gemm_gfx1250_tdm.py) · *changed* — Strided-batched A8W4 (MXFP8 E4M3 A x MXFP4 B) preshuffle GEMM for gfx1250
  `launch_gemm_a8w4_tdm`

## Tests and benchmarks

- [`op_tests/op_benchmarks/triton/bench_batched_gemm_a16wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_batched_gemm_a16wfp4.py)
- [`op_tests/test_batched_gemm_a8w8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_batched_gemm_a8w8.py)
- [`op_tests/test_batched_gemm_a8w8_mxscale_bpreshuffle.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_batched_gemm_a8w8_mxscale_bpreshuffle.py)
- [`op_tests/test_batched_gemm_bf16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_batched_gemm_bf16.py)
- [`op_tests/test_flydsl_batched_gemm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_batched_gemm.py)
- [`op_tests/triton_tests/fusions/test_fused_bmm_rope_kv_cache.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/fusions/test_fused_bmm_rope_kv_cache.py)
- [`op_tests/triton_tests/gemm/batched/test_batched_gemm_a16w8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/batched/test_batched_gemm_a16w8.py)
- [`op_tests/triton_tests/gemm/batched/test_batched_gemm_a16wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/batched/test_batched_gemm_a16wfp4.py)
- [`op_tests/triton_tests/gemm/batched/test_batched_gemm_a8w8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/batched/test_batched_gemm_a8w8.py)
- [`op_tests/triton_tests/gemm/batched/test_batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/batched/test_batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant.py)
- [`op_tests/triton_tests/gemm/batched/test_batched_gemm_afp4wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/batched/test_batched_gemm_afp4wfp4.py)
- [`op_tests/triton_tests/gemm/batched/test_batched_gemm_bf16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/batched/test_batched_gemm_bf16.py)
