---
title: "Batched matrix multiplication: AITER aiter"
kind: implementation_knowledge
operator: batched_gemm
backend: aiter
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Batched matrix multiplication — AITER aiter

Batch strides and batch size affect dispatch as well as M/N/K. A batch axis can expose parallelism that a single small GEMM lacks. Quantized variants add per-batch, per-token or block scale layouts.

This page describes AITER public wrappers and dispatch. AITER is the implementation provider; inspect the called Triton, Gluon, FlyDSL, HIP, CK, ASM or OPUS path before attributing performance to a backend.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-12-15 — [FlyDSL] [gfx1250] Fused MXFP8 BMM: use the tuned row's kernel when its epilogue can serve it ([#9232](https://github.com/ROCm/aiter/pull/9232))
- 2026-12-07 — [FlyDSL] AOT warmup instead of prebuild: warm a tuned GEMM shape up on its first lookup ([#9125](https://github.com/ROCm/aiter/pull/9125))
- 2026-12-03 — [HIP] [FlyDSL] [Perf] gfx950: 4-wave MXFP8 for DSv4.1 32x32 dense and batched wo_a GEMMs ([#8975](https://github.com/ROCm/aiter/pull/8975))
- 2026-12-03 — Return an empty result for a zero batch/row count in batched GEMMs ([#8996](https://github.com/ROCm/aiter/pull/8996))
- 2026-11-19 — [FlyDSL] [gfx950] flydsl batched mxfp8 GEMM: optional fused mxfp8 quant epilogue ([#8101](https://github.com/ROCm/aiter/pull/8101))
- 2026-11-11 — [RFC #7240] Route the DeepSeek V4.1 op surface: seven contracts ([#7728](https://github.com/ROCm/aiter/pull/7728))
- 2026-11-11 — [FlyDSL] [gfx1250] flydsl batched mxfp8 GEMM: optional fused mxfp8 quant epilogue ([#7178](https://github.com/ROCm/aiter/pull/7178))
- 2026-10-27 — [HIP] [OPUS] [FlyDSL] gfx950 MXFP8 bmm: 1x32 weight scales, grouped XCD order, MiniMax-M3 configs ([#6060](https://github.com/ROCm/aiter/pull/6060))
- 2026-10-27 — [HIP] [CK] [OPUS] OPUS global kid to local kid ([#6937](https://github.com/ROCm/aiter/pull/6937))
- 2026-10-25 — [FlyDSL] [gfx1250] Batched mxfp8_32 GEMM with 32x32 weight scales and K tails ([#6864](https://github.com/ROCm/aiter/pull/6864))

## Files and entry points

- [`aiter/ops/batched_gemm_op_a8w8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/batched_gemm_op_a8w8.py) · *changed* — Exact tuned row for this shape and weight-scale block, else one at a padded M; None when no level hits.
  `gen_batched_gemm_a8w8_fake_tensors`, `batched_gemm_a8w8`, `compute_batched_gemm_SplitK`, `get_CKBatchedGEMM_config`, `batched_gemm_a8w8_CK`, `lookup_mxscale_bmm_config`, `batched_gemm_a8w8_mxscale`, `batched_gemm_a8w8_mxscale_bpreshuffle_fused_quant` +15
- [`aiter/ops/batched_gemm_op_bf16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/batched_gemm_op_bf16.py) · *changed*
  `gen_batched_gemm_bf16_tune_fake_tensor`, `batched_gemm_bf16`, `compute_batched_gemm_SplitK`, `get_CKBatchedGEMM_config`, `batched_gemm_bf16_CK`, `batched_gemm_bf16_tune`

## Tuned configs

Tuning choices read by the matching wrapper, not proof of a gain. Per-shape files override DEFAULT.

- [`aiter/configs`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/configs) — 413 files
- [`aiter/configs/model_configs`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/configs/model_configs) — 351 files

## Tests and benchmarks

- [`op_tests/op_benchmarks/triton/bench_batched_gemm_a16wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_batched_gemm_a16wfp4.py)
- [`op_tests/op_benchmarks/triton/bench_batched_gemm_a8w8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_batched_gemm_a8w8.py)
- [`op_tests/test_batched_gemm_a8w8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_batched_gemm_a8w8.py)
- [`op_tests/test_batched_gemm_a8w8_mxscale_bpreshuffle.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_batched_gemm_a8w8_mxscale_bpreshuffle.py)
- [`op_tests/test_batched_gemm_bf16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_batched_gemm_bf16.py)
- [`op_tests/test_flydsl_batched_gemm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_batched_gemm.py)
- [`op_tests/triton_tests/gemm/batched/test_batched_gemm_a16w8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/batched/test_batched_gemm_a16w8.py)
- [`op_tests/triton_tests/gemm/batched/test_batched_gemm_a16wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/batched/test_batched_gemm_a16wfp4.py)
- [`op_tests/triton_tests/gemm/batched/test_batched_gemm_a8w8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/batched/test_batched_gemm_a8w8.py)
- [`op_tests/triton_tests/gemm/batched/test_batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/batched/test_batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant.py)
- [`op_tests/triton_tests/gemm/batched/test_batched_gemm_afp4wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/batched/test_batched_gemm_afp4wfp4.py)
- [`op_tests/triton_tests/gemm/batched/test_batched_gemm_bf16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/batched/test_batched_gemm_bf16.py)

## Older notes

[GEAK implementation notes](aiter.md) — dated; check their source revision before reusing a claim.
