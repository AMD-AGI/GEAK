---
title: "Batched matrix multiplication: AITER triton"
kind: implementation_knowledge
operator: batched_gemm
backend: triton
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Batched matrix multiplication — AITER triton

Batch strides and batch size affect dispatch as well as M/N/K. A batch axis can expose parallelism that a single small GEMM lacks. Quantized variants add per-batch, per-token or block scale layouts.

Follow the public Python wrapper into the launchable Triton function. Tune only parameters that reach that launch; architecture-specific JSON and wrapper-derived split counts can override apparent defaults.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-11-24 — [Triton/Gluon] Explicit tl.fma in blockscale GEMM kernels for Triton 3.9 ([#7544](https://github.com/ROCm/aiter/pull/7544))
- 2026-11-16 — [triton][gemm] fused_fp4_bmm_rope: fix the K tail masks when EVEN_K is false ([#4690](https://github.com/ROCm/aiter/pull/4690))
- 2026-11-13 — [Triton/Gluon] GEMM: compute GRID_MN at runtime instead of as a constexpr ([#7591](https://github.com/ROCm/aiter/pull/7591))
- 2026-11-12 — [Triton/Gluon] [gfx1250] batched a16w8/a8w8/bf16: fp8 output + tuned MLA-absorb decode tiles ([#6238](https://github.com/ROCm/aiter/pull/6238))
- 2026-11-03 — [Triton/Gluon] Add Split-K Variant of A8W8 BMM with Fused Reduce Quant ([#6727](https://github.com/ROCm/aiter/pull/6727))
- 2026-11-03 — [Triton/Gluon] [HIP] [OPUS] [AITERKER-209] Add gfx1250-strict architecture plumbing ([#6767](https://github.com/ROCm/aiter/pull/6767))
- 2026-10-31 — [Triton/Gluon] Mask OOB e8m0 scales on the ragged-K path of batched_gemm_afp4wfp4 ([#7047](https://github.com/ROCm/aiter/pull/7047))
- 2026-10-22 — [Bugfix] Compute Triton split-K partial offsets in int64 ([#6758](https://github.com/ROCm/aiter/pull/6758))

## Files and entry points

- [`aiter/ops/triton/fusions/fused_bmm_rope_kv_cache.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/fusions/fused_bmm_rope_kv_cache.py) — Fused FP4 BMM + RoPE + concat + KV-cache write for MLA.
  `set_use_gemm_splitk_bf16`, `fused_fp4_bmm_rope_cat_and_cache_mla`, `fused_fp8_bmm_rope_cat_and_cache_mla`
- [`aiter/ops/triton/gemm/batched/batched_gemm_a16w8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gemm/batched/batched_gemm_a16w8.py) · *changed* — Whether batched_gemm_a16w8 can take (B, M, K) X and (B, N, K) WQ as given.
  `is_batched_gemm_a16w8_supported`, `batched_gemm_a16w8`
- [`aiter/ops/triton/gemm/batched/batched_gemm_a16wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gemm/batched/batched_gemm_a16wfp4.py) — Computes batched matrix multiplication Y[i] = X[i] @ W[i]^T with BF16 activations and FP4 weights.
  `set_use_gemm_splitk_bf16`, `batched_gemm_a16wfp4_fake_tensor`, `batched_gemm_a16wfp4_`, `batched_gemm_a16wfp4`
- [`aiter/ops/triton/gemm/batched/batched_gemm_a8w8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gemm/batched/batched_gemm_a8w8.py) — Computes batched 8 bit matrix multiplication Y[i] = X[i] @ W[i]^T with per-batch scaling.
  `batched_gemm_a8w8`
- [`aiter/ops/triton/gemm/batched/batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gemm/batched/batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant.py) · *changed* — Computes batched 8 bit matrix multiplication Y[i] = X[i] @ W[i]^T with active activation quantization.
  `batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant`, `_is_gluon_available`
- [`aiter/ops/triton/gemm/batched/batched_gemm_afp4wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gemm/batched/batched_gemm_afp4wfp4.py) — Computes batched FP4 matrix multiplication Y[i] = X[i] @ W[i]^T with FP4 activations and weights.
  `set_use_gemm_splitk_bf16`, `batched_gemm_afp4wfp4`
- [`aiter/ops/triton/gemm/batched/batched_gemm_afp4wfp4_pre_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gemm/batched/batched_gemm_afp4wfp4_pre_quant.py)
  `set_use_gemm_splitk_bf16`, `batched_gemm_afp4wfp4_pre_quant`
- [`aiter/ops/triton/gemm/batched/batched_gemm_bf16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gemm/batched/batched_gemm_bf16.py) · *changed* — Computes batched 16 bit matrix multiplication Y[i] = X[i] @ W[i]^T with optional bias.
  `batched_gemm_bf16`, `_is_gluon_available`
- [`aiter/ops/triton/_triton_kernels/fusions/fused_bmm_rope_kv_cache.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/fusions/fused_bmm_rope_kv_cache.py) · *changed*
  `_unit_rope`, `_fused_fp4_bmm_rope_cat_and_cache_mla_kernel`, `_fused_fp4_bmm_reduce_kernel`, `_fused_fp8_bmm_rope_cat_and_cache_mla_kernel`, `_get_fp4_config`, `_get_fp8_config`
- [`aiter/ops/triton/_triton_kernels/gemm/batched/batched_gemm_a16wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gemm/batched/batched_gemm_a16wfp4.py) · *changed*
  `get_splitk`, `_batched_gemm_a16wfp4_kernel`, `_batched_gemm_a16wfp4_reduce_kernel`, `_get_config`
- [`aiter/ops/triton/_triton_kernels/gemm/batched/batched_gemm_a8w8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gemm/batched/batched_gemm_a8w8.py) · *changed*
  `_batched_gemm_a8w8_kernel`, `_get_config`
- [`aiter/ops/triton/_triton_kernels/gemm/batched/batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gemm/batched/batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant.py) · *changed*
  `_batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant_kernel`, `_sum_splitk_partials`, `_batched_gemm_a8w8_splitk_reduce_per_token_quant_kernel`, `_get_config`
- [`aiter/ops/triton/_triton_kernels/gemm/batched/batched_gemm_afp4wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gemm/batched/batched_gemm_afp4wfp4.py) · *changed*
  `get_splitk`, `_batched_gemm_afp4_wfp4_kernel`, `_batched_gemm_afp4_wfp4_reduce_kernel`, `_get_config`
- [`aiter/ops/triton/_triton_kernels/gemm/batched/batched_gemm_bf16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gemm/batched/batched_gemm_bf16.py) · *changed*
  `_batched_gemm_bf16_kernel`, `_get_config`

## Tuned configs

Tuning choices read by the matching wrapper, not proof of a gain. Per-shape files override DEFAULT.

- [`aiter/ops/triton/configs/gfx1201/triton/gemm/batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1201/triton/gemm/batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant) — 3 files
- [`aiter/ops/triton/configs/gfx1250/triton/gemm/batched_gemm_a16w16`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/gemm/batched_gemm_a16w16) — 5 files
- [`aiter/ops/triton/configs/gfx1250/triton/gemm/batched_gemm_a16wfp4`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/gemm/batched_gemm_a16wfp4)
- [`aiter/ops/triton/configs/gfx1250/triton/gemm/batched_gemm_a8w8`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/gemm/batched_gemm_a8w8)
- [`aiter/ops/triton/configs/gfx1250/triton/gemm/batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/gemm/batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant) — 3 files
- [`aiter/ops/triton/configs/gfx1250/triton/gemm/batched_gemm_afp4wfp4`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/gemm/batched_gemm_afp4wfp4)
- [`aiter/ops/triton/configs/gfx942/triton/gemm/batched_gemm_a16w16`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/gemm/batched_gemm_a16w16) — 2 files
- [`aiter/ops/triton/configs/gfx942/triton/gemm/batched_gemm_a8w8`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/gemm/batched_gemm_a8w8)
- [`aiter/ops/triton/configs/gfx942/triton/gemm/batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/gemm/batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant) — 3 files
- [`aiter/ops/triton/configs/gfx950/triton/gemm/batched_gemm_a16w16`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/batched_gemm_a16w16) — 5 files
- [`aiter/ops/triton/configs/gfx950/triton/gemm/batched_gemm_a16wfp4`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/batched_gemm_a16wfp4) — 3 files
- [`aiter/ops/triton/configs/gfx950/triton/gemm/batched_gemm_a8w8`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/batched_gemm_a8w8)
- [`aiter/ops/triton/configs/gfx950/triton/gemm/batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant) — 6 files
- [`aiter/ops/triton/configs/gfx950/triton/gemm/batched_gemm_afp4wfp4`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/batched_gemm_afp4wfp4) — 3 files

## Tests and benchmarks

- [`op_tests/op_benchmarks/triton/bench_batched_gemm_a16wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_batched_gemm_a16wfp4.py)
- [`op_tests/op_benchmarks/triton/bench_batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant.py)
- [`op_tests/op_benchmarks/triton/bench_batched_gemm_afp4wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_batched_gemm_afp4wfp4.py)
- [`op_tests/op_benchmarks/triton/bench_fused_bmm_rope_kv_cache.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_fused_bmm_rope_kv_cache.py)
- [`op_tests/test_batched_gemm_a8w8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_batched_gemm_a8w8.py)
- [`op_tests/test_batched_gemm_a8w8_mxscale_bpreshuffle.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_batched_gemm_a8w8_mxscale_bpreshuffle.py)
- [`op_tests/test_batched_gemm_bf16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_batched_gemm_bf16.py)
- [`op_tests/triton_tests/fusions/test_fused_bmm_rope_kv_cache.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/fusions/test_fused_bmm_rope_kv_cache.py)
- [`op_tests/triton_tests/gemm/batched/test_batched_gemm_a16w8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/batched/test_batched_gemm_a16w8.py)
- [`op_tests/triton_tests/gemm/batched/test_batched_gemm_a16wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/batched/test_batched_gemm_a16wfp4.py)
- [`op_tests/triton_tests/gemm/batched/test_batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/batched/test_batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant.py)
- [`op_tests/triton_tests/gemm/batched/test_batched_gemm_afp4wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/batched/test_batched_gemm_afp4wfp4.py)

## Older notes

[GEAK implementation notes](triton.md) — dated; check their source revision before reusing a claim.
