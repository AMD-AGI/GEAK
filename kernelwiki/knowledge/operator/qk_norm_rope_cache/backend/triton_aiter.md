---
title: "Fused Q/K normalization, RoPE and cache writes: AITER triton"
kind: implementation_knowledge
operator: qk_norm_rope_cache
backend: triton
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Fused Q/K normalization, RoPE and cache writes — AITER triton

This fusion couples normalization with rotary position encoding and sometimes quantization, splitting and paged cache writes. Position ids, Q/K head counts, rotary convention and cache slot mappings are part of the contract.

Follow the public Python wrapper into the launchable Triton function. Tune only parameters that reach that launch; architecture-specific JSON and wrapper-derived split counts can override apparent defaults.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-11-25 — [Triton] q_rope_mxfp4_quant: optional bf16/f16 weights output (weights_dtype) ([#8632](https://github.com/ROCm/aiter/pull/8632))
- 2026-11-24 — [Triton/Gluon] Fix fused_qk_norm_rope_group_quant ([#6751](https://github.com/ROCm/aiter/pull/6751))
- 2026-11-20 — [Triton/Gluon] Project DeepSeek-V4.1 indexer head weights inside q_rope_mxfp4_quant ([#8244](https://github.com/ROCm/aiter/pull/8244))
- 2026-11-13 — [Triton/Gluon] fused_qkv_split_qk_norm_rope_cache: MRoPE, shuffle KV layout, optional outputs ([#6779](https://github.com/ROCm/aiter/pull/6779))
- 2026-11-11 — [Triton/Gluon] Add fused Qwen3-Next attention prologue (gfx950) ([#6835](https://github.com/ROCm/aiter/pull/6835))
- 2026-11-03 — [Triton/Gluon] [HIP] [OPUS] [AITERKER-209] Add gfx1250-strict architecture plumbing ([#6767](https://github.com/ROCm/aiter/pull/6767))

## Files and entry points

- [`aiter/ops/triton/fusions/fused_qk_norm_rope_group_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/fusions/fused_qk_norm_rope_group_quant.py) · *changed* — Q/K RMSNorm, RoPE, fp8 group quant and SWA cache write.
  `fused_qk_norm_rope_group_quant`, `_get_config`
- [`aiter/ops/triton/fusions/fused_reduce_qk_norm_rope_swa_write.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/fusions/fused_reduce_qk_norm_rope_swa_write.py) — Fused split-K reduce + per-head weighted RMSNorm + RoPE tail on Q, weighted RMSNorm + RoPE tail on KV (+ optional SWA).
  `fused_reduce_qk_norm_rope_swa_write`, `_pick_block_size_m`
- [`aiter/ops/triton/fusions/k_norm_rope_mxfp4_cache.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/fusions/k_norm_rope_mxfp4_cache.py) — RMSNorm -> GPT-J RoPE -> MXFP4 -> paged cache store of one key per token.
  `k_norm_rope_mxfp4_cache`
- [`aiter/ops/triton/rope/fused_qk_norm_rope_cached.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/rope/fused_qk_norm_rope_cached.py) — Per-head RMSNorm then partial NeoX RoPE on q and k, in place.
  `fused_qk_norm_rope_cached`
- [`aiter/ops/triton/rope/fused_qk_norm_rope_gate_fp8_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/rope/fused_qk_norm_rope_gate_fp8_quant.py) — Fused Q/K RMSNorm, RoPE, gate extraction, and grouped FP8 Q/K/V quantization.
  `FusedQKNormRopeGateFp8QuantOutput`, `fused_qk_norm_rope_gate_fp8_quant`, `_validate_gfx950_fp8`, `_require_inner_contiguous`
- [`aiter/ops/triton/rope/fused_qkv_split_qk_norm_rope_cache.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/rope/fused_qkv_split_qk_norm_rope_cache.py) · *changed* — Pick Triton token tile ``BLOCK_T`` for :func:`fused_qkv_split_qk_norm_rope_cache`.
  `infer_rope_cache_triton_block_t`, `fused_qkv_split_qk_norm_rope_cache`
- [`aiter/ops/triton/rope/fused_qkv_split_qk_rope.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/rope/fused_qkv_split_qk_rope.py)
  `fused_qkv_split_qk_rope`
- [`aiter/ops/triton/rope/q_rope_mxfp4_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/rope/q_rope_mxfp4_quant.py) · *changed* — GPT-J RoPE on the last rope_dim dims -> MXFP4 query, plus scaled weights.
  `q_rope_mxfp4_quant`, `_launch_config`
- [`aiter/ops/triton/_triton_kernels/fusions/fused_reduce_qk_norm_rope_swa_write.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/fusions/fused_reduce_qk_norm_rope_swa_write.py) — Fused split-K reduce + per-head weighted RMSNorm + RoPE (tail) on Q, per-row weighted RMSNorm + RoPE (tail) on KV (+ optional SWA KV write).
  `_get_config`, `_batched_rmsnorm_op`, `_batched_unit_rope`, `_fused_reduce_qk_norm_rope_swa_write_kernel`
- [`aiter/ops/triton/_triton_kernels/fusions/k_norm_rope_mxfp4_cache.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/fusions/k_norm_rope_mxfp4_cache.py)
  `_k_norm_rope_mxfp4_cache_kernel`
- [`aiter/ops/triton/_triton_kernels/rope/fused_qk_norm_rope_cached.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/rope/fused_qk_norm_rope_cached.py)
  `_fused_qk_norm_rope_cached_kernel`
- [`aiter/ops/triton/_triton_kernels/rope/fused_qk_norm_rope_gate_fp8_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/rope/fused_qk_norm_rope_gate_fp8_quant.py) — Fused Q/K RMSNorm, RoPE, gate extraction, and FP8 quantization kernels.
  `persistent_qk_norm_rope_gate_token_amax_kernel`, `v_token_amax_kernel`, `segmented_qkv_partial_amax_kernel`, `segmented_qkv_scale_kernel`, `quantize_qk_grouped_kernel`, `quantize_qk_grouped_offset_kernel`, `quantize_v_grouped_offset_kernel`, `_find_sequence_for_token`
- [`aiter/ops/triton/_triton_kernels/rope/fused_qkv_split_qk_norm_rope_cache.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/rope/fused_qkv_split_qk_norm_rope_cache.py) · *changed*
  `_rms_norm`, `_rms_norm_returning_inv`, `_partial_neox_rotated`, `_partial_gptj_rotated`, `_fused_qkv_split_qk_norm_rope_cache_kernel`
- [`aiter/ops/triton/_triton_kernels/rope/fused_qkv_split_qk_rope.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/rope/fused_qkv_split_qk_rope.py)
  `_fused_qkv_split_qk_rope_kernel`
- [`aiter/ops/triton/_triton_kernels/rope/q_rope_mxfp4_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/rope/q_rope_mxfp4_quant.py) · *changed*
  `_q_rope_mxfp4_quant_kernel`
- [`aiter/ops/triton/attention/fused_attention_qk_norm_rope.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/fused_attention_qk_norm_rope.py) · **new** — Fused Qwen3-Next attention prologue (gfx950): Q/K norm + partial RoPE.
  `fused_attention_qk_norm_rope_supported`, `fused_attention_qk_norm_rope`, `_arch_supported`

## Tuned configs

Tuning choices read by the matching wrapper, not proof of a gain. Per-shape files override DEFAULT.

- [`aiter/ops/triton/configs/gfx950/triton/fusions/fused_reduce_qk_norm_rope_swa_write`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/fusions/fused_reduce_qk_norm_rope_swa_write)

## Tests and benchmarks

- [`op_tests/op_benchmarks/triton/bench_fused_qk_norm_rope_gate_fp8_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_fused_qk_norm_rope_gate_fp8_quant.py)
- [`op_tests/op_benchmarks/triton/bench_fused_qk_norm_rope_group_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_fused_qk_norm_rope_group_quant.py)
- [`op_tests/op_benchmarks/triton/bench_fused_reduce_qk_norm_rope_swa_write.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_fused_reduce_qk_norm_rope_swa_write.py)
- [`op_tests/test_flydsl_qk_norm_rope_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_qk_norm_rope_quant.py)
- [`op_tests/test_fused_qk_norm_mrope_cache_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_fused_qk_norm_mrope_cache_quant.py)
- [`op_tests/test_fused_qk_norm_rope_1way_perhead.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_fused_qk_norm_rope_1way_perhead.py)
- [`op_tests/test_fused_qk_norm_rope_cache_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_fused_qk_norm_rope_cache_quant.py)
- [`op_tests/test_fused_qk_norm_rope_group_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_fused_qk_norm_rope_group_quant.py)
- [`op_tests/triton_tests/fusions/test_fused_qk_norm_rope_group_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/fusions/test_fused_qk_norm_rope_group_quant.py)
- [`op_tests/triton_tests/fusions/test_fused_reduce_qk_norm_rope_swa_write.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/fusions/test_fused_reduce_qk_norm_rope_swa_write.py)
- [`op_tests/triton_tests/rope/test_fused_qk_norm_rope_cached.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/rope/test_fused_qk_norm_rope_cached.py)
- [`op_tests/triton_tests/rope/test_fused_qk_norm_rope_gate_fp8_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/rope/test_fused_qk_norm_rope_gate_fp8_quant.py)
