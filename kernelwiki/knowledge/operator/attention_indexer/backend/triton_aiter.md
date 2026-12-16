---
title: "Attention index scoring and selection: AITER triton"
kind: implementation_knowledge
operator: attention_indexer
backend: triton
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Attention index scoring and selection — AITER triton

These kernels compute or select scores used to choose sparse-attention tokens/pages. Paged and contiguous caches, FP8/MXFP4 storage and prefill/decode schedules are separate contracts.

Follow the public Python wrapper into the launchable Triton function. Tune only parameters that reach that launch; architecture-specific JSON and wrapper-derived split counts can override apparent defaults.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-11-30 — [Triton/Gluon] Sparse attention block mask to LUT optimization ([#7455](https://github.com/ROCm/aiter/pull/7455))
- 2026-11-23 — [Triton/Gluon] [JIT] gfx1250-strict enablment fixes ([#7767](https://github.com/ROCm/aiter/pull/7767))
- 2026-11-18 — [Triton/Gluon] [OPUS] [FlyDSL] Route seventeen more ops through the kernel plugin interface ([#8075](https://github.com/ROCm/aiter/pull/8075))
- 2026-11-14 — [Triton/Gluon] fp8_mqa_logits: caller-owned and packed output ([#7517](https://github.com/ROCm/aiter/pull/7517))
- 2026-11-03 — [Triton/Gluon] [HIP] [OPUS] [AITERKER-209] Add gfx1250-strict architecture plumbing ([#6767](https://github.com/ROCm/aiter/pull/6767))
- 2026-10-22 — [Triton/Gluon] Fix int32 overflow in _gluon_deepgemm_fp8_paged_mqa_logits_preshuffle_varctx K/scale load offset ([#5320](https://github.com/ROCm/aiter/pull/5320))

## Files and entry points

- [`aiter/ops/triton/attention/fp8_mqa_logits.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/fp8_mqa_logits.py) · *changed* — This function computes the logits to be used by a topk function for sparse attention.
  `fp8_mqa_logits`, `_async_copy_accepts_distributed_layout`, `_permute_accepts_constexpr_tuple`, `_gfx950_kv_splits`, `_gfx942_tile_fits_lds`
- [`aiter/ops/triton/attention/pa_mqa_logits.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/pa_mqa_logits.py) · *changed* — Build the FP8 decode persistent grid entirely on the GPU.
  `deepgemm_fp8_paged_mqa_logits_ragged_k`, `deepgemm_fp8_paged_mqa_logits_stage1_ragged_k`, `deepgemm_fp8_paged_mqa_logits_stage1`, `deepgemm_fp8_paged_mqa_logits_schedule`, `deepgemm_fp8_paged_mqa_logits_persistent_schedule`, `deepgemm_fp8_paged_mqa_logits`, `_context_lens_and_stride`, `_compile_deepgemm_fp8_paged_mqa_logits`
- [`aiter/ops/triton/attention/pa_mqa_logits_mxfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/pa_mqa_logits_mxfp4.py) — Everything needed to write a preshuffled cache and to read it back.
  `mfma_nonk_dim`, `kv_tile`, `cache_format`, `plan_block_m`, `select_config`, `cache_strides`, `build_candidate_gather`, `build_schedule` +6
- [`aiter/ops/triton/_triton_kernels/attention/block_lut.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/attention/block_lut.py) · *changed* — Triton kernel to build the block-sparse LUT (kv_block_indices) from a 4D block attention mask without using nonzero or argsort.
  `_block_attn_mask_to_lut_kernel`
- [`aiter/ops/triton/_triton_kernels/attention/fp8_mqa_logits.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/attention/fp8_mqa_logits.py) · *changed*
  `_fp8_mqa_logits_kernel`
- [`aiter/ops/triton/_triton_kernels/attention/pa_mqa_logits.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/attention/pa_mqa_logits.py)
  `_sum_combine`, `_deepgemm_fp8_paged_mqa_logits_stage1_ragged_k`, `_deepgemm_fp8_paged_mqa_logits_ragged_k`, `_deepgemm_fp8_paged_mqa_logits_stage1`, `_deepgemm_fp8_paged_mqa_logits_persistent_schedule`, `_deepgemm_fp8_paged_mqa_logits_varctx_schedule`, `_deepgemm_fp8_paged_mqa_logits`, `_gluon_deepgemm_fp8_paged_mqa_logits` +2

## Tests and benchmarks

- [`op_tests/op_benchmarks/triton/bench_fp8_mqa_logits.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_fp8_mqa_logits.py)
- [`op_tests/op_benchmarks/triton/bench_pa_mqa_logits_mxfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_pa_mqa_logits_mxfp4.py)
- [`op_tests/test_flydsl_fp8_mqa_logits.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_fp8_mqa_logits.py)
- [`op_tests/test_flydsl_fp8_paged_mqa_logits.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_fp8_paged_mqa_logits.py)
- [`op_tests/test_flydsl_pa_mqa_logits_fp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_pa_mqa_logits_fp4.py)
- [`op_tests/test_flydsl_pa_mqa_logits_fp4_prefill.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_pa_mqa_logits_fp4_prefill.py)
- [`op_tests/test_pa_mqa_logits_mxfp4_opus.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_pa_mqa_logits_mxfp4_opus.py)
- [`op_tests/test_pa_mqa_logits_offset.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_pa_mqa_logits_offset.py)
- [`op_tests/triton_tests/attention/test_fp8_mqa_logits.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_fp8_mqa_logits.py)
- [`op_tests/triton_tests/attention/test_pa_mqa_logits_2d_context_lens.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_pa_mqa_logits_2d_context_lens.py)
- [`op_tests/triton_tests/attention/test_pa_mqa_logits_mxfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_pa_mqa_logits_mxfp4.py)
- [`op_tests/triton_tests/utils/pa_mqa_logits_mxfp4_ref.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/utils/pa_mqa_logits_mxfp4_ref.py)
- [`op_tests/test_fp8_mqa_logits.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_fp8_mqa_logits.py)
