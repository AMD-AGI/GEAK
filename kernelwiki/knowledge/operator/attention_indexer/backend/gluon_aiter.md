---
title: "Attention index scoring and selection: AITER gluon"
kind: implementation_knowledge
operator: attention_indexer
backend: gluon
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Attention index scoring and selection — AITER gluon

These kernels compute or select scores used to choose sparse-attention tokens/pages. Paged and contiguous caches, FP8/MXFP4 storage and prefill/decode schedules are separate contracts.

Gluon code exposes layouts and asynchronous data movement explicitly. Keep architecture-specific layouts, buffer counts and synchronization tied to the selected implementation; a similarly named Triton wrapper may select Gluon only for particular conditions.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-11-30 — [Triton/Gluon] [Bugfix] [gfx950] Avoid a packed head-fold form that gives intermittent wrong logits in paged_mxfp4_mqa_logits ([#8190](https://github.com/ROCm/aiter/pull/8190))
- 2026-11-14 — [Triton/Gluon] fp8_mqa_logits: caller-owned and packed output ([#7517](https://github.com/ROCm/aiter/pull/7517))
- 2026-11-13 — [Triton/Gluon] fp8_mqa_logits: Do not recompile per batch size on gfx950 ([#7022](https://github.com/ROCm/aiter/pull/7022))
- 2026-11-03 — [Triton/Gluon] [HIP] [OPUS] [AITERKER-209] Add gfx1250-strict architecture plumbing ([#6767](https://github.com/ROCm/aiter/pull/6767))
- 2026-10-22 — [Triton/Gluon] Fix int32 overflow in _gluon_deepgemm_fp8_paged_mqa_logits_preshuffle_varctx K/scale load offset ([#5320](https://github.com/ROCm/aiter/pull/5320))

## Files and entry points

- [`aiter/ops/triton/gluon/pa_mqa_logits.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gluon/pa_mqa_logits.py) · *changed*
  `_sum_combine`, `_load_persistent_mqa_tile`, `_load_varctx_k`, `_load_varctx_scale`, `_gluon_deepgemm_fp8_paged_mqa_logits`, `_gluon_deepgemm_fp8_paged_mqa_logits_preshuffle`, `_gluon_deepgemm_fp8_paged_mqa_logits_preshuffle_varctx`
- [`aiter/ops/triton/_gluon_kernels/gfx1250/attention/fp8_mqa_logits.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx1250/attention/fp8_mqa_logits.py) · *changed*
  `elementwise_max_prop_nan`, `relu_f32`, `MQATDMKVLoaderConfig`, `MQATDMKVLoader`, `mqa_logits_loop_double_buf`, `mqa_logits_loop_pipelined`, `_relu_f32_dual_gfx1250`, `_load_kv_scales_block` +3
- [`aiter/ops/triton/_gluon_kernels/gfx950/attention/fp8_mqa_logits.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx950/attention/fp8_mqa_logits.py) · *changed* — CDNA4 async-copy loader.
  `elementwise_max_prop_nan`, `relu_f32`, `MQAAsyncKVLoaderConfig`, `MQAAsyncKVLoader`, `mqa_logits_loop_double_buf`, `_load_kv_scales_block`, `_store_logits_block`, `_offset_bases_to_blocked` +13
- [`aiter/ops/triton/_gluon_kernels/gfx950/attention/pa_mqa_logits_mxfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx950/attention/pa_mqa_logits_mxfp4.py) · *changed* — Paged MXFP4 MQA-logits kernel for gfx950, plus its scheduler kernel.
  `Config`, `KVState`, `RegLoader`, `LDSLoader`, `Program`, `_axis_layout`, `_scale_group_layout`, `_offset_bases_to_blocked` +22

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
