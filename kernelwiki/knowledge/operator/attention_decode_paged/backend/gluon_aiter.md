---
title: "Paged and unified attention decode: AITER gluon"
kind: implementation_knowledge
operator: attention_decode_paged
backend: gluon
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Paged and unified attention decode — AITER gluon

Paged attention must preserve the block table, sequence lengths, causal mask, query-head to KV-head mapping and cache dtype. Split-KV exposes parallelism at the cost of partial buffers and a reduction pass.

Gluon code exposes layouts and asynchronous data movement explicitly. Keep architecture-specific layouts, buffer counts and synchronization tied to the selected implementation; a similarly named Triton wrapper may select Gluon only for particular conditions.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files (8 more in `git log e9995854a..3d4c106a1` on these files):

- 2026-12-12 — [Triton/Gluon] [Feature] Add DFlash2 conv and unified-attention support ([#9110](https://github.com/ROCm/aiter/pull/9110))
- 2026-11-24 — [Triton/Gluon] [gfx950] unified_attention: bound gathered page ids by the sequence ([#8102](https://github.com/ROCm/aiter/pull/8102))
- 2026-11-20 — [Triton/Gluon] Clamp gfx950 unified attention block-table prefetch in all modes ([#7539](https://github.com/ROCm/aiter/pull/7539))
- 2026-11-18 — [Triton/Gluon] gfx950 unified attention: block-table preload and explicit FMA for batch-1 prefill ([#7985](https://github.com/ROCm/aiter/pull/7985))
- 2026-11-13 — [Triton/Gluon] [GFX950] Unified Attention Improve SW masking ([#7683](https://github.com/ROCm/aiter/pull/7683))
- 2026-11-13 — [Triton/Gluon] Add sigmoid output gate to pa_decode_gluon ([#6842](https://github.com/ROCm/aiter/pull/6842))
- 2026-11-10 — [Triton/Gluon] [GFX12] A8K4V8 Attention ([#7421](https://github.com/ROCm/aiter/pull/7421))
- 2026-11-09 — [Triton/Gluon] [GFX12] Add SPEC_DECODE mode to UA with tunned Qwen35 config ([#7100](https://github.com/ROCm/aiter/pull/7100))
- 2026-11-04 — [Triton/Gluon] Gluon PA decode: allow query_length > 4 on the single-KV-head PS path ([#6244](https://github.com/ROCm/aiter/pull/6244))
- 2026-11-02 — [Triton/Gluon] Window-aware split-KV for sliding-window verify on gfx950 ([#6889](https://github.com/ROCm/aiter/pull/6889))
- 2026-10-29 — [Triton/Gluon] [Perf] gfx1250 unified attention 2D: pass num_seqs and block_table_stride at runtime ([#6999](https://github.com/ROCm/aiter/pull/6999))
- 2026-10-27 — feat(attention): expose paged backend arch support ([#7026](https://github.com/ROCm/aiter/pull/7026))

## Files and entry points

- [`aiter/ops/triton/gluon/pa_decode_gluon.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gluon/pa_decode_gluon.py) · *changed* — Get CDNA version lazily to avoid CUDA initialization during import.
  `get_cdna_version`, `pa_decode_gluon_supports_arch`, `get_occupancy`, `get_recommended_splits`, `define_layout`, `store_temporary_result`, `paged_attention_decode_v2_gluon_large_block_dot_kernel`, `paged_attention_decode_sliding_window_head_1` +12
- [`aiter/ops/triton/_gluon_kernels/gfx1250/attention/unified_attention_2d.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx1250/attention/unified_attention_2d.py) · *changed* — Reduce-max that propagates NaN.
  `elementwise_max_prop_nan`, `reduce_max_prop_nan`, `AttentionConfig`, `TDMKVLoaderConfig`, `TDMKVLoader`, `TDMGatherKVLoader`, `AttentionProgram`, `attention_loop_standard` +14
- [`aiter/ops/triton/_gluon_kernels/gfx1250/attention/unified_attention_3d.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx1250/attention/unified_attention_3d.py) · *changed* — Configuration for unified attention layouts and derived constants.
  `apply_softcap`, `AttentionConfig`, `AttentionProgram`, `find_seq_idx`, `get_q_metadata`, `cdiv_fn`, `get_seq_metadata`, `e2m1_packed_to_fp` +2
- [`aiter/ops/triton/_gluon_kernels/gfx950/attention/paged_attention_output_gate.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx950/attention/paged_attention_output_gate.py) — Gluon (gfx950) paged decode attention with a sigmoid output gate and an optional group-128 FP8 epilogue.
  `_attention_tile`, `_attention_partials`, `_merge_prefix`, `_merge_gate_quantize`
- [`aiter/ops/triton/_gluon_kernels/gfx950/attention/paged_attention_output_gate_short_context.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx950/attention/paged_attention_output_gate_short_context.py) — Short-context Gluon (gfx950) body for paged decode attention with a sigmoid output gate and an optional group-128 FP8 epilogue.
  `_cache_offsets`, `_load_page_indices`, `_prefetch_cache`, `_sigmoid_bf16`, `_quant_scale`, `_split_record`, `_head_softmax`, `_short_attention_partials` +2
- [`aiter/ops/triton/_gluon_kernels/gfx950/attention/unified_attention.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx950/attention/unified_attention.py) · *changed* — Reduce-max that propagates NaN.
  `elementwise_max_prop_nan`, `reduce_max_prop_nan`, `AttentionConfig`, `AsyncKVLoaderConfig`, `AsyncKVLoader`, `AsyncGatherKVLoader`, `AttentionProgram`, `attention_loop_single_buffer` +10
- [`aiter/ops/triton/_gluon_kernels/gfx1250/attention/unified_attention_reduce.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx1250/attention/unified_attention_reduce.py) · *changed* — Gluon split-KV reduce for gfx1250 decode attention (replaces the Triton ``reduce_segments``).
  `reduce_segments_gluon`, `reduce_segments_split_rebalance_gluon`

## Tuned configs

Tuning choices read by the matching wrapper, not proof of a gain. Per-shape files override DEFAULT.

- [`aiter/ops/triton/configs/gfx1250/gluon/attention/unified_attention`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/gluon/attention/unified_attention)
- [`aiter/ops/triton/configs/gfx950/gluon/attention/unified_attention`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/gluon/attention/unified_attention)

## Tests and benchmarks

- [`op_tests/op_benchmarks/triton/bench_paged_attention_output_gate.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_paged_attention_output_gate.py)
- [`op_tests/op_benchmarks/triton/bench_unified_attention.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_unified_attention.py)
- [`op_tests/triton_tests/attention/test_paged_attention_output_gate.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_paged_attention_output_gate.py)
- [`op_tests/triton_tests/attention/test_unified_attention.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_unified_attention.py)
- [`op_tests/test_unified_attention.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_unified_attention.py)
