---
title: "Paged and unified attention decode: AITER triton"
kind: implementation_knowledge
operator: attention_decode_paged
backend: triton
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Paged and unified attention decode — AITER triton

Paged attention must preserve the block table, sequence lengths, causal mask, query-head to KV-head mapping and cache dtype. Split-KV exposes parallelism at the cost of partial buffers and a reduction pass.

Follow the public Python wrapper into the launchable Triton function. Tune only parameters that reach that launch; architecture-specific JSON and wrapper-derived split counts can override apparent defaults.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files (14 more in `git log e9995854a..3d4c106a1` on these files):

- 2026-12-12 — [Triton/Gluon] [Feature] Add DFlash2 conv and unified-attention support ([#9110](https://github.com/ROCm/aiter/pull/9110))
- 2026-12-04 — [Triton/Gluon] unified_attention: architecture-neutral Gluon gate pre… ([#8478](https://github.com/ROCm/aiter/pull/8478))
- 2026-12-02 — [Triton/Gluon] Restructure Unified Attention Kernel (merging 2d/3d and modularization) ([#6337](https://github.com/ROCm/aiter/pull/6337))
- 2026-11-30 — [Triton/Gluon] [Perf] Floor the gfx942 bf16 unified-attention decode tile at 32 ([#6765](https://github.com/ROCm/aiter/pull/6765))
- 2026-11-20 — [Triton/Gluon] unified_attention: public gfx950 Gluon gate predicate ([#7958](https://github.com/ROCm/aiter/pull/7958))
- 2026-11-18 — [Triton/Gluon] gfx950 unified attention: block-table preload and explicit FMA for batch-1 prefill ([#7985](https://github.com/ROCm/aiter/pull/7985))
- 2026-11-10 — [Triton/Gluon] [GFX12] A8K4V8 Attention ([#7421](https://github.com/ROCm/aiter/pull/7421))
- 2026-11-09 — [Triton/Gluon] [GFX12] Add SPEC_DECODE mode to UA with tunned Qwen35 config ([#7100](https://github.com/ROCm/aiter/pull/7100))
- 2026-11-03 — [Triton/Gluon] gfx950 unified attention: split-KV 3D configs for head_size <= 128 keyed on max_seqlen_q ([#6983](https://github.com/ROCm/aiter/pull/6983))
- 2026-11-02 — [Triton/Gluon] Window-aware split-KV for sliding-window verify on gfx950 ([#6889](https://github.com/ROCm/aiter/pull/6889))
- 2026-10-26 — [Triton/Gluon] fix(attention): normalize Gluon split constexpr values ([#6581](https://github.com/ROCm/aiter/pull/6581))
- 2026-10-22 — [Triton/Gluon] Fix unified_attention gfx950 wrong output when packed KV cache is 2–4 GiB ([#6661](https://github.com/ROCm/aiter/pull/6661))

Moved: `aiter/ops/triton/_triton_kernels/flash_attn_triton_amd/fwd_decode.py` → `aiter/ops/triton/_triton_kernels/attention/dao_ai/fwd_decode.py`

## Files and entry points

- [`aiter/ops/triton/attention/lean_atten_paged.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/lean_atten_paged.py) — Lean Attention + Paged Attention ================================ This is a Triton implementation of the Lean Attention algorithm from https://arxiv.org/abs/2405.10480, enhanced with Paged Attention from https://arxiv.o…
  `persistent_lean_attention_paged`, `get_num_splits_and_buffer_sizes`
- [`aiter/ops/triton/attention/pa_decode.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/pa_decode.py) · *changed* — Paged attention decode with automatic V1/V2 dispatch and quantization support.
  `paged_attention_decode`, `paged_attn_decode_v1`, `paged_attn_decode_v2`, `paged_attn_decode_gqa_tdm`, `paged_attn_decode_v1_per_token_quant`, `paged_attn_decode_v2_per_token_quant`, `_pick_partition_size`, `_select_tdm_partition_size` +4
- [`aiter/ops/triton/attention/paged_attention_output_gate.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/paged_attention_output_gate.py) — Paged decode attention with a sigmoid output gate and an optional group-128 FP8 epilogue, for Qwen3-Next-style full-attention layers.
  `paged_attention_output_gate_supported`, `paged_attention_output_gate_group_fp8_quant`, `_gluon_supported`, `_short_body_selected`
- [`aiter/ops/triton/attention/unified_attention.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/unified_attention.py) · *changed* — Return True if `unified_attention` runs these arguments on the gfx950 Gluon kernel.
  `gfx950_gluon_supported`, `unified_attention_gluon_supported`, `use_2d_kernel`, `unified_attention`, `is_2d_gluon_available`, `is_3d_gluon_available`, `is_reduce_gluon_available`, `is_reduce_split_rebalance_gluon_available` +29
- [`aiter/ops/triton/_triton_kernels/attention/lean_atten_paged.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/attention/lean_atten_paged.py) — Lean Attention + Paged Attention ================================ This is a Triton implementation of the Lean Attention algorithm from https://arxiv.org/abs/2405.10480, enhanced with Paged Attention from https://arxiv.o…
  `find_group`, `la_persistent_paged`, `_attn_lean_tile`
- [`aiter/ops/triton/_triton_kernels/attention/pa_decode.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/attention/pa_decode.py) · *changed*
  `_load_config`, `_get_dispatch_config`, `_get_launch_config`, `_paged_attn_decode_v1_wo_dot_kernel`, `_load_kv_page`, `_paged_attn_decode_v1_w_dot_kernel`, `_paged_attn_decode_v2_wo_dot_kernel`, `_paged_attn_decode_v2_wo_dot_reduce_kernel` +8
- [`aiter/ops/triton/_triton_kernels/attention/unified_attention.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/attention/unified_attention.py) · *changed* — First tile and tile count a sliding-window split carves for one sequence.
  `fast_exp`, `cdiv_fn`, `apply_softcap`, `find_seq_idx`, `split_window_tiles`, `AttentionConfig`, `TileLoad`, `KVLoader` +10
- [`aiter/ops/triton/_triton_kernels/attention/dao_ai/fwd_decode.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/attention/dao_ai/fwd_decode.py) · *changed* — Returns configs for both the splitK kernel and reduce kernel.
  `get_fwd_decode_configs`, `cast_uint32_to_half2`, `dequantize`, `quantize_kv_int4`, `dequantize_kv_fp16`, `get_split_k`, `attention_forward_decode_triton_impl`, `_attn_fwd_inner` +2

## Tuned configs

Tuning choices read by the matching wrapper, not proof of a gain. Per-shape files override DEFAULT.

- [`aiter/ops/triton/configs/gfx1100/triton/attention/unified_attention`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1100/triton/attention/unified_attention)
- [`aiter/ops/triton/configs/gfx1150/triton/attention/unified_attention`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1150/triton/attention/unified_attention)
- [`aiter/ops/triton/configs/gfx1151/triton/attention/unified_attention`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1151/triton/attention/unified_attention)
- [`aiter/ops/triton/configs/gfx1200/triton/attention/unified_attention`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1200/triton/attention/unified_attention)
- [`aiter/ops/triton/configs/gfx1201/triton/attention/unified_attention`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1201/triton/attention/unified_attention)
- [`aiter/ops/triton/configs/gfx1250/triton/attention/unified_attention`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/attention/unified_attention)
- [`aiter/ops/triton/configs/gfx942/triton/attention/unified_attention`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/attention/unified_attention)
- [`aiter/ops/triton/configs/gfx950/triton/attention/pa_decode`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/attention/pa_decode)
- [`aiter/ops/triton/configs/gfx950/triton/attention/unified_attention`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/attention/unified_attention)

## Tests and benchmarks

- [`op_tests/op_benchmarks/triton/bench_paged_attention_output_gate.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_paged_attention_output_gate.py)
- [`op_tests/op_benchmarks/triton/bench_unified_attention.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_unified_attention.py)
- [`op_tests/triton_tests/attention/test_paged_attention_output_gate.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_paged_attention_output_gate.py)
- [`op_tests/triton_tests/attention/test_unified_attention.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_unified_attention.py)
- [`op_tests/test_unified_attention.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_unified_attention.py)

## Older notes

[GEAK implementation notes](triton.md) — dated; check their source revision before reusing a claim.
