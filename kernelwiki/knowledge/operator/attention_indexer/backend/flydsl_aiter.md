---
title: "Attention index scoring and selection: AITER flydsl"
kind: implementation_knowledge
operator: attention_indexer
backend: flydsl
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Attention index scoring and selection — AITER flydsl

These kernels compute or select scores used to choose sparse-attention tokens/pages. Paged and contiguous caches, FP8/MXFP4 storage and prefill/decode schedules are separate contracts.

FlyDSL wrappers compile and cache specialized builders. The builder, layout helpers and wrapper arguments jointly define the implementation. Separate first-use compilation from steady-state timing.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files (10 more in `git log e9995854a..3d4c106a1` on these files):

- 2026-12-04 — [Perf] Compute relu as maximum in the FP4 MQA row-group logits kernel (Hyperloom) ([#9104](https://github.com/ROCm/aiter/pull/9104))
- 2026-11-28 — [FlyDSL] [Perf] topk_per_row_small_k: one-wave k=16 path for prefill rows (gfx950) ([#8581](https://github.com/ROCm/aiter/pull/8581))
- 2026-11-02 — [FlyDSL] MiniMax-M3 index score: MXFP4 index-cache prefill scorer ([#7061](https://github.com/ROCm/aiter/pull/7061))
- 2026-11-02 — [FlyDSL] MiniMax-M3 index score: MXFP4 index-cache decode scorer ([#7060](https://github.com/ROCm/aiter/pull/7060))
- 2026-10-28 — [FlyDSL] Read (B, next_n) context lengths in the paged MQA logits kernel ([#6450](https://github.com/ROCm/aiter/pull/6450))
- 2026-10-28 — [HIP] [FlyDSL] [JIT] Reland topk per row gfx950 ([#5686](https://github.com/ROCm/aiter/pull/5686)) without building topk_plain on gfx1250 ([#7014](https://github.com/ROCm/aiter/pull/7014))
- 2026-10-27 — [FlyDSL] fp8_mqa_logits: drop the host row-pad copies ([#6001](https://github.com/ROCm/aiter/pull/6001))
- 2026-10-27 — [FlyDSL] Cache compiled FlyDSL launchers on host paths ([#6946](https://github.com/ROCm/aiter/pull/6946))
- 2026-10-27 — [HIP] [FlyDSL] [JIT] Feat/topk per row gfx950 ([#5686](https://github.com/ROCm/aiter/pull/5686))
- 2026-10-26 — [FlyDSL] [QSA] Add QSA paged MQA logits MFMA scorer for prefill ([#6515](https://github.com/ROCm/aiter/pull/6515))
- 2026-10-25 — [FlyDSL] fp8_mqa_logits: derive the split target from kernel occupancy ([#5921](https://github.com/ROCm/aiter/pull/5921))
- 2026-10-22 — [Triton/Gluon] [HIP] [FlyDSL] fix(topk): graph-safe end=None; tgemm.mm(out=); one amax floor ([#6833](https://github.com/ROCm/aiter/pull/6833))

## Files and entry points

- [`aiter/ops/flydsl/dcp_topk_merge.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/dcp_topk_merge.py) · *changed* — FlyDSL DCP decode TopK merge interface.
  `flydsl_dcp_topk_merge`, `_get_launcher`, `_validate`
- [`aiter/ops/flydsl/fp8_mqa_logits_kernels.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/fp8_mqa_logits_kernels.py) · *changed* — High-level FlyDSL FP8 MQA logits (DeepSeek lightning indexer) API.
  `compile_fp8_mqa_logits`, `flydsl_fp8_mqa_logits`, `_SplitPolicy`, `_split_policy`, `_device_cu_count`, `_splits_by_wave_cost`, `_max_blocks_per_cu`, `_auto_num_splits` +5
- [`aiter/ops/flydsl/kernels/dcp_topk_merge.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/dcp_topk_merge.py) · *changed* — FlyDSL DCP decode TopK merge: global threshold select + owned-slot emit.
  `build_dcp_topk_merge_module`, `_f32_to_ord`, `_make_storage`, `_block_exclusive_prefix_i32`
- [`aiter/ops/flydsl/kernels/minimax_m3_index_score.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/minimax_m3_index_score.py) · *changed* — MiniMax-M3 lightning-indexer decode block-score kernel (FlyDSL, gfx950).
  `fp8_dwords_widen`, `fragment_helpers`, `bf16_dwords_to_fp8`, `e8m0_to_f32`, `fp4_dword_to_bf16`, `e4m3_to_f32`, `e4m3_table_words`, `fp4_dword_to_e4m3` +42
- [`aiter/ops/flydsl/kernels/minimax_m3_index_score_prefill.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/minimax_m3_index_score_prefill.py) · *changed* — MiniMax-M3 lightning-indexer PREFILL block-score kernel (FlyDSL).
  `lds_bytes`, `feature_tiles`, `geometry`, `exact_geometry`, `chunk_blocks`, `kernel_name`, `build_prefill_score`, `alloc_score` +9
- [`aiter/ops/flydsl/kernels/mqa_logits/fp8_mqa_logits.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mqa_logits/fp8_mqa_logits.py) · *changed* — FP8 MQA logits (DeepSeek lightning indexer) -- FlyDSL gfx942/gfx950 kernel builders.
  `MfmaAtom`, `_make_out_row_t`, `_load_pack_i32x8`, `_make_weight_copy`, `_load_row_weights`, `_emit_col_sum`, `_emit_row_neg_inf_fill`, `_no_gemm_kwargs` +5
- [`aiter/ops/flydsl/kernels/mqa_logits/fp8_paged_mqa_logits.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mqa_logits/fp8_paged_mqa_logits.py) · *changed* — Paged FP8 MQA logits (decode), dispatched by architecture.
  `flydsl_fp8_paged_mqa_logits`, `_kernel`
- [`aiter/ops/flydsl/kernels/mqa_logits/fp8_paged_mqa_logits_gfx950.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mqa_logits/fp8_paged_mqa_logits_gfx950.py) · *changed* — gfx950 H32/D128/KVB64 ragged paged FP8 MQA-logits kernel.
  `udiv`, `umod`, `uceildiv`, `device_cu_count`, `flydsl_fp8_paged_mqa_logits`, `_wait_all`, `_guarded`, `_lds_f32x4` +11
- [`aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4.py) · *changed* — Decode/varctx FP4 paged MQA logits (gfx950).
  `build_pa_mqa_logits_fp4_module`, `compile_pa_mqa_logits_fp4`, `flydsl_pa_mqa_logits_fp4`
- [`aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4_common.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4_common.py) · *changed* — Return the tuned gfx950 persistent-grid size without reading the GPU.
  `default_varctx_parallel_unit_num`, `compute_varctx_schedule`, `_validate_packed_scale_config`, `_i32_buffer`, `_load_vec4_i32`, `_varctx_cta_info_kernel`
- [`aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4_prefill.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4_prefill.py) · *changed* — Compute the persistent-grid schedule for ragged-prefill MQA logits.
  `compute_prefill_schedule`, `warmup_prefill_row_plan`, `build_pa_mqa_logits_fp4_prefill_module`, `compile_pa_mqa_logits_fp4_prefill`, `flydsl_pa_mqa_logits_fp4_prefill`, `compute_varqlen_windows`, `flydsl_pa_mqa_logits_fp4_varqlen`, `_RowPlan` +5
- [`aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4_rowgroup.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4_rowgroup.py) · *changed* — FP4 paged MQA logits (gfx950), a group of a sequence's query rows a wave.
  `page_bytes`, `pack_kv_cache`, `pack_q_scales`, `build_pa_mqa_logits_fp4_rowgroup_module`, `compile_pa_mqa_logits_fp4_rowgroup`, `default_rows_per_wave`, `default_kv_nt`, `default_workgroups` +20
- [`aiter/ops/flydsl/kernels/minimax_m3_index_score_split4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/minimax_m3_index_score_split4.py) · **new** — MiniMax-M3 decode index scorer split over four GPUs by context (FlyDSL, gfx950, TP4).
  `grid_for`, `compile_score_push`, `_global_i32_ptr`, `_bits`, `_as_f32`, `_pack8`, `_mfma_fp8_16x16x128`, `_permlane_swap` +13
- [`aiter/ops/flydsl/index_score_decode.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/index_score_decode.py) · **new** — MiniMax-M3 decode indexer over the NVFP4 index cache (gfx1250).
  `score_programs`, `index_topk_decode_score_plane`, `index_topk_decode_nvfp4_supported`, `index_topk_decode_nvfp4`, `_plane_supported`, `_inputs_supported`, `_launch_score`, `_launch_select`
- [`aiter/ops/flydsl/index_score_prefill.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/index_score_prefill.py) · **new** — Causal prefill block scores of index queries over an NVFP4 key cache (gfx1250), and the same scorer fused with the top-16 block selection.
  `index_score_prefill_nvfp4_supported`, `index_score_prefill_nvfp4`, `index_topk_prefill_chunk_blocks`, `index_topk_prefill_nvfp4_preferred`, `index_topk_prefill_nvfp4_supported`, `index_topk_prefill_nvfp4`, `_inputs_supported`, `_score_supported` +3
- [`aiter/ops/flydsl/kernels/mqa_logits/qsa_flydsl_layout.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mqa_logits/qsa_flydsl_layout.py) · **new** — FlyDSL MFMA kernel for the QSA indexer scorer (`qsa_paged_mqa_logits`), prefill.
  `qsa_paged_mqa_logits_flydsl`, `_qsa_logits_layout_kernel`, `_qsa_logits_layout_launch`, `_cdiv`, `_check_supported`
- [`aiter/ops/flydsl/kernels/topk/topk_launch.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/topk/topk_launch.py) · **new** — Host launch of the FlyDSL TopK launchers.
  `run_topk_launcher`, `_launch_key`, `_launcher_on`
- [`aiter/ops/flydsl/kernels/topk/topk_per_row_decode_adaptive.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/topk/topk_per_row_decode_adaptive.py) · **new** — FlyDSL decode TopK-per-row kernel, with a per-row candidate buffer Computes an unordered Top-K index set per decode row from one persistent launch, grid=(blocks_per_row, num_rows), picking a per-row strategy by valid le…
  `decode_adaptive_grid`, `decode_compact_uses_buffer`, `decode_compact_compacts`, `decode_adaptive_want`, `decode_adaptive_parts`, `decode_adaptive_short_max`, `decode_adaptive_certificate`, `DecodeAdaptiveConfig` +5
- [`aiter/ops/flydsl/kernels/topk/topk_per_row_small_k_wave.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/topk/topk_per_row_small_k_wave.py) · **new** — Per-row top-16 of ragged fp32 score rows, one wave per row (FlyDSL, gfx950).
  `row_top16`, `build_topk_per_row_small_k_wave_module`, `wave_strips`, `_s32`, `_key`, `_fold_nan`, `_ballot`, `_popc` +5
- [`aiter/ops/flydsl/topk/row_lens.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/topk/row_lens.py) · **new** — The row-length convention shared by the per-row TopK launchers.
  `no_row_lens`, `row_len_slot`
- [`aiter/ops/flydsl/topk/topk_per_row_radix_stream.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/topk/topk_per_row_radix_stream.py) · **new** — FlyDSL streaming per-row TopK: one workgroup per row, or per slice of one.
  `topk_per_row_radix_stream`, `_split_parts`, `_scratch`

## Tests and benchmarks

- [`op_tests/test_flydsl_dcp_topk_merge.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_dcp_topk_merge.py)
- [`op_tests/test_flydsl_fp8_mqa_logits.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_fp8_mqa_logits.py)
- [`op_tests/test_flydsl_fp8_paged_mqa_logits.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_fp8_paged_mqa_logits.py)
- [`op_tests/test_flydsl_minimax_m3_index_score.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_minimax_m3_index_score.py)
- [`op_tests/test_flydsl_pa_mqa_logits_fp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_pa_mqa_logits_fp4.py)
- [`op_tests/test_flydsl_pa_mqa_logits_fp4_prefill.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_pa_mqa_logits_fp4_prefill.py)
- [`op_tests/test_pa_mqa_logits_mxfp4_opus.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_pa_mqa_logits_mxfp4_opus.py)
- [`op_tests/test_pa_mqa_logits_offset.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_pa_mqa_logits_offset.py)
- [`op_tests/triton_tests/attention/test_fp8_mqa_logits.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_fp8_mqa_logits.py)
- [`op_tests/triton_tests/attention/test_pa_mqa_logits_2d_context_lens.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_pa_mqa_logits_2d_context_lens.py)
- [`op_tests/triton_tests/attention/test_pa_mqa_logits_mxfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_pa_mqa_logits_mxfp4.py)
- [`op_tests/triton_tests/utils/pa_mqa_logits_mxfp4_ref.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/utils/pa_mqa_logits_mxfp4_ref.py)
- [`op_tests/test_fp8_mqa_logits.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_fp8_mqa_logits.py)
