---
title: "Sparse attention: AITER triton"
kind: implementation_knowledge
operator: sparse_attention_nsa
backend: triton
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Sparse attention — AITER triton

Sparse kernels consume selected pages, blocks or token indices. Selection granularity, duplicates, padding and causal masking affect the logical work independently of dense attention shapes.

Follow the public Python wrapper into the launchable Triton function. Tune only parameters that reach that launch; architecture-specific JSON and wrapper-derived split counts can override apparent defaults.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-11-30 — [Triton/Gluon] unified_attention_sparse_mla: read launch values from per-arch config, tuned for gfx1101 and gfx1150 ([#6167](https://github.com/ROCm/aiter/pull/6167))
- 2026-11-23 — [Triton/Gluon] [gfx942] Support fp8 KV caches and fp8 dots in sparse_mla_fwd on gfx942 ([#6199](https://github.com/ROCm/aiter/pull/6199))
- 2026-11-16 — [Triton/Gluon] [gfx942] Read the fp8_dsv32_mla cache in fnuz on gfx942 ([#7510](https://github.com/ROCm/aiter/pull/7510))
- 2026-11-09 — [Triton/Gluon] [QSA] FP8 KV and FP8 / FP4 index caches, stacked-head decode scorer ([#7008](https://github.com/ROCm/aiter/pull/7008))
- 2026-11-05 — Fix the hardcoded die and CU counts in the Triton kernels ([#5505](https://github.com/ROCm/aiter/pull/5505))
- 2026-11-04 — [Triton/Gluon] [GFX950] Add custom sparse MLA kernel for tensor scale fp8 kv cache ([#7429](https://github.com/ROCm/aiter/pull/7429))
- 2026-11-03 — [Triton/Gluon] [HIP] [OPUS] [AITERKER-209] Add gfx1250-strict architecture plumbing ([#6767](https://github.com/ROCm/aiter/pull/6767))
- 2026-10-22 — [Triton/Gluon] [GFX12] Gluon a8w8 Sparse MLA ([#6116](https://github.com/ROCm/aiter/pull/6116))

Removed upstream (no longer listed): `op_tests/test_pa_sparse_prefill.py`

## Files and entry points

- [`aiter/ops/triton/attention/pa_decode_sparse.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/pa_decode_sparse.py) · *changed* — Sparse paged-decode attention over a unified or split KV pool with per-token paged indices.
  `pa_decode_sparse`, `_check_out`, `_as_int32_contiguous_1d`, `_decode_num_splits_occ`, `_last_round_fills`, `_rounds_suit_32`, `_dsv4_block_m`, `_staged_block_m` +7
- [`aiter/ops/triton/attention/pa_prefill_sparse.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/pa_prefill_sparse.py) · *changed* — Sparse paged-prefill attention over two KV sources (prefix + extend) with per-head sink bias — gfx1250 (gluon) only.
  `pa_prefill_sparse`, `_pinned_prefill_config`, `_prep_single_source`, `_as_index_contiguous_1d`, `_as_int32_contiguous_1d`
- [`aiter/ops/triton/attention/qsa.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/qsa.py) · *changed* — QSA operators for index scoring, selection and sparse paged GQA.
  `QSARowLayout`, `qsa_cache_row_layout`, `qsa_store_quantized_rows`, `qsa_paged_mqa_logits`, `qsa_expand_block_indices`, `qsa_sparse_paged_gqa`, `_cache_format`, `_merge_slots` +7
- [`aiter/ops/triton/attention/sparse_mla.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/sparse_mla.py) · *changed* — Sparse (top-k gathered) MLA attention.
  `sparse_mla_fwd`, `_check_out`, `_cache_pointers`, `_get_config`, `_check_packed_arch`, `_check_fp8_arch`, `_check_lds_budget`, `_mla_num_splits` +11
- [`aiter/ops/triton/attention/sparse_mla_dsv4_train.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/sparse_mla_dsv4_train.py)
  `sparse_mla_fwd`, `sparse_mla_bwd`, `SparseMLADSV4Function`, `sparse_mla_dsv4_train`, `_build_inverted_topk`
- [`aiter/ops/triton/_triton_kernels/attention/pa_decode_sparse.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/attention/pa_decode_sparse.py) · *changed* — Sparse paged-decode attention kernels (split-K + per-token paged indices).
  `_pa_decode_sparse`, `_pa_decode_sparse_reduce`
- [`aiter/ops/triton/_triton_kernels/attention/qsa.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/attention/qsa.py) · *changed* — QSA triton kernels for index scoring and sparse paged GQA.
  `_e2m1_value_lo`, `_store_fp8_row`, `_qsa_store_rows_fp8_kernel`, `_qsa_store_rows_fp4_kernel`, `_load_fp4_keys`, `_qsa_paged_mqa_logits_kernel`, `_qsa_paged_mqa_logits_mfma_kernel`, `_qsa_paged_mqa_logits_stacked_kernel` +2
- [`aiter/ops/triton/_triton_kernels/attention/sparse_attention_dsv4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/attention/sparse_attention_dsv4.py)
  `_get_lds_limit`, `_pack_dense_prefix_to_ragged_kernel`, `_compute_topk_lens_kernel`, `_pack_global_topk_ragged_kernel`, `_compute_combined_lens_kernel`, `_combine_topk_swa_indices_ragged_kernel`, `_exp`, `_prefill_prune_configs` +2
- [`aiter/ops/triton/_triton_kernels/attention/sparse_mla_dsv4_train.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/attention/sparse_mla_dsv4_train.py)
  `_sparse_mla_fwd_kernel`, `_bwd_dq_store_dp_kernel`, `_bwd_dkv_interm_kernel`, `_bwd_dkv_gather_kernel`
- [`aiter/ops/triton/_triton_kernels/attention/unified_attention_sparse_mla.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/attention/unified_attention_sparse_mla.py) · *changed*
  `cdiv_fn`, `apply_softcap`, `find_seq_idx`, `_kernel_unified_attention_sparse_mla_2d`
- [`aiter/ops/triton/attention/unified_attention_sparse_mla.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/unified_attention_sparse_mla.py) · *changed* — This function computes the sparse attention.
  `unified_attention_sparse_mla`

## Tuned configs

Tuning choices read by the matching wrapper, not proof of a gain. Per-shape files override DEFAULT.

- [`aiter/ops/triton/configs/gfx942/triton/attention/sparse_attention_dsv4`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/attention/sparse_attention_dsv4)
- [`aiter/ops/triton/configs/gfx942/triton/attention/sparse_mla_dsv4_train`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/attention/sparse_mla_dsv4_train)
- [`aiter/ops/triton/configs/gfx950/triton/attention/sparse_mla_dsv4_train`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/attention/sparse_mla_dsv4_train)

## Tests and benchmarks

- [`op_tests/op_benchmarks/triton/bench_sparse_attention_dsv4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_sparse_attention_dsv4.py)
- [`op_tests/op_benchmarks/triton/bench_sparse_mla.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_sparse_mla.py)
- [`op_tests/op_benchmarks/triton/bench_sparse_mla_dsv4_train.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_sparse_mla_dsv4_train.py)
- [`op_tests/test_vsa_sparse_attention.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_vsa_sparse_attention.py)
- [`op_tests/triton_tests/attention/test_pa_decode_sparse.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_pa_decode_sparse.py)
- [`op_tests/triton_tests/attention/test_pa_prefill_sparse.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_pa_prefill_sparse.py)
- [`op_tests/triton_tests/attention/test_sparse_mla.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_sparse_mla.py)
- [`op_tests/triton_tests/attention/test_sparse_mla_dsv4_train.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_sparse_mla_dsv4_train.py)
- [`op_tests/triton_tests/attention/test_unified_attention_sparse_mla.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_unified_attention_sparse_mla.py)
- [`op_tests/op_benchmarks/triton/bench_pa_decode_sparse.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_pa_decode_sparse.py)

## Older notes

[GEAK implementation notes](triton.md) — dated; check their source revision before reusing a claim.
