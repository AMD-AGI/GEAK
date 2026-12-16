---
title: "Sparse attention: AITER aiter"
kind: implementation_knowledge
operator: sparse_attention_nsa
backend: aiter
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Sparse attention — AITER aiter

Sparse kernels consume selected pages, blocks or token indices. Selection granularity, duplicates, padding and causal masking affect the logical work independently of dense attention shapes.

This page describes AITER public wrappers and dispatch. AITER is the implementation provider; inspect the called Triton, Gluon, FlyDSL, HIP, CK, ASM or OPUS path before attributing performance to a backend.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files (14 more in `git log e9995854a..3d4c106a1` on these files):

- 2026-12-04 — [FlyDSL] [Perf] sparse_pa_nvfp4_decode: in-kernel top-16 selection up to 512 decode rows ([#9235](https://github.com/ROCm/aiter/pull/9235))
- 2026-11-30 — [FlyDSL] [Perf] sparse_pa_nvfp4_decode: all-wave merge, in-kernel index top-16 selection, MXFP8 o_proj output ([#8575](https://github.com/ROCm/aiter/pull/8575))
- 2026-11-23 — [FlyDSL] [QSA] Add FP8 K/V to the sparse prefill ([#8149](https://github.com/ROCm/aiter/pull/8149))
- 2026-11-19 — [FlyDSL] [QSA] Sparse prefill follow-ups: runtime softmax scale, shared helpers, opt-in batch invariance ([#8148](https://github.com/ROCm/aiter/pull/8148))
- 2026-11-18 — [Triton/Gluon] [OPUS] [FlyDSL] Route seventeen more ops through the kernel plugin interface ([#8075](https://github.com/ROCm/aiter/pull/8075))
- 2026-11-18 — [FlyDSL] [QSA] qsa_sparse_prefill: public selection-width and byte-limit query ([#8083](https://github.com/ROCm/aiter/pull/8083))
- 2026-11-16 — [FlyDSL] NVFP4 sparse PA: prefill kernel (`sparse_pa_nvfp4_prefill`) ([#7826](https://github.com/ROCm/aiter/pull/7826))
- 2026-11-13 — [ASM] [HIP] Walk prefix and extend as one tile stream in gfx950 MLA sparse prefill ([#7897](https://github.com/ROCm/aiter/pull/7897))
- 2026-11-02 — [ASM] [HIP] [OPUS] Add gfx950 MLA v4.1 a8w4 prefill kernels for an NVFP4 prefix KV ([#7124](https://github.com/ROCm/aiter/pull/7124))
- 2026-10-28 — [ASM] [HIP] [JIT] Add a gfx950 MLA v4.1 16mx1 prefill kernel for H <= 16 ([#7036](https://github.com/ROCm/aiter/pull/7036))
- 2026-10-26 — [ASM] [HIP] [OPUS] Add gfx950 MLA v4.1 and split-K for the opus MLA sparse prefill and move it to ctypes ([#6675](https://github.com/ROCm/aiter/pull/6675))
- 2026-10-23 — [FlyDSL] Add fused QSA sparse decode for gfx950 ([#6670](https://github.com/ROCm/aiter/pull/6670))

Removed upstream (no longer listed): `op_tests/test_pa_sparse_prefill.py`

## Files and entry points

- [`aiter/ops/mla_sparse_prefill.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/mla_sparse_prefill.py) · *changed* — MLA sparse prefill (DeepSeek DSA): one softmax per query token over its rows of a paged prefix source (``unified_kv``) and of a flat extend source (``kv``), with a per-head sink in the denominator only.
  `mla_sparse_prefill_fp8_asm_fwd`, `mla_sparse_prefill_fp8_asm`, `get_mla_sparse_prefill_v41_backend`, `mla_sparse_prefill`, `mla_sparse_prefill_v4`, `mla_sparse_prefill_v41`, `_check_backend`, `_out_bf16` +30
- [`aiter/ops/msa_attention.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/msa_attention.py) — Sparse block selection for index-head attention.
  `pa_sparse_block_score_decode`, `pa_sparse_block_score_prefill`, `pa_sparse_block_topk`, `pa_sparse_block_topk_cp`
- [`aiter/ops/qsa.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/qsa.py) · *changed* — QSA top-level dispatch: selects the best backend (triton, FlyDSL, etc.) for each QSA operator based on the input shape and available backends.
  `qsa_paged_mqa_logits`, `qsa_select_paged_tokens`, `qsa_sparse_prefill_widths`, `qsa_sparse_prefill_supports_selection`, `qsa_sparse_prefill`
- [`aiter/ops/vsa_sparse_attention.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/vsa_sparse_attention.py) — Run VSA block-sparse attention on contiguous BHSD tensors.
  `vsa_sparse_attention`, `_validate_vsa_inputs`, `_vsa_sparse_attention_fake`, `_vsa_sparse_attention_fwd`
- [`aiter/ops/mla_sparse_prefill_v41_asm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/mla_sparse_prefill_v41_asm.py) · **new** — gfx1250 H64 BF16-Q RoPE/quant + mixed MLA + FP8-O inverse-RoPE/quant.
  `asm_mla_sparse_prefill_v41_fwd`, `_check_tensor`, `_check_disjoint`, `_auto_v41_asm_splits`, `_run_qo`, `_alloc_fake`, `_out_fake`, `_asm_sparse_prefill_v41_alloc` +2
- [`aiter/ops/sparse_mla.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/sparse_mla.py) · **new** — HIP sparse MLA with FP8 latent K/V and BF16 output on gfx950.
  `allocate_sparse_mla_fp8_workspace`, `sparse_mla_fp8_fwd`, `_split_count`, `_jit_sparse_mla_fp8_fwd_out`, `_sparse_mla_fp8_fwd_out`, `_fake_out`
- [`aiter/ops/flydsl/qsa_sparse_decode.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/qsa_sparse_decode.py) · **new** — Fused QSA sparse decode on gfx950: attention straight from the KV pool.
  `recommended_num_splits`, `workspace_partials`, `can_use_flydsl_qsa_sparse_decode`, `flydsl_qsa_sparse_decode`, `_device_info`, `_split_layout`, `_check_device`, `_check_index_tensor`
- [`aiter/ops/flydsl/qsa_sparse_prefill.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/qsa_sparse_prefill.py) · **new** — QSA sparse prefill on gfx942: BF16 D256 sparse attention over packed K/V.
  `flydsl_qsa_sparse_prefill_available`, `flydsl_qsa_sparse_prefill_supports_selection`, `flydsl_qsa_sparse_prefill`, `_union_min_rows`, `_aligned`, `_Arena`, `_Workspace`, `_Hot` +2
- [`aiter/ops/flydsl/kernels/qsa/sparse_decode_attn.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/qsa/sparse_decode_attn.py) · **new** — Fused QSA sparse-decode attention for gfx950.
  `build_sparse_decode_attn`, `_round_up`
- [`aiter/ops/flydsl/kernels/qsa/sparse_decode_reduce.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/qsa/sparse_decode_reduce.py) · **new** — Merge the KV-split partials of the fused QSA sparse decode.
  `build_sparse_decode_reduce`
- [`aiter/ops/flydsl/kernels/qsa/sparse_prefill_direct.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/qsa/sparse_prefill_direct.py) · **new** — Block-native gfx942 QSA sparse attention, without cross-query union construction.
  `DirectPlan`, `scratch_specs`, `prepare`, `run`, `launcher`, `_load_key`, `_global_words`, `_wide_key` +12
- [`aiter/ops/flydsl/kernels/qsa/sparse_prefill_union.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/qsa/sparse_prefill_union.py) · **new** — gfx942 D256 multi-query/multi-head QSA sparse attention with exact membership.
  `run`, `launcher`, `_read_ids_g2r`, `_kv_rows`, `_read_packet_g2s`, `_read_mask_g2r`, `_apply_mask`, `_shuffle_o_r2s2r` +6
- [`aiter/ops/flydsl/kernels/sparse_pa_nvfp4_decode.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/sparse_pa_nvfp4_decode.py) · **new** — MiniMax-M3 NVFP4 sparse paged attention, decode (FlyDSL, gfx950).
  `compile_decode`, `DecodeWorkspace`, `sparse_pa_nvfp4_decode_alloc`, `decode_splits`, `decode_late_v`, `sparse_pa_nvfp4_decode`, `decode_select_supported`, `_atomic_add` +4
- [`aiter/ops/flydsl/kernels/sparse_pa_nvfp4_prefill.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/sparse_pa_nvfp4_prefill.py) · **new** — MiniMax-M3 NVFP4 sparse paged attention, prefill (FlyDSL, gfx950).
  `compile_prefill`, `pick_tile`, `sparse_pa_nvfp4_prefill`, `_get_kernel`
- [`aiter/ops/flydsl/kernels/sparse_pa_nvfp4_select.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/sparse_pa_nvfp4_select.py) · **new** — Top-16 block selection inside the decode-attention workgroup (FlyDSL, gfx950).
  `first_window`, `row_top16_prologue`, `_fkey`, `_s32`, `_ballot`, `_popc`, `_below`, `_imax` +10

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
- [`op_tests/test_mla_sparse_prefill.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_sparse_prefill.py)
- [`op_tests/test_mla_sparse_prefill_v41_asm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_sparse_prefill_v41_asm.py)
