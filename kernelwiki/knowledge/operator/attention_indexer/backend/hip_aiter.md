---
title: "Attention index scoring and selection: AITER hip"
kind: implementation_knowledge
operator: attention_indexer
backend: hip
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Attention index scoring and selection — AITER hip

These kernels compute or select scores used to choose sparse-attention tokens/pages. Paged and contiguous caches, FP8/MXFP4 storage and prefill/decode schedules are separate contracts.

HIP implementations are reached through JIT bindings or native wrappers. Track compile-time templates and dispatch conditions as well as launch dimensions; changing a source file requires confirming that the rebuilt module is loaded.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-12-01 — [HIP] [Perf] topk sampled: a stable mode for topk_select's tie='low' and deterministic (gfx950) ([#7137](https://github.com/ROCm/aiter/pull/7137))
- 2026-11-24 — [HIP] [JIT] Reland gfx950 prefill FP8 MQA logits with gfx950 arch guard ([#8507](https://github.com/ROCm/aiter/pull/8507))
- 2026-11-23 — [HIP] [JIT] Add gfx950 prefill FP8 MQA logits ([#7183](https://github.com/ROCm/aiter/pull/7183))
- 2026-11-13 — [HIP] Fix MSA nvfp4 prefill multi-arch build ([#7903](https://github.com/ROCm/aiter/pull/7903))
- 2026-11-12 — [MSA] nvfp4 index key cache for the MSA indexer: decode and prefill scores ([#6958](https://github.com/ROCm/aiter/pull/6958))
- 2026-10-28 — [HIP] [FlyDSL] [JIT] Reland topk per row gfx950 ([#5686](https://github.com/ROCm/aiter/pull/5686)) without building topk_plain on gfx1250 ([#7014](https://github.com/ROCm/aiter/pull/7014))
- 2026-10-27 — [HIP] [FlyDSL] [JIT] Feat/topk per row gfx950 ([#5686](https://github.com/ROCm/aiter/pull/5686))

## Files and entry points

- [`csrc/kernels/sparse_attn/msa/pa_sparse_block_score_decode.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/sparse_attn/msa/pa_sparse_block_score_decode.cu) · *changed*
- [`csrc/kernels/sparse_attn/msa/pa_sparse_block_score_prefill.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/sparse_attn/msa/pa_sparse_block_score_prefill.cu)
- [`csrc/kernels/sparse_attn/msa/pa_sparse_block_select.hpp`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/sparse_attn/msa/pa_sparse_block_select.hpp) · *changed*
  `launch_score_decode`, `launch_score_prefill`, `launch_topk`, `launch_topk_cp`
- [`csrc/kernels/sparse_attn/msa/pa_sparse_block_select_entry.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/sparse_attn/msa/pa_sparse_block_select_entry.cu) · *changed*
  `sparse_arch_supported`
- [`csrc/kernels/sparse_attn/msa/pa_sparse_block_score_decode_q2.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/sparse_attn/msa/pa_sparse_block_score_decode_q2.cu) · **new**
- [`csrc/kernels/sparse_attn/msa/pa_sparse_block_score_prefill_nvfp4.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/sparse_attn/msa/pa_sparse_block_score_prefill_nvfp4.cu) · **new**
  `pa_sparse_block_score_prefill_nvfp4_kernel`
- [`csrc/kernels/fp8_mqa_logits.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/fp8_mqa_logits.cu) · **new**
  `kernel`
- [`csrc/kernels/topk_per_row_sampled_kernels.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/topk_per_row_sampled_kernels.cu) · **new**
  `__launch_bounds__`, `small_n_block`, `topk_small_n`, `plan_launch`, `launch_phase_b`, `topk_fused_impl`, `ws_layout`, `params_for` +8

## Tests and benchmarks

- [`op_tests/multigpu_tests/test_msa_block_select_cp.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/multigpu_tests/test_msa_block_select_cp.py)
- [`op_tests/test_flydsl_minimax_m3_index_score.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_minimax_m3_index_score.py)
- [`op_tests/test_msa_block_select.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_msa_block_select.py)
