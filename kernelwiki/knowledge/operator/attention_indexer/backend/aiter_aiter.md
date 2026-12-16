---
title: "Attention index scoring and selection: AITER aiter"
kind: implementation_knowledge
operator: attention_indexer
backend: aiter
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Attention index scoring and selection — AITER aiter

These kernels compute or select scores used to choose sparse-attention tokens/pages. Paged and contiguous caches, FP8/MXFP4 storage and prefill/decode schedules are separate contracts.

This page describes AITER public wrappers and dispatch. AITER is the implementation provider; inspect the called Triton, Gluon, FlyDSL, HIP, CK, ASM or OPUS path before attributing performance to a backend.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-12-15 — [Perf] gfx950 stable decode top-k: drop the adaptive band for bounds 16,385..20,000 ([#9598](https://github.com/ROCm/aiter/pull/9598))
- 2026-12-02 — [FlyDSL] [Perf] gfx950 stable decode top-k: index sort from 4096 keys, one-block on 8193..20000-wide planes, 32768-key parts ([#8877](https://github.com/ROCm/aiter/pull/8877))
- 2026-11-24 — [HIP] [JIT] Reland gfx950 prefill FP8 MQA logits with gfx950 arch guard ([#8507](https://github.com/ROCm/aiter/pull/8507))
- 2026-11-23 — [FlyDSL] [JIT] Adaptive decode Top-K kernel, dispatched by one measured gate ([#5677](https://github.com/ROCm/aiter/pull/5677))
- 2026-11-23 — [HIP] [JIT] Add gfx950 prefill FP8 MQA logits ([#7183](https://github.com/ROCm/aiter/pull/7183))
- 2026-11-12 — [MSA] nvfp4 index key cache for the MSA indexer: decode and prefill scores ([#6958](https://github.com/ROCm/aiter/pull/6958))

## Files and entry points

- [`aiter/ops/msa_block_select.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/msa_block_select.py) · *changed* — Bytes of one nvfp4 page: packed e2m1 values, then one e4m3 scale per 16 values.
  `nvfp4_page_bytes`, `pa_sparse_block_score_decode`, `pa_sparse_block_score_prefill`, `pa_sparse_block_topk`, `topk_cp_candidate_numel`, `pa_sparse_block_topk_cp`, `_score_decode_raw`, `_score_prefill_raw` +29
- [`aiter/ops/fp8_mqa_logits.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/fp8_mqa_logits.py) · **new** — Hand-written HIP prefill-phase FP8 MQA indexer logits kernel for gfx950.
  `is_supported`, `fp8_mqa_logits`, `_fp8_mqa_logits`
- [`aiter/ops/topk_decode_gate.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/topk_decode_gate.py) · **new** — Which decode top-k kernel a call goes to, and the measured tables behind it.
  `decode_adaptive_gate_width`, `decode_adaptive_width`, `decode_backend_for_shape`, `_in_bands`, `_decode_backend`

## Tests and benchmarks

- [`op_tests/multigpu_tests/test_msa_block_select_cp.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/multigpu_tests/test_msa_block_select_cp.py)
- [`op_tests/test_msa_block_select.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_msa_block_select.py)
