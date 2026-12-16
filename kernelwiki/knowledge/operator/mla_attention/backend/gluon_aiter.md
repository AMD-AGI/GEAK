---
title: "Multi-head latent attention: AITER gluon"
kind: implementation_knowledge
operator: mla_attention
backend: gluon
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Multi-head latent attention — AITER gluon

MLA combines latent KV storage with non-positional and positional query/key components. Cache representation and projection placement can move substantial work between GEMM and attention.

Gluon code exposes layouts and asynchronous data movement explicitly. Keep architecture-specific layouts, buffer counts and synchronization tied to the selected implementation; a similarly named Triton wrapper may select Gluon only for particular conditions.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-12-04 — [Triton/Gluon] [Bugfix] mla_gluon: write o and lse for an empty sequence with one KV split ([#8869](https://github.com/ROCm/aiter/pull/8869))
- 2026-12-04 — [Triton/Gluon] mla_gluon: move the split metadata kernel to _gluon_kernels/gfx950/attention ([#9155](https://github.com/ROCm/aiter/pull/9155))
- 2026-12-01 — [Triton/Gluon] [Bugfix] mla_gluon: add attn_sink once per sequence with several KV splits ([#8852](https://github.com/ROCm/aiter/pull/8852))
- 2026-11-30 — [Triton/Gluon] [Perf] mla_gluon: fp8 query for the bh16bn128 decode ([#8318](https://github.com/ROCm/aiter/pull/8318))
- 2026-11-30 — [Triton/Gluon] gfx1250 MLA decode: accept a KV cache with strided blocks ([#8074](https://github.com/ROCm/aiter/pull/8074))
- 2026-11-24 — [Triton/Gluon] [Perf] mla_gluon: split rebalance for bh16 decode with mixed KV lengths ([#8204](https://github.com/ROCm/aiter/pull/8204))
- 2026-11-18 — [Triton/Gluon] [OPUS] [FlyDSL] Route seventeen more ops through the kernel plugin interface ([#8075](https://github.com/ROCm/aiter/pull/8075))
- 2026-11-05 — Fix the hardcoded die and CU counts in the Triton kernels ([#5505](https://github.com/ROCm/aiter/pull/5505))
- 2026-11-02 — [Triton/Gluon] Enable and tune pipelined unshuffled MLA decode on gfx1250 ([#6545](https://github.com/ROCm/aiter/pull/6545))

## Files and entry points

- [`aiter/ops/triton/gluon/mla_gluon.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gluon/mla_gluon.py) · *changed* — Unified Gluon MLA entry (gfx950 / CDNA4) - decode and DeepSeek V4 sparse prefill.
  `mla_gluon`, `mla_gluon_split_metadata_info`, `mla_gluon_split_metadata`, `_mla_gluon`, `_mla_softmax_reducev_kernel`, `_mla_gluon_regime`, `_mla_paged_decode_fake`, `_mla_paged_decode_routed` +2
- [`aiter/ops/triton/_gluon_kernels/gfx1250/attention/mla.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx1250/attention/mla.py) · *changed* — Configuration for unified attention layouts and derived constants.
  `MLAConfig`, `MLAProgram`, `fast_exp`, `cdiv_fn`, `apply_softcap`, `_find_seq_idx`, `_mla_decode_lds_pipeline`, `_mla_decode_kv_ring` +4
- [`aiter/ops/triton/_gluon_kernels/gfx950/attention/mla_gluon_split.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx950/attention/mla_gluon_split.py) · **new**
  `_cdiv_f32`, `_split_rebalance`, `_mla_gluon_split_metadata_kernel`

## Tests and benchmarks

- [`op_tests/test_concat_cache_mla.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_concat_cache_mla.py)
- [`op_tests/test_concat_cache_mla_seg.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_concat_cache_mla_seg.py)
- [`op_tests/test_flydsl_mla_reduce.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_mla_reduce.py)
- [`op_tests/test_mla.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla.py)
- [`op_tests/test_mla_decode_gate.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_decode_gate.py)
- [`op_tests/test_mla_decode_pagesize64.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_decode_pagesize64.py)
- [`op_tests/test_mla_flydsl.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_flydsl.py)
- [`op_tests/test_mla_ltx.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_ltx.py)
- [`op_tests/test_mla_persistent.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_persistent.py)
- [`op_tests/test_mla_persistent_round_robin.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_persistent_round_robin.py)
- [`op_tests/test_mla_prefill_ps.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_prefill_ps.py)
- [`op_tests/test_mla_reduce.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_reduce.py)
- [`op_tests/op_benchmarks/triton/bench_mla_gluon.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_mla_gluon.py)
