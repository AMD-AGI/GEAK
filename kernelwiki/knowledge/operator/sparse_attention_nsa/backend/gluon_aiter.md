---
title: "Sparse attention: AITER gluon"
kind: implementation_knowledge
operator: sparse_attention_nsa
backend: gluon
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Sparse attention — AITER gluon

Sparse kernels consume selected pages, blocks or token indices. Selection granularity, duplicates, padding and causal masking affect the logical work independently of dense attention shapes.

Gluon code exposes layouts and asynchronous data movement explicitly. Keep architecture-specific layouts, buffer counts and synchronization tied to the selected implementation; a similarly named Triton wrapper may select Gluon only for particular conditions.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-11-23 — [Triton/Gluon] sparse_mla: Do not recompile per positions offset or cache row on gfx950 ([#8175](https://github.com/ROCm/aiter/pull/8175))
- 2026-11-23 — [Triton/Gluon] [gfx942] Support fp8 KV caches and fp8 dots in sparse_mla_fwd on gfx942 ([#6199](https://github.com/ROCm/aiter/pull/6199))
- 2026-11-16 — [Triton/Gluon] [gfx942] Read the fp8_dsv32_mla cache in fnuz on gfx942 ([#7510](https://github.com/ROCm/aiter/pull/7510))
- 2026-11-04 — [Triton/Gluon] [GFX950] Add custom sparse MLA kernel for tensor scale fp8 kv cache ([#7429](https://github.com/ROCm/aiter/pull/7429))
- 2026-10-22 — [Triton/Gluon] [GFX12] Gluon a8w8 Sparse MLA ([#6116](https://github.com/ROCm/aiter/pull/6116))

Removed upstream (no longer listed): `op_tests/test_pa_sparse_prefill.py`

## Files and entry points

- [`aiter/ops/triton/_gluon_kernels/gfx1250/attention/pa_prefill_sparse.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx1250/attention/pa_prefill_sparse.py) — Gluon (gfx1250) sparse prefill attention over two KV sources with sink.
  `_region_prologue`, `_pa_prefill_sparse`
- [`aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla.py) · *changed* — Gluon (gfx950) sparse decode for DeepSeek-V4 and MLA (GLM-5).
  `Cfg`, `Fmt`, `Seg`, `_max2`, `_rmax`, `_row_partials_layout`, `_row_reduce_lds`, `_cache_load` +40
- [`aiter/ops/triton/_gluon_kernels/gfx1250/attention/pa_decode_sparse.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx1250/attention/pa_decode_sparse.py) · *changed* — Gluon (gfx1250) port of ``_pa_decode_sparse`` with 2-stage software pipelining.
  `_pa_decode_sparse`, `_pa_decode_sparse_reduce`, `_cga_shard0`, `_cga_bcast`, `_cga_bcast_3d`, `_cga_bcast_1d`, `_v4_dequant_lora_mx`, `_v4_dequant_chunk_mx` +10
- [`aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla_fp8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla_fp8.py) · **new** — Gluon (gfx950) sparse MLA on a per-tensor fp8 KV cache ("fp8_scalar") with fp8 dots.
  `sched_barrier`, `fma`, `mul`, `add`, `add_after_trans`, `fma_after_trans`, `relayout`, `Config` +16

## Tuned configs

Tuning choices read by the matching wrapper, not proof of a gain. Per-shape files override DEFAULT.

- [`aiter/ops/triton/configs/gfx942/gluon/attention/sparse_mla`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/gluon/attention/sparse_mla)
- [`aiter/ops/triton/configs/gfx950/gluon/attention/sparse_mla`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/gluon/attention/sparse_mla)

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
- [`op_tests/op_benchmarks/bench_sparse_mla_fp8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/bench_sparse_mla_fp8.py)
- [`op_tests/op_benchmarks/triton/bench_pa_decode_sparse.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_pa_decode_sparse.py)
- [`op_tests/test_sparse_mla_fp8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_sparse_mla_fp8.py)
