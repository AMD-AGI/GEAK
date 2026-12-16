---
title: "Multi-head latent attention: AITER hip"
kind: implementation_knowledge
operator: mla_attention
backend: hip
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Multi-head latent attention — AITER hip

MLA combines latent KV storage with non-positional and positional query/key components. Cache representation and projection placement can move substantial work between GEMM and attention.

HIP implementations are reached through JIT bindings or native wrappers. Track compile-time templates and dispatch conditions as well as launch dimensions; changing a source file requires confirming that the rebuilt module is loaded.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files (3 more in `git log e9995854a..3d4c106a1` on these files):

- 2026-11-23 — [HIP] PA decode PS reduce: optional query_start_loc for ragged (varlen) output ([#6444](https://github.com/ROCm/aiter/pull/6444))
- 2026-11-16 — [HIP] [JIT] Add FP8 sparse MLA with fused BF16 I/O for gfx950 ([#6037](https://github.com/ROCm/aiter/pull/6037))
- 2026-11-09 — [HIP] [Perf] Add a wide split-K reduce for MLA decode and verify with few units and many splits ([#7570](https://github.com/ROCm/aiter/pull/7570))
- 2026-11-09 — [ASM] [HIP] perf(pa): update gfx950 unified MTP code objects ([#7371](https://github.com/ROCm/aiter/pull/7371))
- 2026-11-06 — [HIP] [MLA] Align gfx942 QH64 FP8 page-size planning ([#7464](https://github.com/ROCm/aiter/pull/7464))
- 2026-11-04 — [ASM] [HIP] [JIT] Clamp bf16 MLA decode kv_indices and move gfx950 kernels to opus/gfx950/ ([#7395](https://github.com/ROCm/aiter/pull/7395))
- 2026-11-02 — [ASM] [HIP] [OPUS] Add gfx950 MLA v4.1 a8w4 prefill kernels for an NVFP4 prefix KV ([#7124](https://github.com/ROCm/aiter/pull/7124))
- 2026-10-29 — [HIP] [Feature] mla_reduce_v1: instantiate 12 heads at head dim 128 ([#7087](https://github.com/ROCm/aiter/pull/7087))
- 2026-10-29 — [ASM] [HIP] feat(pa): add opt-in prefix-budget metadata planner ([#6815](https://github.com/ROCm/aiter/pull/6815))
- 2026-10-28 — [ASM] [HIP] [JIT] Add a gfx950 MLA v4.1 16mx1 prefill kernel for H <= 16 ([#7036](https://github.com/ROCm/aiter/pull/7036))
- 2026-10-26 — [ASM] [HIP] [OPUS] Add gfx950 MLA v4.1 and split-K for the opus MLA sparse prefill and move it to ctypes ([#6675](https://github.com/ROCm/aiter/pull/6675))
- 2026-10-22 — [HIP] [JIT] [Feature] MLA decode: add get_mla_decode_shape_support, backed by shared C++ head-fold/backend rules ([#6107](https://github.com/ROCm/aiter/pull/6107))

Removed upstream (no longer listed): `csrc/include/mla_v4_prefill_opus.h`

## Files and entry points

- [`csrc/include/mla_metadata.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/mla_metadata.h) · *changed*
  `get_mla_metadata_v1`, `mla_metadata_cluster_multiplier_v1`
- [`csrc/kernels/mla/metadata.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/metadata.cu) · *changed*
  `get_mla_metadata_v1`, `mla_metadata_cluster_multiplier_v1`, `get_pa_metadata_v1`, `get_ps_metadata_v1`
- [`csrc/kernels/mla/reduce.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/reduce.cu) · *changed*
  `next_power_of_two`, `get_num_work_group_per_bh`, `mla_reduce_v1`
- [`csrc/kernels/mla/reduce_instances/nh10_hd128.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/reduce_instances/nh10_hd128.cu)
- [`csrc/kernels/mla/reduce_instances/nh112_hd512.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/reduce_instances/nh112_hd512.cu)
- [`csrc/kernels/mla/reduce_instances/nh128_hd128.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/reduce_instances/nh128_hd128.cu)
- [`csrc/kernels/mla/reduce_instances/nh128_hd512.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/reduce_instances/nh128_hd512.cu)
- [`csrc/kernels/mla/reduce_instances/nh12_hd512.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/reduce_instances/nh12_hd512.cu)
- [`csrc/kernels/mla/reduce_instances/nh16_hd128.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/reduce_instances/nh16_hd128.cu)
- [`csrc/kernels/mla/reduce_instances/nh16_hd512.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/reduce_instances/nh16_hd512.cu)
- [`csrc/kernels/mla/reduce_instances/nh1_hd128.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/reduce_instances/nh1_hd128.cu)
- [`csrc/kernels/mla/reduce_instances/nh24_hd512.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/reduce_instances/nh24_hd512.cu)
- [`csrc/kernels/mla/reduce_instances/nh2_hd128.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/reduce_instances/nh2_hd128.cu)
- [`csrc/kernels/mla/reduce_instances/nh32_hd128.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/reduce_instances/nh32_hd128.cu)
- [`csrc/kernels/mla/reduce_instances/nh32_hd512.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/reduce_instances/nh32_hd512.cu)
- [`csrc/kernels/mla/reduce_instances/nh40_hd128.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/reduce_instances/nh40_hd128.cu)
- [`csrc/kernels/mla/reduce_instances/nh48_hd128.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/reduce_instances/nh48_hd128.cu)
- [`csrc/kernels/mla/reduce_instances/nh48_hd512.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/reduce_instances/nh48_hd512.cu)
- [`csrc/kernels/mla/reduce_instances/nh4_hd128.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/reduce_instances/nh4_hd128.cu)
- [`csrc/kernels/mla/reduce_instances/nh64_hd128.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/reduce_instances/nh64_hd128.cu)
- [`csrc/kernels/mla/reduce_instances/nh64_hd512.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/reduce_instances/nh64_hd512.cu)
- [`csrc/kernels/mla/reduce_instances/nh64_hd64.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/reduce_instances/nh64_hd64.cu)
- [`csrc/kernels/mla/reduce_instances/nh80_hd512.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/reduce_instances/nh80_hd512.cu)
- [`csrc/kernels/mla/reduce_instances/nh8_hd128.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/reduce_instances/nh8_hd128.cu)
- [`csrc/kernels/mla/reduce_instances/nh8_hd512.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/reduce_instances/nh8_hd512.cu)
- [`csrc/kernels/mla/reduce_instances/nh96_hd128.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/reduce_instances/nh96_hd128.cu)
- [`csrc/kernels/mla/reduce_instances/nh96_hd512.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/reduce_instances/nh96_hd512.cu)
- [`csrc/include/mla.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/mla.h)
- [`csrc/include/mla_hk.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/mla_hk.h)
  `hk_mla_v32_decode_fwd`, `hk_mla_v40_decode_fwd`
- [`csrc/include/mla_reduce.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/mla_reduce.h)
  `mla_reduce_v1`
- [`csrc/kernels/mla/hk_v32_decode_fwd.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/hk_v32_decode_fwd.cu)
  `hk_mla_v32_decode_fwd`
- [`csrc/kernels/mla/hk_v40_decode_fwd.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/hk_v40_decode_fwd.cu)
  `hk_mla_v40_decode_fwd`
- [`csrc/include/mla_reduce_cases.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/mla_reduce_cases.h) · **new**
- [`csrc/kernels/mla/reduce_instances/nh12_hd128.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/reduce_instances/nh12_hd128.cu) · **new**
- [`csrc/kernels/mla/fp8/prefetch.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/fp8/prefetch.cu) · **new**
  `reduce_compact`, `prefetch_attention`
- [`csrc/kernels/mla/fp8/rotating.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/fp8/rotating.cu) · **new**
  `rotating_attention`
- [`csrc/kernels/mla/fp8/small.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/fp8/small.cu) · **new**
  `attention`
- [`csrc/kernels/mla/fp8/streaming.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/fp8/streaming.cu) · **new**
  `streaming_attention`
- [`csrc/kernels/mla/opus_mla_prefill_fwd.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/opus_mla_prefill_fwd.cu) · **new**
  `opus_mla_prefill_split_buffers`, `opus_mla_prefill_split_reduce`, `opus_mla_v4_prefill_a16w16_kargs`, `opus_mla_v4_prefill_a8w8_kargs`, `v41_is_e8m0`, `v41_aligned`, `v41_row_bytes`, `v41_prefill_kargs` +6
- [`csrc/kernels/mla/sparse_mla_fp8.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/sparse_mla_fp8.cu) · **new**
  `check_tensor`, `check_shape`, `check_aligned`, `end_address`, `check_no_overlap`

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
- [`op_tests/test_mla_reduce.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_reduce.py)
- [`op_tests/test_mla_v40_persistent.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_v40_persistent.py)

## Older notes

[GEAK implementation notes](hip.md) — dated; check their source revision before reusing a claim.
