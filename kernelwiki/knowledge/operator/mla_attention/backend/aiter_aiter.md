---
title: "Multi-head latent attention: AITER aiter"
kind: implementation_knowledge
operator: mla_attention
backend: aiter
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Multi-head latent attention — AITER aiter

MLA combines latent KV storage with non-positional and positional query/key components. Cache representation and projection placement can move substantial work between GEMM and attention.

This page describes AITER public wrappers and dispatch. AITER is the implementation provider; inspect the called Triton, Gluon, FlyDSL, HIP, CK, ASM or OPUS path before attributing performance to a backend.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-12-11 — Register mla_decode_fwd_v4_nm_ps, mla_decode_fwd_v4_nm, mla_decode_fwd with kernel provider interface ([#9206](https://github.com/ROCm/aiter/pull/9206))
- 2026-12-07 — [Bugfix] MLA decode: merge only the splits gfx950 bf16 gqa128 stage 1 writes ([#9101](https://github.com/ROCm/aiter/pull/9101))
- 2026-11-26 — [MLA] mla_decode_fwd: has_partials=False skips the reduce launch for plans with no split rows ([#8661](https://github.com/ROCm/aiter/pull/8661))
- 2026-11-24 — [ASM] [HIP] [JIT] Update R1 NVFP4 MLA accuracy and decode performance ([#8200](https://github.com/ROCm/aiter/pull/8200))
- 2026-11-18 — [Triton/Gluon] [OPUS] [FlyDSL] Route seventeen more ops through the kernel plugin interface ([#8075](https://github.com/ROCm/aiter/pull/8075))
- 2026-11-16 — [ASM] Add gfx1250 R1 NVFP4 MLA decode and cache producers ([#7987](https://github.com/ROCm/aiter/pull/7987))
- 2026-11-11 — [RFC #7240] Route the DeepSeek V4.1 op surface: seven contracts ([#7728](https://github.com/ROCm/aiter/pull/7728))
- 2026-11-10 — [Bugfix] MLA decode: merge only the splits gfx950 fp8 gqa16 stage 1 writes ([#7613](https://github.com/ROCm/aiter/pull/7613))
- 2026-11-03 — [Bugfix] Cache the MLA split count, not the split indptr tensor ([#5194](https://github.com/ROCm/aiter/pull/5194))
- 2026-11-03 — [Triton/Gluon] [HIP] [OPUS] [AITERKER-209] Add gfx1250-strict architecture plumbing ([#6767](https://github.com/ROCm/aiter/pull/6767))
- 2026-11-02 — [Bugfix] MLA decode: merge only the splits gfx950 bf16 gqa32 stage 1 writes ([#7182](https://github.com/ROCm/aiter/pull/7182))
- 2026-10-22 — [HIP] [JIT] [Feature] MLA decode: add get_mla_decode_shape_support, backed by shared C++ head-fold/backend rules ([#6107](https://github.com/ROCm/aiter/pull/6107))

## Files and entry points

- [`aiter/mla.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/mla.py) · *changed* — Pick the split count and build the matching uniform split indptr.
  `get_meta_param`, `get_mla_v4_nm_num_kv_splits`, `MlaV4NmPsWorkspace`, `get_mla_v4_nm_ps_workspace`, `mla_decode_fwd_ds32`, `mla_decode_fwd_qh128_asm`, `mla_decode_prepare_page_csr`, `mla_decode_fwd` +34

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

## Older notes

[GEAK implementation notes](aiter.md) — dated; check their source revision before reusing a claim.
