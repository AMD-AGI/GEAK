---
title: "Prefill and full attention: AITER gluon"
kind: implementation_knowledge
operator: attention_prefill_fmha
backend: gluon
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Prefill and full attention — AITER gluon

Tiled attention interleaves QK products, online softmax and probability-value products. Inference paths require the correct causal or variable-length mask, head layout and KV-cache contract. Use forward entry points with dropout disabled.

Gluon code exposes layouts and asynchronous data movement explicitly. Keep architecture-specific layouts, buffer counts and synchronization tied to the selected implementation; a similarly named Triton wrapper may select Gluon only for particular conditions.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-11-10 — [Triton/Gluon] [GFX950] Mha v4 gluon kernel production ([#7192](https://github.com/ROCm/aiter/pull/7192))
- 2026-10-29 — [Triton/Gluon] [GFX950] Productize gluon mha kernel from GFX950-gluon-tutorials ([#5153](https://github.com/ROCm/aiter/pull/5153))

Removed upstream (no longer listed): `op_tests/test_mha_flydsl.py`

## Files and entry points

- [`aiter/ops/triton/_gluon_kernels/gfx950/attention/mha.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx950/attention/mha.py) · *changed* — Gluon MHA forward for gfx950 (CDNA4).
  `kv_async_copy_ok`, `head_split`, `MhaConfig`, `KVStage`, `KeyMask`, `ScoresOut`, `_bits`, `_contig_strided` +39
- [`aiter/ops/triton/_gluon_kernels/gfx950/attention/mha_fp8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx950/attention/mha_fp8.py) · **new**
  `fast_maximum`, `async_load_k`, `async_load_v`, `local_load_k`, `local_load_v`, `apply_mask`, `attn_fwd_tile`, `attn_fwd_inner` +2

## Tuned configs

Tuning choices read by the matching wrapper, not proof of a gain. Per-shape files override DEFAULT.

- [`aiter/ops/triton/configs/gfx950/gluon/attention/chunk_delta_attn`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/gluon/attention/chunk_delta_attn)
- [`aiter/ops/triton/configs/gfx950/gluon/attention/mha`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/gluon/attention/mha)

## Tests and benchmarks

- [`op_tests/test_mha.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mha.py)
- [`op_tests/test_mha_fp8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mha_fp8.py)
- [`op_tests/test_mha_native_splitkv.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mha_native_splitkv.py)
- [`op_tests/test_mha_optional_flydsl.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mha_optional_flydsl.py)
- [`op_tests/test_mha_v4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mha_v4.py)
- [`op_tests/test_mha_v4_sparse.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mha_v4_sparse.py)
- [`op_tests/test_mha_varlen.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mha_varlen.py)
- [`op_tests/test_mha_varlen_fp8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mha_varlen_fp8.py)
- [`op_tests/test_mha_varlen_large_kv.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mha_varlen_large_kv.py)
- [`op_tests/triton_tests/attention/mha_test_utils.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/mha_test_utils.py)
- [`op_tests/triton_tests/attention/test_mha.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_mha.py)
