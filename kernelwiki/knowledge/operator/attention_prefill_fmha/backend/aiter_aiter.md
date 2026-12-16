---
title: "Prefill and full attention: AITER aiter"
kind: implementation_knowledge
operator: attention_prefill_fmha
backend: aiter
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Prefill and full attention — AITER aiter

Tiled attention interleaves QK products, online softmax and probability-value products. Inference paths require the correct causal or variable-length mask, head layout and KV-cache contract. Use forward entry points with dropout disabled.

This page describes AITER public wrappers and dispatch. AITER is the implementation provider; inspect the called Triton, Gluon, FlyDSL, HIP, CK, ASM or OPUS path before attributing performance to a backend.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files (46 more in `git log e9995854a..3d4c106a1` on these files):

- 2026-12-16 — [FlyDSL] [Perf] Accelerate dense flash_attn_func on gfx950 (1.35x vs CK) ([#9749](https://github.com/ROCm/aiter/pull/9749))
- 2026-12-15 — [FlyDSL] [Kernel] gfx950 flash_attn_varlen_func: FlyDSL kernel for the bf16/fp16 calls that ran on CK (1.18x geomean) ([#9742](https://github.com/ROCm/aiter/pull/9742))
- 2026-12-13 — [Bugfix] MHA varlen forward: keep zero token strides away from the ASM kernels ([#7612](https://github.com/ROCm/aiter/pull/7612))
- 2026-12-10 — [Perf] mha_v4: kv_splits="auto" runs a lone tail tile apart ([#9472](https://github.com/ROCm/aiter/pull/9472))
- 2026-11-22 — [HIP] [FlyDSL] [Feature] OPUS bf16 flash-attn: head dim 64 and attention sinks (gfx950) ([#5223](https://github.com/ROCm/aiter/pull/5223))
- 2026-11-18 — [Triton/Gluon] [OPUS] [FlyDSL] Route seventeen more ops through the kernel plugin interface ([#8075](https://github.com/ROCm/aiter/pull/8075))
- 2026-11-13 — [HIP] [Feature] Add group/varlen and sliding-window support to the hd128 opus forward ([#7584](https://github.com/ROCm/aiter/pull/7584))
- 2026-11-11 — [FlyDSL] [FMHA] Paged-KV mha forward prefill ([#7553](https://github.com/ROCm/aiter/pull/7553))
- 2026-11-06 — [CK] [Bugfix] Align batch prefill full-attention dispatch ([#6990](https://github.com/ROCm/aiter/pull/6990))
- 2026-10-29 — [HIP] [Feature] mla_reduce_v1: instantiate 12 heads at head dim 128 ([#7087](https://github.com/ROCm/aiter/pull/7087))
- 2026-10-27 — [CK] [Bugfix] Preserve virtual sinks in single-query batch prefill ([#6760](https://github.com/ROCm/aiter/pull/6760))
- 2026-10-22 — [HIP] [JIT] [Feature] MLA decode: add get_mla_decode_shape_support, backed by shared C++ head-fold/backend rules ([#6107](https://github.com/ROCm/aiter/pull/6107))

Removed upstream (no longer listed): `op_tests/test_mha_flydsl.py`

## Files and entry points

- [`aiter/ops/attention.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/attention.py) · *changed* — Whether the paged-attention ASM backend supports the current GPU.
  `pa_fwd_asm_supports_arch`, `gen_pa_fwd_native_fake`, `gen_pa_fwd_asm`, `pa_fwd_naive`, `pa_fwd`, `pa_fwd_asm`, `paged_attention_common`, `gen_pa_ps_fwd_asm` +112
- [`aiter/ops/mha.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/mha.py) · *changed* — Public wrapper for the OPUS gfx950 bf16 dense (batch) forward: symmetric D_QK == D_V in {64, 128}, plus D_QK=192/D_V=128.
  `cmdGenFunc_mha_fwd`, `common_mha_fwd_fake_tensors`, `gen_mha_fwd_fake_tensors`, `mha_fwd`, `gen_mha_fwd_native_splitkv_fake_tensors`, `mha_fwd_native_splitkv`, `gen_fmha_v3_fwd_fake_tensors`, `fmha_v3_fwd` +61
- [`aiter/ops/mha_v4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/mha_v4.py) · *changed* — MHA v4 recipe selection, validation, and launch APIs.
  `mha_v4_sparse_work_table`, `AttentionFormat`, `AttentionPack`, `AttentionScaleMode`, `mha_v4_mx_producers`, `native_fp8_format`, `mha_v4_kv_tile`, `mha_v4_block_tile` +83
- [`aiter/ops/mha_v4_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/mha_v4_quant.py) · *changed* — Quantization and packed-layout producers for MHA v4.
  `mha_v4_q_multiplier`, `rotate_activation_hd128`, `rotate_activation_mxfp8_quant`, `rotate_activation_mxfp8_quant_k_hd256`, `rotate_activation_mxfp6_quant`, `rotate_activation_mxfp6_quant_k`, `rotate_activation_mxfp4_quant`, `rotate_activation_mxfp4_quant_k` +77
- [`aiter/test_mha_common.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/test_mha_common.py) · *changed* — FlashAttention stores the S matrix in a different way.
  `ck_randval_to_dropout_mask`, `convert_flash_attn_S_to_softmax`, `pad_rearrange_dropout_mask_hts_to_bhss`, `attn_bias_from_alibi_slopes`, `generate_random_padding_mask`, `generate_qkv`, `quantize_fp8_per_bh`, `construct_local_mask` +9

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

## Older notes

[GEAK implementation notes](aiter.md) — dated; check their source revision before reusing a claim.
