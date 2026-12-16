---
title: "Multi-head latent attention: AITER triton"
kind: implementation_knowledge
operator: mla_attention
backend: triton
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Multi-head latent attention — AITER triton

MLA combines latent KV storage with non-positional and positional query/key components. Cache representation and projection placement can move substantial work between GEMM and attention.

Follow the public Python wrapper into the launchable Triton function. Tune only parameters that reach that launch; architecture-specific JSON and wrapper-derived split counts can override apparent defaults.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-12-04 — [Triton] Tune gfx1100 MLA decode for BF16 KV ([#7686](https://github.com/ROCm/aiter/pull/7686))
- 2026-11-30 — [Triton/Gluon] gfx1250 MLA decode: accept a KV cache with strided blocks ([#8074](https://github.com/ROCm/aiter/pull/8074))
- 2026-11-25 — [Triton/Gluon] [Feature] Support NoPE-only MLA absorb output ([#8359](https://github.com/ROCm/aiter/pull/8359))
- 2026-11-24 — [Triton/Gluon] Explicit tl.fma in blockscale GEMM kernels for Triton 3.9 ([#7544](https://github.com/ROCm/aiter/pull/7544))
- 2026-11-17 — [Triton/Gluon] Add RoPE and KV-cache write to the fused bf16 BMM MLA decode kernel ([#7458](https://github.com/ROCm/aiter/pull/7458))
- 2026-11-16 — [Triton/Gluon] [Perf] Tune MLA decode launch configuration for BF16 KV on gfx1201 ([#7476](https://github.com/ROCm/aiter/pull/7476))
- 2026-11-05 — [Triton/Gluon] Add fused bf16 BMM + cat + FP8 quant + head pad for MLA decode ([#7171](https://github.com/ROCm/aiter/pull/7171))
- 2026-11-05 — Fix the hardcoded die and CU counts in the Triton kernels ([#5505](https://github.com/ROCm/aiter/pull/5505))
- 2026-11-03 — [Triton/Gluon] [HIP] [OPUS] [AITERKER-209] Add gfx1250-strict architecture plumbing ([#6767](https://github.com/ROCm/aiter/pull/6767))
- 2026-11-02 — [Triton/Gluon] Enable and tune pipelined unshuffled MLA decode on gfx1250 ([#6545](https://github.com/ROCm/aiter/pull/6545))

## Files and entry points

- [`aiter/ops/triton/attention/mla.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/mla.py) · *changed*
  `select_2d_config`, `select_3d_config`, `mla_prefill_fwd`, `mla_decode_fwd`, `_pipelined_unshuffled_lds_bytes`, `_tuned_decode_config`, `_fits_int32_offsets`
- [`aiter/ops/triton/attention/mla_decode_rope.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/mla_decode_rope.py) · *changed* — Memory-efficient attention for decoding.
  `decode_attention_fwd_grouped_rope`, `_decode_grouped_att_m_fwd_rope`, `_decode_softmax_reducev_fwd`
- [`aiter/ops/triton/fusions/fused_mla_prefill_qkv_fp8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/fusions/fused_mla_prefill_qkv_fp8.py) — One-launch FP8 q/k/v prep for MLA prefill attention.
  `fused_mla_prefill_qkv_fp8`, `_check_out`
- [`aiter/ops/triton/gather_kv_b_proj.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gather_kv_b_proj.py)
  `gather_kv_b_proj`
- [`aiter/ops/triton/_triton_kernels/attention/mla.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/attention/mla.py)
  `fast_exp`, `cdiv_fn`, `apply_softcap`, `_find_seq_idx`, `_mla_prefill_fwd_kernel`, `_mla_decode_fwd_kernel`, `_mla_decode_fwd_reduce_kernel`
- [`aiter/ops/triton/_triton_kernels/attention/mla_decode_rope.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/attention/mla_decode_rope.py) · *changed* — Memory-efficient attention for decoding.
  `_fwd_grouped_kernel_stage1_rope`, `_fwd_kernel_stage2`, `_get_config`
- [`aiter/ops/triton/_triton_kernels/fusions/fused_mla_prefill_qkv_fp8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/fusions/fused_mla_prefill_qkv_fp8.py)
  `_get_config`, `_fused_mla_prefill_qkv_fp8_kernel`
- [`aiter/ops/triton/_triton_kernels/gather_kv_b_proj.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gather_kv_b_proj.py) · *changed*
  `_next_pow2`, `_load_unshuffle_segment`, `_triton_gather_kv_b_proj_fp4_impl`, `_triton_gather_kv_b_proj_impl`, `_triton_gather_kv_b_proj_flat`, `_triton_gather_kv_b_proj`
- [`aiter/ops/triton/fusions/fused_bf16_bmm_cat_quant_pad_mla.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/fusions/fused_bf16_bmm_cat_quant_pad_mla.py) · **new** — MLA query prep in one launch: the bf16 W_UK absorb BMM, concat with the roped q_pe, static per-tensor FP8 quantization, and head padding by duplication.
  `fused_bf16_bmm_cat_quant_pad_mla`, `fused_bf16_bmm_rope_cat_quant_pad_cache_mla`, `_get_config`, `_get_rope_cache_config`, `_launch`

## Tuned configs

Tuning choices read by the matching wrapper, not proof of a gain. Per-shape files override DEFAULT.

- [`aiter/ops/triton/configs/gfx1201/triton/gemm/fused_fp8_bmm_rope_cat_and_cache_mla`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1201/triton/gemm/fused_fp8_bmm_rope_cat_and_cache_mla) — 3 files
- [`aiter/ops/triton/configs/gfx1250/triton/attention/mla_decode_rope`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/attention/mla_decode_rope)
- [`aiter/ops/triton/configs/gfx1250/triton/fusions/fused_mla_prefill_qkv_fp8`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/fusions/fused_mla_prefill_qkv_fp8)
- [`aiter/ops/triton/configs/gfx1250/triton/gemm/fused_fp8_bmm_rope_cat_and_cache_mla`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/gemm/fused_fp8_bmm_rope_cat_and_cache_mla) — 3 files
- [`aiter/ops/triton/configs/gfx942/triton/attention/mla_decode_rope`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/attention/mla_decode_rope)
- [`aiter/ops/triton/configs/gfx942/triton/gemm/fused_fp8_bmm_rope_cat_and_cache_mla`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/gemm/fused_fp8_bmm_rope_cat_and_cache_mla) — 3 files
- [`aiter/ops/triton/configs/gfx950/triton/attention/mla_decode_rope`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/attention/mla_decode_rope)
- [`aiter/ops/triton/configs/gfx950/triton/fusions/fused_mla_prefill_qkv_fp8`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/fusions/fused_mla_prefill_qkv_fp8)
- [`aiter/ops/triton/configs/gfx950/triton/gemm/fused_fp4_bmm_rope_cat_and_cache_mla`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/fused_fp4_bmm_rope_cat_and_cache_mla) — 4 files
- [`aiter/ops/triton/configs/gfx950/triton/gemm/fused_fp8_bmm_rope_cat_and_cache_mla`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/fused_fp8_bmm_rope_cat_and_cache_mla) — 6 files

## Tests and benchmarks

- [`op_tests/op_benchmarks/triton/bench_fused_mla_prefill_qkv_fp8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_fused_mla_prefill_qkv_fp8.py)
- [`op_tests/op_benchmarks/triton/bench_mla_decode_rope.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_mla_decode_rope.py)
- [`op_tests/test_concat_cache_mla.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_concat_cache_mla.py)
- [`op_tests/test_concat_cache_mla_seg.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_concat_cache_mla_seg.py)
- [`op_tests/test_flydsl_gather_kv_b_proj.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_gather_kv_b_proj.py)
- [`op_tests/test_flydsl_mla_reduce.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_mla_reduce.py)
- [`op_tests/test_mla.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla.py)
- [`op_tests/test_mla_decode_gate.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_decode_gate.py)
- [`op_tests/test_mla_decode_pagesize64.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_decode_pagesize64.py)
- [`op_tests/triton_tests/attention/test_mla_decode_rope.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_mla_decode_rope.py)
- [`op_tests/triton_tests/fusions/test_fused_mla_prefill_qkv_fp8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/fusions/test_fused_mla_prefill_qkv_fp8.py)
- [`op_tests/triton_tests/test_gather_kv_b_proj.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/test_gather_kv_b_proj.py)

## Older notes

[GEAK implementation notes](triton.md) — dated; check their source revision before reusing a claim.
