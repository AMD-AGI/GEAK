---
title: "Compressed attention: AITER flydsl"
kind: implementation_knowledge
operator: compressed_attention
backend: flydsl
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Compressed attention — AITER flydsl

Compression changes the representation consumed by attention; fused paths combine preparation and attention steps. Compression ratio, positional features and cache layout must match the source wrapper.

FlyDSL wrappers compile and cache specialized builders. The builder, layout helpers and wrapper arguments jointly define the implementation. Separate first-use compilation from steady-state timing.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-11-24 — [HIP] [JIT] Add gfx950 K-pool indexer cache writers ([#7374](https://github.com/ROCm/aiter/pull/7374))
- 2026-11-23 — [Triton/Gluon] [JIT] gfx1250-strict enablment fixes ([#7767](https://github.com/ROCm/aiter/pull/7767))
- 2026-11-08 — [HIP] [FlyDSL] Add OPUS FP4 MQA writer and query scale layouts ([#7128](https://github.com/ROCm/aiter/pull/7128))
- 2026-11-07 — [FlyDSL] fused_compress_attn: zero padding kv in Phase 1 ([#7550](https://github.com/ROCm/aiter/pull/7550))
- 2026-11-07 — [FlyDSL] [Bugfix] Zero consumed kv in the gfx1250 HCA Phase 2 loop ([#7601](https://github.com/ROCm/aiter/pull/7601))
- 2026-11-04 — [FlyDSL] [gfx950] Add explicit page strides and 64-bit rebase for FP4 MQA logits ([#5518](https://github.com/ROCm/aiter/pull/5518))
- 2026-11-03 — [Triton/Gluon] [HIP] [OPUS] [AITERKER-209] Add gfx1250-strict architecture plumbing ([#6767](https://github.com/ROCm/aiter/pull/6767))
- 2026-10-29 — [Triton/Gluon] Fused compress attn in Gluon ([#6745](https://github.com/ROCm/aiter/pull/6745))

## Files and entry points

- [`aiter/ops/flydsl/kernels/fused_compress_attn.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/fused_compress_attn.py) · *changed* — Fused Compressor boundary kernel for V4 attention (FlyDSL).
  `hca_per_n_config`, `compile_flydsl_fused_compress_attn`, `csa_ksplit_num_waves`, `compile_flydsl_fused_compress_attn_ksplit`, `flydsl_fused_compress_attn`, `_load_f32_vec`, `_load_bf16_vec_then_f32`, `_build_kernel` +1
- [`aiter/ops/flydsl/kernels/fused_compress_attn_common.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/fused_compress_attn_common.py) — Shared flydsl emitters for the V4 compress-attn kernels.
  `group_fp8_mx_dtype`, `state_slot_byte_offset`, `block_base_bytes_i64`, `emit_group_fp8_nm_asm_scatter`, `_ptr_at_byte_off`, `_fp8_const`, `_fexp_f32`, `_wave_reduce_add` +3
- [`aiter/ops/flydsl/kernels/fused_compress_attn_gfx1250.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/fused_compress_attn_gfx1250.py) · *changed* — Fused Compressor boundary kernel for V4 attention -- **gfx1250 (RDNA4, wave32)**.
  `hca_per_n_config_gfx1250`, `compile_flydsl_fused_compress_attn_gfx1250`, `csa_ksplit_num_waves_gfx1250`, `compile_flydsl_fused_compress_attn_ksplit_gfx1250`, `flydsl_fused_compress_attn_gfx1250`, `_load_f32_vec`, `_load_bf16_vec_then_f32`, `_wave_reduce_add` +3
- [`aiter/ops/flydsl/kernels/fused_compress_attn_hca.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/fused_compress_attn_hca.py) · *changed* — HCA-path FlyDSL compress + norm+rope+scatter kernels (2-kernel split).
  `compile_hca_compress_forward`, `compile_hca_norm_rope_scatter`, `flydsl_hca_compress_attn`, `flydsl_hca_compress_forward`, `_build_compress_forward_kernel`, `_build_norm_rope_scatter_kernel`
- [`aiter/ops/flydsl/kernels/fused_compress_attn_hca_gfx1250.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/fused_compress_attn_hca_gfx1250.py) · *changed* — HCA-path compress + norm+rope+scatter kernels -- **gfx1250 (RDNA4, wave32)**.
  `compile_hca_compress_forward_gfx1250`, `compile_hca_norm_rope_scatter_gfx1250`, `flydsl_hca_compress_attn_gfx1250`, `_build_compress_forward_kernel`, `_NormRopeScatterCfg`, `_norm_rope_scatter_cfg`, `_emit_norm_rope_scatter`, `_build_norm_rope_scatter_kernel` +1
- [`aiter/ops/kpool_compress.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/kpool_compress.py) · **new** — kpool cache writers for the GLM-5.3-Flash sparse-attention indexer.
  `kpool_pick_lanes`, `kpool_compress_insert`, `kpool_decode_update`, `kpool_mixed_write`, `_require_gfx950`, `_kpool_compress_insert`, `_kpool_decode_update`, `_kpool_mixed_write`
- [`csrc/kernels/kpool_compress.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/kpool_compress.cu) · **new**
  `__launch_bounds__`
- [`aiter/ops/triton/fusions/fused_compress_attn.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/fusions/fused_compress_attn.py) · **new** — Fused compress attention: one MXFP4 cache row for each plan row.
  `fused_compress_attn_fp4`, `_get_config`

## Tests and benchmarks

- [`op_tests/test_flydsl_compress_attn.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_compress_attn.py)
- [`op_tests/op_benchmarks/triton/bench_fused_compress_attn.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_fused_compress_attn.py)
- [`op_tests/triton_tests/fusions/test_fused_compress_attn.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/fusions/test_fused_compress_attn.py)
