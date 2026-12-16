---
title: "Fused Q/K normalization, RoPE and cache writes: AITER hip"
kind: implementation_knowledge
operator: qk_norm_rope_cache
backend: hip
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Fused Q/K normalization, RoPE and cache writes — AITER hip

This fusion couples normalization with rotary position encoding and sometimes quantization, splitting and paged cache writes. Position ids, Q/K head counts, rotary convention and cache slot mappings are part of the contract.

HIP implementations are reached through JIT bindings or native wrappers. Track compile-time templates and dispatch conditions as well as launch dimensions; changing a source file requires confirming that the rebuilt module is loaded.

**Additional Q/K normalization and quantization fusion.** The [fused Q/K RMSNorm wrapper](https://github.com/ROCm/aiter/blob/b3ad6c461703110dc36286265c16e453ef0e2dd2/aiter/ops/fused_qk_rmsnorm_group_quant.py) and [native kernel body](https://github.com/ROCm/aiter/blob/b3ad6c461703110dc36286265c16e453ef0e2dd2/csrc/kernels/fused_qk_rmsnorm_group_quant.cu) expose preparation variants for quantized attention inputs. They were previously filed with standalone normalization rather than this attention-fusion family.

`fused_qk_rmsnorm_group_quant` supports a quantized-Q path with FP8 or packed FP4 output when the caller supplies output and scale buffers. Packed FP4 rejects transposed scales at this snapshot. Per-token quantization uses the separate `fused_qk_rmsnorm_per_token_quant` entry; passing group size zero through the group-quantized path is rejected. These routines do not by themselves imply RoPE or a paged cache write: compare the actual fused boundary required by the attention consumer.

Validate the Q/K normalization results, quantized Q payload and scales together using the [group-quant tests](https://github.com/ROCm/aiter/blob/b3ad6c461703110dc36286265c16e453ef0e2dd2/op_tests/test_fused_qk_rmsnorm_group_quant.py) and [per-token tests](https://github.com/ROCm/aiter/blob/b3ad6c461703110dc36286265c16e453ef0e2dd2/op_tests/test_fused_qk_rmsnorm_per_token_quant.py). This addition is pinned to AITER `b3ad6c461703` and adds no GPU measurements.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-12-14 — Improve gfx950 wide-cache FP8 decode scheduling ([#9115](https://github.com/ROCm/aiter/pull/9115))
- 2026-12-07 — [HIP] [Bugfix] qk norm rope: find the NeoX partner lane by offset, not XOR ([#8649](https://github.com/ROCm/aiter/pull/8649))
- 2026-12-04 — [HIP] Optimize wide-pool H64 fused attention decode with KV32 and tail splitting on MI355X ([#8983](https://github.com/ROCm/aiter/pull/8983))
- 2026-12-01 — [HIP] fused_norm_rope_attn_rope_cast: reduce H64 two-way splits inside the attention kernel ([#8783](https://github.com/ROCm/aiter/pull/8783))
- 2026-11-30 — fused_qk_rmsnorm: add a barrier between the rows of a block ([#8647](https://github.com/ROCm/aiter/pull/8647))
- 2026-11-27 — [HIP] [Perf] fused_qknorm_idxrqknorm: early loads, hardware converts, DPP exchanges, xor-atomic V nibbles and a prefill variant ([#8472](https://github.com/ROCm/aiter/pull/8472))
- 2026-11-23 — [HIP] fused_qk_rmsnorm: fp8 group quant with E8M0 scales ([#8017](https://github.com/ROCm/aiter/pull/8017))
- 2026-11-16 — [HIP] fused_qknorm_idxrqknorm: write NVFP4 K/V/index-K caches ([#7824](https://github.com/ROCm/aiter/pull/7824))
- 2026-11-09 — [HIP] Added an optional pre-quant k_out_unquantized under fp8 kv-cache to fused_qk_norm_rope_cache_pts_quant_shuffle ([#6808](https://github.com/ROCm/aiter/pull/6808))
- 2026-11-03 — [Triton/Gluon] [HIP] [OPUS] [AITERKER-209] Add gfx1250-strict architecture plumbing ([#6767](https://github.com/ROCm/aiter/pull/6767))
- 2026-11-02 — [HIP] fused_qknorm_idxrqknorm: write MXFP4 index-K and main KV caches, emit an fp8 main Q ([#7057](https://github.com/ROCm/aiter/pull/7057))
- 2026-10-22 — [Triton/Gluon] [HIP] [FlyDSL] fix(topk): graph-safe end=None; tgemm.mm(out=); one amax floor ([#6833](https://github.com/ROCm/aiter/pull/6833))

## Files and entry points

- [`csrc/include/fused_qk_norm_rope_cache_quant.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/fused_qk_norm_rope_cache_quant.h) · *changed*
  `fused_qk_norm_rope_cache_quant_shuffle`, `fused_qk_norm_rope_cache_pts_quant_shuffle`, `fused_qk_norm_rope_2way`, `fused_qk_norm_rope_1way`, `fused_qk_norm_rope_1way_fp8_perhead_quant`, `fused_qk_norm_rope_2way_fp8_perhead_quant`, `v_2way_per_head_fp8_quant`, `v_1way_per_head_fp8_quant` +5
- [`csrc/include/fused_qknorm_idxrqknorm.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/fused_qknorm_idxrqknorm.h) · *changed*
  `fused_qknorm_idxrqknorm`, `fused_qknorm_nvfp4_raw`
- [`csrc/kernels/fused_qk_norm.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/fused_qk_norm.cu) · *changed*
  `fused_qk_rmsnorm_kernel`
- [`csrc/kernels/fused_qk_norm_mrope_cache_quant.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/fused_qk_norm_mrope_cache_quant.cu)
  `has_unit_element_stride`, `fused_qk_norm_mrope_3d_cache_pts_quant_shuffle`
- [`csrc/kernels/fused_qk_norm_rope_cache_quant.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/fused_qk_norm_rope_cache_quant.cu) · *changed*
  `fusedQKNormRopeQuantCacheShuffleKernel`, `fusedQKNormRopeBlockQuantCacheShuffleKernel`, `fused_rope_rms_2way_kernel`, `fused_rope_rms_1way_kernel`, `fused_rope_rms_1way_quad_kernel`, `fused_rope_rms_2way_amax_kernel`, `qk_partial_amax_to_perhead_scale_kernel`, `static_fp8_quant_perhead_kernel` +4
- [`csrc/kernels/fused_qknorm_idxrqknorm.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/fused_qknorm_idxrqknorm.cu) · *changed*
  `fusedQKNormIdxrQKNormKernel`, `fusedNvfp4InsertPrefillKernel`
- [`csrc/include/fused_qk_norm_mrope_cache_quant.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/fused_qk_norm_mrope_cache_quant.h)
  `fused_qk_norm_mrope_3d_cache_pts_quant_shuffle`
- [`csrc/kernels/mla/fused_norm_rope_attn_rope_cast/fused_norm_rope_attn_rope_cast.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/fused_norm_rope_attn_rope_cast/fused_norm_rope_attn_rope_cast.cu) · **new**
  `supports_h64_separate`, `make_params`, `try_launch_fused_fp8_attention`, `check_tensor`, `check_row_view`, `overlaps`, `run_fp8_forward`

## Tests and benchmarks

- [`op_tests/op_benchmarks/triton/bench_fused_qk_norm_rope_gate_fp8_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_fused_qk_norm_rope_gate_fp8_quant.py)
- [`op_tests/test_flydsl_qk_norm_rope_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_qk_norm_rope_quant.py)
- [`op_tests/test_fused_qk_norm_mrope_cache_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_fused_qk_norm_mrope_cache_quant.py)
- [`op_tests/test_fused_qk_norm_rope_1way_perhead.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_fused_qk_norm_rope_1way_perhead.py)
- [`op_tests/test_fused_qk_norm_rope_2way_perhead.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_fused_qk_norm_rope_2way_perhead.py)
- [`op_tests/test_fused_qk_norm_rope_cache_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_fused_qk_norm_rope_cache_quant.py)
- [`op_tests/test_fused_qk_norm_rope_group_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_fused_qk_norm_rope_group_quant.py)
- [`op_tests/test_fused_qknorm_idxrqknorm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_fused_qknorm_idxrqknorm.py)
- [`op_tests/triton_tests/fusions/test_fused_qk_norm_rope_group_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/fusions/test_fused_qk_norm_rope_group_quant.py)
- [`op_tests/triton_tests/fusions/test_fused_reduce_qk_norm_rope_swa_write.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/fusions/test_fused_reduce_qk_norm_rope_swa_write.py)
- [`op_tests/triton_tests/rope/test_fused_qk_norm_rope_cached.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/rope/test_fused_qk_norm_rope_cached.py)
- [`op_tests/triton_tests/rope/test_fused_qk_norm_rope_gate_fp8_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/rope/test_fused_qk_norm_rope_gate_fp8_quant.py)
