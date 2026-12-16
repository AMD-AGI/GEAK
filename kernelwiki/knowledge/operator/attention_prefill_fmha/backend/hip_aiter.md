---
title: "Prefill and full attention: AITER hip"
kind: implementation_knowledge
operator: attention_prefill_fmha
backend: hip
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Prefill and full attention — AITER hip

Tiled attention interleaves QK products, online softmax and probability-value products. Inference paths require the correct causal or variable-length mask, head layout and KV-cache contract. Use forward entry points with dropout disabled.

HIP implementations are reached through JIT bindings or native wrappers. Track compile-time templates and dispatch conditions as well as launch dimensions; changing a source file requires confirming that the rebuilt module is loaded.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-12-12 — [ASM] [HIP] MHA v4: BSHD causal and block-causal for hd256 MXFP4/6/8 on gfx950 ([#9133](https://github.com/ROCm/aiter/pull/9133))
- 2026-11-23 — [HIP] [Bugfix] Pass vectors of the builtins' element types ([#8402](https://github.com/ROCm/aiter/pull/8402))
- 2026-11-22 — [HIP] [FlyDSL] [Feature] OPUS bf16 flash-attn: head dim 64 and attention sinks (gfx950) ([#5223](https://github.com/ROCm/aiter/pull/5223))
- 2026-11-22 — [HIP] Mha v4: run the K-smoothing gate as one HIP call ([#7754](https://github.com/ROCm/aiter/pull/7754))
- 2026-11-19 — [ASM] [HIP] fmha_v4: gfx950 BF16 hd256 THD forward (cu_seqlens), causal and non-causal ([#8067](https://github.com/ROCm/aiter/pull/8067))
- 2026-11-16 — [ASM] [HIP] Mha v4: gfx950 hd256 MXFP8 kernel ([#7756](https://github.com/ROCm/aiter/pull/7756))
- 2026-11-13 — [HIP] [Feature] Add group/varlen and sliding-window support to the hd128 opus forward ([#7584](https://github.com/ROCm/aiter/pull/7584))
- 2026-11-13 — [ASM] [HIP] Sol-Attn: gfx950 kernels ([#7794](https://github.com/ROCm/aiter/pull/7794))
- 2026-11-06 — [Triton/Gluon] [ASM] [HIP] MHAv4 per-row block-sparse geometry, LSE and ragged KV on gfx950 ([#6575](https://github.com/ROCm/aiter/pull/6575))
- 2026-11-03 — [ASM] [HIP] Mha v4: gfx950 hd256 mxfp4/6 kernels with per-batch seqlens_k ([#7173](https://github.com/ROCm/aiter/pull/7173))
- 2026-10-28 — [ASM] [HIP] Mha v4: LSE on sorted-sparse, kernel race fixes, gfx950 refresh ([#6841](https://github.com/ROCm/aiter/pull/6841))
- 2026-10-26 — [ASM] [HIP] [OPUS] Add gfx950 MLA v4.1 and split-K for the opus MLA sparse prefill and move it to ctypes ([#6675](https://github.com/ROCm/aiter/pull/6675))

Removed upstream (no longer listed): `op_tests/test_mha_flydsl.py`

## Files and entry points

- [`csrc/include/fmha_fwd_bf16_opus_launch.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/fmha_fwd_bf16_opus_launch.h) · *changed*
  `resolve_scale`, `fill_d128_kargs`, `d128_preflight`, `launch_d128`, `launch_d192_v128`, `fmha_fwd_bf16_opus_launch`
- [`csrc/include/fmha_fwd_hd128_bf16_opus.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/fmha_fwd_hd128_bf16_opus.h) · *changed*
  `gqa_d128_kernel`
- [`csrc/include/fmha_fwd_hd128_bf16_opus_defs.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/fmha_fwd_hd128_bf16_opus_defs.h) · *changed*
  `ceil_div`
- [`csrc/include/fmha_fwd_hd128_bf16_opus_kernel.hpp`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/fmha_fwd_hd128_bf16_opus_kernel.hpp) · *changed*
  `gqa_d128_kernel`
- [`csrc/include/fmha_fwd_hd192_v128_bf16_opus_defs.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/fmha_fwd_hd192_v128_bf16_opus_defs.h)
  `ceil_div`
- [`csrc/include/fmha_fwd_hd192_v128_bf16_opus_kernel.hpp`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/fmha_fwd_hd192_v128_bf16_opus_kernel.hpp)
  `gqa_d192_v128_kernel`
- [`csrc/include/mha_v4_quant.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/mha_v4_quant.h) · *changed*
  `rotate_activation_hd128`, `rotate_activation_mxfp8_quant`, `rotate_activation_mxfp8_quant_k_hd256`, `rotate_activation_mxfp6_quant`, `rotate_activation_mxfp6_quant_k`, `quantize_v_mxfp6_fp6_p`, `rotate_activation_mxfp4_quant`, `rotate_activation_mxfp4_quant_k` +3
- [`csrc/include/torch/fmha_fwd_bf16_opus.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/torch/fmha_fwd_bf16_opus.h) · *changed*
  `fmha_fwd_bf16_opus_fwd`
- [`csrc/include/torch/mha_v4_fwd.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/torch/mha_v4_fwd.h) · *changed*
  `fmha_v4_fwd`, `fmha_v4_fwd_thd`, `fmha_v4_fwd_sparse`, `fmha_v4_fwd_sol`, `mha_v4_sparse_work_table`
- [`csrc/kernels/mha_native/mha_fwd_native_splitkv.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mha_native/mha_fwd_native_splitkv.cu)
  `mha_fwd_native_splitkv`
- [`csrc/kernels/mha_native/mha_native.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mha_native/mha_native.h)
  `mha_fwd_native_splitkv`
- [`csrc/kernels/mha_v4_quant.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mha_v4_quant.cu) · *changed*
  `hadamard_rotate_activation_hd128_kernel`, `hadamard_rotate_activation_mxfp8_quant_kernel`, `hadamard_rotate_activation_mxfp6_quant_kernel`, `hadamard_rotate_activation_mxfp4_quant_kernel`, `quantize_v_mxfp4_kernel`, `quantize_v_mxfp6_fp6_p_kernel`, `k_smooth_mean_moments_kernel`, `k_smooth_mean_gate_kernel`
- [`csrc/include/attention_ck.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/attention_ck.h)
  `pa_fwd_naive`
- [`csrc/include/attention_dtypes.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/attention_dtypes.h)
- [`csrc/include/fmha_fwd_hd192_v128_bf16_opus.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/fmha_fwd_hd192_v128_bf16_opus.h)
  `gqa_d192_v128_kernel`
- [`csrc/include/mha_common.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/mha_common.h)
  `ParsePhiloxCudaState`
- [`csrc/include/mha_fwd.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/mha_fwd.h)
  `__attribute__`
- [`csrc/include/torch/mha_batch_prefill.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/torch/mha_batch_prefill.h)
  `mha_batch_prefill`
- [`csrc/include/torch/mha_fwd.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/torch/mha_fwd.h)
  `mha_fwd`
- [`csrc/include/torch/mha_v3_fwd.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/torch/mha_v3_fwd.h)
  `fmha_v3_fwd`
- [`csrc/include/torch/mha_v3_varlen_fwd.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/torch/mha_v3_varlen_fwd.h)
  `fmha_v3_varlen_fwd`
- [`csrc/include/torch/mha_varlen_fwd.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/torch/mha_varlen_fwd.h)
- [`csrc/kernels/mha_common.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mha_common.cu)
  `ParsePhiloxCudaState`
- [`csrc/kernels/mha_native/fmha_fwd_d64_bf16_combine.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mha_native/fmha_fwd_d64_bf16_combine.cu)
  `__launch_bounds__`
- [`csrc/kernels/mha_native/fmha_fwd_d64_bf16_msk0_split.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mha_native/fmha_fwd_d64_bf16_msk0_split.cu)
  `__launch_bounds__`
- [`csrc/kernels/mha_native/fmha_fwd_d64_bf16_msk1_split.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mha_native/fmha_fwd_d64_bf16_msk1_split.cu)
  `__launch_bounds__`
- [`csrc/kernels/mha_native/fused/op_combine.hpp`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mha_native/fused/op_combine.hpp)
- [`csrc/kernels/mha_native/fused/op_epilog.hpp`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mha_native/fused/op_epilog.hpp)
- [`csrc/kernels/mha_native/fused/op_gemm.hpp`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mha_native/fused/op_gemm.hpp)
  `gemm0`, `gemm1_bpermute`
- [`csrc/kernels/mha_native/fused/op_lds.hpp`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mha_native/fused/op_lds.hpp) · *changed*
- [`csrc/kernels/mha_native/fused/op_softmax.hpp`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mha_native/fused/op_softmax.hpp)
- [`csrc/kernels/mha_native/fused/pipeline.hpp`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mha_native/fused/pipeline.hpp)
- [`csrc/kernels/mha_native/mha_native_launch.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mha_native/mha_native_launch.h)
- [`csrc/kernels/mha_native/runner/params.hpp`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mha_native/runner/params.hpp)
- [`csrc/include/fmha_fwd_hd128_bf16_opus_swa.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/fmha_fwd_hd128_bf16_opus_swa.h) · **new**
  `gqa_d128_swa_kernel`
- [`csrc/include/fmha_fwd_hd128_bf16_opus_swa_kernel.hpp`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/fmha_fwd_hd128_bf16_opus_swa_kernel.hpp) · **new**
  `gqa_d128_swa_kernel`

## Tests and benchmarks

- [`op_tests/test_flydsl_fmha.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_fmha.py)
- [`op_tests/test_fmha_fwd_mxfp8_asm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_fmha_fwd_mxfp8_asm.py)
- [`op_tests/test_fmha_fwd_with_sink_asm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_fmha_fwd_with_sink_asm.py)
- [`op_tests/test_fmha_fwd_with_sink_varlen_asm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_fmha_fwd_with_sink_varlen_asm.py)
- [`op_tests/test_mha.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mha.py)
- [`op_tests/test_mha_fp8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mha_fp8.py)
- [`op_tests/test_mha_native_splitkv.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mha_native_splitkv.py)
- [`op_tests/test_mha_optional_flydsl.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mha_optional_flydsl.py)
- [`op_tests/test_mha_varlen.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mha_varlen.py)
- [`op_tests/test_mha_varlen_fp8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mha_varlen_fp8.py)
- [`op_tests/test_mha_varlen_large_kv.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mha_varlen_large_kv.py)
