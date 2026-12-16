---
title: "Prefill and full attention: AITER flydsl"
kind: implementation_knowledge
operator: attention_prefill_fmha
backend: flydsl
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Prefill and full attention — AITER flydsl

Tiled attention interleaves QK products, online softmax and probability-value products. Inference paths require the correct causal or variable-length mask, head layout and KV-cache contract. Use forward entry points with dropout disabled.

FlyDSL wrappers compile and cache specialized builders. The builder, layout helpers and wrapper arguments jointly define the implementation. Separate first-use compilation from steady-state timing.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files (1 more in `git log e9995854a..3d4c106a1` on these files):

- 2026-12-16 — [FlyDSL] [Perf] Accelerate dense flash_attn_func on gfx950 (1.35x vs CK) ([#9749](https://github.com/ROCm/aiter/pull/9749))
- 2026-12-15 — [FlyDSL] [Kernel] gfx950 flash_attn_varlen_func: FlyDSL kernel for the bf16/fp16 calls that ran on CK (1.18x geomean) ([#9742](https://github.com/ROCm/aiter/pull/9742))
- 2026-12-15 — [FlyDSL] [AOT] Move the AOT runtime modules from aiter/ops/flydsl to aiter/aot/flydsl ([#9671](https://github.com/ROCm/aiter/pull/9671))
- 2026-12-09 — [FlyDSL] gfx950 batch prefill: replace CK as the default for bf16/fp16 linear KV (1.41x geomean) ([#9194](https://github.com/ROCm/aiter/pull/9194))
- 2026-11-27 — [FlyDSL] generalize gfx942 FMHA varlen backward to head dims 64..192 ([#6522](https://github.com/ROCm/aiter/pull/6522))
- 2026-11-26 — [FlyDSL] Launch the planner, GDN, conv3d, FP8 attention and MegaMoE launchers through the AOT cache ([#8600](https://github.com/ROCm/aiter/pull/8600))
- 2026-11-11 — [FlyDSL] [FMHA] Paged-KV mha forward prefill ([#7553](https://github.com/ROCm/aiter/pull/7553))
- 2026-11-03 — [FlyDSL] FMHA gfx1250: per-tensor fp8 descales for the a8w8 kernel ([#7214](https://github.com/ROCm/aiter/pull/7214))
- 2026-11-02 — [FlyDSL] gfx1201 (RDNA4) FlyDSL BF16 attention optimizations & FP8 attention implementation ([#4188](https://github.com/ROCm/aiter/pull/4188))
- 2026-10-27 — [FlyDSL] Tdm new interface refactor: make_tdm_atom -> make_tile_tdm_atom ([#6718](https://github.com/ROCm/aiter/pull/6718))
- 2026-10-27 — [FlyDSL] [FMHA][gfx1250] FP8/BF8 Support. ([#6702](https://github.com/ROCm/aiter/pull/6702))
- 2026-10-26 — [FlyDSL] [gfx1250] FMHA prefill: support v_hdim 256 ([#6897](https://github.com/ROCm/aiter/pull/6897))

Moved: `aiter/ops/flydsl/kernels/flash_attn_func_gfx1201.py` → `aiter/ops/flydsl/kernels/fmha_gfx1201/flash_attn_func.py`; `aiter/ops/flydsl/kernels/fmha_gfx1250/fmha_b16_buffer_managers.py` → `aiter/ops/flydsl/kernels/fmha_gfx1250/fmha_buffer_managers.py`

## Files and entry points

- [`aiter/ops/flydsl/fmha_kernels.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/fmha_kernels.py) · *changed* — High-level FlyDSL Flash Attention APIs.
  `flydsl_flash_attn_func`, `flydsl_flash_attn_varlen_fwd`, `flydsl_flash_attn_paged_fwd`, `flydsl_mha_batch_prefill`, `flydsl_mha_varlen_fwd`, `flydsl_mha_fwd`, `flydsl_flash_attn_batch_fwd`, `flydsl_flash_attn_varlen_bwd` +13
- [`aiter/ops/flydsl/kernels/flash_attn_func_fp8_gfx950.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/flash_attn_func_fp8_gfx950.py) · *changed* — FlyDSL Flash Attention fp8 (e4m3fn) forward for gfx950.
  `flydsl_flash_attn_fp8_supported`, `flydsl_flash_attn_fp8_func`, `_is_valid_softmax_scale`, `_fp8_rescale_threshold`, `_gpu_arch_cached`, `_num_cu_cached`, `_gpu_arch`, `_num_cu` +5
- [`aiter/ops/flydsl/kernels/fmha_gfx1201/flash_attn_func.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/fmha_gfx1201/flash_attn_func.py) · *changed* — BF16/F16 Flash Attention kernel for gfx1201 (RDNA4).
  `get_flash_attn_lds_bytes`, `build_flash_attn_func_module`
- [`aiter/ops/flydsl/kernels/fmha_gfx1250/fmha_buffer_managers.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/fmha_gfx1250/fmha_buffer_managers.py) · *changed* — Q/K/V staging managers for the gfx1250 MHA kernels.
  `ProducerCtx`, `BufferOpDescriptor`, `AsyncCopyDescriptor`, `TdmCopyDescriptor`, `TdmGatherCopyDescriptor`, `QManagerV1`, `KManagerV1`, `VManagerV1` +23
- [`aiter/ops/flydsl/kernels/fmha_gfx1250/fmha_fwd_prefill_a16w16_m32x8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/fmha_gfx1250/fmha_fwd_prefill_a16w16_m32x8.py) · *changed* — MHA Forward Prefill kernel — ``m32x8`` design, gfx1250 (MI400 / mi450).
  `WarpType`, `kv_split_bytes`, `pick_n_block`, `build_fmha_fwd_prefill_a16w16_m32x8`, `flash_attn_a16w16_m32x8_supported`, `flash_attn_varlen_m32x8`, `flash_attn_paged_m32x8`, `flash_attn_batch_m32x8` +18
- [`aiter/ops/flydsl/kernels/fmha_gfx950/flash_attn_fp8_gfx950.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/fmha_gfx950/flash_attn_fp8_gfx950.py) · *changed* — gfx950 DUALWAVE_SWP FP8 flash attention.
  `build_flash_attn_dualwave_swp_fp8_module`
- [`aiter/ops/flydsl/kernels/fmha_gfx950/op_combine.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/fmha_gfx950/op_combine.py) · *changed* — Split-K combine pass and workspace sizing.
  `DualwaveSplitKCombineContext`, `DualwaveSplitKCombineHelper`, `dualwave_splitk_workspace_elems`
- [`aiter/ops/flydsl/kernels/fmha_gfx950/op_epilog.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/fmha_gfx950/op_epilog.py) · *changed* — Epilogue: output packing and the dense / split-K partial stores.
  `DualwaveFp8StoreHelper`
- [`aiter/ops/flydsl/kernels/fmha_gfx950/op_gemm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/fmha_gfx950/op_gemm.py) · *changed* — The two GEMMs: QK^T and PV.
  `DualwaveFp8GemmHelper`
- [`aiter/ops/flydsl/kernels/fmha_gfx950/op_lds.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/fmha_gfx950/op_lds.py) · *changed* — LDS data movement: Q load, K/V global->LDS, LDS->VGPR.
  `DualwaveFp8QLoader`, `DualwaveFp8PageIdLoader`, `DualwaveFp8KvGmemToLdsLoader`, `DualwaveFp8KvLdsToVgprLoader`
- [`aiter/ops/flydsl/kernels/fmha_gfx950/op_softmax.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/fmha_gfx950/op_softmax.py) · *changed* — Online softmax, with causal / seq-pad masking.
  `DualwaveFp8SoftmaxHelper`
- [`aiter/ops/flydsl/kernels/fmha_gfx950/pipeline.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/fmha_gfx950/pipeline.py) · *changed* — Per-block forward pass: shared primitives, traits, and the kernel context.
  `DualwaveSwpFp8Traits`, `dualwave_fp8_dma_per_iter`, `DualwaveFp8KernelContext`, `_round_up_16`, `_waitcnt_vm_n`, `_s_setprio`, `_read_exec_i64`, `_ds_read_tr8_b64_imm` +34
- [`aiter/ops/flydsl/kernels/fmha_dense_gfx950.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/fmha_dense_gfx950.py) · **new** — Dense BSHD flash attention forward on gfx950.
  `build_dense_fwd`
- [`aiter/ops/flydsl/kernels/varlen_fwd_gfx950.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/varlen_fwd_gfx950.py) · **new** — FlyDSL varlen flash-attention forward for gfx950.
  `build_varlen_fwd`
- [`aiter/ops/flydsl/kernels/batch_prefill_gfx950.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/batch_prefill_gfx950.py) · **new** — FlyDSL batch-prefill (paged KV) forward for gfx950.
  `build_batch_prefill`
- [`aiter/ops/flydsl/kernels/fmha_gfx950/operand_layouts.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/fmha_gfx950/operand_layouts.py) · **new** — MFMA ownership views for the paged K stripes and shuffled V vectors.
  `wide_fp8_mma`, `shuffled_v_copy`, `shuffled_v_layout`, `shuffled_v_tokens`, `k_stripe_layout`, `probability_word_layout`, `probability_swap_pairs`, `probability_tokens` +3

## Tests and benchmarks

- [`op_tests/test_flydsl_fmha.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_fmha.py)
- [`op_tests/test_fmha_fwd_mxfp8_asm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_fmha_fwd_mxfp8_asm.py)
- [`op_tests/test_fmha_fwd_with_sink_asm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_fmha_fwd_with_sink_asm.py)
- [`op_tests/test_fmha_fwd_with_sink_varlen_asm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_fmha_fwd_with_sink_varlen_asm.py)
- [`op_tests/triton_tests/attention/test_na3d_flash.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_na3d_flash.py)
