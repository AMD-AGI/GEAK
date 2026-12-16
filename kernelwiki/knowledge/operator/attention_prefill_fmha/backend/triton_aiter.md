---
title: "Prefill and full attention: AITER triton"
kind: implementation_knowledge
operator: attention_prefill_fmha
backend: triton
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Prefill and full attention — AITER triton

Tiled attention interleaves QK products, online softmax and probability-value products. Inference paths require the correct causal or variable-length mask, head layout and KV-cache contract. Use forward entry points with dropout disabled.

Follow the public Python wrapper into the launchable Triton function. Tune only parameters that reach that launch; architecture-specific JSON and wrapper-derived split counts can override apparent defaults.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files (10 more in `git log e9995854a..3d4c106a1` on these files):

- 2026-12-09 — [Triton/Gluon] [HIP] MHA v4: refuse buffers past 4 GiB instead of returning wrong results ([#9459](https://github.com/ROCm/aiter/pull/9459))
- 2026-11-10 — [Triton/Gluon] [GFX950] Mha v4 gluon kernel production ([#7192](https://github.com/ROCm/aiter/pull/7192))
- 2026-11-06 — [Triton/Gluon] [Feature] MHA: add out_dtype to the Triton forward entry point ([#7232](https://github.com/ROCm/aiter/pull/7232))
- 2026-11-05 — [Triton/Gluon] Add FP8 Flash Attention v2 kernel (gfx942/gfx950) ([#5577](https://github.com/ROCm/aiter/pull/5577))
- 2026-11-04 — [Triton/Gluon] MHAv4 split-KV ([#6560](https://github.com/ROCm/aiter/pull/6560))
- 2026-11-03 — [Triton/Gluon] Add MXFP8 Flash Attention v2 (gfx950 / CDNA4) ([#5578](https://github.com/ROCm/aiter/pull/5578))
- 2026-10-29 — [Triton/Gluon] [GFX950] Productize gluon mha kernel from GFX950-gluon-tutorials ([#5153](https://github.com/ROCm/aiter/pull/5153))
- 2026-10-28 — [Triton/Gluon] bench_sage: diffusion-calibrated input distributions, and a deferred MoE import ([#6869](https://github.com/ROCm/aiter/pull/6869))
- 2026-10-28 — [Triton/Gluon] MHA MXFP8 subtiled kernel ([#7045](https://github.com/ROCm/aiter/pull/7045))
- 2026-10-27 — [Triton/Gluon] MHA FP8 subtiled kernel ([#6508](https://github.com/ROCm/aiter/pull/6508))
- 2026-10-22 — [Triton/Gluon] [FlyDSL] fix cuda and dtype assignments in triton UTs ([#6783](https://github.com/ROCm/aiter/pull/6783))
- 2026-10-21 — [Triton/Gluon] [Bugfix] Scale gfx942 Sage probabilities before FP8 conversion ([#6138](https://github.com/ROCm/aiter/pull/6138))

Moved: `aiter/ops/triton/_triton_kernels/flash_attn_triton_amd/common.py` → `aiter/ops/triton/_triton_kernels/attention/dao_ai/common.py`; `aiter/ops/triton/_triton_kernels/flash_attn_triton_amd/fwd_prefill.py` → `aiter/ops/triton/_triton_kernels/attention/dao_ai/fwd_prefill.py`; `aiter/ops/triton/_triton_kernels/flash_attn_triton_amd/interface_v2.py` → `aiter/ops/triton/_triton_kernels/attention/dao_ai/interface_v2.py`; `aiter/ops/triton/_triton_kernels/flash_attn_triton_amd/interface_v3.py` → `aiter/ops/triton/_triton_kernels/attention/dao_ai/interface_v3.py`; `aiter/ops/triton/_triton_kernels/flash_attn_triton_amd/utils.py` → `aiter/ops/triton/_triton_kernels/attention/dao_ai/utils.py`

Removed upstream (no longer listed): `op_tests/test_mha_flydsl.py`

## Files and entry points

- [`aiter/ops/triton/attention/chunked_pa_prefill.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/chunked_pa_prefill.py) — Unified attention for mixed prefill (multi-token) and decode (single-token) sequences with paged KV cache.
  `chunked_prefill_paged_decode`
- [`aiter/ops/triton/attention/dsv4_indexer.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/dsv4_indexer.py) · *changed* — Compute indexer scores.
  `indexer_fwd`, `indexer_bwd`, `dsv4_indexer`, `_causal_mask`
- [`aiter/ops/triton/attention/extend_attention.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/extend_attention.py) — Memory-efficient attention for prefill.
  `extend_attention_fwd`, `redundant_attention`
- [`aiter/ops/triton/attention/fav3_sage.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/fav3_sage.py) · *changed* — Return Triton launch config for fav3_sage ``sage_fwd``.
  `get_sage_fwd_configs`, `fav3_sage_wrapper_func`, `fav3_sage_func`, `_load_sage_fwd_tables`, `_FAv3SageWrapperFunc`
- [`aiter/ops/triton/attention/fav3_sage_attention_mxfp4_wrapper.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/fav3_sage_attention_mxfp4_wrapper.py) — Returns tuned config for MXFP4 on supported architectures.
  `get_sage_fwd_configs_mxfp4`, `fav3_sage_mxfp4_wrapper`, `fav3_sage_mxfp4_func`, `_FAv3SageMXFP4WrapperFunc`
- [`aiter/ops/triton/attention/mha.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/mha.py) · *changed* — True when the Gluon MHA forward kernel can actually run on this device.
  `is_gluon_available`, `is_gluon_async_copy_ok`, `mha_set_use_fused_bwd_kernel`, `mha_set_impl`, `mha_set_use_int64_strides`, `mha_set_swizzle`, `gluon_forward_unsupported_reason`, `check_gluon_forward_support` +15
- [`aiter/ops/triton/attention/mha_v3.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/mha_v3.py) · *changed* — FlashAttention v3 entry point.
  `flash_attn_func`, `flash_attn_varlen_func`, `flash_attn_with_kvcache_fake_tensor`, `flash_attn_with_kvcache`, `flash_attn_fp8_func`, `flash_attn_varlen_fp8_func`, `_flash_attn_forward`, `_flash_attn_backward` +8
- [`aiter/ops/triton/attention/na3d_flash.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/na3d_flash.py) — 3D neighborhood flash attention launcher.
  `na3d_flash_attn`
- [`aiter/ops/triton/attention/pa_prefill.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/pa_prefill.py) — Paged attention prefill for multi-token context processing with paged KV cache.
  `context_attention_fwd`
- [`aiter/ops/triton/attention/pod_attention.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/pod_attention.py) · *changed* — POD (Prefill-On-Decode) fused attention for simultaneous prefill and decode execution.
  `pod_attention`, `get_num_splits_and_buffer_sizes`
- [`aiter/ops/triton/attention/prefill_attention.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/prefill_attention.py) — Memory-efficient attention for prefill.
  `context_attention_fwd`
- [`aiter/ops/triton/attention/utils.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/utils.py) · *changed* — Convert a dense block attention mask to a ragged look-up table of KV block indices per (batch, head, q_block).
  `block_attn_mask_to_ragged_lut`, `lse_merge`, `sol_prepare`, `_load_block_kb_bounds`, `_lse_merge_config`, `_e8m0_dequantize`, `_e8m0_quantize`, `_sol_attn_pool_kv_quant` +17
- [`aiter/ops/triton/fusions/attn_res.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/fusions/attn_res.py) — Attention-residual (residual candidate gating) forward.
  `attn_res_fwd`, `attn_res_gate`, `_tensor_spec`, `_fresh_tensor_spec`, `_int_spec`, `_next_pow2`, `_dtype_max`, `_pick_attn_res_separate_bl` +14
- [`aiter/ops/triton/quant/mxfp6_fmha_pack.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/quant/mxfp6_fmha_pack.py) · *changed* — MXFP6-E2M3 packing utilities for the gfx950 MHA v4 kernels.
  `fp6_k_raw_buffer_sizes`, `quantize_fp6_v_clean_triton`, `quantize_fp6_v_data_scale_triton`, `quantize_fp6_lastdim_triton`, `fill_fp6_k_scale_tails`, `reorder_fp6_k_lds_order_triton`, `quantize_fp6_k_lds_order_triton`, `fp6_k_lds_order_views_from_raw` +15
- [`aiter/ops/triton/quant/sage_attention_quant_wrappers.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/quant/sage_attention_quant_wrappers.py) · *changed* — Round a V sequence length up to the 128-token FP4 packing tile.
  `sage_quant_mxfp4`, `fp4_v_padded_sequence`, `fp4_v_raw_buffer_size`, `pack_v_mxfp4_colmajor_raw`, `sage_quant_v_mxfp4`, `sage_quant_mxfp6`, `sage_quant`, `rotation_smooth_qk` +6
- [`aiter/ops/triton/_triton_kernels/attention/chunked_pa_prefill.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/attention/chunked_pa_prefill.py)
  `cdiv_fn`, `_kernel_paged_attention_2d`
- [`aiter/ops/triton/_triton_kernels/attention/extend_attention.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/attention/extend_attention.py) — Memory-efficient attention for prefill.
  `_fwd_kernel`, `_get_config`
- [`aiter/ops/triton/_triton_kernels/attention/fav3_sage_attention.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/attention/fav3_sage_attention.py) · *changed* — Calculate the window boundaries for a query block.
  `map_dims`, `compute_window_bounds`, `classify_window_blocks`, `handle_padded_last_block`, `compute_padding_info`, `compute_block_masking`, `sage_fwd`, `_sage_fwd_no_mask` +3
- [`aiter/ops/triton/_triton_kernels/attention/fav3_sage_attention_mxfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/attention/fav3_sage_attention_mxfp4.py) — Calculate padding information for the last K block.
  `compute_padding_info`, `compute_block_masking`, `sage_fwd_mxfp4`, `_sage_fwd_no_mask_mxfp4`, `_sage_fwd_mask_mxfp4`, `_sage_fwd_blocksparse_nomask_mxfp4`, `_sage_fwd_blocksparse_mask_mxfp4`
- [`aiter/ops/triton/_triton_kernels/attention/mha.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/attention/mha.py) · *changed*
  `_cdiv_fn`, `_load_fn`, `_compute_alibi_block`, `_attn_fwd_inner`, `_attn_fwd`, `_get_config`
- [`aiter/ops/triton/_triton_kernels/attention/na3d_flash.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/attention/na3d_flash.py) — Triton flash-style 3D neighborhood attention.
  `_get_config`, `_na3d_flash_fwd`
- [`aiter/ops/triton/_triton_kernels/attention/pa_prefill.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/attention/pa_prefill.py)
  `_fwd_kernel`, `_fwd_kernel_alibi`
- [`aiter/ops/triton/_triton_kernels/attention/pod_attention.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/attention/pod_attention.py) · *changed*
  `read_realtime`, `get_cu_id`, `pod_persistent`
- [`aiter/ops/triton/_triton_kernels/attention/prefill_attention.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/attention/prefill_attention.py) — Memory-efficient attention for prefill.
  `_fwd_kernel`
- [`aiter/ops/triton/_triton_kernels/common/mha_kernel_utils.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/common/mha_kernel_utils.py)
  `_compute_fp8_scaling_factors`
- [`aiter/ops/triton/_triton_kernels/attention/dao_ai/common.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/attention/dao_ai/common.py) · *changed* — Triton kernel helper functions shared across flash attention modules.
  `attention_mask`, `compute_alibi_block`, `compute_fp8_scaling_factors`, `cast_to_fp8`, `apply_rotary_emb`, `apply_rotary`, `_cast_varlen_to_fp8_kernel_2d`, `_rotary_kernel` +2
- [`aiter/ops/triton/_triton_kernels/attention/dao_ai/fwd_prefill.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/attention/dao_ai/fwd_prefill.py) · *changed* — Calculate the window boundaries for a query block.
  `get_fwd_prefill_configs`, `compute_window_bounds`, `classify_window_blocks`, `handle_padded_last_block`, `compute_padding_info`, `compute_block_masking`, `attn_fwd`, `attention_forward_prefill_triton_impl` +1
- [`aiter/ops/triton/_triton_kernels/attention/dao_ai/interface_v2.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/attention/dao_ai/interface_v2.py) · *changed*
  `fwd`, `bwd`, `varlen_fwd`, `varlen_bwd`, `fwd_kvcache`
- [`aiter/ops/triton/_triton_kernels/attention/dao_ai/interface_v3.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/attention/dao_ai/interface_v3.py) · *changed* — Flash Attention v3 forward pass compatible interface for AMD Triton implementation.
  `fwd`, `bwd`, `fwd_combine`, `get_scheduler_metadata`
- [`aiter/ops/triton/_triton_kernels/attention/dao_ai/utils.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/attention/dao_ai/utils.py) · *changed* — Utilities for Flash Attention Triton AMD backend.
  `GpuArch`, `is_fp8`, `get_shape_from_layout`, `get_stride_from_layout`, `get_padded_headsize`, `round_multiple`, `is_hip`, `get_arch` +1
- [`aiter/ops/triton/_triton_kernels/fusions/attn_res.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/fusions/attn_res.py) — AttnRes forward, ported from fla 0.5.2 ``attnres_fwd_kernel``.
  `attnres_fwd_kernel`
- [`aiter/ops/triton/_triton_kernels/quant/sage_attention_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/quant/sage_attention_quant.py) · *changed* — Pack true MXFP4 V with per-(channel, 32-token-block) E8M0 scales.
  `mha_v4_per_tensor_amax_kernel`, `mha_v4_per_tensor_scale_kernel`, `mha_v4_per_tensor_quant_kernel`, `sage_quant_v_kernel`, `sage_quant_v_amax_partial_kernel`, `sage_quant_v_amax_finalize_kernel`, `sage_quant_v_mxfp4_colmajor_kernel`, `sage_quant_kernel` +12
- [`aiter/ops/triton/attention/mha_fp8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/mha_fp8.py) · **new** — Multi-head attention forward with per-tensor fp8 (e4m3) Q, K and V.
  `get_mha_fwd_config`, `get_wmma_layouts`, `mha_fwd`, `mha_varlen_fwd`, `_get_varlen_config`, `_max_offset`
- [`aiter/ops/triton/attention/mha_mxfp8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/mha_mxfp8.py) · **new** — Multi-head attention forward with per-tensor fp8 (e4m3) Q, K and V.
  `get_mha_fwd_config`, `get_wmma_layouts`, `mha_fwd`
- [`aiter/ops/triton/attention/mxfp8_attention.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/mxfp8_attention.py) · **new** — Forward pass of MXFP8 Flash Attention v2.
  `mxfp8_attention_forward`, `mxfp8_attention_backward`, `_get_f8_bwd_dtype`, `_get_tl_f8_bwd_dtype`
- [`aiter/ops/triton/_triton_kernels/attention/mxfp8_attention_kernel.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/attention/mxfp8_attention_kernel.py) · **new** — Fused Attention =============== This is a Triton implementation of the Flash Attention v2 algorithm from Tri Dao (https://tridao.me/publications/flash2/flash2.pdf) Credits: OpenAI kernel team, AMD ML Frameworks Triton t…
  `get_shape_from_layout`, `get_strides_from_layout`, `cdiv_fn`, `load_fn`, `get_autotune_fwd_configs`, `attn_fwd_mxfp8`, `get_padded_head_dim`, `get_autotune_bwd_configs` +6
- [`aiter/ops/triton/attention/block_scale_fp8_attention.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/block_scale_fp8_attention.py) · **new** — Public Python wrapper for the block-scale FP8 Flash Attention v2 Triton kernels.
  `block_scale_fp8_attention`, `_pad_head`, `_bshd_strides`, `_compact_lse`, `_check_block_scale_args`, `_launch_fwd`
- [`aiter/ops/triton/_triton_kernels/attention/block_scale_fp8_attention_kernel.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/attention/block_scale_fp8_attention_kernel.py) · **new** — Triton implementation of Flash Attention v2 with FP8 block-scaling support.
  `get_padded_headsize`, `pad_scale_block_count`, `cdiv_fn`, `dropout_offsets`, `dropout_rng`, `dropout_mask`, `load_fn`, `compute_alibi_block` +10
- [`aiter/ops/triton/_triton_kernels/attention/lse_merge.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/attention/lse_merge.py) · **new** — Triton kernel merging attention partials computed over disjoint key ranges by their log-sum-exp.
  `_lse_merge_kernel`

## Tuned configs

Tuning choices read by the matching wrapper, not proof of a gain. Per-shape files override DEFAULT.

- [`aiter/ops/triton/configs/gfx1101/triton/attention/mha`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1101/triton/attention/mha)
- [`aiter/ops/triton/configs/gfx1150/triton/attention/mha`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1150/triton/attention/mha)
- [`aiter/ops/triton/configs/gfx1151/triton/attention/mha`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1151/triton/attention/mha)
- [`aiter/ops/triton/configs/gfx1200/triton/attention/mha`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1200/triton/attention/mha)
- [`aiter/ops/triton/configs/gfx1201/triton/attention/mha`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1201/triton/attention/mha)
- [`aiter/ops/triton/configs/gfx1250/triton/attention/chunk_delta_attn`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/attention/chunk_delta_attn)
- [`aiter/ops/triton/configs/gfx1250/triton/attention/extend_attention`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/attention/extend_attention)
- [`aiter/ops/triton/configs/gfx1250/triton/attention/mha`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/attention/mha)
- [`aiter/ops/triton/configs/gfx942/triton/attention/chunk_delta_attn`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/attention/chunk_delta_attn)
- [`aiter/ops/triton/configs/gfx942/triton/attention/extend_attention`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/attention/extend_attention)
- [`aiter/ops/triton/configs/gfx942/triton/attention/fav3_sage`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/attention/fav3_sage)
- [`aiter/ops/triton/configs/gfx942/triton/attention/mha`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/attention/mha)
- [`aiter/ops/triton/configs/gfx942/triton/attention/na3d_flash`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/attention/na3d_flash)
- [`aiter/ops/triton/configs/gfx950/triton/attention/chunk_delta_attn`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/attention/chunk_delta_attn)
- [`aiter/ops/triton/configs/gfx950/triton/attention/extend_attention`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/attention/extend_attention)
- [`aiter/ops/triton/configs/gfx950/triton/attention/fav3_sage`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/attention/fav3_sage)
- [`aiter/ops/triton/configs/gfx950/triton/attention/fav3_sage_mxfp4`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/attention/fav3_sage_mxfp4)
- [`aiter/ops/triton/configs/gfx950/triton/attention/mha`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/attention/mha)
- [`aiter/ops/triton/configs/gfx950/triton/attention/na3d_flash`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/attention/na3d_flash)
- [`aiter/ops/triton/configs/gfx950/triton/fusions/attn_res_gate_separate`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/fusions/attn_res_gate_separate)
- [`aiter/ops/triton/configs/gfx950/triton/fusions/attn_res_gate_separate_close_block`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/fusions/attn_res_gate_separate_close_block)
- [`aiter/ops/triton/configs/gfx950/triton/fusions/attn_res_sequence`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/fusions/attn_res_sequence)

## Tests and benchmarks

- [`op_tests/test_flydsl_fmha.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_fmha.py)
- [`op_tests/test_fmha_fwd_mxfp8_asm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_fmha_fwd_mxfp8_asm.py)
- [`op_tests/test_fmha_fwd_with_sink_asm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_fmha_fwd_with_sink_asm.py)
- [`op_tests/test_fmha_fwd_with_sink_varlen_asm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_fmha_fwd_with_sink_varlen_asm.py)
- [`op_tests/test_mha.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mha.py)
- [`op_tests/test_mha_fp8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mha_fp8.py)
- [`op_tests/test_mha_native_splitkv.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mha_native_splitkv.py)
- [`op_tests/triton_tests/attention/test_dsv4_indexer.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_dsv4_indexer.py)
- [`op_tests/triton_tests/attention/test_fav3_sage.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_fav3_sage.py)
- [`op_tests/triton_tests/attention/test_fav3_sage_compile.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_fav3_sage_compile.py)
- [`op_tests/triton_tests/attention/test_na3d_flash.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_na3d_flash.py)

## Older notes

[GEAK implementation notes](triton.md) — dated; check their source revision before reusing a claim.
