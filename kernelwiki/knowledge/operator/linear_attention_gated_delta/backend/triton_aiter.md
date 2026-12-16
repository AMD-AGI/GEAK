---
title: "Linear attention and gated delta rules: AITER triton"
kind: implementation_knowledge
operator: linear_attention_gated_delta
backend: triton
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Linear attention and gated delta rules — AITER triton

Prefill commonly uses chunked state updates while decode applies a recurrent update. State layout, gate transforms, convolution state and in-place update order must match the wrapper.

Follow the public Python wrapper into the launchable Triton function. Tune only parameters that reach that launch; architecture-specific JSON and wrapper-derived split counts can override apparent defaults.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files (5 more in `git log e9995854a..3d4c106a1` on these files):

- 2026-12-03 — [Triton/Gluon] FlashKDA: allow the pinned table upload inside a CUDA graph capture ([#9097](https://github.com/ROCm/aiter/pull/9097))
- 2026-12-01 — [Triton/Gluon] KDA packed decode: accept the fused conv1d weight ([#7225](https://github.com/ROCm/aiter/pull/7225))
- 2026-12-01 — [Triton/Gluon] [gfx950/1250] FlashKDA updates ([#8043](https://github.com/ROCm/aiter/pull/8043))
- 2026-11-24 — [Triton/Gluon] Move fast_launch to utils and key what Triton specializes on ([#8061](https://github.com/ROCm/aiter/pull/8061))
- 2026-11-18 — [Triton/Gluon] [OPUS] [FlyDSL] Route seventeen more ops through the kernel plugin interface ([#8075](https://github.com/ROCm/aiter/pull/8075))
- 2026-11-13 — [Triton/Gluon] Pipelining for fused GDN decode kernel, add ba partials reduction ([#7239](https://github.com/ROCm/aiter/pull/7239))
- 2026-11-05 — [Triton/Gluon] KDA cleanup ([#7034](https://github.com/ROCm/aiter/pull/7034))
- 2026-11-03 — [Gluon] Support a bf16 recurrent state in the fused GDN decode kernel ([#6884](https://github.com/ROCm/aiter/pull/6884))
- 2026-10-27 — [Triton/Gluon] KDA: faster FlashKDA and token-parallel intra forward on gfx950 ([#6177](https://github.com/ROCm/aiter/pull/6177))
- 2026-10-22 — [Triton/Gluon] [FlyDSL] fix cuda and dtype assignments in triton UTs ([#6783](https://github.com/ROCm/aiter/pull/6783))
- 2026-10-22 — [Triton/Gluon] Support BF16 state storage in gfx950 KDA ([#6672](https://github.com/ROCm/aiter/pull/6672))
- 2026-10-21 — [Triton/Gluon] Fused GDN decode kernel for any value/key head ratio (Qwen3.5/3.8) ([#6488](https://github.com/ROCm/aiter/pull/6488))

Removed upstream (no longer listed): `aiter/ops/triton/_triton_kernels/kimi_delta_attn/fast_launch.py`

## Files and entry points

- [`aiter/ops/triton/attention/chunk_kda.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/chunk_kda.py) · *changed* — Chunked Kimi Delta Attention prefill, Gluon on gfx1250 and gfx950: prepare, then the walk.
  `prepare_chunk_kda_metadata`, `chunk_kda_prepare`, `chunk_kda_walk`, `chunk_kda`, `_empty`, `_check_tokens`, `_check_index`, `_walk_gfx950`
- [`aiter/ops/triton/attention/kda.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/kda.py) · *changed* — Fused recurrent Kimi Delta Attention (KDA), gfx950/gfx1250 Gluon decode path.
  `fused_recurrent_kda`, `fused_recurrent_kda_packed_decode`
- [`aiter/ops/triton/gated_delta_net/fused_gdn_decode_qkvz.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gated_delta_net/fused_gdn_decode_qkvz.py) · *changed* — Fused Qwen3-Next Gated DeltaNet decode, with an optional FP8 quant epilogue.
  `fused_gdn_decode_qkvz_supported`, `fused_gdn_decode_qkvz`, `_uses_ratio_generic_kernel`, `_ratio_launch_config`, `_strided_rows`, `_arch_supported`, `_gluon_supported`
- [`aiter/ops/triton/gated_delta_net/fused_gdn_prefill_qkvz.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gated_delta_net/fused_gdn_prefill_qkvz.py) — Fused Qwen3-Next Gated DeltaNet *prefill*, with an FP8 group-quant epilogue.
  `FP8PrecisionConfig`, `gdn_prefill_group_fp8_quant_m1024_3071`, `gdn_prefill_group_fp8_quant_m12289_16384_b1_5`, `gdn_prefill_group_fp8_quant_m12289_16384_b6_15`, `gdn_prefill_group_fp8_quant_m3072_16384`, `fused_gdn_prefill_qkvz_supported`, `fused_gdn_prefill_qkvz`, `_arch_supported` +6
- [`aiter/ops/triton/gated_delta_net/fused_kda_decode.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gated_delta_net/fused_kda_decode.py) — Fused KDA decode: conv1d + delta-rule recurrence + gated RMSNorm.
  `fused_kda_decode`, `_launch_config`
- [`aiter/ops/triton/gated_delta_net/fused_kda_decode_unified.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gated_delta_net/fused_kda_decode_unified.py) · *changed* — Unified fused KDA decode: conv1d + recurrence + gated RMSNorm.
  `fused_kda_decode_unified`
- [`aiter/ops/triton/gated_delta_net/fused_rearrange_sigmoid_gdr.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gated_delta_net/fused_rearrange_sigmoid_gdr.py) — Fused sigmoid-gated delta rule over packed QKV.
  `fused_rearrange_sigmoid_gated_delta_rule`, `_flydsl_gdr_enabled`, `_try_flydsl_mtp`
- [`aiter/ops/triton/gated_delta_net/gated_delta_rule.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gated_delta_net/gated_delta_rule.py) — Gated Delta Rule Operations (Forward Only).
  `fused_recurrent_gated_delta_rule`, `chunk_gated_delta_rule`, `chunk_gated_delta_rule_opt`, `chunk_gated_delta_rule_opt_vk`
- [`aiter/ops/triton/kimi_delta_attn/chunk_delta_attn.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/kimi_delta_attn/chunk_delta_attn.py) · *changed* — Kimi Delta Attention (KDA) chunked forward pass (Forward Only).
  `chunk_kimi_delta_attn`, `warmup_chunk_kimi_delta_attn`
- [`aiter/ops/triton/_triton_kernels/gated_delta_net/decode/fused_conv_recurrent_norm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gated_delta_net/decode/fused_conv_recurrent_norm.py) — Fused KDA decode kernel: conv1d + delta-rule recurrence + gated RMSNorm.
  `fused_conv_recurrent_norm_kernel`, `fused_kda_spec_parallel_v_kernel`, `fused_kda_spec_finalize_kernel`, `_valid_spec_prefix`
- [`aiter/ops/triton/_triton_kernels/gated_delta_net/decode/fused_conv_recurrent_norm_unified.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gated_delta_net/decode/fused_conv_recurrent_norm_unified.py) — Unified fused KDA decode kernel: conv1d + recurrence + gated RMSNorm.
  `_fused_kda_decode_unified_kernel`
- [`aiter/ops/triton/_triton_kernels/gated_delta_net/decode/fused_rearrange_sigmoid_gdr.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gated_delta_net/decode/fused_rearrange_sigmoid_gdr.py)
  `fused_rearrange_sigmoid_gated_delta_rule_update_kernel`
- [`aiter/ops/triton/_triton_kernels/gated_delta_net/decode/fused_recurrent.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gated_delta_net/decode/fused_recurrent.py) — Fused recurrent gated delta rule forward kernel (Forward only).
  `_fused_recurrent_gated_delta_rule_fwd_kernel`
- [`aiter/ops/triton/_triton_kernels/gated_delta_net/decode/fused_sigmoid_gating_recurrent.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gated_delta_net/decode/fused_sigmoid_gating_recurrent.py) — Fused kernel that combines sigmoid gating computation with recurrent delta rule update.
  `is_cuda`, `get_cuda_autotune_config`, `get_hip_autotune_config`, `get_autotune_config`, `fused_sigmoid_gating_delta_rule_update_kernel`, `fused_sigmoid_gating_delta_rule_update`
- [`aiter/ops/triton/_triton_kernels/gated_delta_net/fused_qkvzba_split.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gated_delta_net/fused_qkvzba_split.py) — Fused kernels for QKVZBA split, reshape and concatenation.
  `fused_qkvzba_split_reshape_cat_decode`, `fused_qkvzba_split_reshape_cat_prefill`, `_fused_qkvzba_split_reshape_cat_decode_kernel`, `_fused_qkvzba_prefill_kernel_nqk1`, `_fused_qkvzba_prefill_kernel_nqk2`, `_fused_qkvzba_prefill_kernel_nqk4`, `_fused_qkvzba_prefill_kernel_nqk8`, `_fused_qkvzba_split_reshape_cat_prefill_kernel`
- [`aiter/ops/triton/_triton_kernels/gated_delta_net/gated_delta_rule_utils.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gated_delta_net/gated_delta_rule_utils.py) — Checks the current operating system, Triton version, and Python version, issuing warnings if they don't meet recommendations.
  `check_environments`, `get_abs_err`, `get_err_ratio`, `assert_close`, `tensor_cache`, `input_guard`, `require_version`, `Action` +11
- [`aiter/ops/triton/_triton_kernels/gated_delta_net/prefill/chunk.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gated_delta_net/prefill/chunk.py) — Chunk-based gated delta rule forward computation.
  `chunk_gated_delta_rule_fwd`, `chunk_gated_delta_rule_fwd_opt`, `chunk_gated_delta_rule_fwd_opt_vk`, `_is_unsupported_gfx12_runtime`, `_is_gfx12_runtime`
- [`aiter/ops/triton/_triton_kernels/gated_delta_net/prefill/chunk_delta_h.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gated_delta_net/prefill/chunk_delta_h.py) — Chunk-based hidden state computation for gated delta rule (Forward only).
  `chunk_gated_delta_rule_fwd_kernel_h_blockdim64`, `chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64`, `chunk_gated_delta_rule_fwd_h`, `chunk_gated_delta_rule_fwd_kernel_h_opt`, `chunk_gated_delta_rule_fwd_h_opt`, `chunk_gated_delta_rule_fwd_kernel_h_opt_vk`, `chunk_gated_delta_rule_fwd_h_opt_vk`, `chunk_gated_delta_rule_bwd_dhu` +1
- [`aiter/ops/triton/_triton_kernels/gated_delta_net/prefill/chunk_o.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gated_delta_net/prefill/chunk_o.py) — Chunk-based output computation (Forward only).
  `chunk_fwd_kernel_o`, `chunk_bwd_kernel_dqkwg`, `chunk_bwd_kernel_dv`, `chunk_bwd_kernel_dv_local`, `chunk_fwd_o`, `chunk_fwd_kernel_o_opt`, `chunk_fwd_o_opt`, `chunk_fwd_kernel_o_opt_vk` +8
- [`aiter/ops/triton/_triton_kernels/gated_delta_net/prefill/fused_cumsum_kkt.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gated_delta_net/prefill/fused_cumsum_kkt.py) — Fused cumsum + KKT.
  `safe_exp`, `fused_cumsum_kkt`, `fused_chunk_local_cumsum_scaled_dot_kkt_fwd_kernel`, `fused_chunk_local_cumsum_scaled_dot_kkt_fwd`, `_fused_cumsum_kkt_kernel`
- [`aiter/ops/triton/_triton_kernels/gated_delta_net/prefill/fused_gdn_gating_prefill.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gated_delta_net/prefill/fused_gdn_gating_prefill.py) — Fused sigmoid + gdn_gating kernel for prefill.
  `fused_gdn_gating_sigmoid_kernel`, `fused_gdn_gating_and_sigmoid`
- [`aiter/ops/triton/_triton_kernels/gated_delta_net/prefill/fused_solve_tril_recompute.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gated_delta_net/prefill/fused_solve_tril_recompute.py) — Fused triangular solve + recompute w, u in a single kernel.
  `fused_solve_tril_recompute_w_u_kernel`, `recompute_w_u_head_major_kernel`, `fused_solve_tril_recompute_w_u`, `_should_use_split_path`, `_bp_ld1d`, `_bp_ld2d`, `_bp_st2d`, `_run_split_path`
- [`aiter/ops/triton/_triton_kernels/kimi_delta_attn/chunk_delta_attn_utils.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/kimi_delta_attn/chunk_delta_attn_utils.py) · *changed* — Shared utilities for chunk_delta_attn kernels.
  `chunk_delta_attn_tuned_config`, `chunk_delta_attn_tuned_config_shortlist`, `tensor_cache`, `check_shared_mem`, `softplus`, `input_guard`, `_same_arg`, `_same_call` +1
- [`aiter/ops/triton/_triton_kernels/kimi_delta_attn/chunk_fwd.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/kimi_delta_attn/chunk_fwd.py) · *changed* — Top-level forward function for chunk_delta_attn.
  `chunk_delta_attn_fwd`
- [`aiter/ops/triton/_triton_kernels/kimi_delta_attn/flash_kda.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/kimi_delta_attn/flash_kda.py) · *changed* — Two-kernel fused KDA forward, following the FlashKDA kernel split.
  `flash_kda_supported`, `flash_kda_fwd`, `_flash_kda_prepare_kernel`, `_seg_occupancy_class`, `_flash_kda_segment_kernel`, `_flash_kda_seg_scan_kernel`, `_seg_scan_load_b`, `_seg_scan_clamp` +28
- [`aiter/ops/triton/_triton_kernels/kimi_delta_attn/gate.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/kimi_delta_attn/gate.py) — Gate activation kernels for chunk_delta_attn.
  `beta_sigmoid_fwd_kernel`, `beta_sigmoid_fwd`, `chunk_delta_attn_gate_fwd_kernel`, `chunk_delta_attn_gate_fwd`
- [`aiter/ops/triton/_triton_kernels/kimi_delta_attn/gla_output.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/kimi_delta_attn/gla_output.py) — GLA output computation for chunk_delta_attn forward pass.
  `chunk_gla_fwd_kernel_o`, `chunk_gla_fwd_o`
- [`aiter/ops/triton/_triton_kernels/kimi_delta_attn/intra_attn.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/kimi_delta_attn/intra_attn.py) · *changed* — Intra-chunk attention kernels for chunk_delta_attn forward pass.
  `chunk_delta_attn_fwd_kernel_intra_token_parallel`, `chunk_delta_attn_fwd_kernel_intra_sub_chunk`, `chunk_delta_attn_fwd_kernel_inter_solve_fused`, `chunk_delta_attn_fwd_intra`, `_chunk_delta_attn_fwd_intra_token_parallel`
- [`aiter/ops/triton/_triton_kernels/kimi_delta_attn/wy_fast.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/kimi_delta_attn/wy_fast.py) — Recompute W and U tensors for chunk_delta_attn forward pass.
  `recompute_w_u_fwd_kernel`, `recompute_w_u_fwd`
- [`aiter/ops/triton/attention/kda_gating.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/kda_gating.py) · **new** — KDA gating recurrence on gfx1250: decode, state fork and speculative verify.
  `supports`, `kda_gating_decode`, `_decline`

## Tuned configs

Tuning choices read by the matching wrapper, not proof of a gain. Per-shape files override DEFAULT.

- [`aiter/ops/triton/configs/gfx950/triton/attention/fused_kda_decode`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/attention/fused_kda_decode)

## Tests and benchmarks

- [`op_tests/op_benchmarks/triton/bench_gated_delta_rule_block.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_gated_delta_rule_block.py)
- [`op_tests/op_benchmarks/triton/bench_gated_delta_rule_snapshot_dtype.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_gated_delta_rule_snapshot_dtype.py)
- [`op_tests/test_gated_delta_rule.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_gated_delta_rule.py)
- [`op_tests/triton_tests/attention/test_chunk_kda.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_chunk_kda.py)
- [`op_tests/triton_tests/gated_delta_net/test_fused_gdn_decode_qkvz.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gated_delta_net/test_fused_gdn_decode_qkvz.py)
- [`op_tests/triton_tests/gated_delta_net/test_fused_gdn_prefill_qkvz.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gated_delta_net/test_fused_gdn_prefill_qkvz.py)
- [`op_tests/triton_tests/gated_delta_net/test_fused_kda_decode_unified.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gated_delta_net/test_fused_kda_decode_unified.py)
- [`op_tests/triton_tests/gated_delta_net/test_fused_rearrange_sigmoid_gdr.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gated_delta_net/test_fused_rearrange_sigmoid_gdr.py)
- [`op_tests/triton_tests/gated_delta_net/test_gated_delta_rule_strided_qk.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gated_delta_net/test_gated_delta_rule_strided_qk.py)
- [`op_tests/triton_tests/kimi_delta_attn/test_chunk_delta_attn_fwd.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/kimi_delta_attn/test_chunk_delta_attn_fwd.py)
- [`op_tests/triton_tests/kimi_delta_attn/test_fast_launch.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/kimi_delta_attn/test_fast_launch.py)
- [`op_tests/triton_tests/kimi_delta_attn/test_flash_kda.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/kimi_delta_attn/test_flash_kda.py)

## Older notes

[GEAK implementation notes](triton.md) — dated; check their source revision before reusing a claim.
