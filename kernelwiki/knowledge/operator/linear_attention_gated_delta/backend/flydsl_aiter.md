---
title: "Linear attention and gated delta rules: AITER flydsl"
kind: implementation_knowledge
operator: linear_attention_gated_delta
backend: flydsl
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Linear attention and gated delta rules — AITER flydsl

Prefill commonly uses chunked state updates while decode applies a recurrent update. State layout, gate transforms, convolution state and in-place update order must match the wrapper.

FlyDSL wrappers compile and cache specialized builders. The builder, layout helpers and wrapper arguments jointly define the implementation. Separate first-use compilation from steady-state timing.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-12-15 — [FlyDSL] [AOT] Move the AOT runtime modules from aiter/ops/flydsl to aiter/aot/flydsl ([#9671](https://github.com/ROCm/aiter/pull/9671))
- 2026-12-07 — [FlyDSL] Preserve FP32 precision in GDN prepare inverse block merges ([#6911](https://github.com/ROCm/aiter/pull/6911))
- 2026-11-26 — [FlyDSL] Launch the planner, GDN, conv3d, FP8 attention and MegaMoE launchers through the AOT cache ([#8600](https://github.com/ROCm/aiter/pull/8600))
- 2026-11-23 — [FlyDSL] HotFix/flydsl gfx942 down scale views ([#8448](https://github.com/ROCm/aiter/pull/8448))
- 2026-11-06 — [FlyDSL] [gfx950] Add gdn fused prefill kernel ([#6496](https://github.com/ROCm/aiter/pull/6496))
- 2026-10-23 — [FlyDSL] [gfx950] Causal conv1d prefill and GDN decode/verify kernels for Qwen3.5/Qwen3.8 ([#5992](https://github.com/ROCm/aiter/pull/5992))

## Files and entry points

- [`aiter/ops/flydsl/linear_attention_kernels.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/linear_attention_kernels.py) · *changed* — High-level FlyDSL Linear Attention APIs.
  `get_default_kwargs`, `get_mtp_default_kwargs`, `flydsl_gdr_decode`, `flydsl_gdr_mtp`, `flydsl_gdr_mtp_sglang`, `flydsl_gdn_decode_varlen`, `_gdr_gpu_arch`, `_mtp_variant` +21
- [`aiter/ops/flydsl/linear_attention_prefill_kernels.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/linear_attention_prefill_kernels.py) · *changed* — FlyDSL host wrappers for GDN prefill.
  `reload_tuned_bv_table`, `chunk_gated_delta_rule_fwd_h_flydsl_opt`, `gdn_prepare_flydsl_supported`, `gdn_prepare_fwd_flydsl`, `_hipeq_device_idx`, `_hipeq_shared_memory_per_cu`, `_hipeq_compute_bv`, `_hipeq_select_bv` +18
- [`aiter/ops/flydsl/kernels/gdr_common.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/gdr_common.py) — Vector-copy helpers shared by GDR decode and prefill kernels.
  `_gview`, `_load_vec`, `_store_vec`
- [`aiter/ops/flydsl/kernels/gdr_decode.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/gdr_decode.py) — Gated delta rule over a speculative draft window.
  `create_vk_gdr_decode_kernel`, `create_vk_gdr_mtp_kernel`, `_gview64`, `_fast_exp`
- [`aiter/ops/flydsl/kernels/gdr_prefill/chunk_gated_delta_h.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/gdr_prefill/chunk_gated_delta_h.py) — Gated Delta Net K5 hidden-state recurrence kernel (@flyc.kernel API).
  `compile_chunk_gated_delta_h`, `_make_fast_exp`, `_make_bf16_converter`
- [`aiter/ops/flydsl/kernels/gdr_prefill/gdn_prepare.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/gdr_prefill/gdn_prepare.py) · *changed* — FlyDSL GDN prefill chunk-prepare kernel for the BT=64 path.
  `compile_gdn_prepare`, `_exp2_f32`, `_mfma16`, `_mfma16_f32`, `_acc16_n4`, `_gemm16_n4`, `_accum_to_bf16x4`, `_swizzled_vt_view` +10
- [`aiter/ops/flydsl/gdn_fused_prefill.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/gdn_fused_prefill.py) · **new** — Single-kernel Gated DeltaNet chunked prefill on gfx950 (FlyDSL).
  `gdn_fused_prefill_supported`, `gdn_fused_prefill_fwd`, `_is_gfx950`, `_num_cus`, `_pick_bv`, `_span`, `_flat`, `_token_major`
- [`aiter/ops/flydsl/kernels/gdn_decode_verify.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/gdn_decode_verify.py) · **new** — Gated Delta Net decode recurrence for packed (varlen) batches.
  `create_gdn_decode_verify_kernel`, `_dt`, `_load_vec`, `_store_vec`
- [`aiter/ops/flydsl/kernels/gdr_prefill/gdn_fused_prefill.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/gdr_prefill/gdn_fused_prefill.py) · **new** — Single-kernel Gated DeltaNet chunked prefill (gfx950).
  `compile_gdn_fused_prefill`, `_ld`, `_st`, `_lds_ld`, `_lds_st`, `_g_ld`, `_g_st`, `_vec` +18
- [`aiter/ops/flydsl/kernels/causal_conv1d_prefill.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/causal_conv1d_prefill.py) · **new** — Depthwise causal prefill convolution over a packed (varlen) batch.
  `create_causal_conv1d_prefill_kernel`

## Tests and benchmarks

- [`op_tests/op_benchmarks/triton/bench_gated_delta_rule_block.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_gated_delta_rule_block.py)
- [`op_tests/op_benchmarks/triton/bench_gated_delta_rule_snapshot_dtype.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_gated_delta_rule_snapshot_dtype.py)
- [`op_tests/test_flydsl_gdr_mtp.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_gdr_mtp.py)
- [`op_tests/test_flydsl_linear_attention.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_linear_attention.py)
- [`op_tests/test_flydsl_linear_attention_prefill.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_linear_attention_prefill.py)
- [`op_tests/test_gated_delta_rule.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_gated_delta_rule.py)
- [`op_tests/test_gdn_prepare.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_gdn_prepare.py)
- [`op_tests/test_gdr_decode_packed_bf16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_gdr_decode_packed_bf16.py)
- [`op_tests/test_split_gdr_update.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_split_gdr_update.py)
- [`op_tests/triton_tests/attention/test_chunk_kda.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_chunk_kda.py)
- [`op_tests/triton_tests/gated_delta_net/test_gated_delta_rule_strided_qk.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gated_delta_net/test_gated_delta_rule_strided_qk.py)
- [`op_tests/triton_tests/kimi_delta_attn/test_chunk_delta_attn_fwd.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/kimi_delta_attn/test_chunk_delta_attn_fwd.py)

## Older notes

[GEAK implementation notes](flydsl.md) — dated; check their source revision before reusing a claim.
