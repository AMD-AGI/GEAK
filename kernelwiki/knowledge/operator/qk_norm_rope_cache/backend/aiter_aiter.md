---
title: "Fused Q/K normalization, RoPE and cache writes: AITER aiter"
kind: implementation_knowledge
operator: qk_norm_rope_cache
backend: aiter
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Fused Q/K normalization, RoPE and cache writes — AITER aiter

This fusion couples normalization with rotary position encoding and sometimes quantization, splitting and paged cache writes. Position ids, Q/K head counts, rotary convention and cache slot mappings are part of the contract.

This page describes AITER public wrappers and dispatch. AITER is the implementation provider; inspect the called Triton, Gluon, FlyDSL, HIP, CK, ASM or OPUS path before attributing performance to a backend.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files (21 more in `git log e9995854a..3d4c106a1` on these files):

- 2026-12-15 — [FlyDSL] [AOT] Move the AOT runtime modules from aiter/ops/flydsl to aiter/aot/flydsl ([#9671](https://github.com/ROCm/aiter/pull/9671))
- 2026-12-13 — [FlyDSL] Serve the layernorm interfaces with FlyDSL kernels on gfx942 and gfx950 ([#9426](https://github.com/ROCm/aiter/pull/9426))
- 2026-12-01 — [HIP] [FlyDSL] DSV4.1 decode: FlyDSL sqrtsoftplus router (E384 top-6 / E128 top-3) and Mega-MHC small-M launch, bit-exact ([#8840](https://github.com/ROCm/aiter/pull/8840))
- 2026-11-30 — [FlyDSL] [Perf] MiniMax-M3.1 TP4 decode QKV front as one op: one-launch (1-64 rows) + split-K (65-128 rows) GEMM / norm / RoPE / NVFP4 insert ([#8607](https://github.com/ROCm/aiter/pull/8607))
- 2026-11-27 — [HIP] [Perf] fused_qknorm_idxrqknorm: early loads, hardware converts, DPP exchanges, xor-atomic V nibbles and a prefill variant ([#8472](https://github.com/ROCm/aiter/pull/8472))
- 2026-11-26 — [HIP] [JIT] [Perf] gfx950 mHC: two-kernel packed prefill route for hidden 7168 (4096 to 16384 rows) ([#8146](https://github.com/ROCm/aiter/pull/8146))
- 2026-11-23 — [HIP] [Bugfix] Pass vectors of the builtins' element types ([#8402](https://github.com/ROCm/aiter/pull/8402))
- 2026-11-23 — [FlyDSL] HC gated residual: support fold_w=False in the skinny decode path ([#8087](https://github.com/ROCm/aiter/pull/8087))
- 2026-11-09 — [HIP] Added an optional pre-quant k_out_unquantized under fp8 kv-cache to fused_qk_norm_rope_cache_pts_quant_shuffle ([#6808](https://github.com/ROCm/aiter/pull/6808))
- 2026-11-05 — [FlyDSL] feat(2stageGR) Two-stage Hyper-Connection Gated Residual kernel ([#5913](https://github.com/ROCm/aiter/pull/5913))
- 2026-11-02 — [HIP] fused_qknorm_idxrqknorm: write MXFP4 index-K and main KV caches, emit an fp8 main Q ([#7057](https://github.com/ROCm/aiter/pull/7057))
- 2026-10-23 — [HIP] [JIT] [Feature] Add fused Mega-MHC for DeepSeek V4.1 ([#6520](https://github.com/ROCm/aiter/pull/6520))

## Files and entry points

- [`aiter/ops/fused_qk_norm_mrope_cache_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/fused_qk_norm_mrope_cache_quant.py)
  `fused_qk_norm_mrope_3d_cache_pts_quant_shuffle`
- [`aiter/ops/fused_qk_norm_rope_cache_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/fused_qk_norm_rope_cache_quant.py) · *changed* — QK RMSNorm, then RoPE, then write K/V into shuffled paged caches.
  `fused_qk_norm_rope_cache_quant_shuffle`, `minimax_qk_norm_rope`, `fused_qk_norm_rope_cache_block_quant_shuffle`, `fused_qk_norm_rope_cache_pts_quant_shuffle`, `fused_qk_norm_rope_2way`, `fused_qk_norm_rope_1way`, `fused_qk_norm_rope_group_quant`, `fused_qk_norm_rope_2way_fp8_perhead_quant` +15
- [`aiter/ops/fused_qknorm_idxrqknorm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/fused_qknorm_idxrqknorm.py) · *changed*
  `fused_qknorm_idxrqknorm`, `_is_fp8_e4m3_tensor`, `_fused_qknorm_idxrqknorm_hip`, `_take_deferred_front`, `_run_deferred_front`, `_nvfp4_raw_front`
- [`aiter/ops/fused_norm_rope_attn_rope_cast.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/fused_norm_rope_attn_rope_cast.py) · **new** — Fused optional Q RMSNorm, RoPE, sparse attention, inverse RoPE and MXFP8 on gfx950.
  `is_fused_norm_rope_attn_rope_cast_supported`, `fused_norm_rope_attn_rope_cast_bf16`, `FusedAttentionTailPlan`, `fused_norm_rope_attn_rope_cast`, `_gfx_runtime_for_index`, `_fused_norm_rope_attn_rope_cast_bf16_fwd`, `_fused_norm_rope_attn_rope_cast_fwd`, `_fused_norm_rope_attn_rope_cast_planned_fwd` +11
- [`aiter/ops/flydsl/pull_allreduce_rmsnorm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/pull_allreduce_rmsnorm.py) · **new** — Host side of the ``pull`` schedule of ``FlyQuickAllReduceRMSNorm``: bf16 all-reduce + residual add + Gemma RMSNorm on registered CUDA-graph inputs (TP4, gfx950, hidden 6144).
  `rung_name`, `PullAllReduceRMSNorm`, `_f32_bits`, `_oneshot_kernel`, `_pull_kernel`, `_stream_kernel`, `_IpcRegistry`
- [`aiter/ops/flydsl/layernorm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/layernorm.py) · **new** — Launch wrappers of the FlyDSL LayerNorm kernels (``kernels/layernorm.py``).
  `layernorm_rows`, `layernorm_add_rows`, `layernorm_smoothquant_rows`, `_layernorm_launcher`, `_check_operand`, `_check_rows`, `_addressable`, `_check_input` +5
- [`aiter/ops/flydsl/kernels/layernorm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/layernorm.py) · **new** — LayerNorm forward kernel builders.
  `dtype_to_elem_type`, `RowLayout`, `row_layout`, `build_layernorm_module`, `build_fused_add_layernorm_module`, `build_layernorm_smoothquant_module`, `build_fused_add_layernorm_smoothquant_module`, `_load_vec` +18
- [`aiter/ops/mega_mhc.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/mega_mhc.py) · **new** — HIP delayed Mega-mHC with BF16 or fused MXFP8 output in a single launch.
  `mega_mhc_shuffle_fn`, `MegaMHCWorkspace`, `prepare_mega_mhc`, `mega_mhc`, `mega_mhc_res_preshuffle_supported`, `mega_mhc_res_shuffle`, `mega_mhc_res_unshuffle`, `mega_mhc_res_repeat` +28
- [`csrc/kernels/mega_mhc.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mega_mhc.cu) · **new**
  `mega_mhc_small_m_kernel`
- [`csrc/kernels/mhc_post_pre_gfx950.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mhc_post_pre_gfx950.cu) · **new**
  `mhc_rounded_packed_prefill`, `prefill_finalize_rows`
- [`aiter/ops/fused_indexed_gated_residual.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/fused_indexed_gated_residual.py) · **new** — Gated residual add with a table-indexed gate, in one pass (HIP).
  `fused_indexed_gated_residual_hip`, `fused_indexed_gated_residual`
- [`aiter/ops/flydsl/kernels/hyper_connection_gated_residual/op.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/hyper_connection_gated_residual/op.py) · **new** — Two-stage Gated-Residual ``combine_and_mix`` op.
  `merge_gr_two_stage_weight`, `fold_norm_weight`, `flydsl_gr_two_stage_combine_and_mix`, `flydsl_gr_two_stage_mix`, `flydsl_gr_two_stage_combine`, `_merged_pad`, `_resolve_merged`, `_validate_mix_inputs` +1
- [`aiter/ops/flydsl/kernels/hyper_connection_gated_residual/fused.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/hyper_connection_gated_residual/fused.py) · **new** — Single-launch persistent Gated Residual decode kernel for RDNA4 (wave32).
  `resident_block_limit`, `fused_supported`, `skinny_fused`, `_spin_epoch`, `_pair`, `_dot2`, `_reduce_scatter`, `_geometry` +2
- [`aiter/ops/flydsl/kernels/hyper_connection_gated_residual/skinny.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/hyper_connection_gated_residual/skinny.py) · **new** — Two-kernel skinny (GEMV) Gated Residual for small-M decode.
  `skinny_supported`, `release_counters`, `skinny_two_kernel`, `skinny_chunked_two_kernel`, `_bounded`, `_build_down_fused`, `_build_up_mix_grouped`, `_build_up_mix_rows` +3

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
- [`op_tests/test_fused_norm_rope_attn_rope_cast.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_fused_norm_rope_attn_rope_cast.py)
