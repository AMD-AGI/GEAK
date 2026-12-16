---
title: "Fused Q/K normalization, RoPE and cache writes: AITER flydsl"
kind: implementation_knowledge
operator: qk_norm_rope_cache
backend: flydsl
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Fused Q/K normalization, RoPE and cache writes — AITER flydsl

This fusion couples normalization with rotary position encoding and sometimes quantization, splitting and paged cache writes. Position ids, Q/K head counts, rotary convention and cache slot mappings are part of the contract.

FlyDSL wrappers compile and cache specialized builders. The builder, layout helpers and wrapper arguments jointly define the implementation. Separate first-use compilation from steady-state timing.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-12-15 — [FlyDSL] [AOT] Move the AOT runtime modules from aiter/ops/flydsl to aiter/aot/flydsl ([#9671](https://github.com/ROCm/aiter/pull/9671))
- 2026-12-11 — [HIP] [CK] [FlyDSL] INT8 4-wave GEMM: fused bias, Q/K prep epilogue, persistent multi-role mode and GemmHooks ([#8498](https://github.com/ROCm/aiter/pull/8498))
- 2026-12-03 — [FlyDSL] qkv chain: one counter set per (device, stream), as the split-K GEMM semaphore (fixes recapture exhaustion) ([#9074](https://github.com/ROCm/aiter/pull/9074))
- 2026-12-01 — [FlyDSL] [AOT] Port the remaining AOT-replayed launchers to export_to_c ([#8911](https://github.com/ROCm/aiter/pull/8911))
- 2026-11-30 — [FlyDSL] [Perf] MiniMax-M3.1 TP4 decode QKV front as one op: one-launch (1-64 rows) + split-K (65-128 rows) GEMM / norm / RoPE / NVFP4 insert ([#8607](https://github.com/ROCm/aiter/pull/8607))
- 2026-11-17 — [FlyDSL] Fused online Hadamard rotation + MXFP4 quantization for dense and MoE stage-1 inputs (flydsl_rot_quant) ([#4549](https://github.com/ROCm/aiter/pull/4549))
- 2026-11-03 — [Triton/Gluon] [HIP] [OPUS] [AITERKER-209] Add gfx1250-strict architecture plumbing ([#6767](https://github.com/ROCm/aiter/pull/6767))
- 2026-10-27 — [FlyDSL] Tdm new interface refactor: make_tdm_atom -> make_tile_tdm_atom ([#6718](https://github.com/ROCm/aiter/pull/6718))

## Files and entry points

- [`aiter/ops/flydsl/kernels/qk_norm_rope_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/qk_norm_rope_quant.py) · *changed* — Fused per-token RMSNorm + GPT-J RoPE + optional FP8 quant (FlyDSL).
  `flydsl_qk_norm_rope_quant`, `_idiv`, `_cached_from_dlpack`, `_fp8_const`, `_bf16_row_view`, `_scalar_view`, `_scalar_load`, `_scalar_store` +8
- [`aiter/ops/flydsl/kernels/qk_prep.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/qk_prep.py) · **new** — The Q/K prep that a GEMM epilogue applies to each head of a projection.
  `PrepOp`, `RMSNorm`, `RoPE`, `Hadamard`, `PrepSpec`, `_row_move`, `_butterfly_signs`, `_row_sum` +5
- [`aiter/ops/flydsl/kernels/qk_prep_epilogue.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/qk_prep_epilogue.py) · **new** — A GEMM epilogue with a compile-time Q/K prep, on the 16x16 MFMA accumulator layout.
  `WaveTile`, `Int32Source`, `Fp32Source`, `StoreCRows`, `mfma_drain`, `_load_f32x4`, `_PrepContext`
- [`aiter/ops/flydsl/kernels/qkv_chain.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/qkv_chain.py) · **new** — Host side of the one-launch MiniMax-M3.1 QKV front chain (``qkv_chain_cooperative``).
  `supported`, `supported_split`, `chain_supported`, `qkv_chain_cooperative_insert`, `qkv_chain_split_insert`, `qkv_chain_insert`, `_counters`, `_validate` +1
- [`aiter/ops/flydsl/kernels/qkv_reduce_insert.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/qkv_reduce_insert.py) · **new** — MiniMax-M3.1 QKV split-3 reduce + norm / RoPE + NVFP4 insert, fused (gfx950, TP4 shapes).
  `compile_qkv_reduce_insert`, `_v_pair`, `_v_perm`, `_v_words`
- [`aiter/ops/flydsl/kernels/rot_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/rot_quant.py) · **new** — Fused online Hadamard rotation + MXFP4 quantization (FlyDSL, gfx950).
  `flydsl_rot_quant`, `flydsl_rot_quant_moe_sort`, `_fwht`, `_fwht_across_lanes`, `_amax`, `_ck_scale_offset`, `_padded_scale_cols`, `_fold` +6

## Tests and benchmarks

- [`op_tests/op_benchmarks/triton/bench_fused_qk_norm_rope_gate_fp8_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_fused_qk_norm_rope_gate_fp8_quant.py)
- [`op_tests/op_benchmarks/triton/bench_fused_qk_norm_rope_group_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_fused_qk_norm_rope_group_quant.py)
- [`op_tests/op_benchmarks/triton/bench_fused_reduce_qk_norm_rope_swa_write.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_fused_reduce_qk_norm_rope_swa_write.py)
- [`op_tests/test_flydsl_qk_norm_rope_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_qk_norm_rope_quant.py)
- [`op_tests/test_fused_qk_norm_rope_1way_perhead.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_fused_qk_norm_rope_1way_perhead.py)
- [`op_tests/test_fused_qk_norm_rope_2way_perhead.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_fused_qk_norm_rope_2way_perhead.py)
- [`op_tests/test_fused_qk_norm_rope_cache_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_fused_qk_norm_rope_cache_quant.py)
- [`op_tests/test_fused_qk_norm_rope_group_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_fused_qk_norm_rope_group_quant.py)
- [`op_tests/triton_tests/fusions/test_fused_qk_norm_rope_group_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/fusions/test_fused_qk_norm_rope_group_quant.py)
- [`op_tests/triton_tests/fusions/test_fused_reduce_qk_norm_rope_swa_write.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/fusions/test_fused_reduce_qk_norm_rope_swa_write.py)
- [`op_tests/triton_tests/rope/test_fused_qk_norm_rope_cached.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/rope/test_fused_qk_norm_rope_cached.py)
- [`op_tests/triton_tests/rope/test_fused_qk_norm_rope_gate_fp8_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/rope/test_fused_qk_norm_rope_gate_fp8_quant.py)
