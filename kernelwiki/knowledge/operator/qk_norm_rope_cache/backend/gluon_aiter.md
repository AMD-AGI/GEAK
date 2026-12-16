---
title: "Fused Q/K normalization, RoPE and cache writes: AITER gluon"
kind: implementation_knowledge
operator: qk_norm_rope_cache
backend: gluon
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Fused Q/K normalization, RoPE and cache writes — AITER gluon

This fusion couples normalization with rotary position encoding and sometimes quantization, splitting and paged cache writes. Position ids, Q/K head counts, rotary convention and cache slot mappings are part of the contract.

Gluon code exposes layouts and asynchronous data movement explicitly. Keep architecture-specific layouts, buffer counts and synchronization tied to the selected implementation; a similarly named Triton wrapper may select Gluon only for particular conditions.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-11-24 — [Triton/Gluon] Fix fused_qk_norm_rope_group_quant ([#6751](https://github.com/ROCm/aiter/pull/6751))

## Files and entry points

- [`aiter/ops/triton/_gluon_kernels/gfx1250/fusions/fused_qk_norm_rope_group_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_gluon_kernels/gfx1250/fusions/fused_qk_norm_rope_group_quant.py) · *changed*
  `get_fused_qk_norm_rope_group_quant_layouts`, `norm_quant_rope`, `store_rows`, `fused_qk_norm_rope_group_quant_gfx1250`

## Tuned configs

Tuning choices read by the matching wrapper, not proof of a gain. Per-shape files override DEFAULT.

- [`aiter/ops/triton/configs/gfx1250/gluon/fusions/fused_qk_norm_rope_group_quant`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/gluon/fusions/fused_qk_norm_rope_group_quant)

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
