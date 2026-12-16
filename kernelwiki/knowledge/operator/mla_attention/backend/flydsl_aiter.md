---
title: "Multi-head latent attention: AITER flydsl"
kind: implementation_knowledge
operator: mla_attention
backend: flydsl
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Multi-head latent attention — AITER flydsl

MLA combines latent KV storage with non-positional and positional query/key components. Cache representation and projection placement can move substantial work between GEMM and attention.

FlyDSL wrappers compile and cache specialized builders. The builder, layout helpers and wrapper arguments jointly define the implementation. Separate first-use compilation from steady-state timing.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-11-13 — [FlyDSL] [Perf] gfx1250 gather_kv_b_proj: write FP8 K/V with caller descales ([#7724](https://github.com/ROCm/aiter/pull/7724))
- 2026-11-03 — [FlyDSL] Tdm new interface refactor: make_tdm_atom -> make_tiled_tdm_atom ([#7213](https://github.com/ROCm/aiter/pull/7213))
- 2026-11-03 — [Triton/Gluon] [HIP] [OPUS] [AITERKER-209] Add gfx1250-strict architecture plumbing ([#6767](https://github.com/ROCm/aiter/pull/6767))
- 2026-10-27 — [FlyDSL] Tdm new interface refactor: make_tdm_atom -> make_tile_tdm_atom ([#6718](https://github.com/ROCm/aiter/pull/6718))
- 2026-10-27 — [FlyDSL] Cache compiled FlyDSL launchers on host paths ([#6946](https://github.com/ROCm/aiter/pull/6946))

## Files and entry points

- [`aiter/ops/flydsl/gather_kv_b_proj.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/gather_kv_b_proj.py) · *changed* — FlyDSL backend for the MLA fused gather + kv_b_proj expansion.
  `lds_bytes`, `block_n_of`, `gather_kv_b_proj_flydsl_supported`, `gather_kv_b_proj_flydsl_fp8_supported`, `compile_gather_kv_b_proj`, `gather_kv_b_proj_flydsl`, `_lds_capacity`, `_default_head_tiles` +11
- [`aiter/ops/flydsl/gather_kv_b_proj_gfx1250.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/gather_kv_b_proj_gfx1250.py) · *changed* — gfx1250 MLA gather + FlyDSL ptpc projection.
  `unsupported_reason`, `gather_kv_b_proj_flydsl_gfx1250`, `_projection_runtime`, `_cluster_n`, `_run_projection`
- [`aiter/ops/flydsl/mla_kernels.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/mla_kernels.py) · *changed* — BF16 Q/KV form of :func:`flydsl_mla_pagesize1_fp8_fp8`; no scales.
  `flydsl_mla_pagesize1_fp8_fp8`, `flydsl_mla_pagesize1_bf16_bf16`, `flydsl_mla_pagesize64_fp8_fp8`, `flydsl_mla_decode_reduce`, `_require`, `_require_runtime`, `_require_layout`, `_validate_pagesize1_inputs` +2
- [`aiter/ops/flydsl/mla_reduce_kernels.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/mla_reduce_kernels.py) — High-level FlyDSL MLA decode reduce API.
  `flydsl_mla_reduce_v1`, `_out_dtype_str`, `_pointer_arg`, `_require_tensor`, `_validate_actual_max_splits`, `_validate_mla_reduce_inputs`, `_resolve_actual_max_splits`
- [`aiter/ops/flydsl/kernels/gather_kv_b_proj_gfx1250.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/gather_kv_b_proj_gfx1250.py) · *changed* — MLA gather projection WMMA kernel for gfx1250.
  `launch_gather_kv_b_proj_8wave_gfx1250`, `_pack_fp8x8`
- [`aiter/ops/flydsl/kernels/mla_gfx1250/mla_common.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mla_gfx1250/mla_common.py) — Helpers shared by the gfx1250 MLA kernels.
  `make_fp8_wmma_atom`, `make_global_load_b128`, `wave_layout`, `_instruction_prefetch`, `_xor16_f32`, `_concat_wmma_operand`, `_concat_wmma_operand_k64`, `_concat_ds_tr8_b64` +9
- [`aiter/ops/flydsl/kernels/mla_gfx1250/mla_pagesize1_bf16_bf16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mla_gfx1250/mla_pagesize1_bf16_bf16.py) · *changed* — gfx1250 page-size-1 BF16 persistent MLA decode stage-1 kernel, four waves.
  `keep_alive`, `kv_row_offset`, `launch_mla_pagesize1_bf16_bf16`, `_softmax_group`
- [`aiter/ops/flydsl/kernels/mla_gfx1250/mla_pagesize1_fp8_fp8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mla_gfx1250/mla_pagesize1_fp8_fp8.py) · *changed* — gfx1250 page-size-1 FP8 persistent MLA decode stage-1 kernel, four waves.
  `kv_row_offset`, `launch_mla_pagesize1_fp8_fp8`, `_softmax_group`
- [`aiter/ops/flydsl/kernels/mla_gfx1250/mla_pagesize64_fp8_fp8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mla_gfx1250/mla_pagesize64_fp8_fp8.py) · *changed* — gfx1250 MLA page-size-64 FP8 stage-1 kernel.
  `launch_mla_pagesize64_fp8_fp8`, `_dword_iter`, `_rope_row_to_lds`
- [`aiter/ops/flydsl/kernels/mla_reduce.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/mla_reduce.py) — FlyDSL MLA decode reduce/combine epilogue.
  `Tier`, `select_tier`, `should_use_persistent_launch`, `compile_mla_reduce`, `compile_mla_decode_reduce`, `plan_splitk`, `derive_actual_max_splits`, `plan_splitk_capture_safe` +15

## Tests and benchmarks

- [`op_tests/test_concat_cache_mla.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_concat_cache_mla.py)
- [`op_tests/test_concat_cache_mla_seg.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_concat_cache_mla_seg.py)
- [`op_tests/test_flydsl_gather_kv_b_proj.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_gather_kv_b_proj.py)
- [`op_tests/test_flydsl_mla_reduce.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_mla_reduce.py)
- [`op_tests/test_mla.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla.py)
- [`op_tests/test_mla_decode_gate.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_decode_gate.py)
- [`op_tests/test_mla_decode_pagesize64.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_decode_pagesize64.py)
- [`op_tests/test_mla_flydsl.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_flydsl.py)
- [`op_tests/test_mla_ltx.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_ltx.py)
- [`op_tests/test_mla_persistent.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_persistent.py)
- [`op_tests/test_mla_reduce.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_reduce.py)
- [`op_tests/triton_tests/test_gather_kv_b_proj.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/test_gather_kv_b_proj.py)

## Older notes

[GEAK implementation notes](flydsl.md) — dated; check their source revision before reusing a claim.
