---
title: "Dense matrix multiplication: AITER flydsl"
kind: implementation_knowledge
operator: dense_gemm
backend: flydsl
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Dense matrix multiplication — AITER flydsl

Separate the arithmetic kernel from weight preparation and dispatch. Compare tiles at the actual M/N/K, strides, output type and weight layout. Small M often needs a different grid or split-K policy from prefill.

FlyDSL wrappers compile and cache specialized builders. The builder, layout helpers and wrapper arguments jointly define the implementation. Separate first-use compilation from steady-state timing.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files (15 more in `git log e9995854a..3d4c106a1` on these files):

- 2026-12-15 — [FlyDSL] [Perf] Apply Group-M on gfx950 full-tile A16W16 fallback grids ([#9552](https://github.com/ROCm/aiter/pull/9552))
- 2026-12-12 — [Bugfix] Fix two wrong-output races in the gfx950 half-tile HGEMM ([#9543](https://github.com/ROCm/aiter/pull/9543))
- 2026-12-08 — [Perf] Restore the K-loop load overlap of the FlyDSL async-copy FP8 preshuffle GEMM under FlyDSL 0.5.5 (Hyperloom) ([#9316](https://github.com/ROCm/aiter/pull/9316))
- 2026-12-02 — [FlyDSL] [Bugfix] Fix gfx950 FlyDSL HGEMM output offset overflow ([#8929](https://github.com/ROCm/aiter/pull/8929))
- 2026-11-26 — [FlyDSL] Launch the planner, GDN, conv3d, FP8 attention and MegaMoE launchers through the AOT cache ([#8600](https://github.com/ROCm/aiter/pull/8600))
- 2026-11-17 — [HIP] [OPUS] [FlyDSL] Add OPUS FP4 indexer writer and shared BF16 GEMM weights ([#7798](https://github.com/ROCm/aiter/pull/7798))
- 2026-11-16 — [FlyDSL][gfx950] Add balanced FT split-K and tune BF16 (128,7168,12288) ([#7866](https://github.com/ROCm/aiter/pull/7866))
- 2026-11-04 — [FlyDSL] Glm5 2 qkv proj opt for gfx950 ([#6427](https://github.com/ROCm/aiter/pull/6427))
- 2026-10-28 — [HIP] [FlyDSL] Register top-k for E % 4 and mixed-dtype bias, a16w4 stage2 reduce mode, tuned tables ([#7067](https://github.com/ROCm/aiter/pull/7067))
- 2026-10-27 — [FlyDSL] perf(flydsl): cache per-config host work on the GEMM launch path ([#6762](https://github.com/ROCm/aiter/pull/6762))
- 2026-10-27 — [FlyDSL] Tdm new interface refactor: make_tdm_atom -> make_tile_tdm_atom ([#6718](https://github.com/ROCm/aiter/pull/6718))
- 2026-10-27 — [FlyDSL] Cache compiled FlyDSL launchers on host paths ([#6946](https://github.com/ROCm/aiter/pull/6946))

## Files and entry points

- [`aiter/ops/flydsl/bpreshuffle_gemm_gfx1250.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/bpreshuffle_gemm_gfx1250.py) · *changed* — gfx1250 (WMMA) backend for the FlyDSL a8w8 bpreshuffle GEMM.
  `run_preshuffle_gemm_a8_gfx1250`, `reduce_splitk_partials_gfx1250`, `parse_wmma_kernel_name`, `run_gemm_a8w8_bpreshuffle_gfx1250`, `_lazy_import`, `_as_1d_fp32`, `_launch_splitk_reduce`
- [`aiter/ops/flydsl/gemm_a16w16_gfx1250.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/gemm_a16w16_gfx1250.py) · *changed* — gfx1250 FlyDSL backend for the A16W16 GEMM: torch-facing wrapper.
  `gemm_a16w16`, `_lazy_import`, `_p`, `_cached_launcher`, `_split_k_counters`
- [`aiter/ops/flydsl/gemm_a16w16_policy.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/gemm_a16w16_policy.py) · *changed* — Shape-aware policy selection for the FlyDSL A16W16 GEMM.
  `GemmConfigPruner`, `gfx1250_lds_bytes`, `get_flydsl_ring_configs`, `get_flydsl_ring_splitk_configs`, `get_flydsl_a16w16_configs`, `_gfx1250_configs`, `_gfx1250_tdm_configs`
- [`aiter/ops/flydsl/gemm_kernels.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/gemm_kernels.py) · *changed* — High-level FlyDSL GEMM APIs.
  `flydsl_hgemm_kernel_name`, `get_flydsl_hgemm_kernel_params`, `flydsl_hgemm_policy_runs_on`, `flydsl_hgemm`, `flydsl_preshuffle_gemm_a8`, `_normalize_dtype_name`, `_validate_k_stagger`, `_validate_b_non_temporal` +9
- [`aiter/ops/flydsl/kernels/gather_gemm_8wave.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/gather_gemm_8wave.py) — 8-wave fused gather + kv_b_proj expansion for DeepSeek MLA on CDNA4 (gfx950).
  `lds_block_n`, `BlockScale`, `StoreKV`, `compile_gather_kv_b_proj_8w`, `_raw`, `_gather_a_offsets`, `_WideG2SLoader`, `_pack_fp8` +1
- [`aiter/ops/flydsl/kernels/gemm_a16w16_gfx950.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/gemm_a16w16_gfx950.py) · *changed* — Compute C[M, N] = A[M, K] @ B[K, N].
  `GemmA16W16Gfx950Param`, `GemmABLoadContext`, `AsyncLoadTile`, `make_gemm_a16w16_gfx950_param`, `make_gemm_a16w16_gfx950_kernel_name`, `make_gemm_ab_lds_layouts`, `make_gemm_ab_load_context`, `async_load_to_lds` +10
- [`aiter/ops/flydsl/kernels/gemm_a16w16_gfx950_utils.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/gemm_a16w16_gfx950_utils.py) · *changed*
  `wait_vmcnt_and_barrier`, `wait_lds_and_barrier`, `get_llvm_ptr`, `store_global_f32_vec`, `BlockSwizzle`, `SplitKProtocol`, `make_lds_layout`, `make_transposed_lds_layout` +4
- [`aiter/ops/flydsl/kernels/gemm_a16w16_kernel_gfx1250.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/gemm_a16w16_kernel_gfx1250.py) · *changed*
  `apply_activation_scalar`, `compile_gemm_a16w16`, `_f32`
- [`aiter/ops/flydsl/kernels/gemm_common_gfx1250.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/gemm_common_gfx1250.py) · *changed* — Shared utilities for gfx1250 GEMM kernels (fp16 / mxfp4 / mxfp8).
  `get_flush_lds_size`, `flush_lds_store`, `make_lds_copy_ops`, `make_gemm_grid`, `make_sgpr_opaque`, `prefetch_kernel_code`, `lds_load_b128_raw`, `lds_load_b32_raw` +16
- [`aiter/ops/flydsl/kernels/preshuffle_gemm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/preshuffle_gemm.py) · *changed* — Preshuffle GEMM (layout API): f16/bf16/fp8/int8, ping-pong scf.for loop with scheduler hints.
  `compile_preshuffle_gemm`, `_get_preload`
- [`aiter/ops/flydsl/gemm_a16w16_band.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/gemm_a16w16_band.py) · **new** — Validated band-stream decode configurations and launch contract.
  `band_stream_config`, `band_stream_name_supported`, `gemm_a16w16_band`
- [`aiter/ops/flydsl/gemm_a16w16_ring.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/gemm_a16w16_ring.py) · **new** — Host op for the gfx950 small-M BF16 ring GEMM (``out = x @ w^T``, 1 <= M <= 128), e.g.
  `ring_tiling`, `ring_tilings`, `ring_config`, `ring_name_tiling`, `ring_supported`, `shuffle_weight_ring`, `unshuffle_weight_ring`, `gemm_a16w16_ring` +3
- [`aiter/ops/flydsl/kernels/gemm_a16w16_band_gfx950.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/gemm_a16w16_band_gfx950.py) · **new** — BF16 decode band-stream policy for gfx950.
  `build_band_stream`, `_as_i32`, `_rsrc`, `_bstore`, `_swizzle_xor16`, `_lds_ptr3`, `_gep`
- [`aiter/ops/flydsl/kernels/gemm_a16w16_ring_gfx950.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/gemm_a16w16_ring_gfx950.py) · **new** — BF16 small-M ring GEMM for gfx950: ``out[M, N] = x[M, K] @ w[N, K]^T``, 1 <= M <= 128.
  `ring_depth`, `supported_shape`, `fits`, `compile_ring`, `_sb`, `_lds_ptr`, `_barrier`
- [`aiter/ops/flydsl/kernels/gemm_a16w16_skinny_gfx950.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/gemm_a16w16_skinny_gfx950.py) · **new** — Skinny A16W16 GEMM for gfx950 (the FlyDSL HGEMM ``sk`` policy).
  `skinny_config_error`, `compile_gemm_a16w16_skinny_gfx950`, `gemm_a16w16_skinny`
- [`aiter/ops/flydsl/kernels/gemm_hooks.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/gemm_hooks.py) · **new** — Hooks: code that a persistent multi-role FlyDSL GEMM runs inside its kernel.
  `GemmHooks`, `validate_roles`, `name_suffix`, `role_block_coords`, `make_host_steps`

## Tests and benchmarks

- [`op_tests/flydsl_tests/test_gemm_a16w16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/flydsl_tests/test_gemm_a16w16.py)
- [`op_tests/test_deepgemm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_deepgemm.py)
- [`op_tests/test_f4gemm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_f4gemm.py)
- [`op_tests/test_flydsl_hgemm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_hgemm.py)

## Older notes

[GEAK implementation notes](flydsl.md) — dated; check their source revision before reusing a claim.
