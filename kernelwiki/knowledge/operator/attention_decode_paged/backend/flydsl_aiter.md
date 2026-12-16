---
title: "Paged and unified attention decode: AITER flydsl"
kind: implementation_knowledge
operator: attention_decode_paged
backend: flydsl
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Paged and unified attention decode — AITER flydsl

Paged attention must preserve the block table, sequence lengths, causal mask, query-head to KV-head mapping and cache dtype. Split-KV exposes parallelism at the cost of partial buffers and a reduction pass.

FlyDSL wrappers compile and cache specialized builders. The builder, layout helpers and wrapper arguments jointly define the implementation. Separate first-use compilation from steady-state timing.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files (14 more in `git log e9995854a..3d4c106a1` on these files):

- 2026-11-16 — [FlyDSL] [Perf] pa_decode: gfx950 reducer issues all partition loads in one rung ([#7701](https://github.com/ROCm/aiter/pull/7701))
- 2026-11-13 — [FlyDSL] [Perf] pa_decode: gfx942 schedule tuning (K/V streaming, latency hiding, grid-size policies) ([#7709](https://github.com/ROCm/aiter/pull/7709))
- 2026-11-13 — [FlyDSL] [Perf] pa_decode: gfx950 fused BF16 MTP4 verify tile, decode load scheduling and lean FP8 MTP4; four paths extended to gfx942 ([#7700](https://github.com/ROCm/aiter/pull/7700))
- 2026-11-06 — [FlyDSL] Move _e8m0_byte_to_f32 into mxfp4_gemm_common ([#7424](https://github.com/ROCm/aiter/pull/7424))
- 2026-11-05 — [FlyDSL] Make PA planner batch and capacity runtime values ([#7205](https://github.com/ROCm/aiter/pull/7205))
- 2026-11-04 — [FlyDSL] pa_decode: MXFP4 K/V in the shared PA tile kernel (gfx950, query_length 1) ([#7056](https://github.com/ROCm/aiter/pull/7056))
- 2026-11-03 — [FlyDSL] pa_decode: peel the last KV tile so only it carries the V tail mask ([#7197](https://github.com/ROCm/aiter/pull/7197))
- 2026-10-30 — [FlyDSL] Use HIP to query XCC count and share it with FlyDSL PA ([#6645](https://github.com/ROCm/aiter/pull/6645))
- 2026-10-30 — [FlyDSL] pa_decode: zero V rows past the context before PV ([#7092](https://github.com/ROCm/aiter/pull/7092))
- 2026-10-28 — [FlyDSL] Simplify PA decode reducer bound and reuse shared helpers ([#7077](https://github.com/ROCm/aiter/pull/7077))
- 2026-10-27 — [FlyDSL] Tdm new interface refactor: make_tdm_atom -> make_tile_tdm_atom ([#6718](https://github.com/ROCm/aiter/pull/6718))
- 2026-10-27 — [FlyDSL] [Misc] Make FlyDSL PA decode kernels identifiable in traces ([#6940](https://github.com/ROCm/aiter/pull/6940))

## Files and entry points

- [`aiter/ops/flydsl/pa_decode.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/pa_decode.py) · *changed* — FP8, BF16 or MXFP4 paged-attention decode on gfx942/gfx950/gfx1250.
  `pa_decode_nhd_max_query_length`, `pa_decode_default_workgroup_budget`, `launch_pa_decode_ps_reduce`, `pa_decode`, `_constant_scale`, `_kv_fx_dtype`, `_default_workgroup_budget`, `_nhd_strides` +3
- [`aiter/ops/flydsl/pa_decode_tuning.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/pa_decode_tuning.py) · *changed* — Native FlyDSL autotuning and cached work-plan preparation for PA decode.
  `prepare_pa_decode_plan`, `main`, `_tuning_cache_tag`, `_cache_geometry`, `_PADecodeAutotuneResources`, `_pa_decode_configs`, `_pa_decode_default`, `_validate_pa_decode_config` +6
- [`aiter/ops/flydsl/kernels/pa_decode/context.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/pa_decode/context.py) · *changed* — Per-CTA operands, thread ownership and partition bounds for PA decode.
  `PaDecodeContext`
- [`aiter/ops/flydsl/kernels/pa_decode/op_epilog.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/pa_decode/op_epilog.py) · *changed* — Normalize PA output and store packed partition partials.
  `PaDecodeEpilogue`
- [`aiter/ops/flydsl/kernels/pa_decode/op_gemm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/pa_decode/op_gemm.py) · *changed* — FP8/BF16 operand conversion and QK/PV MFMA/WMMA operations.
  `PaDecodeGemm`, `Gfx1250Gemm`
- [`aiter/ops/flydsl/kernels/pa_decode/op_lds.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/pa_decode/op_lds.py) · *changed* — LDS views, query staging and paged K/V/scale loads.
  `PaDecodeLds`, `PaDecodeQueryLoader`, `PaDecodeKVLoader`, `Gfx1250Memory`, `Gfx1250Mxfp4Loader`, `_gptr`, `_fp4_dword_to_bf16`
- [`aiter/ops/flydsl/kernels/pa_decode/op_softmax.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/pa_decode/op_softmax.py) · *changed* — PA score masking, online softmax, and BF16/FP8 probability staging.
  `PaDecodeSoftmax`
- [`aiter/ops/flydsl/kernels/pa_decode/pipeline.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/pa_decode/pipeline.py) · *changed* — PA decode prologue and single-/multi-query tile pipelines.
  `PaDecodePipeline`, `Gfx1250Bf16Pipeline`, `Gfx1250Bf16WavePipeline`, `Gfx1250WavePipeline`, `Gfx1250Pipeline`, `Gfx1250Mxfp4Pipeline`, `_store_quantized`
- [`aiter/ops/flydsl/kernels/pa_decode/traits.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/pa_decode/traits.py) · *changed* — Compile-time specialization and storage layout for paged-attention decode.
  `pa_fx_dtypes`, `nvfp4_kv`, `d256_pipe`, `d256_page64_pipe`, `nhd_max_query_length`, `require_nhd_pipe`, `max_tiles_per_task`, `stage_page_capacity` +7
- [`aiter/ops/flydsl/kernels/pa_decode_kernel.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/pa_decode_kernel.py) · *changed* — FP8 and BF16 paged-attention tile kernel.
  `mxfp4_gfx1250_query_splits`, `mxfp4_gfx1250_resident_ctas`, `compile_pa_decode_tile`, `nvfp4_query_splits`, `gfx1250_tile_traits`, `compile_gfx1250_pa_decode`, `_dtype_tag`, `_pa_decode_tile_kernel_name`
- [`aiter/ops/flydsl/kernels/pa_decode_plan.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/pa_decode_plan.py) · *changed* — GPU work planning for FlyDSL paged attention with mixed context lengths.
  `compile_pa_decode_plan`, `PADecodePlan`, `plan_pa_decode`, `_lds_max_batch`, `_block_threads`, `_step_slots`
- [`aiter/ops/flydsl/kernels/pa_decode_reduce.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/pa_decode_reduce.py) · *changed* — Partitioned-softmax reduction kernel for FlyDSL paged attention.
  `compile_pa_decode_ps_reduce`, `_shuffle_offsets`, `_fast_div`
- [`aiter/ops/flydsl/unified_attention.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/unified_attention.py) · **new** — FlyDSL unified-attention entrypoint.
  `unified_attention_flydsl`
- [`aiter/ops/flydsl/unified_attention_kernels.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/unified_attention_kernels.py) · **new** — FlyDSL fp8 paged unified attention on gfx950.
  `is_flydsl_available`, `flydsl_unified_attention`, `_buckets_for`, `_bucket_batch_chunks`, `_warm_up`, `_kernel`, `_get_kernel`, `_pa_decode_supports_fp8_query` +16
- [`aiter/ops/flydsl/kernels/pa_decode/op_merge.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/pa_decode/op_merge.py) · **new** — Merge gfx1250 PA decode partitions in the tile kernel.
  `Gfx1250PartitionMerge`, `Gfx1250ClusterMerge`, `Gfx1250OutputQuant`, `Gfx1250OutputMxQuant`, `_global_pointer`, `_softmax_weight`, `_combine`, `_cluster_sync` +4
- [`aiter/ops/flydsl/kernels/pa_decode/op_mxfp8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/flydsl/kernels/pa_decode/op_mxfp8.py) · **new** — MXFP8 output of the PA decode epilogues: o_proj's group-32 FP8 input.
  `group_code`, `group_reciprocal`, `MxFp8Groups`, `lane_masks`

## Tests and benchmarks

- [`op_tests/cpp/test_pa_decode_gluon_aot.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/cpp/test_pa_decode_gluon_aot.py)
- [`op_tests/test_flydsl_pa_decode.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_pa_decode.py)
- [`op_tests/test_pa_decode_bf16_asm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_pa_decode_bf16_asm.py)
- [`op_tests/triton_tests/attention/test_pa_decode.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_pa_decode.py)
