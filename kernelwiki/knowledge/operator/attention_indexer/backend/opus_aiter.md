---
title: "Attention index scoring and selection: AITER opus"
kind: implementation_knowledge
operator: attention_indexer
backend: opus
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Attention index scoring and selection — AITER opus

These kernels compute or select scores used to choose sparse-attention tokens/pages. Paged and contiguous caches, FP8/MXFP4 storage and prefill/decode schedules are separate contracts.

OPUS implementations combine architecture-aware policies and native kernel instances. Follow policy and dispatch code to the launched entry and verify that the intended instance engages.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-11-26 — [HIP] [OPUS] [JIT] [Feature] Fused BF16 MQA logits + top-2048 for the DSA indexer on gfx950 (Lumen GLM-5.3 / Kimi-K3.1) ([#8560](https://github.com/ROCm/aiter/pull/8560))
- 2026-11-07 — [HIP] [OPUS] [JIT] MXFP4 MQA logits update: one API for V4 and V4.1 with Table/Free/Prefill schedules ([#6952](https://github.com/ROCm/aiter/pull/6952))

Removed upstream (no longer listed): `csrc/kernels/opus_mqa_logits/pa_mqa_logits_mxfp4/pa_mqa_logits_mxfp4_kernels.cu`, `csrc/kernels/opus_mqa_logits/pa_mqa_logits_mxfp4/pa_mqa_logits_mxfp4_opus.h`

## Files and entry points

- [`aiter/ops/opus/pa_mqa_logits_mxfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/opus/pa_mqa_logits_mxfp4.py) · *changed* — MXFP4 paged MQA logits (OPUS kernels): one entry for DeepSeek-V4 (64 index heads) and V4.1 (32 index heads, full and candidate layers).
  `MqaLogitsScheduleBuffers`, `MqaLogitsSchedule`, `MqaLogitsConfig`, `mqa_logits_mxfp4_config`, `mqa_logits_mxfp4_schedule`, `mqa_logits_mxfp4`, `_instances_raw`, `_build_schedule_raw` +17
- [`csrc/kernels/opus_mqa_logits/pa_mqa_logits_mxfp4/pa_mqa_logits_mxfp4_pybind.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/opus_mqa_logits/pa_mqa_logits_mxfp4/pa_mqa_logits_mxfp4_pybind.cu) · *changed*
- [`csrc/kernels/opus_mqa_logits/pa_mqa_logits_mxfp4/pa_mqa_logits_mxfp4.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/opus_mqa_logits/pa_mqa_logits_mxfp4/pa_mqa_logits_mxfp4.cu) · **new**
  `mqa_logits_build_groups`, `mqa_logits_build_sched`, `mqa_logits_build_sched_emit`, `mqa_logits_build_sched_finish`
- [`csrc/kernels/opus_mqa_logits/pa_mqa_logits_mxfp4/pa_mqa_logits_mxfp4.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/opus_mqa_logits/pa_mqa_logits_mxfp4/pa_mqa_logits_mxfp4.h) · **new**
  `mqa_logits_mxfp4_build_schedule`, `mqa_logits_mxfp4_launch`
- [`csrc/kernels/opus_mqa_logits/pa_mqa_logits_mxfp4/pa_mqa_logits_mxfp4_common.cuh`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/opus_mqa_logits/pa_mqa_logits_mxfp4/pa_mqa_logits_mxfp4_common.cuh) · **new**
  `cta_sync`, `ceil_div_rcp`, `part_point`
- [`csrc/kernels/opus_mqa_logits/pa_mqa_logits_mxfp4/pa_mqa_logits_mxfp4_gfx950.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/opus_mqa_logits/pa_mqa_logits_mxfp4/pa_mqa_logits_mxfp4_gfx950.cu) · **new**
  `kv_kernel`, `qshare_kernel`, `rows_kernel`
- [`csrc/kernels/opus_mqa_logits/pa_mqa_logits_mxfp4/pa_mqa_logits_mxfp4_gfx950_common.cuh`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/opus_mqa_logits/pa_mqa_logits_mxfp4/pa_mqa_logits_mxfp4_gfx950_common.cuh) · **new**
  `wave64_incl_scan`, `mqa_assign`, `sched_mfma_pairs`, `permlane_head_reduce2`, `global_load_as`, `scalar_load`, `kv_scale_word`, `row_out` +9
- [`csrc/kernels/opus_mqa_logits/pa_mqa_logits_mxfp4/pa_mqa_logits_mxfp4_gfx950_kv.cuh`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/opus_mqa_logits/pa_mqa_logits_mxfp4/pa_mqa_logits_mxfp4_gfx950_kv.cuh) · **new**
  `kv_kernel`
- [`csrc/kernels/opus_mqa_logits/pa_mqa_logits_mxfp4/pa_mqa_logits_mxfp4_gfx950_qshare.cuh`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/opus_mqa_logits/pa_mqa_logits_mxfp4/pa_mqa_logits_mxfp4_gfx950_qshare.cuh) · **new**
  `qshare_kernel`
- [`csrc/kernels/opus_mqa_logits/pa_mqa_logits_mxfp4/pa_mqa_logits_mxfp4_gfx950_rows.cuh`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/opus_mqa_logits/pa_mqa_logits_mxfp4/pa_mqa_logits_mxfp4_gfx950_rows.cuh) · **new**
  `rows_kernel`
- [`aiter/ops/opus/mqa_topk_bf16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/opus/mqa_topk_bf16.py) · **new** — BF16 MQA logits fused with top-k (OPUS, gfx950): the DSA lightning indexer for training.
  `MqaTopkConfig`, `mqa_topk_bf16_config`, `mqa_topk_bf16`, `mqa_logits_bf16`, `_mqa_topk_bf16_instances_raw`, `_mqa_topk_bf16_workspace_bytes_raw`, `_mqa_topk_bf16_launch_raw`, `_mqa_logits_bf16_launch_raw` +8
- [`csrc/kernels/opus_mqa_logits/mqa_topk_bf16/mqa_topk_bf16_gfx950.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/opus_mqa_logits/mqa_topk_bf16/mqa_topk_bf16_gfx950.cu) · **new**
  `scan_kernel`, `fallback_kernel`, `emit_kernel`

## Tests and benchmarks

- [`op_tests/op_benchmarks/triton/bench_fp8_mqa_logits.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_fp8_mqa_logits.py)
- [`op_tests/op_benchmarks/triton/bench_pa_mqa_logits_mxfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_pa_mqa_logits_mxfp4.py)
- [`op_tests/test_flydsl_fp8_mqa_logits.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_fp8_mqa_logits.py)
- [`op_tests/test_flydsl_fp8_paged_mqa_logits.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_fp8_paged_mqa_logits.py)
- [`op_tests/test_flydsl_pa_mqa_logits_fp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_pa_mqa_logits_fp4.py)
- [`op_tests/test_flydsl_pa_mqa_logits_fp4_prefill.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_pa_mqa_logits_fp4_prefill.py)
- [`op_tests/test_pa_mqa_logits_mxfp4_opus.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_pa_mqa_logits_mxfp4_opus.py)
- [`op_tests/test_pa_mqa_logits_offset.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_pa_mqa_logits_offset.py)
- [`op_tests/triton_tests/attention/test_fp8_mqa_logits.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_fp8_mqa_logits.py)
- [`op_tests/triton_tests/attention/test_pa_mqa_logits_2d_context_lens.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_pa_mqa_logits_2d_context_lens.py)
- [`op_tests/triton_tests/attention/test_pa_mqa_logits_mxfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_pa_mqa_logits_mxfp4.py)
- [`op_tests/triton_tests/utils/pa_mqa_logits_mxfp4_ref.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/utils/pa_mqa_logits_mxfp4_ref.py)
