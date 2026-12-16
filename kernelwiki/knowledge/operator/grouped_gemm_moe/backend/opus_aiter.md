---
title: "Grouped GEMM and MoE expert computation: AITER opus"
kind: implementation_knowledge
operator: grouped_gemm_moe
backend: opus
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Grouped GEMM and MoE expert computation — AITER opus

MoE execution couples token/expert sorting with gate/up projection, activation and down projection. The row distribution per expert, top-k, padded block count and placement of routing weights affect both work and correctness.

OPUS implementations combine architecture-aware policies and native kernel instances. Follow policy and dispatch code to the launched entry and verify that the intended instance engages.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-10-27 — [OPUS] [FlyDSL] [JIT] [Feature] Build the MoE and MegaMoE AOT caches by replaying the runtime on CPU ([#6362](https://github.com/ROCm/aiter/pull/6362))

Moved: `op_tests/op_benchmarks/triton/bench_moe_gemm_a8w4_cudagraph.py` → `op_tests/op_benchmarks/triton/bench_moe_gemm_a8w4.py`

Removed upstream (no longer listed): `op_tests/op_benchmarks/triton/bench_moe_gemm_a8w4_proton.py`

## Files and entry points

- [`aiter/ops/opus/moe_stage1_a8w4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/opus/moe_stage1_a8w4.py) · *changed* — Adapt the common fused-MoE Stage1 ABI to the Opus runtime API.
  `opus_moe_stage1_a8w4_fwd`, `opus_a8w4_stage1_wrapper`, `_opus_runtime_swiglu_limit`, `_contiguous`, `_gen_opus_moe_stage1_a8w4_fake_tensors`, `_opus_moe_stage1_a8w4_fwd_raw`, `_make_out_scale`
- [`aiter/ops/opus/moe_stage2_a8w4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/opus/moe_stage2_a8w4.py) · *changed* — Resolved runtime plan for one tuned Opus A8W4 Stage2 selection.
  `OpusA8W4LaunchConfig`, `opus_moe_stage2_a8w4_decode_fwd`, `opus_moe_stage2_reduce_token_slot_route_output_fwd`, `is_opus_a8w4_stage2_kernel`, `route_bucket_metadata`, `stage2_launch_config`, `parse_stage2_config`, `cfg_is_supported` +21
- [`csrc/opus_moe/include/opus_moe.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/opus_moe/include/opus_moe.h)
  `opus_moe_stage2_a8w4_decode_fwd`, `opus_moe_stage2_reduce_token_slot_route_output_fwd`, `opus_moe_stage1_a8w4_fwd`
- [`csrc/opus_moe/opus_moe.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/opus_moe/opus_moe.cu)

## Tests and benchmarks

- [`op_tests/op_benchmarks/triton/bench_moe_gemm_a8w4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_moe_gemm_a8w4.py)
- [`op_tests/triton_tests/moe/test_moe_gemm_a8w4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/moe/test_moe_gemm_a8w4.py)
