---
title: "Grouped GEMM and MoE expert computation: AITER ck"
kind: implementation_knowledge
operator: grouped_gemm_moe
backend: ck
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Grouped GEMM and MoE expert computation — AITER ck

MoE execution couples token/expert sorting with gate/up projection, activation and down projection. The row distribution per expert, top-k, padded block count and placement of routing weights affect both work and correctness.

CK implementations select generated/template instances. The selected instance, layout and specialization determine behavior; compare through the same public wrapper and include required packing or reduction.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-12-14 — [CK] [MoE] Run FP8 MoE on any multiple-of-8 intermediate size, without padding HBM ([#7129](https://github.com/ROCm/aiter/pull/7129))
- 2026-12-03 — [CK] aiter#6643: relu2 for legacy ck_gemm_moe_2stages kernel ([#7139](https://github.com/ROCm/aiter/pull/7139))
- 2026-11-16 — [CK] [JIT] [aiter] Clamp FP8 per_Token / per_Tensor SiLU on #7019's runtime swiglu_limit ([#7361](https://github.com/ROCm/aiter/pull/7361))
- 2026-11-11 — [HIP] [CK] [JIT] Enable swiglu_limit for FP8 per_1x128 blockscale MoE ([#7019](https://github.com/ROCm/aiter/pull/7019))

## Files and entry points

- [`csrc/ck_gemm_moe_2stages_codegen/gemm_moe_ck2stages.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/ck_gemm_moe_2stages_codegen/gemm_moe_ck2stages.cu) · *changed*
  `map_activation_to_ck_stage1`, `moe_dispatch`, `ck_moe_stage1`, `ck_moe_stage2`
- [`csrc/ck_tile_gemm_moe_2stages/include/moe_cktile2stages.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/ck_tile_gemm_moe_2stages/include/moe_cktile2stages.h)
- [`csrc/ck_tile_gemm_moe_2stages/moe_cktile2stages.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/ck_tile_gemm_moe_2stages/moe_cktile2stages.cu) · *changed*
  `moe_dispatch`, `cktile_moe_gemm1`, `cktile_moe_gemm2`
- [`csrc/ck_gemm_moe_2stages_codegen/gemm_moe_ck2stages.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/ck_gemm_moe_2stages_codegen/gemm_moe_ck2stages.h) · *changed*
  `getTypeValue`, `ck_moe_stage1_gemm`, `ck_moe_stage2_gemm`

## Tests and benchmarks

- [`op_tests/flydsl_tests/test_flydsl_grouped_gemm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/flydsl_tests/test_flydsl_grouped_gemm.py)
- [`op_tests/flydsl_tests/test_flydsl_moe.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/flydsl_tests/test_flydsl_moe.py)
- [`op_tests/flydsl_tests/test_moe_mxfp4_inter_dim_align.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/flydsl_tests/test_moe_mxfp4_inter_dim_align.py)
- [`op_tests/multigpu_tests/bench_mega_moe.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/multigpu_tests/bench_mega_moe.py)

## Older notes

[GEAK implementation notes](ck.md) — dated; check their source revision before reusing a claim.
