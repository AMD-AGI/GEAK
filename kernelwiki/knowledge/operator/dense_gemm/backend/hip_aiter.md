---
title: "Dense matrix multiplication: AITER hip"
kind: implementation_knowledge
operator: dense_gemm
backend: hip
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Dense matrix multiplication — AITER hip

Separate the arithmetic kernel from weight preparation and dispatch. Compare tiles at the actual M/N/K, strides, output type and weight layout. Small M often needs a different grid or split-K policy from prefill.

HIP implementations are reached through JIT bindings or native wrappers. Track compile-time templates and dispatch conditions as well as launch dimensions; changing a source file requires confirming that the rebuilt module is loaded.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-10-22 — [Triton/Gluon] [HIP] [FlyDSL] fix(topk): graph-safe end=None; tgemm.mm(out=); one amax floor ([#6833](https://github.com/ROCm/aiter/pull/6833))

## Files and entry points

- [`csrc/kernels/iq2r/iq2r_gemm_gfx950.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/iq2r/iq2r_gemm_gfx950.cu) · *changed*
  `iq2r_encode_assign_kernel`, `iq2r_encode_base_kernel`, `iq2r_encode_pack_kernel`, `iq2r_materialize_kernel`, `glm53_gate_m1_kernel`, `glm53_gate_prefill_kernel`, `glm53_down_tp4_kernel`, `glm53_down_prefill_tp4_kernel` +6
- [`csrc/include/gemm_common.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/gemm_common.h) — granularity level
- [`csrc/include/gemm_dispatch_utils.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/include/gemm_dispatch_utils.h)
  `get_device_cu_num`, `get_device_gfx`

## Tests and benchmarks

- [`op_tests/flydsl_tests/test_gemm_a16w16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/flydsl_tests/test_gemm_a16w16.py)
- [`op_tests/test_deepgemm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_deepgemm.py)
- [`op_tests/test_f4gemm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_f4gemm.py)
- [`op_tests/test_flydsl_hgemm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_hgemm.py)
