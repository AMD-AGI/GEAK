---
title: "Dense matrix multiplication: AITER opus"
kind: implementation_knowledge
operator: dense_gemm
backend: opus
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Dense matrix multiplication — AITER opus

Separate the arithmetic kernel from weight preparation and dispatch. Compare tiles at the actual M/N/K, strides, output type and weight layout. Small M often needs a different grid or split-K policy from prefill.

OPUS implementations combine architecture-aware policies and native kernel instances. Follow policy and dispatch code to the launched entry and verify that the intended instance engages.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-12-10 — [OPUS] Add gfx950 opus a16w16 NT/NN/TT/TN layout gemm ([#7933](https://github.com/ROCm/aiter/pull/7933))
- 2026-11-20 — [HIP] [OPUS] Add OPUS GEMM BlockScale_Mxfp8 GEMM for M <=1024 Shape. ([#7387](https://github.com/ROCm/aiter/pull/7387))
- 2026-10-27 — [HIP] [CK] [OPUS] OPUS global kid to local kid ([#6937](https://github.com/ROCm/aiter/pull/6937))

## Files and entry points

- [`aiter/ops/opus/gemm_op_a16w16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/opus/gemm_op_a16w16.py) · *changed* — A16W16 exact launch, Torch workspace, and shape-driven compatibility.
  `opus_gemm_a16w16_tune`, `gemm_a16w16_opus`, `a16w16_4wave_kid_runs`, `gemm_a16w16_layout_opus`, `_gen_opus_gemm_a16w16_launch_fake_tensors`, `_opus_gemm_a16w16_launch_raw`, `_launch_a16w16_backend`, `_check_a16w16_launch_layout` +17
- [`csrc/opus_gemm/include/opus_bmm.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/opus_gemm/include/opus_bmm.h) · *changed*
  `opus_gemm_a8w8_mxscale_bmm_launch`
- [`csrc/opus_gemm/include/opus_gemm.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/opus_gemm/include/opus_gemm.h) · *changed*
  `opus_gemm_a16w16_launch`, `opus_gemm_a8w8_launch`, `opus_gemm_a8w8_blockscale_launch`, `opus_gemm_a8w8_blockscale_bpreshuffle_launch`
- [`csrc/opus_gemm/opus_bmm.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/opus_gemm/opus_bmm.cu) · *changed* — split_k
  `opus_bmm_a8w8_mxscale_exact_dispatch`, `opus_gemm_a8w8_mxscale_bmm_launch`
- [`csrc/opus_gemm/opus_gemm.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/opus_gemm/opus_gemm.cu) · *changed*
  `opus_a8w8_kid_dispatch`, `opus_a8w8_blockscale_kid_dispatch`, `opus_a8w8_blockscale_bpreshuffle_kid_dispatch`, `opus_a16w16_kid_dispatch`, `opus_a16w16_has_non_workspace_kernel`, `opus_a16w16_has_workspace_kernel`, `opus_a16w16_workspace_dispatch`, `opus_gemm_a16w16_launch_impl` +6

## Tests and benchmarks

- [`op_tests/flydsl_tests/test_gemm_a16w16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/flydsl_tests/test_gemm_a16w16.py)
- [`op_tests/test_deepgemm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_deepgemm.py)
- [`op_tests/test_f4gemm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_f4gemm.py)
- [`op_tests/test_flydsl_hgemm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_hgemm.py)
