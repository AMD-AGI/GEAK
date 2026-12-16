---
title: "Splitk streamk gemm: AITER triton"
kind: implementation_knowledge
operator: splitk_streamk_gemm
backend: triton
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Splitk streamk gemm — AITER triton

Entry points in this family have distinct input, layout and numerical contracts. Read the wrapper and its reference before choosing a replacement.

Follow the public Python wrapper into the launchable Triton function. Tune only parameters that reach that launch; architecture-specific JSON and wrapper-derived split counts can override apparent defaults.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-11-24 — [Triton/Gluon] Add gemm_a16w32: bf16 x fp32-weight GEMM (fp32 FMA at small M, bf16x3 MFMA above) ([#7770](https://github.com/ROCm/aiter/pull/7770))
- 2026-11-12 — [Triton/Gluon] Fused a16w16 GEMM with a separate tile and split-K per output ([#7228](https://github.com/ROCm/aiter/pull/7228))
- 2026-10-22 — [Bugfix] Compute Triton split-K partial offsets in int64 ([#6758](https://github.com/ROCm/aiter/pull/6758))

## Files and entry points

- [`aiter/ops/triton/_triton_kernels/common/splitk_reduce.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/common/splitk_reduce.py) · *changed*
  `_gemm_splitk_reduce_kernel`, `_batched_gemm_splitk_reduce_kernel`, `_tile_on_xcd`, `_sum_splits_on_xcd`
- [`aiter/ops/triton/gemm/fused/fused_gemm_a16w16_dual_splitk.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gemm/fused/fused_gemm_a16w16_dual_splitk.py) · **new** — Computes the 16 bit matmul Y = X x WT for W = [W1; W2] in one launch, with a separate tile size and split-K for each part: W1 is the first N1 = N - n2 rows, W2 the last n2 rows.
  `fused_gemm_a16w16_dual_splitk`, `_part_splitk_params`
- [`aiter/ops/triton/_triton_kernels/gemm/fused/fused_gemm_a16w16_dual_splitk.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gemm/fused/fused_gemm_a16w16_dual_splitk.py) · **new**
  `_dual_splitk_tile`, `_fused_gemm_a16w16_dual_splitk_kernel`, `_dual_splitk_reduce_tile`, `_fused_gemm_a16w16_dual_splitk_reduce_kernel`, `_get_config`
- [`aiter/ops/triton/utils/fused_splitk.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/utils/fused_splitk.py) · **new** — Host side of fused split-K: per-stream arrival counters and the partials.
  `split_counters`, `fused_splitk_workspace`, `_split_counters_keyed`

## Tests and benchmarks

- [`op_tests/tuning_tests/test_asm_splitk_guard.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/tuning_tests/test_asm_splitk_guard.py)

## Older notes

[GEAK implementation notes](triton.md) — dated; check their source revision before reusing a claim.
