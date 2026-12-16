---
title: "Dense matrix multiplication: AITER triton"
kind: implementation_knowledge
operator: dense_gemm
backend: triton
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Dense matrix multiplication — AITER triton

Separate the arithmetic kernel from weight preparation and dispatch. Compare tiles at the actual M/N/K, strides, output type and weight layout. Small M often needs a different grid or split-K policy from prefill.

Follow the public Python wrapper into the launchable Triton function. Tune only parameters that reach that launch; architecture-specific JSON and wrapper-derived split counts can override apparent defaults.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-12-04 — [Triton/Gluon] gfx1151 gemm_a16w16: round before the activation to avoid spills ([#6676](https://github.com/ROCm/aiter/pull/6676))
- 2026-11-30 — [Triton/Gluon] gemm_a16w16_gated: add bias and a gate_first option for diffusers GEGLU ([#6707](https://github.com/ROCm/aiter/pull/6707))
- 2026-11-18 — [Triton/Gluon] [OPUS] [FlyDSL] Route seventeen more ops through the kernel plugin interface ([#8075](https://github.com/ROCm/aiter/pull/8075))
- 2026-11-13 — [Triton/Gluon] GEMM: compute GRID_MN at runtime instead of as a constexpr ([#7591](https://github.com/ROCm/aiter/pull/7591))
- 2026-11-11 — [Triton/Gluon] [gfx1250] gemm_a16w16: GPT-OSS decode buckets retuned with rotating weights; LM-head files ([#7289](https://github.com/ROCm/aiter/pull/7289))
- 2026-11-05 — Fix the hardcoded die and CU counts in the Triton kernels ([#5505](https://github.com/ROCm/aiter/pull/5505))
- 2026-11-03 — [Triton/Gluon] [HIP] [OPUS] [AITERKER-209] Add gfx1250-strict architecture plumbing ([#6767](https://github.com/ROCm/aiter/pull/6767))
- 2026-10-22 — [Bugfix] Compute Triton split-K partial offsets in int64 ([#6758](https://github.com/ROCm/aiter/pull/6758))
- 2026-10-21 — [Triton/Gluon] [Bugfix] gfx1250 Gluon a8w8 blockscale: NUM_BUFFERS config key, clamped to the split ([#6679](https://github.com/ROCm/aiter/pull/6679))

## Files and entry points

- [`aiter/ops/triton/gemm/basic/gemm_a16w16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gemm/basic/gemm_a16w16.py) · *changed* — Computes 16 bit matrix multiplication Y = X @ W^T Uses the gluon backend automatically on supported architectures (gfx1250) and the triton backend everywhere else.
  `gemm_a16w16_fake_tensor`, `gemm_a16w16_`, `gemm_a16w16`, `_is_gluon_available`, `_gemm_a16w16_routed`, `_gemm_a16w16_native`
- [`aiter/ops/triton/gemm/basic/gemm_a16w16_atomic.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gemm/basic/gemm_a16w16_atomic.py) · *changed* — Computes 16 bit matrix multiplication Y = X @ W^T using atomic operations for split-K reduction.
  `gemm_a16w16_atomic_fake_tensor`, `gemm_a16w16_atomic_`, `gemm_a16w16_atomic`
- [`aiter/ops/triton/gemm/basic/gemm_a16w16_gated.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gemm/basic/gemm_a16w16_gated.py) · *changed* — Computes 16 bit gated matrix multiplication Y = X @ W^T with gating mechanism (e.g., SwiGLU).
  `gemm_a16w16_gated`
- [`aiter/ops/triton/_triton_kernels/gemm/basic/gemm_a16w16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gemm/basic/gemm_a16w16.py) · *changed*
  `_gemm_a16_w16_kernel`, `_get_config`
- [`aiter/ops/triton/_triton_kernels/gemm/basic/gemm_a16w16_atomic.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gemm/basic/gemm_a16w16_atomic.py) · *changed*
  `_gemm_a16_w16_atomic_kernel`, `_get_config`
- [`aiter/ops/triton/_triton_kernels/gemm/basic/gemm_a16w16_gated.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gemm/basic/gemm_a16w16_gated.py) · *changed*
  `_gemm_a16_w16_gated_kernel`, `_get_config`
- [`aiter/ops/triton/_triton_kernels/gemm/basic/gemm_a16w16_persistent.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gemm/basic/gemm_a16w16_persistent.py) · *changed* — Kernel for computing the matmul C = A x B.
  `gemm_a16w16_persistent_kernel_`

## Tuned configs

Tuning choices read by the matching wrapper, not proof of a gain. Per-shape files override DEFAULT.

- [`aiter/ops/triton/configs/gfx1100/triton/gemm/gemm_a16w16`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1100/triton/gemm/gemm_a16w16) — 13 files
- [`aiter/ops/triton/configs/gfx1150/triton/gemm/gemm_a16w16`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1150/triton/gemm/gemm_a16w16)
- [`aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_a16w16`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_a16w16) — 25 files
- [`aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_a16w16_atomic`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_a16w16_atomic)
- [`aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_a16w16_gated`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_a16w16_gated)
- [`aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_a16w16_persistent`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_a16w16_persistent) — 4 files
- [`aiter/ops/triton/configs/gfx1250/triton/gemm/grouped`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/gemm/grouped)
- [`aiter/ops/triton/configs/gfx942/triton/gemm/gemm_a16w16`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/gemm/gemm_a16w16) — 26 files
- [`aiter/ops/triton/configs/gfx942/triton/gemm/gemm_a16w16_atomic`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/gemm/gemm_a16w16_atomic)
- [`aiter/ops/triton/configs/gfx942/triton/gemm/gemm_a16w16_gated`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/gemm/gemm_a16w16_gated)
- [`aiter/ops/triton/configs/gfx942/triton/gemm/gemm_a16w16_persistent`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/gemm/gemm_a16w16_persistent)
- [`aiter/ops/triton/configs/gfx942/triton/gemm/grouped`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/gemm/grouped)
- [`aiter/ops/triton/configs/gfx950/triton/gemm/gemm_a16w16`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/gemm_a16w16) — 45 files
- [`aiter/ops/triton/configs/gfx950/triton/gemm/gemm_a16w16_atomic`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/gemm_a16w16_atomic) — 4 files
- [`aiter/ops/triton/configs/gfx950/triton/gemm/gemm_a16w16_gated`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/gemm_a16w16_gated)
- [`aiter/ops/triton/configs/gfx950/triton/gemm/gemm_a16w16_persistent`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/gemm_a16w16_persistent) — 17 files
- [`aiter/ops/triton/configs/gfx950/triton/gemm/grouped`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/grouped)

## Tests and benchmarks

- [`op_tests/op_benchmarks/triton/bench_gemm_a16w16_gated.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_gemm_a16w16_gated.py)
- [`op_tests/triton_tests/gemm/basic/test_gemm_a16w16_gated.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/basic/test_gemm_a16w16_gated.py)

## Older notes

[GEAK implementation notes](triton.md) — dated; check their source revision before reusing a claim.
