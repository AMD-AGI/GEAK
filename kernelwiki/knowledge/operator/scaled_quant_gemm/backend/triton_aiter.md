---
title: "Scaled and mixed-precision GEMM: AITER triton"
kind: implementation_knowledge
operator: scaled_quant_gemm
backend: triton
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Scaled and mixed-precision GEMM — AITER triton

The quantization format, scale granularity and scale layout are part of the operator contract. Follow the wrapper from logical K to packed storage K and from source weights to the kernel-specific preshuffle.

Follow the public Python wrapper into the launchable Triton function. Tune only parameters that reach that launch; architecture-specific JSON and wrapper-derived split counts can override apparent defaults.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files (1 more in `git log e9995854a..3d4c106a1` on these files):

- 2026-12-04 — [Triton/Gluon] Add gfx950 preshuffled AFP4WFP4 GEMM configs for Qwen3.8-27B MXFP4 on MI350P ([#7425](https://github.com/ROCm/aiter/pull/7425))
- 2026-12-01 — [Triton/Gluon] [Hardware] Enable gemm_a16wfp4 and gemm_a8wfp4 on software-emulated FP4 (gfx1101) ([#7532](https://github.com/ROCm/aiter/pull/7532))
- 2026-11-24 — [Triton/Gluon] Add gemm_a16w32: bf16 x fp32-weight GEMM (fp32 FMA at small M, bf16x3 MFMA above) ([#7770](https://github.com/ROCm/aiter/pull/7770))
- 2026-11-24 — [Triton/Gluon] Explicit tl.fma in blockscale GEMM kernels for Triton 3.9 ([#7544](https://github.com/ROCm/aiter/pull/7544))
- 2026-11-18 — [Triton/Gluon] [OPUS] [FlyDSL] Route seventeen more ops through the kernel plugin interface ([#8075](https://github.com/ROCm/aiter/pull/8075))
- 2026-11-13 — [Triton/Gluon] GEMM: compute GRID_MN at runtime instead of as a constexpr ([#7591](https://github.com/ROCm/aiter/pull/7591))
- 2026-11-05 — Fix the hardcoded die and CU counts in the Triton kernels ([#5505](https://github.com/ROCm/aiter/pull/5505))
- 2026-11-03 — [Triton/Gluon] [HIP] [OPUS] [AITERKER-209] Add gfx1250-strict architecture plumbing ([#6767](https://github.com/ROCm/aiter/pull/6767))
- 2026-10-23 — [Triton/Gluon] Add Triton A8W8 Per-token Preshuffled GEMM ([#6850](https://github.com/ROCm/aiter/pull/6850))
- 2026-10-22 — [Bugfix] Compute Triton split-K partial offsets in int64 ([#6758](https://github.com/ROCm/aiter/pull/6758))
- 2026-10-22 — [Triton/Gluon] feat(triton): add gemm_a16w4 int4 weight-only GEMM (W4A16) for GPTQ/AWQ checkpoints ([#6778](https://github.com/ROCm/aiter/pull/6778))
- 2026-10-21 — [Triton/Gluon] [Bugfix] gfx1250 Gluon a8w8 blockscale: NUM_BUFFERS config key, clamped to the split ([#6679](https://github.com/ROCm/aiter/pull/6679))

## Files and entry points

- [`aiter/ops/triton/gemm/basic/gemm_a16w8_blockscale.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gemm/basic/gemm_a16w8_blockscale.py) — Computes the 8 bit matmul Y = X x WT using the block-scale quantization approach.
  `gemm_a16w8_blockscale`, `gemm_a16w8_blockscale_preshuffle`
- [`aiter/ops/triton/gemm/basic/gemm_a16wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gemm/basic/gemm_a16wfp4.py) · *changed* — Computes matrix multiplication Y = X @ W^T with BF16 activations and FP4 weights.
  `gemm_a16wfp4_fake_tensor`, `gemm_a16wfp4_`, `gemm_a16wfp4`, `gemm_a16wfp4_preshuffle_fake_tensor`, `gemm_a16wfp4_preshuffle_`, `gemm_a16wfp4_preshuffle`
- [`aiter/ops/triton/gemm/basic/gemm_a8w8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gemm/basic/gemm_a8w8.py) · *changed* — Computes 8 bit matrix multiplication Y = (X @ W^T) * (x_scale * w_scale) with optional bias.
  `gemm_a8w8`, `gemm_a8w8_preshuffle`
- [`aiter/ops/triton/gemm/basic/gemm_a8w8_blockscale.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gemm/basic/gemm_a8w8_blockscale.py) · *changed* — Computes 8 bit matrix multiplication Y = X @ W^T using block-wise quantization scales.
  `gemm_a8w8_blockscale`, `gemm_a8w8_blockscale_preshuffle`, `_gemm_a8w8_blockscale_routed`, `_gemm_a8w8_blockscale_native`
- [`aiter/ops/triton/gemm/basic/gemm_a8w8_blockscale_group32.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gemm/basic/gemm_a8w8_blockscale_group32.py) — Compatibility entry point for E4M3 GEMM with 1x32 or 32x32 E8M0 scales.
  `gemm_a8w8_blockscale_group32`
- [`aiter/ops/triton/gemm/basic/gemm_a8w8_per_token_scale.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gemm/basic/gemm_a8w8_per_token_scale.py) — Computes 8 bit matrix multiplication Y = X @ W^T using per-token quantization scales.
  `gemm_a8w8_per_token_scale`
- [`aiter/ops/triton/gemm/basic/gemm_a8wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gemm/basic/gemm_a8wfp4.py) · *changed* — Computes matrix multiplication Y = X @ W^T with FP8 activations and FP4 weights.
  `set_use_gemm_splitk_bf16`, `gemm_a8wfp4`
- [`aiter/ops/triton/gemm/basic/gemm_afp4wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gemm/basic/gemm_afp4wfp4.py) · *changed* — Computes matrix multiplication Y = X @ W^T with FP4 activations and FP4 weights.
  `set_use_gemm_splitk_bf16`, `get_splitk`, `gemm_afp4wfp4_fake_tensor`, `gemm_afp4wfp4_`, `gemm_afp4wfp4`, `gemm_afp4wfp4_preshuffled_scales`, `gemm_afp4wfp4_preshuffle`, `gemm_afp4wfp4_preshuffled_weight_scales`
- [`aiter/ops/triton/gemm/basic/gemm_afp4wfp4_pre_quant_atomic.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gemm/basic/gemm_afp4wfp4_pre_quant_atomic.py)
  `gemm_afp4wfp4_pre_quant`
- [`aiter/ops/triton/gemm/basic/gemm_afp8wfp8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gemm/basic/gemm_afp8wfp8.py) · *changed* — Compute X @ W.T with E4M3 operands and compact E8M0 scales.
  `gemm_afp8wfp8`, `gemm_afp8wfp8_preshuffle`, `_split_k_partition`, `_is_gluon_available`, `_resolve_x_scale_strides`
- [`aiter/ops/triton/_triton_kernels/gemm/basic/gemm_a16w8_blockscale.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gemm/basic/gemm_a16w8_blockscale.py) · *changed*
  `_gemm_a16w8_blockscale_kernel`, `_gemm_a16w8_blockscale_preshuffle_kernel`, `_get_config`
- [`aiter/ops/triton/_triton_kernels/gemm/basic/gemm_a16wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gemm/basic/gemm_a16wfp4.py) · *changed*
  `get_splitk`, `_gemm_a16wfp4_kernel`, `_gemm_a16wfp4_preshuffle_kernel`, `_get_config`
- [`aiter/ops/triton/_triton_kernels/gemm/basic/gemm_a8w8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gemm/basic/gemm_a8w8.py) · *changed*
  `_gemm_a8w8_kernel`, `_gemm_a8w8_preshuffle_kernel`, `_get_config`
- [`aiter/ops/triton/_triton_kernels/gemm/basic/gemm_a8w8_blockscale.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gemm/basic/gemm_a8w8_blockscale.py) · *changed*
  `_gemm_a8w8_blockscale_kernel`, `_gemm_a8w8_blockscale_preshuffle_kernel`, `_get_config`
- [`aiter/ops/triton/_triton_kernels/gemm/basic/gemm_a8w8_per_token_scale.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gemm/basic/gemm_a8w8_per_token_scale.py) · *changed*
  `_gemm_a8w8_per_token_scale_kernel`, `_get_config`
- [`aiter/ops/triton/_triton_kernels/gemm/basic/gemm_a8wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gemm/basic/gemm_a8wfp4.py) · *changed*
  `_gemm_a8wfp4_kernel`, `_get_config`, `_get_splitk`
- [`aiter/ops/triton/_triton_kernels/gemm/basic/gemm_afp4wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gemm/basic/gemm_afp4wfp4.py) · *changed*
  `_gemm_afp4wfp4_kernel`, `_gemm_afp4wfp4_kernel_preshuffle_scales`, `_gemm_afp4wfp4_preshuffle_kernel`, `_get_config`
- [`aiter/ops/triton/_triton_kernels/gemm/basic/gemm_afp8wfp8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gemm/basic/gemm_afp8wfp8.py) · *changed*
  `_gemm_afp8wfp8_kernel`, `_gemm_afp8wfp8_packed_kernel`, `_gemm_afp8wfp8_preshuffle_kernel`, `_get_config`
- [`aiter/ops/triton/gemm/basic/gemm_a16w4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gemm/basic/gemm_a16w4.py) · **new** — Computes Y = X @ dequant(W)^T with 16-bit activations and group-wise int4 weights (W4A16, for GPTQ and AWQ checkpoints).
  `gemm_a16w4`
- [`aiter/ops/triton/_triton_kernels/gemm/basic/gemm_a16w4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gemm/basic/gemm_a16w4.py) · **new**
  `_unpack_uint4`, `_gemm_a16w4_kernel`, `_get_config`

## Tuned configs

Tuning choices read by the matching wrapper, not proof of a gain. Per-shape files override DEFAULT.

- [`aiter/ops/triton/configs/gfx1100/triton/gemm/gemm_a8w8_blockscale`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1100/triton/gemm/gemm_a8w8_blockscale) — 6 files
- [`aiter/ops/triton/configs/gfx1101/triton/gemm/gemm_a8w8`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1101/triton/gemm/gemm_a8w8)
- [`aiter/ops/triton/configs/gfx1150/triton/gemm/gemm_a8w8`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1150/triton/gemm/gemm_a8w8)
- [`aiter/ops/triton/configs/gfx1150/triton/gemm/gemm_a8w8_blockscale`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1150/triton/gemm/gemm_a8w8_blockscale) — 10 files
- [`aiter/ops/triton/configs/gfx1150/triton/gemm/gemm_afp4wfp4`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1150/triton/gemm/gemm_afp4wfp4)
- [`aiter/ops/triton/configs/gfx1151/triton/gemm/gemm_a8w8`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1151/triton/gemm/gemm_a8w8)
- [`aiter/ops/triton/configs/gfx1151/triton/gemm/gemm_a8w8_blockscale`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1151/triton/gemm/gemm_a8w8_blockscale) — 10 files
- [`aiter/ops/triton/configs/gfx1151/triton/gemm/gemm_afp4wfp4`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1151/triton/gemm/gemm_afp4wfp4)
- [`aiter/ops/triton/configs/gfx1201/triton/gemm/gemm_a8w8`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1201/triton/gemm/gemm_a8w8) — 21 files
- [`aiter/ops/triton/configs/gfx1201/triton/gemm/gemm_a8w8_blockscale`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1201/triton/gemm/gemm_a8w8_blockscale) — 32 files
- [`aiter/ops/triton/configs/gfx1201/triton/gemm/gemm_a8w8_blockscale_preshuffled`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1201/triton/gemm/gemm_a8w8_blockscale_preshuffled) — 5 files
- [`aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_a16w8_blockscale`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_a16w8_blockscale)
- [`aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_a16w8_blockscale_preshuffled`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_a16w8_blockscale_preshuffled)
- [`aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_a16wfp4`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_a16wfp4)
- [`aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_a16wfp4_preshuffled`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_a16wfp4_preshuffled)
- [`aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_a8w8`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_a8w8) — 8 files
- [`aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_a8w8_blockscale`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_a8w8_blockscale)
- [`aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_a8w8_blockscale_preshuffled`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_a8w8_blockscale_preshuffled) — 7 files
- [`aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_a8w8_per_token_scale`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_a8w8_per_token_scale)
- [`aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_a8wfp4`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_a8wfp4)
- [`aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_afp4wfp4`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_afp4wfp4)
- [`aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_afp4wfp4_preshuffled`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_afp4wfp4_preshuffled)
- [`aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_afp8wfp8`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_afp8wfp8)
- [`aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_afp8wfp8_a128_w1x32`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_afp8wfp8_a128_w1x32)
- [`aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_afp8wfp8_a128_w32x32`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_afp8wfp8_a128_w32x32)
- [`aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_afp8wfp8_a32_w128x128`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_afp8wfp8_a32_w128x128)
- [`aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_afp8wfp8_a32_w1x32`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_afp8wfp8_a32_w1x32)
- [`aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_afp8wfp8_a32_w32x32`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_afp8wfp8_a32_w32x32)
- [`aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_afp8wfp8_preshuffled`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/gemm/gemm_afp8wfp8_preshuffled)
- [`aiter/ops/triton/configs/gfx942/triton/gemm/gemm_a16w8_blockscale`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/gemm/gemm_a16w8_blockscale)
- [`aiter/ops/triton/configs/gfx942/triton/gemm/gemm_a16w8_blockscale_preshuffled`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/gemm/gemm_a16w8_blockscale_preshuffled)
- [`aiter/ops/triton/configs/gfx942/triton/gemm/gemm_a8w8`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/gemm/gemm_a8w8) — 32 files
- [`aiter/ops/triton/configs/gfx942/triton/gemm/gemm_a8w8_blockscale`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/gemm/gemm_a8w8_blockscale) — 47 files
- [`aiter/ops/triton/configs/gfx942/triton/gemm/gemm_a8w8_blockscale_preshuffled`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/gemm/gemm_a8w8_blockscale_preshuffled) — 29 files
- [`aiter/ops/triton/configs/gfx942/triton/gemm/gemm_a8w8_per_token_scale`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/gemm/gemm_a8w8_per_token_scale) — 26 files
- [`aiter/ops/triton/configs/gfx942/triton/gemm/gemm_afp8wfp8`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/gemm/gemm_afp8wfp8)
- [`aiter/ops/triton/configs/gfx942/triton/gemm/gemm_afp8wfp8_a128_w1x32`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/gemm/gemm_afp8wfp8_a128_w1x32)
- [`aiter/ops/triton/configs/gfx942/triton/gemm/gemm_afp8wfp8_a128_w32x32`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/gemm/gemm_afp8wfp8_a128_w32x32)
- [`aiter/ops/triton/configs/gfx942/triton/gemm/gemm_afp8wfp8_a32_w128x128`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/gemm/gemm_afp8wfp8_a32_w128x128)
- [`aiter/ops/triton/configs/gfx942/triton/gemm/gemm_afp8wfp8_a32_w1x32`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/gemm/gemm_afp8wfp8_a32_w1x32)
- [`aiter/ops/triton/configs/gfx942/triton/gemm/gemm_afp8wfp8_a32_w32x32`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/gemm/gemm_afp8wfp8_a32_w32x32)
- [`aiter/ops/triton/configs/gfx942/triton/gemm/gemm_afp8wfp8_preshuffled`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/gemm/gemm_afp8wfp8_preshuffled)
- [`aiter/ops/triton/configs/gfx950/triton/gemm/gemm_a16w8_blockscale`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/gemm_a16w8_blockscale) — 3 files
- [`aiter/ops/triton/configs/gfx950/triton/gemm/gemm_a16w8_blockscale_preshuffled`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/gemm_a16w8_blockscale_preshuffled) — 3 files
- [`aiter/ops/triton/configs/gfx950/triton/gemm/gemm_a16wfp4`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/gemm_a16wfp4) — 5 files
- [`aiter/ops/triton/configs/gfx950/triton/gemm/gemm_a16wfp4_preshuffled`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/gemm_a16wfp4_preshuffled) — 2 files
- [`aiter/ops/triton/configs/gfx950/triton/gemm/gemm_a8w8`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/gemm_a8w8) — 8 files
- [`aiter/ops/triton/configs/gfx950/triton/gemm/gemm_a8w8_blockscale`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/gemm_a8w8_blockscale) — 29 files
- [`aiter/ops/triton/configs/gfx950/triton/gemm/gemm_a8w8_blockscale_preshuffled`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/gemm_a8w8_blockscale_preshuffled) — 21 files
- [`aiter/ops/triton/configs/gfx950/triton/gemm/gemm_a8w8_per_token_scale`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/gemm_a8w8_per_token_scale) — 9 files
- [`aiter/ops/triton/configs/gfx950/triton/gemm/gemm_a8wfp4`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/gemm_a8wfp4) — 2 files
- [`aiter/ops/triton/configs/gfx950/triton/gemm/gemm_afp4wfp4`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/gemm_afp4wfp4) — 43 files
- [`aiter/ops/triton/configs/gfx950/triton/gemm/gemm_afp4wfp4_preshuffled`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/gemm_afp4wfp4_preshuffled) — 39 files
- [`aiter/ops/triton/configs/gfx950/triton/gemm/gemm_afp8wfp8`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/gemm_afp8wfp8) — 2 files
- [`aiter/ops/triton/configs/gfx950/triton/gemm/gemm_afp8wfp8_a128_w1x32`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/gemm_afp8wfp8_a128_w1x32)
- [`aiter/ops/triton/configs/gfx950/triton/gemm/gemm_afp8wfp8_a128_w32x32`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/gemm_afp8wfp8_a128_w32x32)
- [`aiter/ops/triton/configs/gfx950/triton/gemm/gemm_afp8wfp8_a32_w128x128`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/gemm_afp8wfp8_a32_w128x128)
- [`aiter/ops/triton/configs/gfx950/triton/gemm/gemm_afp8wfp8_a32_w1x32`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/gemm_afp8wfp8_a32_w1x32) — 16 files
- [`aiter/ops/triton/configs/gfx950/triton/gemm/gemm_afp8wfp8_a32_w32x32`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/gemm_afp8wfp8_a32_w32x32) — 19 files
- [`aiter/ops/triton/configs/gfx950/triton/gemm/gemm_afp8wfp8_preshuffled`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/gemm_afp8wfp8_preshuffled) — 11 files

## Tests and benchmarks

- [`op_tests/flydsl_tests/bench_flydsl_gemm_a16wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/flydsl_tests/bench_flydsl_gemm_a16wfp4.py)
- [`op_tests/flydsl_tests/test_flydsl_gemm_a16wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/flydsl_tests/test_flydsl_gemm_a16wfp4.py)
- [`op_tests/op_benchmarks/triton/bench_gemm_a16w8_blockscale.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_gemm_a16w8_blockscale.py)
- [`op_tests/op_benchmarks/triton/bench_gemm_a8w8_per_token_scale.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_gemm_a8w8_per_token_scale.py)
- [`op_tests/test_gemm_a16w8_asm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_gemm_a16w8_asm.py)
- [`op_tests/test_gemm_a8w8_blockscale.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_gemm_a8w8_blockscale.py)
- [`op_tests/test_gemm_a8w8_blockscale_cktile_aq_rowmajor.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_gemm_a8w8_blockscale_cktile_aq_rowmajor.py)
- [`op_tests/test_gemm_a8w8_blockscale_fallback.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_gemm_a8w8_blockscale_fallback.py)
- [`op_tests/triton_tests/gemm/basic/test_gemm_a16w8_blockscale.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/basic/test_gemm_a16w8_blockscale.py)
- [`op_tests/triton_tests/gemm/basic/test_gemm_a16wfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/basic/test_gemm_a16wfp4.py)
- [`op_tests/triton_tests/gemm/basic/test_gemm_a8w8_blockscale.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/basic/test_gemm_a8w8_blockscale.py)
- [`op_tests/triton_tests/gemm/basic/test_gemm_a8w8_per_token_scale.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/basic/test_gemm_a8w8_per_token_scale.py)

## Older notes

[GEAK implementation notes](triton.md) — dated; check their source revision before reusing a claim.
