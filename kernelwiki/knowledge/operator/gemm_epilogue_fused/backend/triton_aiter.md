---
title: "Gemm epilogue fused: AITER triton"
kind: implementation_knowledge
operator: gemm_epilogue_fused
backend: triton
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Gemm epilogue fused — AITER triton

Entry points in this family have distinct input, layout and numerical contracts. Read the wrapper and its reference before choosing a replacement.

Follow the public Python wrapper into the launchable Triton function. Tune only parameters that reach that launch; architecture-specific JSON and wrapper-derived split counts can override apparent defaults.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-12-14 — [Triton/Gluon] [Feature] Add all_reduce_add_rmsnorm: fused all-reduce + residual add + RMSNorm for gfx950 ([#8257](https://github.com/ROCm/aiter/pull/8257))
- 2026-12-12 — [Triton/Gluon] Add triton_ar: Lamport all-reduce for gfx950 (wave split) ([#8223](https://github.com/ROCm/aiter/pull/8223))
- 2026-12-09 — [Triton/Gluon] [Feature] ff_a16w16_fused_ungated: optional up/down biases and a single-workgroup config for small FFNs (gfx950) ([#8785](https://github.com/ROCm/aiter/pull/8785))
- 2026-11-25 — [Triton/Gluon] [Feature] Fused MoE top-k combine + reduce-scatter for gfx950 ([#7771](https://github.com/ROCm/aiter/pull/7771))
- 2026-11-24 — [Triton/Gluon] Explicit tl.fma in blockscale GEMM kernels for Triton 3.9 ([#7544](https://github.com/ROCm/aiter/pull/7544))
- 2026-11-13 — [Triton/Gluon] GEMM: compute GRID_MN at runtime instead of as a constexpr ([#7591](https://github.com/ROCm/aiter/pull/7591))
- 2026-11-05 — [Triton/Gluon] [Bugfix] Fix uneven split-K bug in fused a8w8 blockscale GEMMs ([#6854](https://github.com/ROCm/aiter/pull/6854))
- 2026-11-05 — [Triton/Gluon] Add fused_reduce_add_rmsnorm ([#6678](https://github.com/ROCm/aiter/pull/6678))
- 2026-11-05 — Fix the hardcoded die and CU counts in the Triton kernels ([#5505](https://github.com/ROCm/aiter/pull/5505))
- 2026-10-28 — [Triton/Gluon] Add gfx1250 Gluon all-reduce for 4 ranks ([#6923](https://github.com/ROCm/aiter/pull/6923))
- 2026-10-22 — [Bugfix] Compute Triton split-K partial offsets in int64 ([#6758](https://github.com/ROCm/aiter/pull/6758))
- 2026-10-22 — [Triton/Gluon] Add fused_gemm_a16w16_mul_add for the DiT gated residual ([#6674](https://github.com/ROCm/aiter/pull/6674))

## Files and entry points

- [`aiter/ops/triton/gemm/feed_forward/ff_a16w16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gemm/feed_forward/ff_a16w16.py) — Full feed-forward block with gating (e.g swiglu).
  `ff_a16w16_nogate`, `ff_a16w16_gated`
- [`aiter/ops/triton/gemm/feed_forward/ff_a16w16_fused_gated.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gemm/feed_forward/ff_a16w16_fused_gated.py) · *changed* — Computes a full feed-forward operation with a gated activation (e.g FF with SwiGLU) Uses the first half of the output (along the N dim) as a gate for the second half.
  `ff_a16w16_fused_gated`
- [`aiter/ops/triton/gemm/feed_forward/ff_a16w16_fused_ungated.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gemm/feed_forward/ff_a16w16_fused_ungated.py) · *changed* — Computes a full feed-forward operation with activation (e.g FF with Relu): Y = act(X @ w_up.T + b_up) @ w_down + b_down.
  `ff_a16w16_fused_ungated`
- [`aiter/ops/triton/gemm/fused/fused_gemm_a16w16_quant_x.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gemm/fused/fused_gemm_a16w16_quant_x.py) · *changed* — Computes 16-bit matmul Y = X @ W^T and also emits an MXFP8-quantized X.
  `fused_gemm_a16w16_quant_x`
- [`aiter/ops/triton/gemm/fused/fused_gemm_a8w8_blockscale_a16w16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gemm/fused/fused_gemm_a8w8_blockscale_a16w16.py) — Computes the 8 bit matmul Y = X x WT + B using the block-scale quantization approach for x_fp8 and w_fp8.
  `fused_gemm_a8w8_blockscale_a16w16`
- [`aiter/ops/triton/gemm/fused/fused_gemm_a8w8_blockscale_mul_add.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gemm/fused/fused_gemm_a8w8_blockscale_mul_add.py) · *changed* — Computes matrix multiplication Y = X @ W^T with FP8 activations and FP8 weights.
  `set_use_gemm_splitk_bf16`, `get_splitk`, `fused_gemm_a8w8_blockscale_mul_add`
- [`aiter/ops/triton/gemm/fused/fused_gemm_a8w8_blockscale_split_cat.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gemm/fused/fused_gemm_a8w8_blockscale_split_cat.py) · *changed* — Computes the 8 bit matmul C = X @ W^T using the block-scale quantization approach.
  `fused_gemm_a8w8_blockscale_split_cat`, `fused_gemm_a8w8_blockscale_preshuffle_split_cat`
- [`aiter/ops/triton/gemm/fused/fused_gemm_afp4wfp4_a16w16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gemm/fused/fused_gemm_afp4wfp4_a16w16.py) · *changed* — Computes the 8 bit matmul Y = X x WT + B using the block-scale quantization approach for x_fp4 and w_fp4.
  `fused_gemm_afp4wfp4_a16w16`
- [`aiter/ops/triton/gemm/fused/fused_gemm_afp4wfp4_mul_add.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gemm/fused/fused_gemm_afp4wfp4_mul_add.py) · *changed* — Computes matrix multiplication Y = X @ W^T with FP4 activations and FP4 weights.
  `set_use_gemm_splitk_bf16`, `get_splitk`, `fused_gemm_afp4wfp4_mul_add`, `fused_gemm_afp4wfp4_preshuffle_add_mul`
- [`aiter/ops/triton/gemm/fused/fused_gemm_afp4wfp4_split_cat.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gemm/fused/fused_gemm_afp4wfp4_split_cat.py) · *changed* — Computes the 4 bit matmul C = X @ W^T using the block-scale quantization approach.
  `fused_gemm_afp4wfp4_split_cat`, `fused_gemm_afp4wfp4_preshuffle_split_cat`
- [`aiter/ops/triton/_triton_kernels/gemm/feed_forward/ff_a16w16_fused_gated.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gemm/feed_forward/ff_a16w16_fused_gated.py) · *changed*
  `_ff_a16w16_fused_gated`, `_get_config`
- [`aiter/ops/triton/_triton_kernels/gemm/feed_forward/ff_a16w16_fused_ungated.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gemm/feed_forward/ff_a16w16_fused_ungated.py) · *changed*
  `_ff_a16w16_fused_ungated`, `_get_config`
- [`aiter/ops/triton/_triton_kernels/gemm/fused/fused_gemm_a16w16_quant_x.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gemm/fused/fused_gemm_a16w16_quant_x.py) · *changed*
  `_fused_gemm_a16w16_quant_x_kernel`, `_get_config`
- [`aiter/ops/triton/_triton_kernels/gemm/fused/fused_gemm_a8w8_blockscale_a16w16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gemm/fused/fused_gemm_a8w8_blockscale_a16w16.py) · *changed*
  `_fused_gemm_a8w8_blockscale_a16w16_kernel`, `_fused_gemm_a8w8_blockscale_a16w16_reduce_kernel`, `_get_config`
- [`aiter/ops/triton/_triton_kernels/gemm/fused/fused_gemm_a8w8_blockscale_mul_add.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gemm/fused/fused_gemm_a8w8_blockscale_mul_add.py) · *changed*
  `_fused_gemm_a8w8_blockscale_mul_add_kernel`, `_fused_gemm_a8w8_blockscale_mul_add_reduce_kernel`, `_get_config`
- [`aiter/ops/triton/_triton_kernels/gemm/fused/fused_gemm_a8w8_blockscale_split_cat.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gemm/fused/fused_gemm_a8w8_blockscale_split_cat.py) · *changed*
  `_fused_gemm_a8w8_blockscale_split_cat`, `_fused_gemm_a8w8_blockscale_preshuffle_split_cat`, `_fused_gemm_a8w8_blockscale_split_cat_reduce`, `_get_config`
- [`aiter/ops/triton/_triton_kernels/gemm/fused/fused_gemm_afp4wfp4_a16w16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gemm/fused/fused_gemm_afp4wfp4_a16w16.py) · *changed*
  `_fused_gemm_afp4wfp4_a16w16_kernel`, `_fused_gemm_afp4wfp4_preshuffle_a16w16_kernel`, `_fused_gemm_afp4wfp4_a16w16_reduce_kernel`, `_get_config`
- [`aiter/ops/triton/_triton_kernels/gemm/fused/fused_gemm_afp4wfp4_mul_add.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gemm/fused/fused_gemm_afp4wfp4_mul_add.py) · *changed*
  `_fused_gemm_afp4wfp4_mul_add_kernel`, `_fused_gemm_afp4wfp4_preshuffle_mul_add_kernel`, `_fused_gemm_afp4wfp4_mul_add_reduce_kernel`, `_get_config`
- [`aiter/ops/triton/_triton_kernels/gemm/fused/fused_gemm_afp4wfp4_split_cat.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gemm/fused/fused_gemm_afp4wfp4_split_cat.py) · *changed*
  `_fused_gemm_afp4wfp4_split_cat`, `_fused_gemm_afp4wfp4_preshuffle_split_cat`, `_fused_gemm_afp4wfp4_split_cat_reduce`
- [`aiter/ops/triton/_triton_kernels/gemm/fused/fused_gemm_a16w16_mul_add.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/gemm/fused/fused_gemm_a16w16_mul_add.py) · **new**
  `_fused_gemm_a16w16_mul_add_kernel`, `_get_config`
- [`aiter/ops/triton/gemm/fused/fused_gemm_a16w16_mul_add.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/gemm/fused/fused_gemm_a16w16_mul_add.py) · **new** — Computes out = a * (X @ W^T + bias) + b in one kernel, with 16 bit inputs.
  `fused_gemm_a16w16_mul_add`, `_fits_int32`, `_mul_add_operand`
- [`aiter/ops/triton/comms/fused/all_reduce_add_rmsnorm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/comms/fused/all_reduce_add_rmsnorm.py) · **new** — Fused all-reduce + residual add + RMSNorm for gfx950 (TlLamport2RMSNorm): residual_out = all_reduce(x) + residual (fp32 sum, rounded once) out = RMSNorm(residual_out) * weight (bf16, or static per-tensor fp8) Two plain-…
  `TlLamport2RMSNorm`, `_get_config`, `_no_buffer_ops`, `_LamportInbox`
- [`aiter/ops/triton/_triton_kernels/comms/fused/all_reduce_add_rmsnorm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/comms/fused/all_reduce_add_rmsnorm.py) · **new** — Triton kernels of the fused all-reduce + residual add + RMSNorm op (aiter/ops/triton/comms/fused/all_reduce_add_rmsnorm.py): plain Triton, Triton 3.4+, gfx950.
  `_pick`, `_aptr`, `_hint`, `_sentinel`, `_canon`, `_lo`, `_hi`, `_pack` +4
- [`aiter/ops/triton/comms/fused/all_reduce_rmsnorm_quant.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/comms/fused/all_reduce_rmsnorm_quant.py) · **new** — Returns out = RMSNorm(residual_out) and residual_out = all-reduce(x) + residual over the 4 ranks of ``group`` on gfx1250, with one kernel launch.
  `all_reduce_rmsnorm_quant`
- [`aiter/ops/triton/comms/fused/moe_combine_reduce_scatter.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/comms/fused/moe_combine_reduce_scatter.py) · **new** — The IPC buffers and launch colours of ``fused_moe_combine_reduce_scatter`` for one group of 2, 4 or 8 ranks on gfx950.
  `MoeCombineReduceScatter`, `fused_moe_combine_reduce_scatter`, `_get_config`
- [`aiter/ops/triton/normalization/fused_reduce_add_rmsnorm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/normalization/fused_reduce_add_rmsnorm.py) · **new** — Split-K reduce + residual add + RMSNorm in one kernel (the no-quant form of fused_reduce_rms_fp8_group_quant).
  `fused_reduce_add_rmsnorm`
- [`aiter/ops/triton/comms/triton_ar.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/comms/triton_ar.py) · **new** — Triton all-reduce (sum) for gfx950: TritonAllReduce, a Lamport all-reduce after aiter's custom all-reduce (CAR), in plain Triton.
  `TritonAllReduce`, `_no_buffer_ops`

## Tuned configs

Tuning choices read by the matching wrapper, not proof of a gain. Per-shape files override DEFAULT.

- [`aiter/ops/triton/configs/gfx1250/triton/gemm/ff_a16w16_fused`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/gemm/ff_a16w16_fused)
- [`aiter/ops/triton/configs/gfx1250/triton/gemm/fused_gemm_a8w8_blockscale_a16w16`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/gemm/fused_gemm_a8w8_blockscale_a16w16)
- [`aiter/ops/triton/configs/gfx1250/triton/gemm/fused_gemm_afp4wfp4_a16w16`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/gemm/fused_gemm_afp4wfp4_a16w16)
- [`aiter/ops/triton/configs/gfx1250/triton/gemm/fused_gemm_afp4wfp4_preshuffled_a16w16`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx1250/triton/gemm/fused_gemm_afp4wfp4_preshuffled_a16w16)
- [`aiter/ops/triton/configs/gfx942/triton/gemm/ff_a16w16_fused`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/gemm/ff_a16w16_fused)
- [`aiter/ops/triton/configs/gfx942/triton/gemm/fused_gemm_a8w8_blockscale_a16w16`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx942/triton/gemm/fused_gemm_a8w8_blockscale_a16w16)
- [`aiter/ops/triton/configs/gfx950/triton/gemm/ff_a16w16_fused`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/ff_a16w16_fused) — 14 files
- [`aiter/ops/triton/configs/gfx950/triton/gemm/fused_gemm_a8w8_blockscale_a16w16`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/fused_gemm_a8w8_blockscale_a16w16) — 2 files
- [`aiter/ops/triton/configs/gfx950/triton/gemm/fused_gemm_a8w8_blockscale_mul_add`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/fused_gemm_a8w8_blockscale_mul_add) — 2 files
- [`aiter/ops/triton/configs/gfx950/triton/gemm/fused_gemm_afp4wfp4_a16w16`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/fused_gemm_afp4wfp4_a16w16) — 2 files
- [`aiter/ops/triton/configs/gfx950/triton/gemm/fused_gemm_afp4wfp4_mul_add`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/fused_gemm_afp4wfp4_mul_add) — 2 files
- [`aiter/ops/triton/configs/gfx950/triton/gemm/fused_gemm_afp4wfp4_preshuffled_a16w16`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/configs/gfx950/triton/gemm/fused_gemm_afp4wfp4_preshuffled_a16w16)

## Tests and benchmarks

- [`op_tests/op_benchmarks/triton/bench_fused_gemm_a8w8_blockscale_a16w16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_fused_gemm_a8w8_blockscale_a16w16.py)
- [`op_tests/op_benchmarks/triton/bench_fused_gemm_a8w8_blockscale_mul_add.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_fused_gemm_a8w8_blockscale_mul_add.py)
- [`op_tests/op_benchmarks/triton/bench_fused_gemm_afp4wfp4_a16w16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_fused_gemm_afp4wfp4_a16w16.py)
- [`op_tests/op_benchmarks/triton/bench_fused_gemm_afp4wfp4_mul_add.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_fused_gemm_afp4wfp4_mul_add.py)
- [`op_tests/triton_tests/gemm/fused/test_fused_gemm_a8w8_blockscale_a16w16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/fused/test_fused_gemm_a8w8_blockscale_a16w16.py)
- [`op_tests/triton_tests/gemm/fused/test_fused_gemm_a8w8_blockscale_mul_add.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/fused/test_fused_gemm_a8w8_blockscale_mul_add.py)
- [`op_tests/triton_tests/gemm/fused/test_fused_gemm_a8w8_blockscale_split_cat.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/fused/test_fused_gemm_a8w8_blockscale_split_cat.py)
- [`op_tests/triton_tests/gemm/fused/test_fused_gemm_afp4wfp4_a16w16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/fused/test_fused_gemm_afp4wfp4_a16w16.py)
- [`op_tests/triton_tests/gemm/fused/test_fused_gemm_afp4wfp4_mul_add.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/fused/test_fused_gemm_afp4wfp4_mul_add.py)
- [`op_tests/triton_tests/gemm/fused/test_fused_gemm_afp4wfp4_split_cat.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/fused/test_fused_gemm_afp4wfp4_split_cat.py)
- [`op_tests/op_benchmarks/triton/bench_fused_gemm_a16w16_mul_add.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_fused_gemm_a16w16_mul_add.py)
- [`op_tests/triton_tests/gemm/fused/test_fused_gemm_a16w16_mul_add.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/fused/test_fused_gemm_a16w16_mul_add.py)

## Older notes

[GEAK implementation notes](triton.md) — dated; check their source revision before reusing a claim.
