---
title: "Scaled and mixed-precision GEMM: AITER aiter"
kind: implementation_knowledge
operator: scaled_quant_gemm
backend: aiter
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Scaled and mixed-precision GEMM — AITER aiter

The quantization format, scale granularity and scale layout are part of the operator contract. Follow the wrapper from logical K to packed storage K and from source weights to the kernel-specific preshuffle.

This page describes AITER public wrappers and dispatch. AITER is the implementation provider; inspect the called Triton, Gluon, FlyDSL, HIP, CK, ASM or OPUS path before attributing performance to a backend.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files (25 more in `git log e9995854a..3d4c106a1` on these files):

- 2026-12-10 — [FlyDSL] [Perf] gfx950: K-wave MXFP8 decode GEMM and persistent bmm for DSv4.1 decode ([#9221](https://github.com/ROCm/aiter/pull/9221))
- 2026-12-10 — [Bugfix] Fix A4W4 mutation schemas under torch.compile ([#8474](https://github.com/ROCm/aiter/pull/8474))
- 2026-11-25 — [Fix][Perf] Guard underfilled MXFP8 compute tiles and tune K3 TP1 DSpark ([#8566](https://github.com/ROCm/aiter/pull/8566))
- 2026-11-17 — [CK] [FlyDSL] [JIT] [Kernel] Add gfx950 4-wave INT8 bpreshuffle GEMM ([#6828](https://github.com/ROCm/aiter/pull/6828))
- 2026-11-05 — [HIP] [FlyDSL] tune bmm and mxfp8 together ,update related tuned csv ([#7439](https://github.com/ROCm/aiter/pull/7439))
- 2026-11-04 — [HIP] [CK] [FlyDSL] [GEMM][gfx950] Tune narrow-N MXFP4 with CSV-selected preshuffle kernels ([#7317](https://github.com/ROCm/aiter/pull/7317))
- 2026-11-03 — [FlyDSL] [JIT] Build the GEMM, conv, chunk_gdn_h and FP8 FMHA AOT caches by replaying the runtime ([#6956](https://github.com/ROCm/aiter/pull/6956))
- 2026-11-02 — [CK] [FlyDSL] Introduce FP8 a8w8 gemm kernel with fp32 blockscale to uplift the MI355 blockwise gemm perf ([#5969](https://github.com/ROCm/aiter/pull/5969))
- 2026-10-29 — [Perf] Add Kimi-K3 gfx950 A8W8 bpreshuffle tuned configs ([#6410](https://github.com/ROCm/aiter/pull/6410))
- 2026-10-29 — [Feature] Add gemm_a8w8_bpreshuffle_out for caller-owned bf16 outputs ([#6437](https://github.com/ROCm/aiter/pull/6437))
- 2026-10-27 — [FlyDSL] perf(flydsl): cache per-config host work on the GEMM launch path ([#6762](https://github.com/ROCm/aiter/pull/6762))
- 2026-10-27 — [HIP] [OPUS] [FlyDSL] gfx950 MXFP8 bmm: 1x32 weight scales, grouped XCD order, MiniMax-M3 configs ([#6060](https://github.com/ROCm/aiter/pull/6060))

## Files and entry points

- [`aiter/ops/gemm_op_a16w8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/gemm_op_a16w8.py) · *changed* — out = (A @ B.T) * B_scale with BF16 activations and FP8 weights, for decode on gfx950.
  `gemm_a16w8_asm`, `_gemm_a16w8_asm`
- [`aiter/ops/gemm_op_a4w4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/gemm_op_a4w4.py) · *changed* — FlyDSL kernelName for an untuned shape.
  `compute_gemm_SplitK`, `get_GEMM_config`, `flydsl_a4w4_fallback_kernel`, `gemm_a4w4_fake`, `gemm_a4w4`, `gemm_a4w4_asm`, `unpack_mxfp8_out_scale`, `gemm_mxfp4_asm` +23
- [`aiter/ops/gemm_op_a4w6.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/gemm_op_a4w6.py) · *changed* — gfx950 A4W6 GEMM.
  `get_GEMM_A4W6_config`, `clear_gemm_a4w6_config_cache`, `gemm_a4w6_asm`, `gemm_a4w6`, `_default_gemm_a4w6_kernel`, `_get_GEMM_A4W6_config_cached`, `_compiled_gemm_a4w6_configs`, `_select_gemm_a4w6_kernel` +1
- [`aiter/ops/gemm_op_a6w4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/gemm_op_a6w4.py) · *changed* — gfx950 A6W4 GEMM.
  `quant_mxfp4_gemm_hip_out`, `quant_mxfp4_gemm_hip_out`, `get_GEMM_A6W4_config`, `clear_gemm_a6w4_config_cache`, `mxfp4_gemm_pack_size`, `quant_mxfp4_gemm`, `gemm_a6w4_asm`, `gemm_a6w4` +10
- [`aiter/ops/gemm_op_a6w6.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/gemm_op_a6w6.py) · *changed* — Quantize into caller-provided gfx950 GEMM-layout buffers.
  `quant_mxfp6_gemm_hip_out`, `quant_mxfp6_gemm_hip_out`, `quant_mxfp6`, `pack_big`, `pack_scale`, `quant_mxfp6_torch`, `dequant_mxfp6_torch`, `pack_big_torch` +37
- [`aiter/ops/gemm_op_a8w4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/gemm_op_a8w4.py) · *changed* — gfx1250 MXFP8 (activation) x MXFP4 (weight) GEMM (a8w4).
  `gemm_a8w4_mxfp8`, `_mxfp8_mxfp4_gemm_asm`, `_gemm_a8w4_mxfp8_fake`
- [`aiter/ops/gemm_op_a8w8.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/gemm_op_a8w8.py) · *changed* — Notes for use gemm_a8w8_ASM: 1.
  `gen_gemm_a8w8_ck_fake_tensors`, `gemm_a8w8_ck`, `gen_gemm_a8w8_bpreshuffle_ck_fake_tensors`, `gemm_a8w8_bpreshuffle_ck`, `gen_gemm_a8w8_bpreshuffle_cktile_fake_tensors`, `gemm_a8w8_bpreshuffle_cktile`, `gemm_a8w8_bpreshuffle_flydsl`, `gemm_a8w8_blockscale_flydsl` +101
- [`aiter/ops/gemm_op_mixed_mxfp.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/gemm_op_mixed_mxfp.py) — Shared runtime tuning helpers for mixed MXFP GEMMs.
  `_get_device_gfx_cu`, `_load_mixed_mxfp_configs`, `_find_mixed_mxfp_config`
- [`aiter/ops/mxfp8fp4gemm_common.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/mxfp8fp4gemm_common.py) — MXFP8 ASM configuration, using the shared tuned/untuned CSV convention.
  `get_mxfp8_config_file`, `get_mxfp8_asm_dir`, `mxfp8_compile_guard`, `_Mxfp8Config`

## Tuned configs

Tuning choices read by the matching wrapper, not proof of a gain. Per-shape files override DEFAULT.

- [`aiter/configs`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/configs) — 413 files
- [`aiter/configs/model_configs`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/configs/model_configs) — 351 files

## Tests and benchmarks

- [`op_tests/op_benchmarks/hip/bench_gemm_mixed_mxfp.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/hip/bench_gemm_mixed_mxfp.py)
- [`op_tests/op_benchmarks/triton/bench_gemm_a16w8_blockscale.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/op_benchmarks/triton/bench_gemm_a16w8_blockscale.py)
- [`op_tests/test_gemm_a16w8_asm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_gemm_a16w8_asm.py)
- [`op_tests/test_gemm_a4w6.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_gemm_a4w6.py)
- [`op_tests/test_gemm_a6w4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_gemm_a6w4.py)
- [`op_tests/test_gemm_a6w6.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_gemm_a6w6.py)
- [`op_tests/test_mxfp8fp4gemm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mxfp8fp4gemm.py)
- [`op_tests/triton_tests/gemm/basic/test_gemm_a16w8_blockscale.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/gemm/basic/test_gemm_a16w8_blockscale.py)

## Older notes

[GEAK implementation notes](aiter.md) — dated; check their source revision before reusing a claim.
