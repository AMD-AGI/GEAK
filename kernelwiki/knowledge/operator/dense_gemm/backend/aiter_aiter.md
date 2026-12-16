---
title: "Dense matrix multiplication: AITER aiter"
kind: implementation_knowledge
operator: dense_gemm
backend: aiter
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Dense matrix multiplication — AITER aiter

Separate the arithmetic kernel from weight preparation and dispatch. Compare tiles at the actual M/N/K, strides, output type and weight layout. Small M often needs a different grid or split-K policy from prefill.

This page describes AITER public wrappers and dispatch. AITER is the implementation provider; inspect the called Triton, Gluon, FlyDSL, HIP, CK, ASM or OPUS path before attributing performance to a backend.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files (8 more in `git log e9995854a..3d4c106a1` on these files):

- 2026-12-15 — [HIP] [Bugfix] bf16 GEMM bpreshuffle: fall back to FlyDSL when the asm table lacks the arch ([#9564](https://github.com/ROCm/aiter/pull/9564))
- 2026-12-15 — [FlyDSL] [AOT] Move the AOT runtime modules from aiter/ops/flydsl to aiter/aot/flydsl ([#9671](https://github.com/ROCm/aiter/pull/9671))
- 2026-12-07 — [FlyDSL] AOT warmup instead of prebuild: warm a tuned GEMM shape up on its first lookup ([#9125](https://github.com/ROCm/aiter/pull/9125))
- 2026-11-20 — [GEMM] Restore Torch fallback for CPU tensors ([#8251](https://github.com/ROCm/aiter/pull/8251))
- 2026-11-18 — [Triton/Gluon] [OPUS] [FlyDSL] Route seventeen more ops through the kernel plugin interface ([#8075](https://github.com/ROCm/aiter/pull/8075))
- 2026-11-17 — [HIP] [OPUS] [FlyDSL] Add OPUS FP4 indexer writer and shared BF16 GEMM weights ([#7798](https://github.com/ROCm/aiter/pull/7798))
- 2026-11-04 — [FlyDSL] Glm5 2 qkv proj opt for gfx950 ([#6427](https://github.com/ROCm/aiter/pull/6427))
- 2026-10-27 — [Bugfix] Declare gemm_a16w16 non-mutating so torch.compile stops reading past packed bias views ([#6902](https://github.com/ROCm/aiter/pull/6902))
- 2026-10-27 — [FlyDSL] perf(flydsl): cache per-config host work on the GEMM launch path ([#6762](https://github.com/ROCm/aiter/pull/6762))
- 2026-10-27 — [HIP] [OPUS] [FlyDSL] gfx950 MXFP8 bmm: 1x32 weight scales, grouped XCD order, MiniMax-M3 configs ([#6060](https://github.com/ROCm/aiter/pull/6060))
- 2026-10-27 — [HIP] [CK] [OPUS] OPUS global kid to local kid ([#6937](https://github.com/ROCm/aiter/pull/6937))
- 2026-10-22 — [Triton/Gluon] [HIP] [FlyDSL] fix(topk): graph-safe end=None; tgemm.mm(out=); one amax floor ([#6833](https://github.com/ROCm/aiter/pull/6833))

## Files and entry points

- [`aiter/ops/deepgemm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/deepgemm.py) — DeepGEMM front-end (CK backend).
  `deepgemm_ck`, `deepgemm`, `opus_gemm_a16w16_tune`
- [`aiter/ops/gemm_op_a16w16.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/gemm_op_a16w16.py) · *changed* — 1 when `gemm_a16w16_asm` without a kernelName finds a kernel for N on the running arch, else 0.
  `gemm_a16w16_asm_has_kernel`, `get_semaphore_workspace`, `gemm_a16w16_asm`, `_gemm_a16w16_asm`, `_get_semaphore_workspace_keyed`
- [`aiter/ops/gemm_op_common.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/gemm_op_common.py) · *changed* — Whether a replay of the whole table has a FlyDSL kernel to build for the device: some shape of it has (:func:`_has_tuned_rows`).
  `has_device_rows`, `warm_up_tuned_shape`, `get_padded_m`, `find_padded_m_row`, `mxscale_w_scale_block`, `mxscale_bmm_groups_of_block`, `mxscale_w_scale_block_cell`, `with_mxscale_w_scale_block` +3
- [`aiter/tuned_gemm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/tuned_gemm.py) · *changed* — * Copyright (C) Advanced Micro Devices, Inc.
  `get_GEMM_A16W16_config_`, `is_skinny_default_shape`, `get_GEMM_A16W16_tuned_config`, `get_GEMM_A16W16_config`, `save_shapes`, `gen_gemm_a16w16_fake_tensor`, `gemm_a16w16`, `gemm_a16w16_out` +17

## Tuned configs

Tuning choices read by the matching wrapper, not proof of a gain. Per-shape files override DEFAULT.

- [`aiter/configs`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/configs) — 413 files
- [`aiter/configs/model_configs`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/configs/model_configs) — 351 files

## Tests and benchmarks

- [`op_tests/test_deepgemm.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_deepgemm.py)

## Older notes

[GEAK implementation notes](aiter.md) — dated; check their source revision before reusing a claim.
