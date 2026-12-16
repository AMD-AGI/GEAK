---
title: "Fused MoE compute and communication: AITER aiter"
kind: implementation_knowledge
operator: fused_moe_grouped_gemm
backend: aiter
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Fused MoE compute and communication — AITER aiter

These paths fuse several stages of MoE, sometimes including inter-GPU communication. Their synchronization and buffer ownership are part of correctness, alongside local GEMM arithmetic.

This page describes AITER public wrappers and dispatch. AITER is the implementation provider; inspect the called Triton, Gluon, FlyDSL, HIP, CK, ASM or OPUS path before attributing performance to a backend.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-12-08 — [FlyDSL] [MoE] moev2 PR3: MoeEngine and the multi-GPU MoE classes as v2 segments (not graduated) ([#9209](https://github.com/ROCm/aiter/pull/9209))
- 2026-11-06 — [Feature][MoE] fused_moe: skip moe_sorting when the caller registers a BM=16 presort ([#6484](https://github.com/ROCm/aiter/pull/6484))

## Files and entry points

- [`aiter/ops/comm_fused_moe_runtime.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/comm_fused_moe_runtime.py) · *changed* — Lightweight runtime for communication-compute fused MoE Stage2.
  `CommFusedMoeRuntime`

## Tuned configs

Tuning choices read by the matching wrapper, not proof of a gain. Per-shape files override DEFAULT.

- [`aiter/configs`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/configs) — 413 files

## Tests and benchmarks

- [`op_tests/multigpu_tests/test_comm_fused_moe.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/multigpu_tests/test_comm_fused_moe.py)
- [`op_tests/tuners/tune_comm_fused_moe.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/tuners/tune_comm_fused_moe.py)

## Older notes

[GEAK implementation notes](aiter.md) — dated; check their source revision before reusing a claim.
