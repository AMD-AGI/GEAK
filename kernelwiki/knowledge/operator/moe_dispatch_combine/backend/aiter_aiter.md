---
title: "All to all dispatch combine: AITER aiter"
kind: implementation_knowledge
operator: moe_dispatch_combine
backend: aiter
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# All to all dispatch combine — AITER aiter

Entry points in this family have distinct input, layout and numerical contracts. Read the wrapper and its reference before choosing a replacement.

This page describes AITER public wrappers and dispatch. AITER is the implementation provider; inspect the called Triton, Gluon, FlyDSL, HIP, CK, ASM or OPUS path before attributing performance to a backend.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-11-27 — [HIP] comms: general all_to_all (MXFP8 codes + e8m0 scales, registered buffers, graph-capturable) in the custom_all_reduce family ([#8587](https://github.com/ROCm/aiter/pull/8587))

## Files and entry points

- [`aiter/ops/sp_head_exchange.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/sp_head_exchange.py) · *changed* — SP4 head exchange into contiguous token-major rows.
  `sp_head_exchange`, `all_to_all`

## Tests and benchmarks

- [`op_tests/multigpu_tests/test_sp_head_exchange.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/multigpu_tests/test_sp_head_exchange.py)

## Older notes

[GEAK implementation notes](aiter.md) — dated; check their source revision before reusing a claim.
