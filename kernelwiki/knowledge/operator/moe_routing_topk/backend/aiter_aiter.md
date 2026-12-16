---
title: "MoE routing, sorting and token assignment: AITER aiter"
kind: implementation_knowledge
operator: moe_routing_topk
backend: aiter
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# MoE routing, sorting and token assignment — AITER aiter

Routing selects experts and constructs the token order consumed by expert GEMMs. Softmax/sigmoid, grouped selection, padding and expert-id conventions vary across entry points.

This page describes AITER public wrappers and dispatch. AITER is the implementation provider; inspect the called Triton, Gluon, FlyDSL, HIP, CK, ASM or OPUS path before attributing performance to a backend.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-11-16 — [CK] [JIT] [aiter] Clamp FP8 per_Token / per_Tensor SiLU on #7019's runtime swiglu_limit ([#7361](https://github.com/ROCm/aiter/pull/7361))
- 2026-11-11 — [HIP] [CK] [JIT] Enable swiglu_limit for FP8 per_1x128 blockscale MoE ([#7019](https://github.com/ROCm/aiter/pull/7019))

## Files and entry points

- [`aiter/ops/moe_sorting.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/moe_sorting.py)
  `moe_sorting_fwd`
- [`aiter/ops/fused_moe_router.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/fused_moe_router.py) · **new** — Single-barrier fused routing preamble: biased grouped topk + moe_sort + MXFP4 activation quant, in one (or, above M~104, two) launches.
  `fused_moe_router_impl`, `fused_moe_router_workspace_size`, `get_fused_moe_router_workspace`, `_fused_moe_router_impl_fake`, `_get_fused_moe_router_workspace_keyed`
- [`aiter/ops/moe_limits.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/moe_limits.py) · **new** — CK SiLU override: None/0/+inf disable; positive finite values clamp.
  `normalize_swiglu_limit`

## Tests and benchmarks

- [`op_tests/test_moe_sorting.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_moe_sorting.py)
- [`op_tests/test_moe_sorting_mxfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_moe_sorting_mxfp4.py)

## Older notes

[GEAK implementation notes](aiter.md) — dated; check their source revision before reusing a claim.
