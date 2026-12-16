---
title: "MoE routing, sorting and token assignment: AITER opus"
kind: implementation_knowledge
operator: moe_routing_topk
backend: opus
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# MoE routing, sorting and token assignment — AITER opus

Routing selects experts and constructs the token order consumed by expert GEMMs. Softmax/sigmoid, grouped selection, padding and expert-id conventions vary across entry points.

OPUS implementations combine architecture-aware policies and native kernel instances. Follow policy and dispatch code to the launched entry and verify that the intended instance engages.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-10-26 — feat: pad-row count for HERD, gfx1250 sigmoid top-k and MXFP4 sort+quant ([#6938](https://github.com/ROCm/aiter/pull/6938))

## Files and entry points

- [`aiter/ops/moe_sorting_opus.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/moe_sorting_opus.py) · *changed* — Fused route sort + compact MXFP4 activation quantization.
  `moe_sorting_opus_get_workspace_size`, `moe_sorting_opus_fwd`, `mxfp4_moe_sort_quant_fwd`

## Tests and benchmarks

- [`op_tests/test_moe_sorting.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_moe_sorting.py)
- [`op_tests/test_moe_sorting_mxfp4.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_moe_sorting_mxfp4.py)
