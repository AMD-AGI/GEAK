---
title: "Sliding-window attention: mask and tile-pruning variants"
kind: implementation_knowledge
operator: sliding_window_attention
backend: triton
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
performance_status: not_measured_in_kernelwiki
---

# Sliding-window attention: mask and tile-pruning variants

[unified_attention](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/unified_attention.py) translates its left-window argument to `SLIDING_WINDOW = 1 + window_size[0]`. [the device implementation](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/_triton_kernels/attention/unified_attention.py) computes the first allowed key from each query's absolute position and prunes unreachable KV tiles before applying the elementwise mask. Preserve that inclusive/exclusive convention when moving between attention APIs.

## Scheduling and fusion boundaries

A window changes both visible KV traffic and the wrapper's 2-D/3-D selection. The [paged-prefill wrapper](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/triton/attention/pa_prefill.py) also exposes `sliding_window`, using `0` or `None` to disable it. Do not pass the same numeric argument through both interfaces without checking their conventions.

This page describes the Triton route; the shared wrapper can select architecture-specific Gluon kernels. Recheck their mask and dtype eligibility instead of assuming every optional feature is supported by every route.

Validate positions at the left boundary, prefix/chunk offsets, short sequences and partial pages. Time at several context lengths above and below the window size. A full-context baseline and a windowed kernel solve different contracts unless the baseline applies the same mask.

Since the previous pin, upstream merged the 2-D/3-D kernels into one modular kernel ([#6337](https://github.com/ROCm/aiter/pull/6337)), added a deterministic (batch-invariant) decode option ([#6876](https://github.com/ROCm/aiter/pull/6876)), FP8 unified attention for gfx950 ([#4676](https://github.com/ROCm/aiter/pull/4676)) and a gfx950 batch-1 prefill block-table preload ([#7985](https://github.com/ROCm/aiter/pull/7985)). The wrapper still raises on non-causal attention.

## Evidence and validation

- [op_tests/triton_tests/attention/test_unified_attention.py](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_unified_attention.py)
- [op_tests/triton_tests/attention/test_pa_prefill.py](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/triton_tests/attention/test_pa_prefill.py)

Re-checked against AITER `3d4c106a1` (2026-12-16): paths and named symbols still exist. Source contracts, not measured winners.
