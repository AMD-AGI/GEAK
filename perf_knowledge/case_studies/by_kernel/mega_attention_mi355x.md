---
title: Multi-rank attention fusion on MI355X — four regions, what fused and what limited it
kind: case_study
gens: [gfx950]
dtypes: [bf16, fp8_e4m3]
regimes: [decode, prefill]
status: experimental
updated: 2026-12-09
sources:
  - GEAK mode=mega runs on 4x MI355X (TP4), 2026-11-06 to 2026-12-09
---

# Multi-rank attention fusion on MI355X

> **Measured-by-us**, rank-max CUDA-graph time, paired A/B against the frozen baseline with a null arm, TP4 on
> MI355X (gfx950). Method: `[[optimization/multi_gpu_fusion/README.md]]`.

## The four regions
| region | stock launches | best fused | launches | delivered |
|---|---|---|---|---|
| attention-output boundary (o-norm, gate, o_proj, TP all-reduce, two norms, gated residual, fp32 router) | 9 | 1.58x at 64 tokens, 1.65x at 8 | 1 | yes |
| whole attention block for speculative verify (FP8 QKV GEMM .. attention .. o_proj .. RS/AG) | 8 | 1.17x (full layers 1.07-1.25x, sliding 1.09-1.34x) | 1 | best candidate, final re-test not run |
| context-parallel tail (W_vc BMM, all-to-all, LSE combine), GLM-5.2 DCP4 | 5 | decode verify 1.13-1.20x, prefill 1.03-1.11x | 2 | yes |
| GLM-5.3 DSA attention block, verify | 13-15 | 1.08x at M18, 1.05x weighted | 11 | best lane-verified candidate |

Large token counts (256 and above for the output boundary, prefill for the others) kept the stock path in every run.

## What decided the gain
- **Where the time was a serial chain of small kernels, one persistent launch paid**: the output boundary went 9 -> 1
  launch, and the gain came from moving work off the post-reduce tail (router math decomposed through the norms so it
  runs during the waits), not from the launch count itself.
- **Grid-wide barriers inside the fused kernel are regressions** at 1 CTA per CU; readiness counters per phase are
  required (attention block: 0.68x with barriers, then 0.94x -> 1.17x with counters and tuning).
- **Balance the attention work by KV tokens per CTA**, not by request: the single largest lever on the attention block.
- **Byte-exact outputs cap the front**: when KV-cache bytes must match the stock chain (GLM-5.3), the q/kv front cannot
  be reordered; only a reduce+norm fusion that sums in the stock order survived.
- **Long prefill favours stream pipelining over fusion**: on the DCP tail a non-fused two-stream pipeline won the 32k
  prefill case (1.85x) while the fused kernel won decode verify.
- **Tuned stock kernels are hard to beat piecewise**: grouped sparse-MLA, push-style all-reduce and pull all-gather
  variants all measured slower.

## Starting from a stored implementation
Re-running the output-boundary task with the experience store on, the planner opened a lane from the stored 1.58x
implementation in round 1; Verify re-measured it here at 1.576x (8/8 pairs). The cold run had reached the same level
in round 11.

## Pitfalls hit
- Accuracy at small M changed when one lower-precision QKV GEMM path served every M; check the per-M error.
- 32-bit KV offsets limited the KV pool size; production pools need 64-bit page bases.
- A UT null arm that reads 1.03-1.05 (input refresh inside the timed call) inflates raw ratios; use null-corrected ones.
- A positive control interrupted by another tenant on the same GPUs left calibration pending all run; re-measure it.

## Sources
- GEAK mode=mega runs, 4x MI355X: output boundary 2026-11-18/19 and 2026-12-02; attention block 2026-11-06;
  GLM-5.2 DCP tail 2026-11-28; GLM-5.3 attention block 2026-12-08. Measured-by-us.
