---
title: Multi-rank MoE fusion on MI355X — five regions, what fused and what limited it
kind: case_study
gens: [gfx950]
dtypes: [mxfp8, mxfp4, fp8_e4m3, bf16]
regimes: [decode, prefill]
status: experimental
updated: 2026-12-09
sources:
  - GEAK mode=mega runs on MI355X (EP8 and TP4/EP4), 2026-09 to 2026-12-09
  - "[[case_studies/by_kernel/megamoe_ep8_mi355x.md]]"
  - "[[case_studies/by_model/glm53_tp4ep4_l3_mega_mi355x.md]]"
---

# Multi-rank MoE fusion on MI355X

> **Measured-by-us**, rank-max CUDA-graph time, paired A/B against the frozen baseline with a null arm, on MI355X
> (gfx950). Method: `[[optimization/multi_gpu_fusion/README.md]]`. The MegaMoE details are in
> `[[case_studies/by_kernel/megamoe_ep8_mi355x.md]]`.

## The five regions
| region | stock launches | best fused | launches | delivered |
|---|---|---|---|---|
| MegaMoE EP8, small tokens/rank (MXFP8 act, MXFP4 weights, 384 experts) | 4 | 1.12-1.19x at 64 tokens/rank | 1 | yes (1.121x in the 64+8192 integrated patch) |
| MegaMoE EP8, 8192 tokens/rank | 4 | 1.22x | 2 | yes (1.219x in the integrated patch) |
| MoE block with replicated activations, TP4/EP4, speculative verify | 7 | 1.18x with full expert replication, 1.07-1.14x without | 5 | best candidate |
| GLM-5.2 MoE + all-reduce region, TP4/EP4 | — | 1.09-1.10x weighted | 8 | no (gate mismatch, see pitfalls) |
| GLM-5.3 MoE block, TP4/EP4, decode | 10-12 | 1.06x weighted, 1.07x at M18 | 6 | yes |

## What decided the gain
- **The size regime picks the structure.** Below ~200 tokens/rank the one-time weight read dominates and one resident
  persistent kernel wins (each weight byte read once, GEMM2 started per tile, combine by the last arriver); above it a
  two-launch persistent pipeline wins (quantization kept separate, GEMM2 claim order grouped for operand reuse,
  next-GEMM weights prefetched). The two-launch design at 64 tokens/rank measured 0.90x.
- **Keep producer and consumer on one XCD** in the small-token kernel: no cross-die release fence; cross-XCD work
  stealing and write-through GEMM1 stores both measured slower.
- **The most expert-loaded rank caps decode MoE.** With EP routing one rank often holds far more experts (GLM-5.3:
  21 against 12-14) and runs near the HBM limit; fusion removes launches and waits, not that rank's bytes. On the
  replicated-activation block, balancing experts across ranks was the largest lever (+6%), ahead of fusion.
- **Front-end fusion pays on decode**: router post-processing, top-k, sort, act-quant and buffer zero in one launch,
  byte-exact to stock (GLM-5.3: most of its gain; replicated block: +4%).
- **Tuned GEMMs are hard to beat by merging them**: a GEMM1+GEMM2 one-launch kernel was correct but 3-6x slower on
  GLM-5.3, and a drop-in single-kernel MoE (GEMM1 + SiLU + GEMM2 + in-kernel all-reduce) ran slightly slower than the
  frozen chain on the GLM-5.2 region at 240 rows. The MegaMoE one-launch kernel won only with a schedule built for that regime.

## Starting from stored implementations
The integrated MegaMoE patch (64 -> 1 launch at 1.121x, 8192 -> 2 launches at 1.219x, other capacities on the stock
path) and the 8192 two-launch pipeline (1.215x) are kept in the experience store as starting points; a repeated
MegaMoE task opens lanes from them and re-measures them.

## Pitfalls hit
- A small-capacity baseline that was not bit-exact on repeated input: an LDS work word reused as a has-work flag raced.
- A block-size sweep run on the same input read stale buffers and hid that a wide tile dropped columns.
- An atomic publish at a GEMM1 loop tail shifted register allocation and faulted far from the edit.
- A region UT with one pass/fail verdict and no launch count against a contract asking for per-case accuracy rows and
  launch counts: every candidate stayed unselectable, so a 1.10x search delivered nothing. Match the contract to
  what the UT reports.
- Charging each turn its allocated time instead of the wall time stopped runs after about 60% of their budget.

## Sources
- GEAK mode=mega runs on MI355X: MegaMoE EP8 size sweep and runs 2026-09 to 2026-11-25; replicated-activation MoE
  block 2026-11-06; GLM-5.2 MoE region 2026-11-26 to 2026-11-28; GLM-5.3 MoE block 2026-12-08. Measured-by-us.
