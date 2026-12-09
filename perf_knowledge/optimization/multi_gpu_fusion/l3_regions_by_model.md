---
title: where L3 mega fusion applies, per model and serving config (DeepSeek-V4-Pro, GLM-5.x on MI355X)
kind: technique
gens: [gfx950]
regimes: [decode, prefill]
updated: 2026-12-09
sources:
  - SGLang/AITER code of the deployed images (DeepSeek-V4-Pro sglang 5d9c956f8e / aiter 2bb549102; GLM-5.3 sglang ca4bedfffa; GLM-5.2 sglang d26ec4690d / aiter acf8fdf93)
  - GEAK kernel_fusion and mode=mega measurements on MI355X, 2026-11 to 2026-12
---

# where L3 mega fusion applies, per model and serving config

L3 = several heavy operators of one stage, compute and communication together, as one or two persistent kernels
(e.g. dispatch + GEMM + combine, o_proj + all-reduce + RMSNorm). This is `mode=mega` on a region UT.

## When L3 is the right level
Rows per decode step = concurrency x tokens per request (draft + 1 with speculative decoding).
- **Rows within a whole-layer kernel's limit (48-64 rows in the reference implementations)**: fuse the whole layer
  instead (L4); an L3 region inside it is redundant.
- **Rows above that limit**: L3 regions are the largest fusion units worth trying.
- **Only regions with communication inside need L3**: with data-parallel attention there is no communication after
  attention, so there is no attention region to fuse.

## DeepSeek-V4-Pro (61 layers, MQA 128 heads, mHC, CSA/HCA attention, 384 experts top-6, FP4 experts)
| config | L3 regions |
|---|---|
| TP8 EP1 conc 1/4 | none: whole-layer fusion (L4) |
| TP8 CP8 EP1 conc 16-48 | MoE (TP): router + sort + quant + GEMM1 + GEMM2 + all-reduce + mHC -> 1 (AITER's `mega_moe_tp` is a starting point); attention: sparse MLA + o_proj (wo_a + wo_b) + all-reduce |
| TP8 DPA8 EP8 conc 128-384 | MegaMoE: quant + dispatch + GEMM1 + GEMM2 + combine -> 1 (`[[case_studies/by_kernel/megamoe_ep8_mi355x.md]]`); no attention region (data-parallel attention) |

## GLM-5.2 / 5.3 (78 layers, MLA 64 heads + DSA top-2048, 256 experts top-8 + shared, MTP 5 steps)
GLM-5.2 runs bf16 attention projections, GLM-5.3 FP8; the MoE (MXFP4) is shared.

| config | L3 regions |
|---|---|
| TP8 EP1 conc 1-4, TP4 EP4 conc 4/8 | none: whole-layer fusion (L4) |
| TP8 EP1 conc 10, TP4 EP4 conc 10-20 | attention: qkv_a .. sparse MLA .. o_proj + all-reduce + RMSNorm; MoE block: router .. GEMM1 + GEMM2 + reduce (`[[case_studies/by_model/glm53_tp4ep4_l3_mega_mi355x.md]]`) |
| TP4 EP4 DCP4 conc 40 (GLM-5.2) | attention with the DCP tail: sparse MLA + pack + all-to-all + LSE combine + V-absorb BMM + o_proj + all-reduce + RMSNorm (`[[case_studies/by_kernel/mega_attention_mi355x.md]]`); MoE + EP reduce |

### Why the GLM MoE region (all-reduce form) gains little in decode
- GEMM1/GEMM2 already read weights at 92-95% of HBM bandwidth; fusion only removes the gaps (~15% of MoE time).
- Each token waits for all local experts before the reduce-scatter, so the RS sits after GEMM2 with nothing to hide
  it in a one-wave decode GEMM2. Measured: stage2 + EP reduce fused 0.94-0.96x; a drop-in single-kernel TP MoE 301
  vs 296 µs at 240 rows.
- Prefill is where it pays: the all-reduce after MoE is ~11.6% of prefill time and many GEMM waves can hide it.
- Switching to all-to-all helps only with data-parallel attention: under TP/DCP every rank already has every token,
  and the combine is the reduce-scatter.
- Merging GEMM1 and GEMM2 on one GPU measured 0.54x; keep the tuned GEMMs as separate stages inside the region.

## Where the deployments stand (AIMeX roofline, MI355X, 2026-11-25)
- DeepSeek-V4-Pro TP8 DPA8 EP8 conc 256: P90 interactivity 52% of roofline, throughput 58%.
- GLM-5.3 TP4 EP4 conc 10: 0.37 -> 0.39 of the roofline interactivity after the L3 attention and MoE fusions.

## Sources
- Region boundaries read from the SGLang/AITER code of the deployed images; measurements from GEAK kernel_fusion /
  mode=mega runs and the AIMeX roofline summary of 2026-11-25. Regions without a measurement are candidates.
