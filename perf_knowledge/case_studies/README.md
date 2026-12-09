---
title: Case studies — real measured / sourced AMD MI-GPU kernel optimization runs
kind: case_study
gens: [gfx942, gfx950]
regimes: [prefill, decode, both]
status: sota
updated: 2026-06-08
sources:
  - GEAK/e2e_workflow/knowledge/gemm_tuning/aiter_gemm_tuning.md
  - GEAK/e2e_workflow/knowledge/gemm_attention_backends.md
---

# Case studies

End-to-end and per-kernel optimization runs on AMD Instinct GPUs, written up the way they
actually happened — **including the attempts that failed**. Every number here is either
**measured-by-us** (a same-session A/B from a real eval dir, labelled with the stack/date) or
**vendor-reported** (AMD blog / vLLM blog, labelled as such). Nothing is invented or
extrapolated past its source. Where a figure differs between runs (box drift across sessions),
both are shown with their provenance.

The methodology these follow is in [`../workflows/optimize_e2e_model.md`](../workflows/optimize_e2e_model.md)
(e2e flow), [`../workflows/optimize_single_kernel.md`](../workflows/optimize_single_kernel.md)
(inner loop), and [`../workflows/gemm_tuning_workflow.md`](../workflows/gemm_tuning_workflow.md)
(the GEMM recipe). Read those for the *how*; these case studies are the *what happened*.

## How to read a case study
Each file follows: **Context → Baseline → What we tried → What worked / what didn't (both kept)
→ Final result (numbers) → Lessons → Sources**. The accept gate everywhere is the project
standard: `delta% > 0.5% noise band AND cand_min > ref_max` on a tight same-session A/B, plus
**engagement proof** on the live path and **output parity** (see
[`../workflows/optimize_e2e_model.md`](../workflows/optimize_e2e_model.md)).

## by_model/  — full e2e serving runs

| case | model / stack | headline | kind |
|---|---|---|---|
| [`by_model/qwen3.5-27b_sglang_e2e.md`](by_model/qwen3.5-27b_sglang_e2e.md) | Qwen3.5-27B / sglang 0.5.11 / MI300X | **triton attn + GEMM tune ≈ +6% cumulative** (measured) | flagship |
| [`by_model/deepseek_mla_mi300x.md`](by_model/deepseek_mla_mi300x.md) | DeepSeek (MLA) / aiter / MI300X | **17× MLA decode**, 1.2–1.6× TPOT (vendor) | MLA serving |
| [`by_model/llama_fp8_serving.md`](by_model/llama_fp8_serving.md) | Llama-class fp8 / vLLM+sglang / MI300X | fp8 recipe + AITER fused kernels (vendor) | quant serving |
| [`by_model/glm53_tp4ep4_l3_mega_mi355x.md`](by_model/glm53_tp4ep4_l3_mega_mi355x.md) | GLM-5.3 TP4/EP4 decode / MI355X | L3 mega: attention 1.05x, MoE 1.06x; e2e p90 interactivity +5% (measured) | multi-GPU fusion |

## by_kernel/  — single-kernel / single-lever wins

| case | lever | headline | kind |
|---|---|---|---|
| [`by_kernel/gemm_aiter_db_tuning.md`](by_kernel/gemm_aiter_db_tuning.md) | aiter per-shape GEMM DB tune | **+2.23% e2e** (measured), 246 engagement hits | GEMM tune |
| [`by_kernel/gated_delta_backend_swap.md`](by_kernel/gated_delta_backend_swap.md) | `--attention-backend triton` | **+4.15–4.96% e2e** (measured/KB) | backend swap |
| [`by_kernel/fused_norm_quant_win.md`](by_kernel/fused_norm_quant_win.md) | RMSNorm+fp8-quant fusion | 1–6% e2e latency (vendor, sglang #18466) | fusion |
| [`by_kernel/mfma_tile_selection.md`](by_kernel/mfma_tile_selection.md) | 16×16 vs 32×32 MFMA tile | 16×16 default on MI300X (vendor) | tile choice |
| [`by_kernel/megamoe_ep8_mi355x.md`](by_kernel/megamoe_ep8_mi355x.md) | EP8 MoE → persistent kernel(s) | **1.17x @ T=64, 1.22x @ T=8192** rank-max (measured) | multi-GPU fusion |
| [`by_kernel/mega_attention_mi355x.md`](by_kernel/mega_attention_mi355x.md) | TP attention regions fused into 1-2 launches | **1.58x** output boundary, 1.17x block, 1.13-1.20x DCP verify (measured) | multi-GPU fusion |
| [`by_kernel/mega_moe_mi355x.md`](by_kernel/mega_moe_mi355x.md) | EP / TP MoE regions fused into 1-6 launches | **1.22x** MegaMoE 8192, 1.12-1.19x at 64, 1.06x GLM-5.3 decode (measured) | multi-GPU fusion |
| [`by_kernel/fusion_geak_vs_bare_claude_code_mi300x.md`](by_kernel/fusion_geak_vs_bare_claude_code_mi300x.md) | L3 mega: GEAK vs a bare Claude Code session | attention block 1.32x vs 1.01x; EP8 MoE 1.16x vs 1.45x (measured) | workflow comparison |

## Cross-links
- Workflows: [`../workflows/`](../workflows/) · Operators: [`../operators/`](../operators/)
- aiter backend: [`../backends/aiter/`](../backends/aiter/) · Quantization: [`../quantization/`](../quantization/)
- Optimization techniques: [`../optimization/`](../optimization/) · SOTA matrix: [`../index/sota_matrix.md`](../index/sota_matrix.md)

## Sources
- Provenance ledger for the GEMM/attention levers: `GEAK/e2e_workflow/knowledge/{gemm_tuning/aiter_gemm_tuning.md,gemm_attention_backends.md}`.

<!-- MANIFEST: case_studies index — routes to by_model/{qwen3.5-27b_sglang_e2e,deepseek_mla_mi300x,llama_fp8_serving,glm53_tp4ep4_l3_mega_mi355x} and by_kernel/{gemm_aiter_db_tuning,gated_delta_backend_swap,fused_norm_quant_win,mfma_tile_selection,megamoe_ep8_mi355x,mega_attention_mi355x,mega_moe_mi355x,fusion_geak_vs_bare_claude_code_mi300x}; every number labelled measured-by-us vs vendor-reported. -->
