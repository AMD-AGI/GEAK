---
title: GLM-5.3 TP4/EP4 decode on MI355X — L3 mega fusion of the attention and MoE blocks
kind: case_study
gens: [gfx950]
dtypes: [fp8_e4m3, mxfp4, bf16]
regimes: [decode]
status: experimental
updated: 2026-12-09
sources:
  - GEAK kernel_fusion L3 run on GLM-5.3 TP4/EP4 (SGLang, AITER), 4x MI355X per group, 2026-12-07 to 2026-12-09
  - "[[case_studies/by_kernel/mega_attention_mi355x.md]]"
  - "[[case_studies/by_kernel/megamoe_ep8_mi355x.md]]"
---

# GLM-5.3 TP4/EP4 on MI355X: L3 mega fusion of two decoder-layer regions

> All numbers are **measured-by-us**: region UTs with the oracle on, 3 candidate + 3 null runs, null-corrected,
> weighted by served calls; e2e is the InferenceX AgentX replay, alternating arms, isolation audited. One run.

## Context
Speculative decode (MTP verify, draft, draft-extend) of GLM-5.3 on TP4/EP4, SGLang + AITER. Two L3 regions per
decoder layer were frozen as multi-rank UTs and optimized with `kernel_lane.js mode=mega`, starting from the stock
chain (nothing reused from earlier runs):
- **moe_block**: router GEMM -> top-k -> shared-expert append -> EP sort -> MXFP4 act-quant -> GEMM1 -> GEMM2 ->
  TP all-reduce + residual + next RMSNorm. Stock: 10-12 launches per decode call.
- **attention_block** (DSA sparse MLA): qkv_a split-K GEMM + reduce + q/kv RMSNorm -> q_b -> (L6 indexer) -> w_kc
  BMM + RoPE + KV write -> sparse MLA -> w_vc BMM + quant -> o_proj -> TP all-reduce + norm. Stock: 13-15 launches
  per verify call on shared-indexer layers, 20-24 on full-indexer layers.

## Result
| region | weighted vs stock | target case | launches per call | delivered by |
|---|---|---|---|---|
| moe_block | 1.057x (decode 1.066x, prefill 1.00x) | verify M18 1.067x | M18 11 -> 6 | the lane's finalist (all gates) |
| attention_block | 1.052x (decode 1.069x, prefill 1.00x) | verify M18 L7 1.082x | M18 L7 14 -> 11 | the best lane-verified candidate (final re-test did not finish) |

e2e (conc 10, same session, both regions): p90 interactivity +5.0%, median +2.8%, throughput/GPU +0.6%; launches
per MTP cycle 2,200 -> 1,670 (-24%). gsm8k and acceptance length unchanged.

## What worked
- **moe**: one Triton launch for the whole front end (top-k with stock numerics, shared-expert append, EP sort,
  MXFP4 act-quant, buffer zero; a self-resetting last-arriver counter keeps it graph-replay safe), byte-exact to
  stock with a runtime check per bucket — 4 launches saved; the shared expert split across TP ranks instead of
  computed 4x; a one-launch AR + residual + RMSNorm tail at M11-18 (the 2-stage tail stays at M>=24).
- **attention**: one HIP launch for the qkv_a split-K reduce + q/kv RMSNorm, summing in the stock order so the
  KV-cache bytes stay identical (the largest single gain); the w_vc BMM writing the o_proj fp8 input and scales
  directly; the one-launch AR at verify M12/M18; the full-indexer branch on a captured side stream; per-M sparse-MLA
  split-K configs.
- Every lever is engaged per (phase, M bucket, layer kind) on the host at capture time; prefill keeps the stock chain.

## What did not pay (measured)
- moe: GEMM1+GEMM2 in one launch (correct, 3-6x slower); a persistent valid-unit GEMM1 claim (0.98x); peer-push
  AR+RMSNorm tails (slower than the stock reduce-scatter + norm); MALL warm-up of W2; static GEMM1 tile knobs.
- attention: fusing the front (q/kv) projections with exact KV bytes — the atomic-free form ran 3-20x slower and a
  last-arriver split-K raced (rank errors in 2 of 5 runs); a grouped sparse-MLA kernel (3-8x slower); a
  single-handshake push all-reduce (slower at every M); smaller front fusions (under the gain gate).

## Why the ceiling was low
- **moe is set by the slowest rank's weight stream.** At M18 one rank holds 21 routed experts against 12-14 on the
  others; its GEMM1+GEMM2 run at ~87% of the achievable HBM rate, and the light ranks wait for it in the tail.
  Fusion removes launches and waits but not that rank's bytes; the remaining lever is cross-rank expert balancing.
- **attention's biggest share (the front, ~32% at M18) must keep KV-cache bytes identical**, which rules out the
  reorderings a fused front needs; the other fused forms lost to the tuned stock kernels.
- Only decode is covered; prefill and the rest of the layer are unchanged, so the e2e throughput gain is small.

## Process notes
- The attention UT's null arm read 1.03-1.05 on the shared-indexer layers in both null runs (the UT's input refresh
  sits inside the timed call): only null-corrected ratios are comparable.
- The mode=mega version used here charged each turn its allocated time instead of the wall time it took, so both
  lanes stopped starting rounds after 9-10 h of a 16 h budget and had to be resumed; the attention lane's final
  re-test then missed its deadline. Pass `deadline_epoch` and size the per-turn window to the work.

## Lessons
- Before fusing an EP MoE decode block, read the per-rank expert counts: an imbalanced rank caps the gain.
- On attention blocks, ask first which outputs must stay byte-exact; it decides whether the front can be fused.
- Gains of 5-8% per region are a realistic L3 ceiling for decode blocks that are weight-stream or exactness bound.

## Sources
- GEAK kernel_fusion L3 run, GLM-5.3 TP4/EP4 on MI355X, 2026-12-07 to 2026-12-09 (region UTs, lane registries,
  solo re-measure, e2e A/B at conc 10). Measured-by-us.
