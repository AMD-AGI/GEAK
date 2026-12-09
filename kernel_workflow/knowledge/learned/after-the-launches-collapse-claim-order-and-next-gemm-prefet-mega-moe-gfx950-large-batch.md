---
key: EP8 MoE at 8192 tokens/rank on MI355X, persistent two-launch pipeline; which levers carried the win after the launches were collapsed
type: lever
confidence: ★★
effect: 1.21x rank-max graph A/B vs the frozen 4-launch baseline at 8192 tokens/rank (uniform route case), 1.155x in the official bench; null arm within the worst pair
confirms_cited: 0
confirms_blind: 0
losses: 0
attempts: 24
toolchain: unknown
last_seen: 2026-11-25
name: after-the-launches-collapse-claim-order-and-next-gemm-prefet-mega-moe-gfx950-large-batch
description: Large-token EP MoE two-launch persistent pipeline: GEMM2 claim order and two-level W2 prefetch gave most of 1.21x; removing waits alone gave 1.04x
keywords: ['mega', 'moe', 'expert-parallel', 'persistent-kernel', 'claim-order', 'weight-prefetch', 'l2-locality', 'large-batch']
kernels: ['mega_moe_stage1', 'mega_moe_gemm2']
platforms: ['gfx950']
kernel_class: mega_moe
regime: large-batch
layer: learned
lifecycle: active
origin_kernels: ['mega_moe_stage1', 'mega_moe_stage2', 'mega_moe_gemm2']
cost: L3
verified_on: 2026-11-25
---
# After the launches collapse, claim order and next-GEMM prefetch are the levers
- lever: Once the stages share one persistent pipeline, reorder the GEMM2 work claims so co-running workers reuse one operand slice, and prefetch the next GEMM's weights (they depend on nothing) during the current GEMM.
- apply: Claim order is a bijection over all work units grouped by operand; prefetch depth is a tuned constant, retuned after each structural change.
- stack: total 1.213x (verified, incremental in landing order)
  - 1. persistent two-launch pipeline, per-tile GEMM1->GEMM2 readiness - 1.044x (round 3)
  - 2. GEMM2 claim order grouped so concurrent workers share an operand slice - 1.075x then 1.103x (rounds 6, 10)
  - 3. two-level prefetch of the GEMM2 weights during GEMM1 - 1.181x (round 11)
  - 4. constant retuning on the new structure - 1.213x (round 18); rounds 19-23 added under 1 point
- verify: Paired graph A/B on uniform and skewed routes with a null arm; graph replay N times with a hot source rank that moves each call.
- pitfall: Deterministic fault after adding a readiness publish -> agent-scope atomic RMW at the GEMM1 loop tail shifted register allocation -> publish at the head of the next iteration.
About one round in three produced no score (crash, stale route, dispatch race, LDS race) -> run the replay and moving-hot-rank checks before Verify.
- caution: Also verify the reuse-friendly claim order on skewed routes: with one hot expert it can push all concurrent traffic onto one link.
- source: GEAK mode=mega run wf_cbde260f (24 rounds), 8x MI355X, 2026-11
