---
key: GLM-5-class MoE block (router, top-k, shared expert, EP sort, MXFP4 GEMM1/GEMM2, TP all-reduce + norm) in speculative decode, TP4/EP4 on MI355X
type: lever
confidence: ★★
effect: 1.057x weighted vs the stock chain (decode cases 1.066x, prefill 1.00x), target verify case M18 1.067x per-case; launches per call 11 -> 6; e2e p90 interactivity +5% together with the attention block
confirms_cited: 0
confirms_blind: 0
losses: 0
attempts: 14
toolchain: unknown
last_seen: 2026-12-09
name: fuse-the-moe-front-end-and-tail-the-expert-heavy-rank-sets-t-mega-moe-gfx950-decode
description: TP4/EP4 MoE decode on MI355X: one-launch front end + TP-split shared expert + one-launch AR tail gave 1.06x; the slowest rank's expert stream caps it
keywords: ['mega', 'moe', 'expert-parallel', 'front-end-fusion', 'shared-expert', 'allreduce-fusion', 'expert-imbalance', 'decode']
kernels: ['mfma_moe1', 'mfma_moe2', 'allreduce_fusion_kernel_1stage']
platforms: ['gfx950']
kernel_class: mega_moe
regime: decode
layer: learned
lifecycle: active
origin_kernels: ['mfma_moe1', 'mfma_moe2', 'allreduce_fusion_kernel_1stage', 'reduce_scatter_cross_device_store', 'fused_qk_rmsnorm']
cost: L3
verified_on: 2026-12-09
---
# Fuse the MoE front end and tail; the expert-heavy rank sets the ceiling
- lever: Collapse the small kernels before GEMM1 into one byte-exact launch, stop computing the shared expert on every rank, and use the one-launch all-reduce tail where its size wins; leave GEMM1 and GEMM2 to the tuned stock kernels.
- apply: Choose each lever on the host at graph capture per (phase, M bucket, layer type); prefill and eager calls keep the stock chain; a self-resetting counter keeps the front end replay-safe.
- stack: total 1.057x weighted (verified, incremental in landing order)
  - 1. one launch for top-k, shared-expert append, EP sort, act-quant and buffer zero, byte-exact to stock - most of the gain
  - 2. shared expert split across TP ranks instead of computed on every rank - about +0.5% at M18, +2% at M48
  - 3. one-launch all-reduce + residual + RMSNorm tail at M11-18 (two-stage tail kept at M24 and above)
- verify: Per-rank stage times at the target size before planning: if one rank's GEMM1 is far above the others, expect the gain to stop at the front end and tail.
- pitfall: GEMM1+GEMM2 in one launch was correct but 3-6x slower -> the merged kernel lost the tuned per-GEMM tiling -> keep two GEMM launches.
A persistent GEMM1 claim loop measured 0.98x -> the heavy rank is weight-stream bound (about 87% of achievable HBM), not scheduling bound -> balance experts instead.
- caution: Also verify the routed-expert count per rank at the served batch sizes; cross-rank expert balancing is the lever fusion cannot replace.
- source: GEAK kernel_fusion L3 run on GLM-5.3 TP4/EP4, 4x MI355X, 2026-12-07 to 2026-12-09
