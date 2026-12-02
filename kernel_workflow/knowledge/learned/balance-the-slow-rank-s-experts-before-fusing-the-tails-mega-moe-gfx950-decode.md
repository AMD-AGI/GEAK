---
key: TP4/EP4 MoE block with replicated activations and MXFP4 experts (speculative-decode verify) on MI355X, 7 launches fused to 5
type: lever
confidence: ★★
effect: paired 1.175x at the M=56 case with full expert replication; per-case M16 1.28x, M32-M64 1.17-1.18x; the deployable variant without replication 1.07-1.14x
confirms_cited: 0
confirms_blind: 0
losses: 0
attempts: 12
toolchain: unknown
last_seen: 2026-11-06
name: balance-the-slow-rank-s-experts-before-fusing-the-tails-mega-moe-gfx950-decode
description: TP/EP MoE with replicated activations: dynamic expert balance, a fused one-launch front and merged GEMM1+GEMM2 claims gave 1.08-1.18x
keywords: ['mega', 'moe', 'tensor-parallel', 'expert-balance', 'persistent-kernel', 'ticket-claim', 'ipc', 'decode']
kernels: ['_mega_front1', '_expert_a4_g12']
platforms: ['gfx950']
kernel_class: mega_moe
regime: decode
layer: learned
lifecycle: active
origin_kernels: ['muse_finalize_allreduce_tp4', '_expert_a4', '_mega_front1', '_expert_a4_g12']
cost: L3
verified_on: 2026-11-06
---
# Balance the slow rank's experts before fusing the tails
- lever: When every rank holds all activations, the slow rank's expert stream sets the time: rebalance experts across ranks first, then fuse the router-to-scatter front into one launch and merge the two expert GEMMs under ticket claiming.
- apply: Expert redundancy is a memory trade; a hot-subset (EPLB-style) copy per rank keeps part of the gain within budget.
- stack: total 1.1758x at selection (verified, incremental in landing order)
  - 1. dynamic EP expert balance with redundant expert weights - about +6.4% (round 4); full replication does not fit serving memory
  - 2. one-launch front: router, pooler slab exchange, route/norm/quant and scatter - about +4%
  - 3. GEMM1 and GEMM2 in one launch with atomic-ticket claiming - about +1%
  - 4. IPC store and flag fixes (range-checked stores, one cache line per flag) - about +2.6%
- verify: Per-rank time of the merged expert launch (HBM-bound on the weight stream) before and after balancing; paired A/B with a null arm.
- pitfall: Dependent-grid GEMM2 ordered by program id deadlocked on gfx950 -> blocks were not co-resident in id order -> claim work by atomic ticket.
Folding the finalize all-reduce into the expert kernel was 2.2% slower -> its row body was slower than the dedicated all-reduce kernel -> keep the tail separate.
- caution: Also verify the memory cost of redundant experts across all layers, not one layer in a unit test.
- source: GEAK mode=mega run on the Muse MoE block, 4x MI355X, 2026-11-06
