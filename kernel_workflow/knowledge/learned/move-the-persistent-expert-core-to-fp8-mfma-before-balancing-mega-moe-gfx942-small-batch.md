---
key: Qwen3-235B-class EP8 MoE, fp8 block-scaled, on 8x MI300X starting from the aiter/mori 8-launch path
type: lever
confidence: ★★
effect: paired median 1.054x at 64 tokens/rank (8/8 pairs), 1.12x at the 128 case; the 32 case keeps the baseline path; median latency only
confirms_cited: 0
confirms_blind: 0
losses: 0
attempts: 12
toolchain: unknown
last_seen: 2026-11-02
name: move-the-persistent-expert-core-to-fp8-mfma-before-balancing-mega-moe-gfx942-small-batch
description: EP8 fp8 MoE on MI300X aiter path, 8 to 2 launches: a HIP fp8-MFMA persistent core, LPT work pool, once-per-destination publish: 1.05-1.12x
keywords: ['mega', 'moe', 'expert-parallel', 'persistent-kernel', 'lpt-scheduling', 'fp8', 'hip', 'tail-latency']
kernels: ['EpDispatch', 'EpCombine']
platforms: ['gfx942']
kernel_class: mega_moe
regime: small-batch
layer: learned
lifecycle: active
origin_kernels: ['_k2_persistent', 'EpDispatch', 'EpCombine']
cost: L3
verified_on: 2026-10-28
---
# Move the persistent expert core to fp8 MFMA before balancing it
- lever: Write the persistent expert core with fp8 MFMA (a Triton core reached only a small fraction of HBM bandwidth), then feed it from a unified work pool ordered longest-processing-time first and publish arrivals once per destination.
- apply: Front kernel: route, quant and P2P dispatch push; second kernel: dispatch wait, unified GEMM1/GEMM2 pool, combine push and reduce.
- verify: Median and p99 per call from a long replay, not the median alone.
- pitfall: Median improved while the per-call p99 got heavier than the baseline's -> not attributed (no spin timeouts recorded) -> report the win as median-only and measure the tail.
- caution: Also verify the tail latency with a per-call replay before claiming a serving gain.
- source: GEAK mode=mega run on the aiter path, 8x MI300X, 2026-10-28
