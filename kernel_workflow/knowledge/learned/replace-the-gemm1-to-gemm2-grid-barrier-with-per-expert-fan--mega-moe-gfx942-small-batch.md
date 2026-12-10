---
key: Qwen3-235B-class EP8 MoE, fp8 block-scaled, on 8x MI300X; a 10-launch scratch chain fused into one persistent kernel
type: lever
confidence: ★★
effect: paired vs the frozen 10-launch baseline: 1.25x at 64 tokens/rank, 1.12x at 32, 1.28x at 128 per-case; graph replay and accuracy pass
confirms_cited: 0
confirms_blind: 0
losses: 0
attempts: 12
toolchain: unknown
last_seen: 2026-11-02
name: replace-the-gemm1-to-gemm2-grid-barrier-with-per-expert-fan--mega-moe-gfx942-small-batch
description: EP8 fp8 MoE on MI300X fused from 10 launches to one persistent kernel: per-expert GEMM1-done fan-in, tile-contiguous weights: 1.12-1.28x
keywords: ['mega', 'moe', 'expert-parallel', 'persistent-kernel', 'fan-in', 'fp8', 'weight-streaming', 'triton']
kernels: ['_k2_persistent']
platforms: ['gfx942']
kernel_class: mega_moe
regime: small-batch
layer: learned
lifecycle: active
origin_kernels: ['_k2_persistent', 'EpDispatch', 'EpCombine']
cost: L3
verified_on: 2026-11-02
---
# Replace the GEMM1-to-GEMM2 grid barrier with per-expert fan-in
- lever: Let each expert's GEMM2 start when that expert's GEMM1 tiles are done (one counter per expert, agent scope) instead of after a whole-grid barrier, then lay the weights out tile-contiguously per size bucket.
- apply: System scope only on peer edges; epoch-monotone flags so the graph can replay without resets.
- stack: total 1.2456x at 64 tokens/rank (verified, incremental in landing order)
  - 1. fused topology with reset-free epoch flags - 1.075x
  - 2. per-expert GEMM1-done fan-in replacing the whole-grid barrier, expert-major single-ticket claim - 1.100x
  - 3. tile-contiguous weight streams and per-size buckets, fused at every size - 1.204x
  - 4. register and config retuning - 1.245x; folding the front into the persistent kernel added under 1.5%
- verify: Graph replay x256 per case, paired A/B with a null arm, launches per call counted from a trace.
- pitfall: Whole-grid barrier with system-scope tickets measured 0.84x -> every block paid the slowest producer -> per-expert fan-in.
Two instances with different modes in one process faulted -> they shared counter buffers -> one counter set per instance.
- caution: Also verify finer or weighted tail units and 2 waves/SIMD: both were slower here, but the result depends on the tile shape. Also verify what the barrier cost: its tickets were system-scope, and on gfx942 the fences (whole-L2 writeback per workgroup), not the wait, can be most of a barrier's cost; a fence-free barrier may be cheap.
- source: GEAK mode=mega run from a scratch baseline, 8x MI300X, 2026-11-02
