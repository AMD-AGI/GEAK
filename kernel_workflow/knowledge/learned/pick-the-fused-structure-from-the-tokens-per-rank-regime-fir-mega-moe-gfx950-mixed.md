---
key: EP8 MoE (MXFP8 activations, MXFP4 weights) with dispatch, GEMM1, GEMM2 and combine fused across 8 ranks on MI355X; which fused structure fits which tokens-per-rank
type: routing
confidence: ★★
effect: per-case vs the frozen 4-launch baseline, rank-max graph time: one persistent kernel 1.31x at 1 token/rank, 1.16x at 16-32, 1.17-1.19x at 64, 1.15-1.16x at 84-128 and 1.19x at 168 with decode-bucket GEMM2 configs (0.97x at a full 256); two-launch pipeline 1.04x at 256, 1.10x at 2048, 1.21x at 4096, 1.16-1.22x at 8192, 1.19x at 16384 but 0.90x at 64 and 0.88x at 128
confirms_cited: 0
confirms_blind: 0
losses: 0
attempts: 3
toolchain: unknown
last_seen: 2026-11-25
name: pick-the-fused-structure-from-the-tokens-per-rank-regime-fir-mega-moe-gfx950-mixed
description: EP MoE fused across ranks: one persistent kernel wins at small tokens/rank, a two-launch pipeline at large; boundary near 200 tokens/rank
keywords: ['mega', 'moe', 'expert-parallel', 'persistent-kernel', 'launch-fusion', 'size-regime', 'dispatch-combine', 'mxfp4']
kernels: ['mega_moe_stage1', 'mega_moe_stage2']
platforms: ['gfx950']
kernel_class: mega_moe
regime: mixed
layer: learned
lifecycle: active
origin_kernels: ['mega_moe_stage1', 'mega_moe_stage2', 'mega_moe_gemm2']
cost: L3
verified_on: 2026-10-19
roofline: small tokens/rank: weight-read bound (all experts' weights once); large: compute plus dispatch/combine payload bound
---
# Pick the fused structure from the tokens-per-rank regime first
- lever: Place every guard on the regime map before designing: where the one-time weight read dominates, a single resident persistent kernel that reads each weight byte once and starts GEMM2 per tile wins; where math and the dispatch/combine payloads dominate, a persistent two-launch pipeline (quantization kept separate) wins.
- apply: One dispatch rule on the capacity known at call time selects the bucket path; a bucket whose fused path loses keeps the baseline path as a declared fallback with its measured ratio.
- verify: Re-time the frozen baseline at each size first; compare it to the weight-read floor (active experts x weight bytes / achieved HBM bandwidth); paired graph A/B per bucket, every rank printing the path marker.
- pitfall: Small bucket stayed within ~1% of baseline for 13 rounds -> one shared structure carried the large-size fixed costs into the small regime -> one run per regime, then integrate both paths behind the dispatch rule.
- caution: Also verify the boundary on your shape: it moves with experts per rank, topk and the activation format; a single kernel tuned for capacity 64 asserted at 128 and above until its GEMM2 configs were re-derived per decode bucket.
- source: GEAK mode=mega size sweep and runs on 8x MI355X, 2026-10-19 to 2026-11-25
