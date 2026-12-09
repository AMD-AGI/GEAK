---
key: EP8 MoE at 1-64 tokens/rank on MI355X fused into one persistent kernel; the XCD-local design that reached the weight-read floor
type: lever
confidence: ★★
effect: per-case vs the frozen 4-launch baseline: 1.17-1.19x at 64 tokens/rank, 1.16x at 16-32, 1.31x at 1; a GEAK run seeded with this design reached 1.18x in 10 rounds; a cold GEAK run without it reached 1.13x
confirms_cited: 0
confirms_blind: 0
losses: 0
attempts: 10
toolchain: unknown
last_seen: 2026-11-25
name: keep-each-gemm1-slice-and-its-gemm2-consumer-on-one-xcd-mega-moe-gfx950-small-batch
description: Small-token EP MoE single persistent kernel: XCD-contiguous GEMM1 slices, GEMM2 on the same XCD counter, exit-ticket combine; 1.17-1.19x
keywords: ['mega', 'moe', 'expert-parallel', 'persistent-kernel', 'xcd-locality', 'weight-streaming', 'small-batch', 'exit-ticket']
kernels: ['mega_moe_stage1']
platforms: ['gfx950']
kernel_class: mega_moe
regime: small-batch
layer: learned
lifecycle: active
origin_kernels: ['mega_moe_stage1', 'mega_moe_stage2', 'mega_moe_gemm2']
cost: L3
verified_on: 2026-10-20
roofline: GEMMs at ~1.12x of the ideal HBM weight-read time at 64 tokens/rank
---
# Keep each GEMM1 slice and its GEMM2 consumer on one XCD
- lever: Give each XCD a contiguous slice of GEMM1 so A stays in that XCD's L2, start GEMM2 units from a counter on the same XCD (no cross-die release fence, L1-only invalidate), read every weight byte once with per-CU contiguous non-temporal loads, and let the last arriving worker reduce the combine (exit ticket).
- apply: 512 CTAs at 2 per CU, B loads before A with lookahead 2, half-tile GEMM2 ring; one launch, no launch handshake.
- verify: Bit-exact repeat of the same input (the baseline must be bit-exact first), graph replay with alternating inputs, rank-max paired A/B.
- pitfall: Small-capacity baseline was not bit-exact -> an LDS work word reused as a has-work flag raced -> give each wave its own copy; then the baseline repeats bit-exactly.
Write-through GEMM1 stores and cross-XCD work stealing both measured slower -> keep producer and consumer on one XCD instead.
- caution: Also verify every early HBM read: warm-up or preloading the next stage during the front end cost time in every variant tried.
- source: hand-built reference kernel plus GEAK mode=mega runs wf_cd582fa2 and the generic 64 run, 8x MI355X, 2026-10-20 to 2026-11-25
