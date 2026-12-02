---
key: TP4 attention block for speculative-decode verify on MI355X (FP8 QKV GEMM, QK norm/RoPE/KV write, full and sliding attention, merge/norm/gate, o_proj, IPC reduce-scatter and all-gather), 8 launches to 1
type: lever
confidence: ★★
effect: paired vs the frozen 8-launch baseline: full-attention cases 1.07-1.25x, sliding-window cases 1.09-1.34x per-case, target geomean 1.174x; serving A/B verify step -3.9%, decode throughput +3.8%
confirms_cited: 0
confirms_blind: 0
losses: 0
attempts: 12
toolchain: unknown
last_seen: 2026-11-06
name: in-a-one-launch-block-every-grid-barrier-is-a-regression-giv-mega-attention-gfx950-decode
description: Whole TP attention block (QKV GEMM to o_proj and RS/AG) in one launch: readiness counters, not grid barriers; token-balanced attention; 1.17x
keywords: ['mega', 'attention', 'tensor-parallel', 'persistent-kernel', 'readiness-counter', 'token-balance', 'speculative-verify', 'decode']
kernels: ['muse_attnblk_mega']
platforms: ['gfx950']
kernel_class: mega_attention
regime: decode
layer: learned
lifecycle: active
origin_kernels: ['muse_attnblk_mega', 'muse_verify_fly', '_swa_verify_partials', '_reduce_norm_gate']
cost: L3
verified_on: 2026-11-06
---
# In a one-launch block every grid barrier is a regression; give attention equal tokens per CTA
- lever: Link the phases with readiness counters (epoch-scaled monotone flags), never grid-wide barriers, and split attention so every CTA gets an equal number of KV tokens across requests.
- apply: One CTA per CU with a residency assert; projection weights prefetched into LDS during attention; IPC reduce-scatter/all-gather tile-pipelined with data as flag.
- stack: total 1.174x (verified, incremental in landing order)
  - 1. token-balanced attention alone, still 8 launches - 1.22x on the full-attention target, null on sliding
  - 2. one launch with phases separated by grid barriers - 0.68x; readiness counters instead - 0.94x
  - 3. in-kernel attention at the balanced rate, last-arriver merge, o_proj split-K - 1.06x then 1.12x
  - 4. deeper per-CU K/V pipeline - 1.156x
  - 5. weight loads at kernel entry, wider fp8 MFMA in the head region - 1.174x
- verify: 256 graph replays with replay error zero; paired A/B on full and sliding layers with the real KV length spread.
- pitfall: Phase-separated one-launch kernel ran at 0.68x -> each grid barrier at 1 CTA/CU serialized the device -> readiness edges.
Two waves per SIMD did not fit (415 VGPR) and cross-step software pipelining lost -> attention at its load-and-convert floor.
Moving a weight stream into the attention region was 16% slower on sliding layers -> HBM contention with K/V.
- caution: Also verify accuracy at small M when one lower-precision GEMM path is used at every size, and the KV offset width against the serving pool size.
- source: GEAK mode=mega run on the Muse attention block, 4x MI355X, 2026-11-06
