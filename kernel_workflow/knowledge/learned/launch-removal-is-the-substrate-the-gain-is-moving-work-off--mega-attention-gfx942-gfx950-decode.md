---
key: Attention-output boundary of a TP decoder layer (o-norm, gate, o_proj, TP all-reduce, two norms, gated residual, fp32 router GEMM), 8 launches fused to 1
type: lever
confidence: ★★
effect: paired vs the frozen 8-launch baseline: TP8 MI300X 1.50x at 64 tokens and 1.21x at 8 tokens per-case; TP4 MI355X 1.58x at 64 and 1.65x at 8; the 256-token case keeps the baseline path (1.00x)
confirms_cited: 0
confirms_blind: 0
losses: 0
attempts: 24
toolchain: unknown
last_seen: 2026-11-19
name: launch-removal-is-the-substrate-the-gain-is-moving-work-off--mega-attention-gfx942-gfx950-decode
description: TP attention-output boundary (norms, o_proj, all-reduce, router) in one persistent kernel: move router math off the tail; 1.50x MI300X, 1.58x MI355X
keywords: ['mega', 'attention', 'tensor-parallel', 'all-reduce', 'persistent-kernel', 'ipc', 'router', 'decode']
kernels: ['muse_attn_out_mega_kernel']
platforms: ['gfx942', 'gfx950']
kernel_class: mega_attention
regime: decode
layer: learned
lifecycle: active
origin_kernels: ['muse_attn_out_mega_kernel', 'cross_device_reduce_2stage']
cost: L3
verified_on: 2026-11-19
---
# Launch removal is the substrate; the gain is moving work off the serial tail
- lever: Fuse the boundary into one persistent kernel with per-tile cross-rank readiness, then take work off the serial post-reduce chain: decompose the router through the norms so it overlaps the waits, and prefetch the projection weights during the join.
- apply: Per-size dispatch inside the operator; sizes where the fused path loses keep the scratch path.
- stack: total 1.497x on MI300X (verified, incremental in landing order)
  - 1. one launch with tile-level reduce-scatter/all-gather over IPC - +1.6% only
  - 2. router reduce split, expert-split all-gather, W_o prefetch out of the join - +14 points
  - 3. 16-byte loads and stores after the acquire, single-pass epilogue - +3.5 points
  - 4. unconditional fragment-major A loads (the compiler had inserted a full vmcnt wait per row block) - +5.6 points
  - 5. router decomposed through the norms so most of it runs during the waits - +18 points
  - 6. all-gather push peer rotation - about +2%
- verify: Paired A/B per size with a null arm; 256 fresh-input graph replays; check the emitted ISA for compiler-inserted full waits.
- pitfall: Launch removal alone gave +1.6% against a launch-cost model of ~18% -> launch count was not the cost -> look for the serial chain.
Default-off experiment code left in the hot kernel slowed it -> it changed register allocation -> remove dead arms.
Pull-mode all-gather was 30% slower and helper CTAs for the reduce 15% slower -> remote polling and arrival-bound phases.
- caution: Also verify residency assumptions per GPU: the helper-CTA grid here was sized for one product.
- source: GEAK mode=mega runs wf_11e2f680 (TP8, 8x MI300X, 2026-11-03) and wf_c7fb8908 (TP4, 4x MI355X, 2026-11-19)
