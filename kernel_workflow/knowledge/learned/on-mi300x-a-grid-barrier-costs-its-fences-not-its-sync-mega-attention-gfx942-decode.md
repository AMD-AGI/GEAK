---
key: Persistent multi-rank kernels on MI300X (gfx942): what a device-wide barrier and a cross-CTA handoff really cost
type: pitfall
confidence: ★★
effect: attn TP4 m64: 4 barriers with per-WG fences = 29% of the call, one fence per XCD cuts that by 35%; EP8 MoE t64: per-item system fences = 50-70% of the call; acquire-spinning 2x slower
confirms_cited: 0
confirms_blind: 0
losses: 0
attempts: 3
toolchain: unknown
last_seen: 2026-12-10
name: on-mi300x-a-grid-barrier-costs-its-fences-not-its-sync-mega-attention-gfx942-decode
description: MI300X: a grid barrier is cheap, its fences are not (each a whole-L2 writeback/invalidate); publish with write-through stores + vmcnt(0)
keywords: ['mega', 'persistent-kernel', 'grid-barrier', 'threadfence', 'l2-writeback', 'uncached', 'write-through', 'readiness-counter', 'attention', 'moe']
kernels: ['mega_attn', 'moe_kernel']
platforms: ['gfx942']
kernel_class: mega_attention
regime: decode
layer: learned
lifecycle: active
origin_kernels: ['mega_attn', 'moe_kernel']
cost: L3
verified_on: 2026-12-10
---
# On MI300X a grid barrier costs its fences, not its synchronization
- lever: Publish cross-CTA data with write-through (sc1) or uncached stores and wait only for vmcnt(0) before the flag store; spin with relaxed loads and acquire once. A device-wide barrier built this way is cheap, so a phase-by-phase persistent kernel is a valid one-launch structure on gfx942.
- apply: Do not put __threadfence() (agent/system scope) per work-group or per item: on gfx942 it lowers to buffer_wbl2 (+ buffer_inv), a whole-L2 writeback/invalidate. If a fence is needed, one per XCD (the last WG of the XCD) instead of one per WG.
- verify: Count barriers x cost in a call-level timeline (s_memrealtime stamps per phase), A/B the fence placement with everything else fixed, graph replay x256.
- pitfall: Per-WG __threadfence in 4 grid barriers = 29% of the call at m64 (attn TP4) -> fences, not the wait -> one fence per XCD (-35%), write-through stores need none.
Spinning on a flag with __ATOMIC_ACQUIRE loads made the call ~2x slower -> every acquire is an L2 invalidate -> spin relaxed, then one acquire.
Per-item system fences in an EP8 MoE persistent kernel took 50-70% of a call -> an uncached heap needs only vmcnt(0) before the flag store.
- caution: A gfx950 card advises readiness counters instead of grid barriers; that holds where barriers are expensive. On gfx942 measure both: a 4-rank attention block reached one launch with fence-free device barriers where a readiness-counter design stalled below the baseline (12-10).
- source: GEAK mode=mega runs on 8x MI300X: EP8 MoE (v2.4-v2.6, 2026-12-01..03), attn TP4 lane one_barrier_phases board (2026-12-10); a bare Claude Code session on the same TP4 case used fence-free barriers.
