---
key: DCP4 sparse-MLA attention region (sparse attention, W_vc batched GEMM, pack, all-to-all, LSE combine) of a GLM-5-class model on MI355X
type: lever
confidence: ★★
effect: paired vs the stock 5-launch path: decode verify cases 1.13-1.20x, prefill cases 1.03-1.11x, 2 launches; a separate non-fused run that pipelined long prefill over 2 streams reached 1.85x at the 32k prefill case but about 1.06x on verify
confirms_cited: 0
confirms_blind: 0
losses: 0
attempts: 2
toolchain: unknown
last_seen: 2026-11-06
name: fuse-the-tail-for-decode-pipeline-it-for-long-prefill-mega-attention-gfx950-mixed
description: Context-parallel attention tail (W_vc, all-to-all, LSE combine) as one IPC-push kernel: 1.13-1.20x decode verify; long prefill favours stream pipelining
keywords: ['mega', 'attention', 'context-parallel', 'all-to-all', 'lse-combine', 'ipc', 'decode', 'prefill']
kernels: ['sparse_mla']
platforms: ['gfx950']
kernel_class: mega_attention
regime: mixed
layer: learned
lifecycle: active
origin_kernels: ['muse_attnblk_mega', 'muse_verify_fly', '_swa_verify_partials', '_reduce_norm_gate']
cost: L3
verified_on: 2026-11-28
---
# Fuse the tail for decode; pipeline it for long prefill
- lever: For decode and verify sizes, fuse W_vc, the all-to-all and the LSE combine into one persistent kernel that pushes partials over IPC; for long prefill the cost is the serial exchange after a large GEMM, so chunk it and overlap chunks on two streams.
- apply: Keep the attention kernel stock; small-row draft cases keep the stock path.
- verify: Per-case paired A/B over both decode-verify and prefill sizes; the two designs win in different regimes, so weight cases as serving does.
- pitfall: The run stopped after one round with a 2-launch candidate -> stop-on-first-deliverable was on -> turn it off when the target spans regimes.
- caution: Also verify which regime carries the weighted score before choosing a design: the decode-verify win and the prefill win came from different structures.
- source: GEAK mode=mega run wf_1b48bd9c, 4x MI355X, 2026-11-28; comparison run on the same region, 2026-11-26
