---
key: GLM-5-class DSA attention block (qkv_a split-K, q/kv RMSNorm, q_b, indexer, sparse MLA, w_vc BMM, o_proj, TP all-reduce) for speculative verify, TP4 on MI355X
type: lever
confidence: ★★
effect: 1.052x weighted vs the stock chain (verify cases 1.069x, prefill 1.00x), target case M18 shared-indexer layer 1.082x per-case; launches 14 -> 11
confirms_cited: 0
confirms_blind: 0
losses: 0
attempts: 19
toolchain: unknown
last_seen: 2026-12-09
name: when-kv-bytes-must-stay-identical-fuse-only-in-the-stock-sum-mega-attention-gfx950-decode
description: DSA sparse-MLA verify block on MI355X: with KV bytes kept identical only a stock-order reduce+norm front fusion paid; 1.05x weighted, 14 to 11 launches
keywords: ['mega', 'attention', 'sparse-mla', 'speculative-verify', 'bit-exact', 'split-k', 'allreduce-fusion', 'decode']
kernels: ['fused_qk_rmsnorm', 'reduce_scatter_cross_device_store']
platforms: ['gfx950']
kernel_class: mega_attention
regime: decode
layer: learned
lifecycle: active
origin_kernels: ['mfma_moe1', 'mfma_moe2', 'allreduce_fusion_kernel_1stage', 'reduce_scatter_cross_device_store', 'fused_qk_rmsnorm']
cost: L3
verified_on: 2026-12-08
---
# When KV bytes must stay identical, fuse only in the stock summation order
- lever: Fuse the split-K reduce and the q/kv norms into one launch that sums exactly like the stock chain, fold the activation quant into the producer BMM, and overlap independent branches on a captured side stream.
- apply: Engage per (verify, M bucket, layer kind) on the host; prefill keeps the stock chain.
- stack: total 1.052x weighted (verified, incremental in landing order)
  - 1. one launch for the qkv_a split-K reduce + q/kv RMSNorm, summed in the stock order so KV bytes are unchanged - the largest step
  - 2. w_vc BMM writing the o_proj fp8 input and scales directly
  - 3. one-launch all-reduce at verify M12/M18; full-indexer branch on a captured side stream; per-M sparse-MLA split-K configs
- verify: Compare KV-cache bytes against the stock chain on every case; read null-corrected ratios (this UT's null arm read 1.03-1.05).
- pitfall: An atomic-free fused front was 3-20x slower and a last-arriver split-K raced (rank errors in 2 of 5 runs) -> byte-exact KV forbids the reordering a fused front needs -> keep the GEMMs, fuse only reduce+norm.
Grouped sparse-MLA and a single-handshake push all-reduce were slower at every size -> the tuned stock kernels already sit near their floor.
- caution: Also verify whether the deployment really requires byte-exact KV; relaxing it to a tolerance reopens the front fusion.
- source: GEAK kernel_fusion L3 run on GLM-5.3 TP4/EP4, 4x MI355X, 2026-12-07 to 2026-12-09
