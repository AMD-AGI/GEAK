# gfx950 attention-output parts (MI355X)

Device parts from the verified one-launch attention-output kernel (attn_tp4_1L, `fused_kernel.hip`, Muse Spark,
TP4, BF16, one persistent kernel per rank, 256 CTAs x 256 threads). One call: per-head RMSNorm + sigmoid gate of the
attention output, o_proj (each CTA a 32-column slice), cross-rank all-reduce of the slice (common/slice_allreduce.h),
post-attention RMSNorm, gated residual, pre-FFN RMSNorm, and the MoE router logits.

Result vs the stock 9-kernel path (CUDA graph, max over ranks, UT correctness with 256 graph replays): 2.51x / 2.24x /
1.79x at 8 / 64 / 256 tokens with an int7 link and bf16 router weights; 1.90x at 64 tokens with a bf16 link and hi/lo
router weights, every output's error at the stock's (12-10).

| file | purpose | parameters | source (fused_kernel.hip lines) | verified in |
|---|---|---|---|---|
| `a_prep.h` | per-head RMSNorm (64) * sigmoid(gate) -> bf16 in MFMA 16x16x32 A order, one wave per (row tile, head); the per-XCD barrier that publishes it | KD | 592-616, 659-687, 698-722 | attn_tp4_1L |
| `gemm_slice.h` | one CTA: [M][2048] x W^T for 32 columns with MFMA 16x16x32 bf16, W slice in registers streamed behind pipelined A batches, 4-wave K split reduced in LDS; host W permutation | MT, KD | 617-633, 870-919, 945-959 | attn_tp4_1L |
| `rowstat_finalize.h` | post norm + gated residual + pre-FFN norm from four row sums (one row-stat sync), lane-spread replica atomics, arrival-word grid sync, MFMA-order router input | SR, MAXM, G, H | 568, 581-588, 729-734, 1019-1049, 1433-1550 | earlier attn_tp4_1L versions (replica stats default), attn_tp4_1L |
| `router_tile.h` | 16 experts x 512 k per CTA on its own XCD's slices: same-XCD slice flags, MFMA, float atomics; optional bf16 hi/lo weights (fp32-equivalent) | MT, HILO | 1625-1735 | attn_tp4_1L; HILO in the 12-10 precision run |

All parts assume 256 threads (4 waves), thread layout c4 = t & 7, r0 = t >> 3 for row-slice work, and the epoch of
`../common/sync.h`. Preconditions are in each header's top comment.

## Tests (`tests/`)

| test | part(s) | instantiations |
|---|---|---|
| `t_aprep_gemm.hip` | a_prep.h, gemm_slice.h | KD 2048, N 8192, M 8 / 64 / 256 (MT 1 / 4 / 16), two calls each, poisoned A buffer |
| `t_rowstat_router.hip` | rowstat_finalize.h, router_tile.h (+ gemm_slice.h host permutation) | H 8192, 256 experts, M 8 / 64 / 256, three calls each; bf16 and hi/lo router |

Build: `hipcc --offload-arch=gfx950 -O3 <test>.hip -o /tmp/<t>`. Status: both pass on MI355X (ROCm 7.2), 12-16.
