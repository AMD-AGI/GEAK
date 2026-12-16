# gfx942 decode-attention parts (MI300X)

Device parts extracted from two verified one-launch persistent decode attention-block kernels (one launch per rank:
add+RMSNorm, QKV GEMM, q/k RMSNorm + NeoX RoPE, KV-cache write, split-KV paged attention + combine, o_proj, in-kernel
cross-rank all-reduce, add+RMSNorm+fp8 quant). Inner loops are the verified ones; shape constants are template parameters.

Source kernels (bf16 paged KV cache NHD, page 16, head_dim 128, ctx 4096, M in {8, 64, 256}; speedup vs the stock
13-kernel-per-rank path, CUDA graph, max over ranks):

| id | kernel | model / split | per rank | result |
|---|---|---|---|---|
| 30B | `attn30b_tp2_1L/kernel_src/mega_attn.hip` | Qwen3-30B-A3B attention, hidden 2048, 32 q / 4 kv heads, TP=2 | 16 q / 2 kv | 1.36x |
| 32B | `attn32b_tp4_1L/kernel_src/mk.hip` (+ `fl_ops.hip` helpers) | Qwen3-32B attention, hidden 5120, 64 q / 8 kv heads, TP=4 | 16 q / 2 kv | 1.23x |

## Parts

| file | purpose | parameters | source | verified in |
|---|---|---|---|---|
| `mk_common.h` | bf16 RNE conversion, MFMA 16x16x16 bf16 operand views, wave sum/max, nt 16 B load/store | - | 30B :13-94, 199-208; 32B fl_ops.hip :77-90, 416-418 | 30B, 32B |
| `grid_barrier.h` | `flag_barrier`: XCD-hierarchical flag-array grid barrier (no same-address atomics). `bar_arrive`/`bar_wait`/`bar_sync`: XCD-hierarchical counter barrier, split-phase, optional release/acquire skip for uncached data | grid % 8 == 0 and <= 1024 (flag); SLEEP (counter) | 30B :145-195, 1502; 32B mk.hip :37-77 | 30B (flag), 32B (counter) |
| `gemm_smallm.h` | `gemm_tile_ksplit<NT,K>`: 16 x NT*16 tile, K split over 4 waves, A loader functor. `gemm_astage<MB,KL,NKB,WL,AOp>`: MB*16 x 64 tile, W slice in registers (optionally preloaded, optionally row-contiguous via LDS), A staged through LDS with prefetch. `AOpAddNorm` (A = bf16(rb(x+resid)*w_in) + per-row sum of squares), `AOpRows`, `addnorm_a8` | NT, K; MB, KL, NKB, WL, AOp, K, N | 30B :210-241, 1245-1266; 32B mk.hip :79-217 | 30B (M<=16 QKV, o_proj), 32B (QKV + o_proj, all M) |
| `qk_norm_rope.h` | `head_norm_rope`: per-head RMSNorm + NeoX RoPE (one wave). `qkv_epilogue_wave<H,HQ,HKV>`: split-K sum, input rstd, q/k norm + rope, q -> qn, k/v -> paged cache slot | H, HQ, HKV | 32B mk.hip :233-239; 30B :1528-1565 | 32B (fused), 30B (S1b, M<=16) |
| `decode_attn.h` | `decode_attn_item<G,HKV,H,KSQ,DEPTH>`: one block per (seq, kv head, split); fused q/k norm + rope + new-token k/v cache write; MFMA QK^T / PV per 16-token page, DEPTH pages in flight; 4-wave LDS merge; split partials + last-arriver combine (self-resetting counter) | G in {4,8,16}, HKV, H, KSQ, DEPTH; runtime splits, pps, uncp | 32B mk.hip :229-542 | 32B (DEPTH 4/2/1, splits 16/4/1 at M 8/64/256) |
| `add_rmsnorm_fp8.h` | `add_rmsnorm_fp8_row<H>`: rout = rb(ar + resid1), RMSNorm * w_post, per-token fp8 e4m3fnuz quant (scale amax/240) | H, amax floor | 32B mk.hip :544-600; 30B :1958-1991 | 32B, 30B |
| `../common/allreduce_tile.h` | lossless cross-rank all-reduce over IPC uncached buffers. `ar1_*`: one-shot push to every rank, per-block epoch slots, rank-order sum, parity double buffer. `ar2_*`: per-64-column-tile two-shot (split-K last-arriver sum, reduce-scatter to tile owner, all-gather, per-tile flags) | TP, H, MAXM, SLOTS; TP, H, MAXM, KSO, MB, FT | 30B :1492-1525, 1855-1956; 32B mk.hip :602-779 | 30B (one-shot, TP 2), 32B (two-shot, TP 4) |

Block size is 256 threads (4 waves) for every part. Preconditions (layouts, alignment, co-residency, uncached / IPC
memory, epochs) are in each header's top comment.

## Tests (`tests/`)

One `.hip` per part, both model shapes (hidden 2048 / 5120, 16 q / 2 kv heads per rank, TP 2 / 4), CPU reference,
multi-rank parts simulated with per-rank buffers on one device. Build: `hipcc --offload-arch=gfx942 -O3 <test>.hip`.

| test | part(s) | instantiations |
|---|---|---|
| `t_grid_barrier.hip` | grid_barrier.h | grid 608 (flag, counter), 300 (counter), 3 launches |
| `t_gemm_smallm.hip` | gemm_smallm.h | H 2048 / 5120 x (MB 1, KL 512, M 8), (MB 4, KL 128, M 64), (MB 16, KL 32, M 256); o_proj K 2048; ksplit NT 2 |
| `t_qk_norm_rope.hip` | qk_norm_rope.h | H 2048 / 5120, HQ 16, HKV 2 |
| `t_decode_attn.hip` | decode_attn.h | G 8, HKV 2, H 2048 / 5120, (M 8, S 16, DEPTH 4), (M 64, S 4, DEPTH 2), (S 1, DEPTH 1); G 16, HKV 1 |
| `t_add_rmsnorm_fp8.hip` | add_rmsnorm_fp8.h | H 2048 / 5120 |
| `t_allreduce_tile.hip` | common/allreduce_tile.h | one-shot TP 2 / H 2048, TP 4 / H 5120; two-shot TP 4 / H 5120 (KSO 4), TP 2 / H 2048 |

Status: all tests compile for gfx942 (hipcc, ROCm 7.2); not yet run on a GPU.
