# gfx942 mega parts: common + MoE

Device parts extracted from two verified one-launch MoE kernels (one persistent kernel per rank, Qwen3-235B-A22B MoE
layer, fp8 e4m3fnuz weights with 128x128 block scales, mori shmem heap for peer memory, MI300X):

- **moe_ep8_1L**: EP=8, 16 local experts, 2 experts per XCD. 1.81x vs the stock 8-kernel path.
- **moe_ep4_1L_port**: EP=4, 32 local experts, 4 experts per XCD. The same design ported by another agent. 1.45x.

The diff between the two kernels was used to separate split-specific constants from reusable code. Split-specific
constants are now template parameters: WS, NLOC, experts per leader (EPL), list base, sync offsets, `2*x` vs `4*x`
expert mapping. The inner loops are the default-build code paths, unchanged. Removed: dev knobs (`#ifndef` arms),
timing arms, `TS()` stamps, and the SS2 small-M build variant.

| file | purpose | parameters | source (mega_moe.hip lines) | verified in |
|---|---|---|---|---|
| common/prims.h | buffer rsrc + 16 B buffer loads, bf16/fp8 pack, SiLU, LDS barrier, `UNROLL` | - | ep8 41-120, 228-256 | ep8, ep4 |
| common/xgmi_sync.h | epoch (graph-replay-safe monotone tags), peer signal/wait (system scope), XCD-local release/acquire, flag, counter barrier, XCC id | NTH, SLEEP | ep8 70-82, 1269-1272, 1339-1341, 1527-1535, 1659-1661, 1721-1728, 1880-1884, 1917-1927 | ep8, ep4 |
| moe/route_quant.h | top-k (rank count) + renormalised softmax + dest-rank mask; bf16 row -> fp8 with 1x128 scales | H, NE, TOPK, NLOC, NTH | ep8 1276-1319 | ep8 (NLOC 16), ep4 (NLOC 32) |
| moe/dispatch.h | P2P push of fp8 row + scales to dest ranks, meta to all ranks, per-(src,token) flags; slot layout, row code | H, NE, TOPK, WS, MAXT, NTH | ep8 1283-1284, 1321-1341 (+ ep4 FPP preload) | ep8 (WS 8), ep4 (WS 4) |
| moe/row_list.h | leader: wait dispatch flags, build per-expert row lists (packed block scan), publish XCD flag | EPL, WS, MAXT, MAXROWS, NTH | ep4 1590-1681 (ep8 1527-1607 = EPL 2) | ep8 (EPL 2), ep4 (EPL 4) |
| moe/gemm1_silu.h | fp8 block-scale GEMM1 gate/up + SiLU*up -> fp8 act (scale per row x 96); join arrive | MoeGemmShape: H, INTER, NSRC, MAXT, MAXROWS, TOPK | ep8 197-226, 369-783, 1614-1633, 1750-1755 | ep8, ep4 |
| moe/gemm2_push.h | fp8 GEMM2 with in-place block rescale, weighted int8 push to owner slot, last-CTA flag publish | MoeGemmShape | ep8 810-1228, 1769-1800 (+ ep4 reload) | ep8, ep4 |
| moe/combine.h | owner: wait TOPK flags, sum int8 slots -> bf16 row | H, TOPK, MAXT, NTH, SLEEP | ep8 1863-1914 | ep8, ep4 |

`common/allreduce_tile.h` comes from the attention extraction. See `attn/README.md`.

Facts about composition, taken from the source kernels:
- **Block placement:** one 256-thread block per CU, all blocks co-resident. Blocks b, b+8, b+16, ... share an XCD
  (EP4 observed that block 0 is not always on XCD 0).
- **Expert-to-XCD affinity:** row lists and act are published through XCD-local L2 (`xcd_*`). The GEMM1 and GEMM2
  CTAs of an expert, and the leader that builds its list, must be on the same XCD.
- **Per-XCD schedule:**
  - EP8: per XCD, 16 CTAs for each of 2 experts (G1 -> join -> G2).
  - EP4: per XCD, 16 CTAs x 2 expert pairs, interleaved as G1(A), G1(B), G2(A, reload), G2(B, reload).
- **Peer memory:** all peer-written buffers are fine-grained/uncached symmetric-heap memory (mori `shmem_malloc` +
  `shmem_ptr_p2p`), zeroed once. Epoch counters are per block, zeroed once.
- **Build flags:** `-O3 --offload-arch=gfx942 -mllvm -amdgpu-mfma-vgpr-form`. Without the mllvm flag, the GEMM2 test
  instantiation spills 16 B/lane. With it, GEMM1 and GEMM2 have no scratch.

Tests (`tests/`): each test instantiates its part with the EP8 shape and the EP4 shape and checks against a host
reference on one GPU; simulated peers are separate buffers on that GPU. Build with
`hipcc --offload-arch=gfx942 -O3 -c tests/<t>.hip`. Link without `-c` to run.
