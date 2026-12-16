# gfx942 device parts: one line each (what | limits | test)

Header-only HIP device code lifted from verified one-launch kernels, shape constants as template parameters. Read the
header's top comment (preconditions) before using a part. Tests build with
`hipcc --offload-arch=gfx942 -O3 <test>.hip` and check against a host reference on one GPU.

- `common/prims.h` | buffer resource + 16 B buffer loads, bf16/fp8 pack, SiLU, LDS barrier | - | (used by the MoE tests)
- `common/xgmi_sync.h` | per-block launch epoch, peer signal/wait (system scope), same-XCD release/acquire, flag,
  counter barrier, XCC id | peer buffers uncached and zeroed once; all blocks co-resident | `tests/test_xgmi_sync.hip`
- `common/allreduce_tile.h` | lossless cross-rank all-reduce of bf16 tiles inside a kernel: one-shot push or two-shot
  per 64-column tile | IPC uncached buffers; monotone epoch equal on all ranks | `attn/tests/t_allreduce_tile.hip`
- `attn/grid_barrier.h` | device-wide phase barrier, XCD-hierarchical: flag array (no shared atomics) or split-phase
  counter | grid co-resident; flag variant needs grid % 8 == 0 and <= 1024 | `attn/tests/t_grid_barrier.hip`
- `attn/mk_common.h` | bf16 RNE, MFMA 16x16x16 bf16 operand views, wave sum/max, non-temporal 16 B load/store | - |
  (used by the attn tests)
- `attn/gemm_smallm.h` | small-M bf16 GEMM tiles: K-split over 4 waves, or W slice in registers with A staged in LDS;
  optional fused add+RMSNorm on A | M <= 256, 256 threads | `attn/tests/t_gemm_smallm.hip`
- `attn/qk_norm_rope.h` | per-head RMSNorm + NeoX RoPE; QKV epilogue writing q and the paged k/v slot | head_dim 128 |
  `attn/tests/t_qk_norm_rope.hip`
- `attn/decode_attn.h` | paged decode attention item (seq, kv head, split), MFMA QK^T / PV, split partials with
  last-arriver combine | bf16 NHD cache, page 16, head_dim 128, GQA group 4/8/16 | `attn/tests/t_decode_attn.hip`
- `attn/add_rmsnorm_fp8.h` | residual add + RMSNorm + per-token fp8 e4m3fnuz quant | - | `attn/tests/t_add_rmsnorm_fp8.hip`
- `moe/route_quant.h` | top-k with renormalised softmax + destination-rank mask; bf16 row -> fp8 with 1x128 scales |
  - | `tests/test_route_quant.hip`
- `moe/dispatch.h` | P2P push of fp8 rows + scales to destination ranks, per-(src, token) flags | mori heap peer
  pointers | `tests/test_dispatch.hip`
- `moe/row_list.h` | per-expert row lists from dispatch flags (block scan), published through the XCD L2 | the
  expert's consumers on the same XCD | `tests/test_row_list.hip`
- `moe/gemm1_silu.h` | fp8 128x128 block-scale GEMM1 gate/up + SiLU*up -> fp8 activations | build with
  `-mllvm -amdgpu-mfma-vgpr-form` | `tests/test_gemm1.hip`
- `moe/gemm2_push.h` | fp8 GEMM2 with in-place block rescale, weighted push to the owner rank | same flag |
  `tests/test_gemm2.hip`
- `moe/combine.h` | owner side: wait for top-k contributions, sum to a bf16 row | - | `tests/test_combine.hip`

`README.md` files in each directory say which verified kernels a part came from.
