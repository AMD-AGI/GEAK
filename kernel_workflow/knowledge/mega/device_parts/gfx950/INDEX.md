# gfx950 device parts: one line each (what | limits | test)

Header-only HIP device code from the two one-launch kernels verified on 8x MI355X (attn_tp4_1L: attention-output TP4,
HIP; moe_ep4_1L: MegaMoE EP4, FlyDSL re-expressed in HIP), shape constants as template parameters. Read the header's top comment
(preconditions) before using a part. Tests build with `hipcc --offload-arch=gfx950 -O3 <test>.hip -o /tmp/<t>` and check
against a host model; `tests/run_all.sh` runs them all. Facts about the GPU: `../../facts/gfx950.md`.

- `common/sync.h` | per-CTA call epoch, agent / system / same-XCD-L2 flags with a trapping timeout, cache policies 16 /
  17, vmcnt wait, XCC check | flags zeroed once; grid co-resident; L2 flags same XCD only | `tests/test_sync.hip`
- `common/link_format.h` | [rows][32] fp32 slice as bf16, int8 + row scale or int7 (scale in nibbles) | 8 lanes per row;
  int8 / int7 are lossy (int7 raised an error 4x on the source) | `tests/test_link_format.hip`
- `common/slice_allreduce.h` | in-kernel all-reduce of one 32-column slice per CTA across WORLD GPUs, pull mode (owner
  pulls partials, peers pull the result) | uncached IPC buffers, fresh allocations; same epoch on all ranks; WORLD a
  power of two | `tests/test_slice_allreduce.hip` (4 GPUs)
- `attn/a_prep.h` | per-head RMSNorm * sigmoid(gate) -> MFMA-order bf16 A; per-XCD barrier | head_dim 64 | `attn/tests/t_aprep_gemm.hip`
- `attn/gemm_slice.h` | [M][2048] x W^T, 32 columns per CTA, MFMA 16x16x32 bf16 (gfx950 only), W in registers | KD 2048,
  M <= 256 | `attn/tests/t_aprep_gemm.hip`
- `attn/rowstat_finalize.h` | post norm + gated residual + pre-FFN norm from four row sums, one grid sync | 256 CTAs
  co-resident | `attn/tests/t_rowstat_router.hip`
- `attn/router_tile.h` | router logits [M][256] from [M][8192], 16 experts x 512 k per CTA on its XCD's slices; bf16 or
  hi/lo (fp32-equivalent) weights | 256 CTAs; logits zeroed first | `attn/tests/t_rowstat_router.hip`
- `moe/mx_quant_row.h` | bf16 row -> fp8 e4m3fn + 1x32 E8M0 while copying (bit-exact per_1x32_mx_quant) | HID % 1024
  == 0; one wave | `tests/test_mx_quant_row.hip`
- `moe/entry_ticket.h` | CTA roles by arrival, call epoch and parity slot | counter zeroed once | `tests/test_dispatch_plan.hip`
- `moe/dispatch_push.h` | route push; dedup push of one fp8 row per (token, destination) with per-producer row flags |
  K <= 64, <= 64 producers, uncached peer buffers | `tests/test_dispatch_plan.hip` (4 GPUs)
- `moe/dispatch_plan.h` | destination plan in deterministic entry order; a consumer's early plan of one m-tile; per-row
  producer waits | EPR <= 64, tile <= 32, decode sizes | `tests/test_dispatch_plan.hip` (4 GPUs)

`README.md` files say which verified kernel and lines each part came from.
