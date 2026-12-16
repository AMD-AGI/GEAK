# gfx950 mega parts: common + MoE

Device parts for one-launch multi-rank kernels on MI355X (gfx950), from the two one-launch kernels verified on this box
(8x MI355X, 12-09/10):

| id | kernel | operator / split | result vs stock |
|---|---|---|---|
| attn_tp4_1L | `fused_kernel.hip` (HIP) | Muse Spark attention output: head norm + gate, o_proj, TP all-reduce, post norm, gated residual, pre-FFN norm, router; TP4, BF16 | 1 launch (from 9): 2.51x / 2.24x / 1.79x at 8 / 64 / 256 tokens; 1.90x at 64 with a bf16 link (stock-level error) |
| moe_ep4_1L | AITER FlyDSL MegaMoE, `kernels/mega_moe/` (Python DSL) | MegaMoE EP4: quant, dispatch, GEMM1, GEMM2, combine; 256 experts (64 per rank), top-6, hidden 7168, a8w4 | 1 launch (from 4): 1.35x at 64 tokens/rank (re-measured 1.358x, 8192 tokens 1.238x) |

The attention parts are the source's HIP code with its default-build branches, knobs removed and shape constants as
template parameters. The MoE kernel is FlyDSL, so its parts are HIP re-expressions of its default decode path (same
lane mapping, order, layouts and flags); the tests, not the source run, show the HIP is right. Each header's top comment
says what it does, its preconditions, its source lines (of the verified version of the kernel) and where it was
verified. `attn/README.md` covers the
attention parts.

| file | purpose | parameters | source | verified in |
|---|---|---|---|---|
| common/sync.h | per-CTA call epoch, agent / system / same-XCD-L2 flags with a trapping timeout, buffer resource, cache policies, vmcnt wait, XCC check | SPIN_TIMEOUT_TICKS | attn_tp4_1L 307-308, 342-444, 543-552, 1743 | attn_tp4_1L |
| common/link_format.h | a [rows][32] fp32 slice over xGMI as bf16, int8 + row scale, or int7 with the scale in nibbles (lossy) | F, AUX, MAXM | attn_tp4_1L 446-525 | attn_tp4_1L (int7 at 64/256, bf16 at 8 tokens) |
| common/slice_allreduce.h | in-kernel all-reduce of one 32-column slice per CTA across WORLD GPUs: reduce-scatter to the owner by pull, all-gather by pull | WORLD, G, RPT, F, MAXM | attn_tp4_1L 30-32, 962-967, 1031-1116, 1137-1268 | attn_tp4_1L (TP4) |
| moe/mx_quant_row.h | bf16 row -> fp8 e4m3fn + 1x32 E8M0 scales by one wave while copying it (bit-exact per_1x32_mx_quant) | HID, CM | moe_ep4_1L dispatch.py 266, 318-367 | moe_ep4_1L |
| moe/entry_ticket.h | CTA roles by arrival ticket; call epoch and parity slot from the ticket generation | - | moe_ep4_1L mega_moe_stage1.py 330-346, 357 | moe_ep4_1L |
| moe/dispatch_push.h | route push to every destination; dedup push of one fp8 row per (token, destination) with per-producer and per-source row flags | NPES, EPR, MTPR, K, HID, CM | moe_ep4_1L dispatch.py 370-500 | moe_ep4_1L |
| moe/dispatch_plan.h | destination plan from pushed routes in deterministic entry order (LDS, ballots); a consumer's early plan of its claimed m-tile; per-row producer waits | NPES, EPR, MTPR, K, TILE_M | moe_ep4_1L dispatch.py 517-886, mega_moe_stage1.py 808-824 | moe_ep4_1L |

Not extracted (tied to one operator or one owner layout): the attention kernel's per-XCD owner stats with epoch-tagged
values, its split-K and router-split variants; the MoE kernel's FP8 x FP4 GEMM1 / GEMM2 (aiter MXFP4
kernels), its work-claim queue and the combine.

Facts about composition, from the source kernels and the tests (more in `../../facts/gfx950.md`):
- **Grid:** 256 CTAs x 256 threads, one per CU, all co-resident; CTA b on XCD b & 7. The MoE kernel's decode grid ran
  2 CTAs per CU, roles by arrival ticket.
- **Per-XCD data:** the attention kernel builds one copy of its GEMM input per XCD (32 CTAs each) and keeps the router
  input of a k-slice on the XCD that produced it, so same-XCD L2 flags (st_l2 / spin_l2) suffice there.
- **Peer memory:** IPC buffers from hipExtMallocWithFlags(..., hipDeviceMallocUncached), each a fresh allocation; the
  MoE kernel's mori heap is uncached too. Peer-written data is stored write-through (cache policy 17 or 19).
- **Epochs:** flags hold the call epoch and only rise; parity buffers by epoch & 1; nothing is reset, so graph replay
  needs no host state.

Tests (`tests/`, MoE and common; `attn/tests/`, attention): each checks its part on gfx950 against a host model, most
bit for bit. Build `hipcc --offload-arch=gfx950 -O3 <test>.hip -o /tmp/<t>` (never `-o /dev/null` as root) and run it;
`tests/run_all.sh` builds and runs all of them. test_slice_allreduce and test_dispatch_plan need 4 GPUs (one process,
peer access); test_sync uses 2 when present.

| test | part(s) | what |
|---|---|---|
| test_sync.hip | common/sync.h | XCD placement, 3 epochs of same-XCD and cross-XCD hand-off with poisoned data, 200 GPU0 -> GPU1 peer rounds, clock rate, a spin that traps |
| test_link_format.hip | common/link_format.h | bf16 exact; int8 / int7 within half a step; int7 writes 32 B per row |
| test_slice_allreduce.hip | common/slice_allreduce.h | 4 GPUs, 256 CTAs each, M 64 / 256 / 8 / 64, bf16 bit-exact against a model of its rounding; int7 within its steps |
| test_mx_quant_row.hip | moe/mx_quant_row.h | fp8 and E8M0 bytes bit-exact; probe of the fp8 conversion |
| test_dispatch_plan.hip | moe/entry_ticket.h, dispatch_push.h, dispatch_plan.h | 4 GPUs, EP4 decode shape, two calls: rows, flags, plan, every early tile record and the bytes a consumer reads, bit-exact |

Status: every test passes on 8x MI355X (gfx950, ROCm 7.2), 12-16.
