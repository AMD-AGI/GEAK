# Structure and synchronization of a persistent layer kernel

## Classify the kernel first

| Layer class | How to recognise it | Consequence |
| --- | --- | --- |
| full, one launch | input norm → attention → FFN/MoE, both all-reduces inside, per-tile tags under one epoch | launch count is minimal; all gain is inside the launch |
| dual launch (front + tail) | front writes KV / key table, tail runs attention core, FFN/MoE, collectives; boundary is a device-level release | legitimate when one launch cannot hold both in VGPR/LDS or KV records must be visible across producers (DeepSeek-V4.1 K1/K2 on gfx950). Merging is a multi-round project |
| partial, from the attention output | framework keeps attention; kernel starts at o_proj / post-attention norm | attention levers do not apply; weights can still be issued at kernel start |
| multi-layer per launch | 2+ layers per launch | epoch once per launch; bound the depth by code size and compile time (Qwen3.8 verify: layer 0, 1..3, then groups of 4 = 13 launches) |

| Schedule inside the launch | Recognise | Consequence |
| --- | --- | --- |
| every workgroup runs every stage | grid = CU count, usually 256 threads (up to 512 registers per wave incl. AGPRs) | simple default; a stage that finishes unevenly delays every workgroup behind it |
| per-stage task tables | task i on workgroup `(base + i) mod grid`, per-stage bases; usually 512 threads (256 registers per wave) | fits stages whose task counts differ by ~10×; levers are bases, readers per token, XCD placement |
| two wave groups | 512 threads; a long-stream side (QKV, attention, gate/up) and a short side (norms, o_proj, router, down, all-reduce) | overlap inside a workgroup; halves registers per wave, splits LDS; sides talk only through tagged hand-offs |

Multi-row decode steps come in two designs: **rows as MFMA columns** (each shared weight tile loaded once for all
rows) and **workgroup groups per row** (each group re-reads dense weights; loses as rows grow unless the reads hit
the XCD's L2). A row's output must be bit-identical whatever row index it gets; padded rows (e.g. KV slot −1) exit
at once.

## One launch, in outline

```
seq      = epoch read from the control region            # same in every block; never a host step counter
deadline = device clock + tick budget from the host      # one per launch
for stage in order:
    for tile in tiles this block owns:
        wait(input tiles, tag == seq, deadline, site=port)   # on failure: skip dependent work
        compute; store hand-off data (coherent / write-through stores)
        publish(tile, tag = seq)                              # data first, tag last
all-reduce: partial[rank][seq & 1]; grid barrier; cross-rank barrier; fp32 sum in rank order
last block out: launch counter = seq
```

- **Epoch from the device.** Graph replay freezes host arguments, so every tag, barrier target and double-buffer
  half derives from a device epoch. Nothing is zeroed between steps; the launch counter also proves the kernel ran.
  Size the tag for the longest session (a 32-bit tag advanced per layer per step wraps after 2³² ÷ layers steps) or
  clear at a known point, and test the wrap. If several layer instances share a control region, the tag must
  identify the instance too (e.g. `step × L + layer + 1`).
- **Advance the epoch once per step**, not per layer: a per-layer completion counter showed up as an ~8% layer gap,
  ~3% after the change.
- **Control region per rank**: uncached device memory exported over IPC; every multi-writer slot on its own 128-byte
  line; header, sticky error word, epoch, per-rank slots, one release word per XCD, barrier counters, mailboxes.
  Create it once, outside capture, collectively on every rank.
- **Tagged mailboxes**: one 64-bit store holding a 32-bit payload and the tag. Poll only the tiles you consume, in
  bulk (all threads poll their tiles, then one block barrier; ~30× cheaper than tile by tile in one measurement).
  A mailbox belongs to its destination: hand a value to a peer by publishing into the peer's region.
- **Bounded waits and a sticky error word.** Every cross-block or cross-rank wait has a deadline; on expiry set the
  error word (cause, site, rank) locally and on every peer, then stop dependent work. Never a bare spin around a
  plain load. The host reads the word only off the hot path (a per-step host read breaks capture). Give each hand-off
  port its own site id; after a timeout look first at the **producer of the most upstream port** not carrying this
  launch's tag — the word often names a downstream waiter.
- **Stage scratch and task flags** (split-K attention, cross-block MoE reductions): flag := epoch after the data.
  No-deadlock rule: tasks run in increasing number on resident blocks, so a task may wait only for smaller task
  numbers; the merger is the highest-numbered task of its group.

## In-kernel all-reduce and peer memory

- Each rank's partial buffer is uncached, IPC-shared and double-buffered by epoch parity. Sum in **fp32 in rank
  order** on every rank → bit-identical ranks (measured bit-identical to the framework's collective on 2 ranks).
  Match the native rounding of the stored sum (AITER's custom all-reduce truncates the bf16 sum on gfx942).
- Fuse it into neighbours: GEMV epilogues store partials directly; each workgroup reduces only the slice it consumes
  next (reduce-scatter style); residual add and the next RMSNorm happen in the reduce epilogue, combining
  sum-of-squares slices in slice order, never arrival order.
- **Real bugs**: slot capacity must be (largest width sharing the buffer) × hidden for every width, or halves of
  different widths overlap; a peer must address the buffer as opened allocation base + offset (the caching
  allocator sub-allocates), or the reduce reads other memory silently.
- Peer base addresses loaded from memory are per-lane: `readfirstlane` both halves into SGPRs, or every peer access
  becomes a waterfall loop.

## Memory scope and ordering

| Edge | Scope | Note |
| --- | --- | --- |
| same workgroup | LDS + workgroup barrier | barrier waits only on LDS (`lgkmcnt`), see below |
| CTAs of one GPU | agent/device scope | do not escalate to system scope because the GPU has XCDs |
| different GPUs | system scope, peer-visible symmetric storage | uncached peer buffers |

- A wait is a relaxed load; pair it with an **acquire** before consuming guarded data ("works at bs=128, garbage
  at bs=8192").
- **gfx942 cheap hand-offs (measured)**: ordinary release/acquire emit a cache write-back/invalidate per call and
  serialize across 304 blocks inside each XCD. Publish = drain own stores, block barrier, relaxed tag store; wait =
  poll only. Layer overhead floor fell ~13×; publish ~30×, wait ~50×, grid barrier ~20× cheaper. Price: hand-off data
  must use coherent (`sc1`) loads/stores — a plain load after the wait returned stale data almost every time.
- **gfx950 lowering (read from ISA)**:

| Source | gfx950 emits | Trap |
| --- | --- | --- |
| workgroup `barrier()` | `s_waitcnt lgkmcnt(0); s_barrier` | does **not** drain `vmcnt`: other waves' `buffer_store`s are still in flight |
| `fence_agent_release` | `buffer_wbl2 sc1` | a cross-XCD L2 write-back, once per tile per block |
| system acquire | `buffer_inv sc0 sc1` | must be on the consumer |
| non-temporal load | `nt` bit | orders nothing |

  Correct publish: agent release on **every** wave before the barrier, then one counter bump —
  `buffer_wbl2 sc1; s_waitcnt vmcnt(0); s_barrier; global_atomic_add`. The broken form passes replay 1 (buffers
  zeroed, identical inputs) and fails on replay 2 with the previous generation's data.
- **Write-through instead of per-block release fences**: mark payload stores write-through (gfx95x buffer cache bits
  `sc0=1, nt=2, sc1=16`; write-through = `17`), then `s_waitcnt vmcnt(0)` before the completion atomic. A per-block
  `fence_system_release` over ~200 blocks measured +0.411 ms.
- **A wait the compiler may move is not a wait.** `const`/`__restrict__` on a buffer another block writes lets the
  compiler hoist the load above the spin; on warm replay the stale data is nearly right and passes tolerance. Grep
  for these after every fusion and confirm in the ISA that dependent loads follow the wait.
- A `tid == 0` atomic publish at a loop **tail** can be folded into the loop-exit mask and fault; publish at the head
  of the next iteration, and the last tile in the drain.
- Bulk loads in flight delay a poll's result under in-order `vmcnt`: issue polls before bulk loads or poll from a
  separate wave. Ballots right after a divergent spin can be miscompiled: barrier between them.

## Residency, acyclicity, counters

- **Every participant index must be resident**: role tickets, grid barriers and counters wait on blocks that must be
  co-resident. Size the grid from the compiled binary's measured occupancy (VGPR, LDS) and assert it per width; a
  participant count legal at one size can hang at another. At 512 threads and ~160 KB LDS gfx950 holds 1 workgroup
  per CU: at most 256 resident blocks. Count residency per XCD where waits are XCD-local.
- **Acyclic roles**: work the workers gate on must finish before the coordinator reaches its coordination point.
- **Reset-free counters**: never clear an arrival counter between generations; raise the target by the per-generation
  increment. Every producer bumps exactly once per generation; a data-dependent bump count passes once and hangs
  later. Don't key a generation on a counter that also counts launches that publish nothing.
- **Same path on every rank, every step**: a rank that falls back to the native layer while others launch hangs all
  of them until the deadline.
- **Graph capture**: fixed device addresses for every buffer; per-call addresses (KV cache, metadata) are arguments
  re-read each call. A host-toggled parity index is frozen at capture — double-buffer peer buffers with a device
  epoch.

## Compile caches

FlyDSL keys its compile cache on the launcher's source and scalar closure values, not on helper modules. After
editing a runtime or stage helper, put a digest of the sources in the kernel name or clear the cache, or you measure
the old kernel. Each decode width is its own build. See [measure and debug](measure_and_debug.md#ab-arms-must-be-two-binaries).
