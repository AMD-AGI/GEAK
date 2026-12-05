# megakernel_mi300x — a verified one-launch multi-rank kernel on MI300X (optional reference)

Use this when you write a persistent kernel that does a whole multi-rank operator in one launch per rank on gfx942.
It is a reference from a DIFFERENT operator (an EP=8 fp8 MoE layer), not an answer for yours: take the mechanisms,
not the math. Nothing here is required; read only what you need.

## Files
- `ref_ep_moe_mega.hip` — the whole EP8 MoE layer as ONE persistent kernel per rank (route + fp8 quant + P2P
  dispatch + grouped fp8 GEMM1/SiLU/GEMM2 + P2P combine + reduce). Correct under the task's UT (eager and 256
  CUDA-graph replays), 1 launch per call per rank; tuned from a first correct version at 0.59x of the stock
  8-kernel path to 1.52x over about eleven hours.
- `ref_ep_moe_region.py` — how it is built (torch cpp_extension `load`, `-mllvm -amdgpu-mfma-vgpr-form`), how its
  cross-rank buffers are placed on a symmetric heap (mori shmem), and how it is launched graph-capturably.
- `xgmi_sync.h` — release/acquire, flag, counter and out-of-range-load helpers for uncached P2P memory and
  intra-kernel workgroup handoff on gfx942, with the measured cost of each choice in its comments.

## Mechanisms in the reference (search the .hip for the names)
1. **Monotone epochs instead of resets.** Every flag and counter only grows; a block's epoch is its launch count
   (`st`). Waits compare against `epoch * expected` (wrap-safe). Nothing is zeroed between calls, so the kernel is
   CUDA-graph replay safe with no host sync and no memset launch.
2. **Static receive slots, producer pushes.** Each rank writes its rows straight into the owner's
   `[parity][src][row]` slot on the peer's symmetric heap, then publishes a per-row flag; parity alternates with the
   epoch so a fast rank never overwrites a slot the slow rank is still reading.
3. **XCD-local joins, not grid barriers.** Work items are mapped so a phase only waits on blocks of its own XCD
   (`b % 8 == xcd`), with agent-scope counters per XCD (`sync`), instead of a grid-wide barrier.
4. **Cheap release/acquire.** Release = `s_waitcnt vmcnt(0)` after the payload stores (a full system release
   fence cost +11 us per call on the MoE); acquire = `buffer_inv sc0; s_waitcnt vmcnt(0)` after the flag poll.
   Poll a few flags in parallel (lanes < 8) with `s_sleep`, then ballot.
5. **Epilogue pushes.** The last compute phase writes its partial results directly into the consumer's slot
   (P2P store) and flags it, so the reduction reads local memory.
6. **Phase timestamps.** `TS(i)` records `s_memrealtime` per block per phase into an optional buffer; that is how
   the time per phase and the waiting between phases were found without a profiler.
7. **Buffer loads with an out-of-range offset** return 0 at no memory cost (see `mkrs`/`OOB_OFF`), which removes
   bounds branches from tile loops.

## Pitfalls met while building it
- A grid sync or a system-scope fence per tile costs tens of microseconds; one per phase is the budget.
- Flags on cacheable memory read stale across XCDs: use uncached/system-scope accesses for cross-XCD and P2P flags.
- Occupancy: one block per CU (304) persistent; more blocks than CUs deadlocks a spin-wait.
