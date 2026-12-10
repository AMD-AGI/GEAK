---
title: synchronization and liveness in a persistent multi-rank kernel (gfx950 lowerings, gfx942 fence costs)
kind: technique
gens: [gfx942, gfx950]
regimes: [prefill, decode, both]
updated: 2026-12-01
sources:
  - https://llvm.org/docs/AMDGPUUsage.html#memory-model
  - GEAK kernel_workflow mode=mega runs, EP8 MoE on 8x MI355X (gfx950), 2026-09..2026-11
---

# synchronization and liveness in a persistent multi-rank kernel

These are **prerequisites, not options**: get them wrong and the fused kernel hangs or reads stale
data instead of running slowly. Lowerings below were read from emitted gfx950 ISA; a compiler update
can change them, so re-dump before relying on one.

## Readiness edges
- **Per-item readiness instead of a whole-phase join.** An all-rank barrier makes every consumer pay
  the max over all producers, which is where load skew shows. Publish per destination item
  (token/tile) and wait only on what you read.
- **But price the publication first.** On an 8-XCD part a per-item system-scope atomic or release
  lowers to a cross-die writeback. Measured on gfx950: `fence_system_release` per block over ~200 blocks
  cost **+0.411 ms**, more than the wait it removed. Rank per-item readiness first only if the exposed
  wait exceeds the publication cost at the scope you actually need; otherwise the gain is in the CU
  partition and launch structure (`[[optimization/multi_gpu_fusion/dependency_and_resources.md]]`).
- **Removing a barrier needs buffering.** A single-buffered staging buffer is why the barrier existed
  (it stops iteration N+1 overwriting rows N has not consumed). Use parity double-buffering or per-slot
  completion counters first, or the kernel is correct once and wrong in a loop.
- Keep the old barrier behind a compile-time fallback switch: an honest control and an escape hatch.

## On gfx942 (MI300X): the fence is the cost, not the barrier
- `__threadfence()` at agent or system scope lowers to `buffer_wbl2` (+ `buffer_inv`): a whole-L2 writeback /
  invalidate. Four grid barriers with a fence per workgroup were 29% of an attention call at 64 tokens; one fence per
  XCD (the last workgroup of each) cut that by 35%, and write-through (sc1) or uncached stores + `vmcnt(0)` before the
  flag store need none.
- Spinning with acquire loads made the call ~2x slower (each acquire invalidates L2): spin relaxed, acquire once.
- With these, a device-wide barrier is cheap and a phase-by-phase persistent kernel is a valid one-launch structure.
  Measured in GEAK mode=mega runs on MI300X (attention TP4, EP8 MoE), 2026-12.

## Scope
| edge | scope |
|---|---|
| CTA → CTA on one GPU | **agent** scope; do not escalate to system because the GPU has several XCDs |
| GPU → peer GPU | **system** scope, peer-visible symmetric storage |

- A wait is a relaxed load and does not invalidate L1: pair every wait with an **acquire** before
  reading the guarded data. Missing acquires are the classic "correct at bs=128, garbage at 8192".
- Cheaper publish than a per-block release fence: mark payload and scale stores **write-through**
  (gfx95x buffer cache-policy bits `bit0=sc0, bit1=nt, bit4=sc1`; write-through = `sc0|sc1 = 17`),
  `s_waitcnt vmcnt(0)`, then the completion atomic. Measured cheaper than the fence on the same edge.
  Check for an existing `out_cache_modifier`-style hook first.

## What gfx950 emits (measured on MI355X)
| source | ISA | trap |
|---|---|---|
| workgroup barrier | `s_waitcnt lgkmcnt(0); s_barrier` | does **not** drain `vmcnt`: other waves' `buffer_store`s are still in flight |
| agent-scope release | `buffer_wbl2 sc1` | a cross-XCD L2 writeback, executed per output tile per block |
| system-scope acquire | `buffer_inv sc0 sc1` | must be on the consumer side |
| non-temporal load/store | `nt` bit | orders nothing |

- **Publish bug:** "every wave stores, barrier, thread 0 bumps the counter" orders nothing. Correct
  shape: agent-scope release on every wave, then barrier, then one atomic under an exec mask
  (`buffer_wbl2 sc1; s_waitcnt vmcnt(0); s_barrier` on all threads, then one `global_atomic_add`).
  Then check the consumer: acquire present, no load of the produced region hoisted above the wait, and
  the flag's clear cannot land after the producer's increment (that is a hang).
- **Publish at the head of the next iteration, not at the loop tail.** A `tid == 0` atomic at the tail
  was folded into the loop-exit mask and faulted (illegal access, not a wrong answer). Publish the last
  tile explicitly in the drain. This was hit twice by different engineers on independent kernels.
- **Keep atomics out of the hot loop.** An atomic RMW in the main loop or its tail shifts register
  allocation for the whole kernel: a slowdown or a deterministic fault far from the edit.

## The compiler may move your wait
- Do not put `const` / `__restrict__` (or a DSL's equivalent aliasing promise) on a pointer whose
  contents another block of the same kernel writes. Measured case: the compiler hoisted the load above
  the readiness spin and read the previous replay's data, which was nearly right and passed tolerance.
- Verify ordering in the **ISA**: dependent loads after the spin, the `s_waitcnt`/acquire between.
- Test with **poisoned inputs** (NaN/sentinel in the produced buffer before launch, repeated replay).
  Real inputs cannot detect a hoisted load.

## Residency, acyclicity, counters
- **Every participant index must be resident.** Roles assigned by arrival ticket; a block waiting on a
  non-resident ticket deadlocks the grid. Measured: a stage at 1 WG/CU had exactly tickets
  `0..num_cu-1` resident; one off-by-one pushed a share to ticket `num_cu` → hang on all 8 GPUs.
  Resident count depends on VGPR/LDS and per-bucket grid size, so a legal count at one size hangs at
  another: derive it, assert it, count it per XCD where the hardware schedules per XCD. A
  512-thread / 159744 B block on a 256-CU MI355X allows at most 256 resident blocks; a wait still
  targeting the pre-fusion block count hangs.
- **The coordinator must owe the workers nothing.** If the plan-owner block also holds a share the
  workers wait on, scheduled after its coordination point, the cycle hangs at every size. Move that
  work before the coordination point. Tell: forcing a target the workers alone can satisfy passes.
- **Reset-free counters.** Never clear an arrival counter between generations (the clear races the
  next generation). Let it rise monotonically and raise the target per generation
  (`generation × expected`); every producer bumps exactly once per generation, independent of data
  and tiling. If a clear is unavoidable, the ticket-0 block does it before publishing the epoch gate.
  Do not key a generation on a counter that variants without the publishing role also bump.
- **A publish spanning several blocks** needs the consumer to expect every block's arrival (e.g.
  `topk × num_n_blocks`), not one per item.

## Graph capture and replay
- A host-toggled parity index is **frozen at capture**: host-side buffer swapping is a no-op under a
  replayed graph. Use a device-side epoch/parity that advances in the kernel.
- Replay 1 can pass because buffers were zeroed at allocation and inputs are identical; replay 2
  reads the previous generation. Accept only after N replays, and compare the first call after an
  input change with a repeated call: stale per-launch metadata shows only on the first.
- Host readback (device sync, `.item()`, print) is illegal during capture; guard any in-kernel meter
  readback with `is_current_stream_capturing()` and validate meters eagerly.

## Sources
- LLVM AMDGPU memory model: scope semantics and release/acquire lowering on GFX9.4/GFX9.5.
- GEAK `mode=mega` EP8 MoE runs on 8x MI355X (gfx950): every measured cost, ISA lowering and hang above
  was found by dumping ISA or bisecting a fused candidate.
