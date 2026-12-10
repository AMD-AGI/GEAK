---
title: dependency graph, idle engines and resource partition for a fused operator
kind: technique
gens: [gfx942, gfx950]
regimes: [prefill, decode, both]
updated: 2026-12-01
sources:
  - https://github.com/mirage-project/mirage
  - GEAK kernel_workflow mode=mega runs, EP8 MoE on 8x MI355X (gfx950), 2026-09..2026-11
---

# dependency graph, idle engines, resource partition

Three separate questions; keep them separate in the analysis:
- **may** two pieces of work overlap (dependency, a property of the problem);
- **which engine is idle** when they could (occupancy, a property of the schedule);
- **who gets the CUs** once they do (partition, a decision you now own).

## 1. The tile-level task graph
- **A kernel is not a node.** Node = one output tile of one stage (the unit the producer already
  writes atomically). Partition by tile, not by the operator's semantic group (expert, head,
  sequence): a group has data-dependent size and its largest member becomes the tail.
- **Edge rule:** A → B iff A's output *region* overlaps B's input region. Overlap is per bytes, not
  per buffer; the pairs with no path between them are the parallelism the launch order destroys.
- **Operands with no producer** (next GEMM's weights, scales, descriptors, index tables) have no
  edge, so the graph never shows them. They can be loaded while the producer runs. Record
  `producer_independent_operands` per edge; `[]` is a valid answer.
- **Edge scope**, narrowest that suffices:

  | scope | needs | cost class |
  |---|---|---|
  | lane / register | nothing | free |
  | same workgroup | LDS store + barrier | ~tens of ns |
  | same device | release/acquire, agent scope | ~hundreds of ns; cross-XCD on MI300/MI355 |
  | cross rank | peer-visible store + polled flag, system scope | µs-class, measure it |

  A naive global-memory sync per edge has been measured at ≳1.2 µs; hundreds of fine edges make the
  kernel latency-bound unless something overlaps them.
- **Enforced by today:** `launch_boundary | barrier | fence/flag | none_needed`. The count of
  `launch_boundary` edges whose true scope is narrower than grid-wide is the size of the opportunity.
  A producer epilogue ending in a plain `buffer_store` publishes nothing; a consumer with no acquire
  waits on nothing. Such an edge must be **added** before it can be optimized, and adding costs.
- **Counter pairing** per edge: `whole` (one per stage; the multi-launch barrier, never a regression,
  the right default for unanalysed edges) · `tile` (1:1 tilings) · `tile_cover` (consumer waits on
  every intersecting producer tile) · `tile_reduce` (partial-sum fan-in). Counters cost atomics;
  price thousands of them against the window before refining.
- **Critical path and slack** from measured durations. Critical path ≤ e2e; a proposal claiming more
  than `e2e − critical_path` is wrong. Only zero-slack nodes are targets; predict where the critical
  path moves next.
- Shrink before scheduling: event fusion (same producer and consumer sets → one event),
  normalization (one counter per task), BFS linearization (a legal order, not an optimal one).
- Data-dependent shape (routing): keep the task set fixed and compute wait counts at run time from
  the routing tensor; admit tasks at run time only when whole branches can be empty.

## 2. Which engine is idle
1. **Counter-free bound from the timing trace:** per kernel, active CUs ≤ `min(grid_blocks ×
   blocks_per_CU, CUs)`, averaged by duration. A low bound is conclusive (one published example:
   43.7% of the device). Tiny grids on the critical path pin the device to their size.
2. **Per-pipe counters** (`rocprofv3 --pmc SQ_BUSY_CYCLES SQ_INSTS_VALU SQ_INSTS_MFMA SQ_WAIT_ANY
   SQ_LDS_IDX_ACTIVE SQ_LDS_BANK_CONFLICT`). SQ counters aggregate all shader engines: divide by CU
   count. Use the engine clock under load. On gfx950 the profiler's VGPR count is in units of 2
   (summary 128 = ISA `.vgpr_count` 256); cross-check against ISA metadata.
3. **Inter-kernel gap distribution** (median/max), which prices the launch-count argument.

| observation | class | what helps |
|---|---|---|
| one pipe ≥ ~80% | throughput-bound | less work on that pipe, or move it to an idle one |
| pipes low, `SQ_WAIT_ANY` high, gaps ~0 | latency-bound | more independent work in flight per wave: prefetch, software pipelining |
| pipes low, gaps large | launch-bound | fewer launches, graph capture |
| pipes low, occupancy maxed | not occupancy | stop adding waves |

Latency-bound kernels are routinely mis-fixed with occupancy: if every wave stalls on the same
dependency, more waves add stalled waves and take the registers software pipelining needs.

**The dependency is on the first read, not on the task.** A consumer's descriptor reads, barrier
init and weight/scale loads touch nothing the producer writes. A kernel boundary makes them
inexpressible early; in a fused form they run during the producer and only the activation load waits
(split loader: activation loader waits on readiness, weight loader runs ahead). This is a stronger
argument for fusion than launch overhead and survives a zero gap. Trace the weight pointer to a
module-resident tensor first.

**Charge the framework.** A persistent kernel has a fixed cost with no work in it (one published
case: 4.7 of 44.3 µs). Report fused time raw and minus framework; the fixed cost is why fused can
lose at small shapes and win at large ones.

**One resource shape for every role.** A fused kernel has one VGPR count, block size and LDS budget.
Measured on gfx950: unifying two MoE stages at the small shape gave the cheaper role the larger
role's 234 VGPR, dropping it from 3 to 2 waves/SIMD; LDS could be negotiated, registers could not.
Name the worst-fit role and price it; a fused kernel without that role, or a fused path gated to the
large bucket, is a valid design.

Every direction should name the pipe it fills, that pipe's measured utilization, and a claim bounded
by `min(pipe headroom, e2e − critical_path)`. Two directions on the same pipe are not additive.

## 3. Who gets the CUs
- **Specialization** at wave, workgroup, CU-role or rank level. For a symmetric multi-rank operator,
  ask whether a small, globally depended-upon, sync-heavy stage should run on one rank and broadcast:
  `duplicated_cost × ranks` vs `broadcast + idle`.
- **Fixed roles:** a persistent kernel's role split is fixed at launch. Size it for the phase with
  the least parallelism; an under-provisioned scheduler serializes everything.
- **Static vs dynamic:** static wins on uniform work; dynamic wins when task duration depends on data
  (routing, skew). Measured on gfx950: a work-stealing claim queue for a uniform sweep cost ~89 ns of
  e2e per claimed chunk (+0.30 ms at 8192 tokens); a static grid-strided split beat it. A single
  global queue is the first thing to stop scaling; shard it.
- **Wave quantization:** the last wave runs at `(blocks mod capacity)/capacity`. That tail is what
  fusion fixes when another stage's ready work fills it.
- **CTA-local phase pipeline, not a grid-wide sequence.** Give each CTA a shard of upstream and
  downstream queues; when its own upstream shard is empty it starts downstream items whose readiness
  is satisfied, without waiting for other shards. Invariants: sharded queue heads; "my shard is
  empty" is never evidence the grid drained; startup-role CTAs join the compute queues; each item
  waits on its own producer with an acquire; no global "stage done" barrier; the whole grid resident.
  The static `max(A/f, B/(1-f))` argument rejects a fixed CU split, not this schedule. A phase-by-phase
  kernel with cheap grid barriers is the other one-launch structure (fence-free barriers won on a gfx942
  attention block; per-phase counters won on a gfx950 one); keep both until their cost breakdowns decide.
- **Claim order is a tuning surface.** The persistent scheduler replaces the original grid's
  block→tile map and its cache reuse; group concurrent claims to share an operand slice, keep the map
  a bijection, and re-check on skewed routes (a reuse-friendly order can put all traffic on one link).
- **The floor is per engine, not a scalar.** Same-engine stages: the floor is the sum. Different
  binding engines: the prize is `serial − max_engine_floor`, captured only if the consumer really runs
  during the producer.
- State the **moving bottleneck** in every proposal: critical path through X now (N µs) → after the
  change through Y (M µs).

## Sources
- Mirage Persistent Kernel: tGraph edge rule, event fusion, normalization, BFS linearization.
- Public megakernel write-ups: active-CU bound, split loader, empty-framework cost, partition by tile;
  EventTensor-style data-dependent event updates. Numbers are other people's, quoted for shape.
- GEAK `mode=mega` EP8 MoE runs on gfx950: VGPR unification, work-stealing cost, claim order, CTA-local
  phase pipeline.
