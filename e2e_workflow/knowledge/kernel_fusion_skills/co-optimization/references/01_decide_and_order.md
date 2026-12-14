# 01 — Decide what to fuse, and in what order to fuse and optimize

## 1. What fusion can buy

Only one thing a multi-launch form cannot: a consumer may start on *part* of the producer's output
before the producer finishes, and work across the boundary becomes *expressible* during the producer
(prefetch, prologue, descriptor setup). Fewer launches, warm caches, no weight re-load are cheaper by
other means. Fusion removes **waiting** (launch gaps, partial-wave tails, grid joins, cross-rank
barriers), never **work**; claim order, chunking, resource shape and codegen move the work's cost
either way, so plan kernel optimization together with the fusion.

## 2. The three-condition test, per edge

A fine-grained producer->consumer edge pays only if all three hold:
1. **Partial handover exists.** If the consumer's first op on the producer output reduces over an
   axis the producer partitions (full-row norm/softmax, full-K dot, accumulate-before-final), there
   is no partial readiness. Static check, no GPU.
2. **The consumer's binding engines have headroom while the producer runs** (demand vector over
   MFMA/VALU issue, VMEM/LDS issue, HBM, interconnect). Two throughput-bound GEMMs on one engine with
   a static `f/(1-f)` CU split take `max(A/f, B/(1-f)) >= A+B`. This rejects a permanent role split,
   not a phase-staggered CTA pipeline (tail fill, downstream VMEM/P2P/epilogue overlap). A
   shader-issued P2P store is not free DMA (waves, issue slots, VMEM, registers).
3. **The producer runs more than one wave.** `waves = ceil(blocks / (CUs x blocks_per_CU))`; one wave
   => window ~0; window <= `(waves-1)/waves x producer_us`. Compare with per-edge sync cost x edges.

Expect few edges to pass (megakernel decode layer: 1 of 6 pairs, covering 28% of the producer).
**An edge that fails may still be worth fusing for a kernel-level reason** (usually the 1+1>2 source):
consumer's producer-independent operands (weights, scales, descriptors, index tables) loaded during
the producer (holds even at 0 inter-kernel gap); output kept on-chip / same-XCD L2 (no HBM round
trip, no wide fence); the last partial wave filled with another stage's ready work; a claim order
that gives cross-stage reuse. Write the reason down; "fewer launches" alone does not count.

## 3. The cheaper-lever ladder (stop at the first rung that closes the gap)

0. Baseline = production path serving today (tuned library kernels, graph on); Qwen3 MoE read 1.25x
   vs a scratch chain, 1.05x vs tuned aiter. Buckets come from the recipe's batch distribution (`07`).
1. Remove work (algorithm, layout, redundant materialization, precision). Balance ragged work across
   CTAs and ranks (`02` B11-B12): token-balanced attention alone gave 1.22x on the Muse layer with 8
   launches; rank balance was the largest Muse MoE lever.
2. Fuse adjacent kernels sharing operands (no dependency machinery).
3. Run independent branches concurrently.
4. Graph capture (~300 ns residual per node). On MI355X serving, captured kernels ran back-to-back
   (~8 µs per replay only); a launch model predicted ~18.5 µs saved, removing 7 launches gave ~1 µs.
   That measurement is of a graph-replayed step. A step kind the deployment runs eager (commonly
   prefill/extend chunks) is not covered by it: if its trace shows idle gaps between kernels, the GPU
   waits on host dispatch and a removed launch saves the measured gap (`fusion-analysis` Estimation);
   capturing that step is the cheaper lever when the deployment allows it.
5. Overlap dependent consumers without persistence (PDL on NVIDIA; ROCm lacks it — a legitimate,
   explicit argument for fusion on AMD).
6. Persistent / megakernel, only for edges passing §2 or carrying a §2 kernel-level reason.

Public calibration: adjacent fusion + concurrent branches + dependent launch reach 90-95% of an ideal
megakernel; restructuring the DAG beat fine-grained sync on the old structure (49.2 vs 59.4 µs);
on-GPU dynamic scheduling lost on regular dense work (0.82-0.89x); compiler tiles in a fused kernel
often lose to tuned library kernels (charged to the fusion).

## 4. Ordering fusion and kernel optimization

### 4.1 The order that worked
1. Tune each stage standalone per bucket (parity bar), kept in a selector the fused path can call.
2. Fused skeleton, correctness first, unproven edges `whole`, tuned bucket configs; a coarse barrier
   before the final reduction/combine is allowed.
3. Parity pass: stage-meter busy vs standalone; fix every slower stage.
4. Fusion-only levers: cross-stage prefetch, fence-free local handoff, tail fill, third queue,
   skew-gated preemption, deferred publication.
5. Re-tune constants per bucket; sweep interacting constants together.
6. Attribute with the same tree's fusion-off control.

### 4.2 Why not "optimize standalone to the end, then fuse"
The fused scheduler discards standalone persistence/spatial remap/grid-mapping reuse (recreate it
with the claim order); one resource shape means a stage using all registers can force the whole
kernel to 1 WG/CU; standalone-tuned constants are wrong for the fused structure.

### 4.3 Why not "fuse everything first, optimize later"
Fusion alone is small (0.2 of 4.7 ms at 8192); one expensive construct erases it and a speed gate
rejects the intermediate before the paying levers exist. Judge **enabling steps** on function
(compiles, path marker, correct, 1000 replays) and only the **terminal step** on speed vs the
pre-chain baseline. Overlap machinery before parity optimizes the wrong quantity. First skeletons
read 0.32x-1.05x across six operators (three below 1.0x: grid barriers, compiler core replacing a
tuned core, system-scope handshakes). Budget ~15 directions for one launch -> parity -> readiness
edges -> levers (12 were not enough).

### 4.4 Structural levers vs tuned constants
Structural = switch (stage order, boundary, queue, handoff protocol). Constant = number (tile, waves,
chunk, group size, prefetch depth, reducer count). Only structural on/off is an env switch; derive
constants per bucket in the selector and self-degrade them by budget (LDS, residency).

### 4.5 Keep tuned production stages outside unless they fit
A stage production runs at the floor with a tuned library kernel (Muse MoE experts ~91% of HBM) stays
a separate launch; rewriting to fuse lost 5-10% (FlyDSL) or ran at 13-19% of HBM (Triton skinny fp8).
Fuse the front and tail around it and state the share of the block left to win.

## 5. Regimes: one structure per regime, then integrate

Per guard compute rows per expert/group, bytes read once, FLOPs, cross-rank bytes; the largest lower
bound binds; a baseline far above every bound means fixed costs dominate.

| regime | binding | lever family |
|---|---|---|
| fixed-cost / latency (tiny batch) | launches, handshakes, flag round trips | one launch, skip empty work, fewest round trips, no grid barrier |
| weight streaming (few rows per expert) | HBM read of all weights | read every byte once, contiguous per-WG chunks, nontemporal loads, overlap only through required bytes, single persistent kernel |
| compute + communication (large batch) | MFMA and interconnect | two-launch pipeline, stripe readiness, claim order for reuse, combine as third queue, skew preemption |

MegaMoE EP8: single-kernel recipe 1.17-1.19x at 64 tok/rank, fails at 128/256; two-launch loses at
64/128 (0.90/0.877x), wins from 256 (1.035x .. 1.22x at 8192); boundary ~200 tok/rank. A run sharing
one structure across regimes held its small bucket within ~1% for 13 rounds. One run per regime,
then a dispatch rule on call-time quantities only, verified by a switch test (interleaved sizes,
graph and eager, ragged ranks).

## 6. Concurrency creates an allocation problem
Every proposal states: current critical path X (N µs), expected N', **the next critical path Y** and
its bound. Two levers filling the same pipe are not additive. Static scheduling wins on regular work,
dynamic on data-dependent (skewed) work; a static schedule built from averages collapses on skew.
