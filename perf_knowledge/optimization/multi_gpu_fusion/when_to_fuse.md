---
title: when a multi-GPU fusion pays (preconditions, cheaper levers, wrong-reason acceptance)
kind: technique
gens: [gfx942, gfx950]
regimes: [prefill, decode, both]
updated: 2026-12-01
sources:
  - GEAK kernel_workflow mode=mega runs, EP8 MoE on 8x MI355X (gfx950), 2026-09..2026-11
  - https://github.com/mirage-project/mirage
---

# when a multi-GPU fusion pays

## TL;DR
A persistent/fused form buys one thing the multi-launch form cannot: **a consumer starts on part of
a producer's output before the producer finishes**, and the far side of a kernel boundary (weight
loads, descriptors) can be in flight early. Fewer launches, warm caches and fewer host calls are
cheaper to get by other means. "Do not fuse" must stay a reachable conclusion.

## The three conditions (check per edge, not per operator)
1. **Partial handover exists.** If the consumer's first operation on the producer's output is a
   reduction over an axis the producer partitions (softmax/norm over the full vector, a dot over the
   full contraction), there is no partial result and no window. Check statically, first; it fails
   often. One published profile of an open-source decode megakernel found 1 of 6 operator pairs
   admitted a partial start, covering 28% of that producer.
2. **The consumer has idle hardware while the producer runs.** Model each stage as a demand vector
   over MFMA/VALU issue, VMEM/LDS issue, HBM and the interconnect. Two throughput-bound GEMMs on the
   same engine split statically as `max(A/f, B/(1-f))`, minimized at `A+B`: the serial time. A
   shader-issued P2P `buffer_store` is not a free DMA: it costs resident waves, issue slots and VMEM.
3. **The producer takes more than one wave.** `waves = ceil(blocks / (CUs × blocks_per_CU))`. At 1
   wave the first tile is ready when the whole producer is; the window is ~0. With N waves the window
   is at most `(N-1)/N × producer_us`. Compare that to the per-edge sync cost before designing.

Record per edge: handover yes/no and why; measured headroom; waves and window; sync cost; verdict
`PAYS / DOES NOT PAY / UNKNOWN (which measurement settles it)`.

## Remove a wait, not a launch
- Measured on gfx950 EP8: folding a 0.9 µs quantization pass into the persistent kernel behind an
  in-kernel join cost **+1.0 to +65 µs** (worst on skewed routes): a hardware load-balanced kernel
  boundary was replaced by a software max-of-N over few, unevenly dispatched blocks.
- Captured-graph bubbles between adjacent kernels are ~0.3 µs; launch + teardown ~1.3 µs captured.
  "We remove N boundaries" is worth about N × 0.3 µs.
- The rule runs both ways: **a small inter-kernel gap is not grounds to reject a fusion.** On the
  same operator the gap was 0.2% of e2e while the exposed cross-rank wait was hundreds of µs at
  rank-max p95. Decide with:
  - a **no-payload control** (same compute, peer stores removed): the delta bounds what hiding the
    transfer can recover;
  - an **instrumented wait** (in-kernel counter around the peer wait, rank-max p95, ≥20 replays),
    uniform vs skewed route. A wait that grows under skew while bytes stay flat is serialization
    (scheduling), not transfer.
  - Only if both are ~0 is "no fusion win" the conclusion. Write the number that drove it.
- **Launch count is not an objective.** A one-launch milestone built for its own sake on a phase
  worth 0.6% of e2e measured slower on all four guards and was withdrawn. Ask who the natural producer
  of the data is: a cast belongs in the producer's epilogue, not in the consumer megakernel. When a
  reference design is cited, name the mechanism copied; fast GEMM libraries take pre-quantized input
  and keep dispatch/combine outside.

## Fuse or tune: what the measurements said (MI355X / MI300X, six operators)
- Compare the **best** of each path: fusion first tunes its members, then fuses, so "fused" is compared with "each
  member tuned", never with today's kernels.
- **The fused structure alone never gained more than ~5%**, and three of six were slower (0.32-0.84x) until stage
  parity was restored. With in-kernel work after fusion all six beat the tuned production path (1.05x-1.50x), and
  most of the gain came from that in-kernel work (MegaMoE 67-77%, attention-output ~97%).
- Decide with **G - L**: G = what only fusion can add (removed waits and HBM round trips, overlap), L = what fusion
  costs (one resource shape for every stage, grid fill, lost per-stage tuning). Measure G with a no-payload control
  and several M; read L from metadata and stage-parity arms.
- **Fixed rules predicted badly**: decisions frozen in advance from such estimates were right in 2 of 7 regions,
  against 57-62% for agents that measured as they went. Use the rules to order the tries, not to skip them.

## The cheaper-lever ladder (stop at the first rung that closes the measured gap)
1. Remove work (algorithm, layout, padding, precision).
2. Fuse adjacent kernels that share operands.
3. Run independent branches concurrently (streams/queues).
4. Graph capture.
5. Dependent-launch overlap. NVIDIA has PDL (~0.5–2 µs per edge); **ROCm has no direct
   equivalent**, which is a legitimate argument for fusion on AMD, but make it explicitly.
6. Persistent / fused form, only for edges that pass the three conditions.

Public calibration (other hardware): restructuring a chain as a branching DAG (rung 3) beat
dependent launch on the original chain (65.5 → 49.2 vs 59.4 µs); a decode step as one megakernel led
captured graphs + dependent launch by ~2.7% (983 vs 1010 µs). On-GPU dynamic scheduling of regular
dense work ran 0.82–0.89x. Rungs 2–5 typically reach 90–95% of an ideal megakernel; a fused proposal
spends most of the risk on the last 5–10%. Say so.

Run the ladder as an ablation when you can (`T0` baseline … `T5` fused) and report what each rung
bought; `T4 → T5` is what the fused kernel itself is worth.

## Where a well-tuned distributed operator's gain actually comes from
- Gains track **how much exposed wait there was to absorb**. The guard with the most exposed wait
  should gain most; if not, something else moved the number.
- Small sizes sit near the noise floor; single pairs can read negative.
- A skewed route can gain less than a uniform one: under skew the bottleneck becomes the overloaded
  producer, which overlap cannot shorten (that needs a different tile→block mapping).
- Expect a few % to ~20% rank-max on a well-tuned operator (see the case study). A result far outside
  that is first a measurement or attribution fault: check the path marker, the denominator, and that
  both arms ran in the same rep.

## Three ways a fused result gets accepted for the wrong reason
1. **A whole-grid-join arm has no overlap.** "All blocks finish A, grid barrier, then B" keeps the
   multi-launch order, so its gain is never evidence of overlap. As a structure it is judged by its own
   costs (the barrier's fences, one VGPR/LDS budget sized by the larger role): on gfx950 EP8 MoE the
   join version won on imbalanced routes and lost on balanced ones; on a gfx942 attention block a
   fence-free barrier version was the fastest one-launch structure. Do not drop it on its first number.
2. **Attribute before claiming a mechanism.** A grid join can act as an unintended cross-rank
   synchronizer that shortens a downstream peer wait. Real, maybe shippable, but not overlap. Toggle
   only the fusion flag on the same tree (A,B,A,B) to attribute; comparing to the frozen baseline also
   credits every other change on the branch. A gain present with fusion off is kernel efficiency.
3. **A route gate resolved once and cached is not shippable.** Under graph capture the first batch
   would pick the path forever. Shippable form: one captured graph per path plus a host-side
   per-batch rule known at call time.

## Building a fusion in stages
Producer readiness → consumer wait → one launch: only the last step can be faster. Earlier steps add
signalling and buffers with nothing to hand work to.
- **Enabling step**: judged on function (compiles, path marker on every rank, correct, replay-safe);
  its timing is a cost against a declared budget, never grounds to drop it. Keep it in the tree.
- **Terminal step**: judged on speed against the **pre-chain** baseline, not the tree the
  prerequisites already slowed.
- A prerequisite is a debt: close the chain or revert it and say why. A half-built chain left in place
  is worse than none.

## Sources
- GEAK `mode=mega` EP8 MoE runs on 8x MI355X (gfx950), 2026-09..2026-11: ingress-join, one-launch
  milestone, gap-vs-wait and staged-fusion results.
- Public megakernel analyses and replications (decode-step megakernel vs captured graphs + dependent
  launch; DAG restructuring vs dependent launch; dynamic vs static on-GPU scheduling). Numbers are
  other people's, on other hardware, quoted as order-of-magnitude calibration.
- Mirage Persistent Kernel: task-graph formulation used for "edge" above.
