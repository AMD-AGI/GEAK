# When a persistent fused kernel pays — and when it does not

Fusing into a persistent kernel buys one thing a multi-launch form cannot have: a consumer may start on **part**
of a producer's output before the producer finishes, and the producer-independent prologue (weights, scales,
descriptors) of the next stage can run during the current one. Fewer launches, warm caches and kept-on-chip
intermediates are real too, but cheaper mechanisms often get most of them.

## Three conditions per edge

Evaluate per producer → consumer edge, not per operator:

1. **Partial hand-off exists.** If the consumer's first operation is a reduction over an axis the producer
   partitions (a norm over the full hidden vector, a softmax, a full-K dot product), the last tile is what it needs
   and partial readiness is worth nothing. Check this first, statically. In one published profile of a 1B decode
   megakernel only 1 of 6 operator pairs admitted a partial start (QKV → attention per KV head), covering 28% of the
   producer.
2. **The consumer's engines are idle while the producer runs.** Model each stage as a demand vector over
   MFMA/VALU, VMEM/LDS issue, HBM and interconnect. Two stages bound by the same engine split statically finish in
   `max(A/f, B/(1−f)) ≥ A+B` — no gain from a fixed CU split (a phase-staggered CTA pipeline can still fill tails;
   see [distributed fusion](distributed_fusion.md)). Shader-issued P2P stores are not free DMA.
3. **The producer runs more than one wave.** `waves = ceil(blocks / (CUs × blocks_per_CU))`. With 1 wave the first
   tile is ready when the whole producer is; the window is ~0. The window is at most `(waves−1)/waves` of the
   producer's time. Compare it with the per-edge sync cost before building.

The tile-level task graph is the tool: nodes are output tiles, an edge exists iff the producer's output **region**
overlaps the consumer's input region, each edge records its scope (register / LDS / same-XCD L2 / cross-XCD /
cross-rank) and what enforces it today (`launch_boundary`, `barrier`, `flag`, or a false edge). The number of
`launch_boundary` edges whose real scope is narrower than grid-wide is the opportunity. Also list the operands no
edge carries (next stage's weights, scales, index tables): they depend on nothing and can be loaded early without
any flag.

## The cheaper-lever ladder

Stop at the first rung that closes the measured gap:

1. Remove work (layout, precision, redundant compute).
2. Fuse adjacent kernels that share operands (no dependency machinery).
3. Run independent branches concurrently (streams).
4. Graph capture (on MI355X a captured node still costs ~2.3 µs: count nodes).
5. Overlap dependent launches — ROCm has no PDL equivalent, which is a legitimate argument for fusion on AMD.
6. Persistent kernel, only for edges that pass the three conditions.

Calibration from public work: adjacent fusion + concurrent branches + dependent launch typically reach 90–95% of an
ideal megakernel; one replication had a hand-written megakernel only ~2.7% ahead of a captured 81-kernel graph with
dependent launch. Dynamic on-GPU scheduling lost on regular dense work (0.82–0.89×) and won on routed work.

When stages are already fused as a monokernel on AMD, the measured large wins came from structure that a
multi-launch form cannot express: rows of a multi-row decode step inside one kernel (−59% P90 in one HIP design),
per-tile hand-offs instead of stage barriers, and reorganizing who loads what before each wait.

## Attribute the win

A fused form changes launch count, boundary synchronization and cross-stage overlap at once. Ablate:

```
kernel-by-kernel T0 → + adjacent fusion T1 → + graph T2 → + concurrent branches T3 → + partial hand-off T4 → persistent T5
```

`T4 → T5` is what the persistent form is worth. Report the overlapped fraction of each producer, not the word
"overlap". Measure the same tree with only the fusion switch toggled (A,B,A,B); comparing against a frozen
upstream baseline credits the fusion with every other change on the branch.

Three ways a result gets accepted for the wrong reason:

- **A whole-grid join is a control, not a candidate.** "All blocks finish A, join, then B" in one launch keeps the
  serial order. It measures the cost of unifying the roles (one VGPR budget, one LDS budget, the join). It tends
  to win on skewed routes (idle time absorbs the cost) and lose on balanced ones.
- **A faster operator with a slower fused body.** A grid-wide join can align ranks and shrink a downstream
  peer wait by more than the fusion costs. Keep it if the contract is operator latency, but do not call it overlap.
- **A route gate resolved once and cached.** Under graph capture the first batch would choose the path forever.
  Shippable form: one graph per path plus a host-side per-batch rule.

## Build in stages, judge each correctly

Producer-side readiness, double buffers and signalling cannot be faster on their own; judge them on function
(compiles, path marker present, correct, 1000 replays without deadlock). Only the terminal step that closes the
chain is judged on speed, and against the baseline from before the first prerequisite landed. Close the chain or
revert it; a half-built chain leaves the tree slower.

## Report per edge

```
edge: <producer tile> -> <consumer tile>
  (1) partial hand-off?    yes/no + why
  (2) consumer engines idle during producer?   measured
  (3) producer waves N; window <= (N-1)/N * producer_us;  per-edge sync cost (scope)
  verdict: PAYS / DOES NOT PAY / UNKNOWN (+ the measurement that would settle it)
```
