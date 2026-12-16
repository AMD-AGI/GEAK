# Distributed fusion: one persistent kernel for a multi-rank operator

Applies when ≥ 2 kernels per call are strictly serialized, at least one exchanges data with peer ranks, and the
profile shows **waiting** (e.g. `waitcnt` + barrier above ~35% of accounted cycles, or a cross-rank barrier whose
cost grows under load skew). Numbers are from an 8× MI355X EP8 MoE (AITER MegaMoE) workload.

## First measurement: the no-payload control

Run the same compute with the peer stores removed. The delta is the exposed communication cost — the ceiling on what
hiding transfers can buy. If it barely moves, there is nothing to hide on that edge; CTA-local tail filling and the
resource partition may still pay. Then time the peer wait itself in-kernel (rank-max p95 over ≥ 20 replays) on a
uniform and a skewed route: a wait that grows under skew while bytes do not is **serialization**, a scheduling
problem; if bytes moved, it is a transfer problem.

Do not reject a fusion because the inter-kernel gap is small (12.4 µs, 0.2% of e2e in one case): the gap is what
fusion removes incidentally; the exposed wait (hundreds of µs rank-max there) is what it removes on purpose.

## Levers, in order

0. **Is the fused kernel compile-screenable?** If its body calls the communication runtime at trace time it can only
   run under a full multi-rank lease; plan rounds that answer several questions per run.
1. **Enumerate missing readiness edges** statically: a producer epilogue ending in a plain store publishes nothing; a
   consumer with no acquire waits on nothing. Each such pair is enforced only by the launch boundary. Intra-rank and
   cross-rank edges differ (agent vs system scope); classify before planning. An edge that does not exist must be
   added first, and the publication costs something.
2. **CTA-local phase pipeline, not a grid-wide sequence.** Each CTA drains its own upstream shard, then starts ready
   downstream items, without waiting for other shards. Queue heads sharded, no global claim atomic, each item waits
   on its own producer readiness, grid resident, graph acyclic. Reject any plan of the form
   `drain_all(stage1) → barrier → drain_all(stage2)`: one launch, same serialization.
3. **Per-item readiness instead of whole-phase joins** — only when the publication is cheaper than the wait it
   removes. A per-item system-scope atomic or release fence on an 8-XCD part can exceed the wait
   (`fence_system_release` over ~200 blocks: +0.411 ms). Use agent-scope publication, sharded arrival counters,
   write-through stores. Removing a barrier requires double buffering by device parity or per-slot completion
   counters first; keep the barrier behind a compile-time fallback flag as the A/B control.
4. **Charge the fusion for the boundary it removes.** A kernel boundary is a hardware load-balanced join; an
   in-kernel counter is a software max-of-N over few, big, unevenly dispatched blocks. Folding a 0.9 µs quant pass
   into the persistent kernel cost +1.0 µs (512 uniform) to +65 µs (8192 skew). Ask who naturally produces the data
   (an activation cast belongs in the producer's epilogue). Launch count is not an objective: a one-launch milestone
   measured slower on all four guards and was withdrawn.
5. **Scope matches the domain**: agent scope for CTAs of one GPU, system scope only across GPUs; every relaxed wait
   paired with an acquire.
6. **Residency, acyclicity, reset-free counters** are prerequisites, not options (see
   [structure and sync](structure_and_sync.md#residency-acyclicity-counters)). Excluding a coordinator from the
   participant set without shrinking the count pushed one share onto a non-resident ticket and hung all 8 GPUs.

Measured anti-patterns: a work-stealing claim queue for a uniform phase (~89 ns per claimed chunk on every block's
critical path; a static grid-strided split won); unrolling to restore outstanding loads (no change, so the residual
was not latency-bound); cutting LDS to raise occupancy when 256 VGPRs at 512 threads already pin 1 WG/CU (+2.33 ms);
a per-rank load test for skew that lives inside a rank (use max tiles per expert).

## Resource partition

- Static per-CU queues win for uniform work; dynamic scheduling wins only when task duration depends on data.
- Report waves and tail occupancy per stage: a 512-block grid on 148 slots runs its last wave at 46%. Filling that
  tail with another stage's ready work is what fusion actually fixes, and it is not a launch-overhead effect.
- The floor is per engine (MFMA, VMEM/LDS issue, HBM, links), not a scalar sum; name the next critical path after any
  re-allocation.
- In a persistent scheduler the claim order replaces the grid's tile mapping and its cache reuse: group claims so
  concurrent workers share an operand slice; sweep group size with chunk size; check that a reuse-friendly order does
  not collapse onto one link or channel under skew. On one operator the claim order alone was worth more than all
  the waiting fusion removed.
- One VGPR count serves every fused role: unifying registers dropped a cheaper role from 3 to 2 waves/SIMD with no
  LDS involvement. Gate the fused path to the bucket where it wins and fall back elsewhere, declared.

## MegaMoE size regimes (EP8, gfx950, A8W4)

Profile: 384 experts (48 per rank), top-6, hidden 7168, inter 3072, MXFP8 activations, MXFP4 weights. All 48 local
experts ≈ 1.68 GB → ≈ 244 µs at the measured 6.9 TB/s; compute ≈ 0.16 µs × T; ridge near T ≈ 1500 tokens/rank.

| Regime | T (tokens/rank) | Binding | Levers that fit |
| --- | --- | --- | --- |
| R1 latency / partial weights | 1–8 | fixed costs: launch gaps, cross-rank handshakes (~1–3 µs each), count exchange; only 6–31 experts active | one launch; skip untouched experts; fold count exchange into the payload signal; parity double buffers instead of reset handshakes; no grid barrier |
| R2 weight streaming | 32–1024 | reading 1.68 GB once | one persistent kernel; every weight byte once with per-CU contiguous chunks and nontemporal loads; start GEMM2 on an M tile when its GEMM1 stripes finish; overlap the dispatch front end only through bytes read anyway; combine in the tail |
| R3 compute + communication | ≥ 2048 | compute and dispatch/combine payloads exceed the weight read | persistent two-launch pipeline (quant separate), stripe-level GEMM1 → GEMM2 readiness, GEMM2 preemption under skew, in-kernel combine after local drain, block-FP8 transport |

Measured anchors (rank-max, graph): T=64 0.3458 → 0.2946 ms (1.174×, single persistent kernel); T=8192 4.6751 →
≈ 3.85 ms (1.216× graph A/B); T=4096 1.207×; T=2048 1.096×; T=256 1.035×; T=128 no faster design found. Every extra
early HBM read (warm-up, preloading the next stage during the front end) cost +1–10 µs in every variant tried; work
stealing across XCDs re-read A from HBM and lost. Measure the frozen baseline at any new T; do not interpolate.

Keep one structure per regime and integrate behind a dispatch rule on call-time quantities: a run that shared one
structure across regimes held its small bucket within ~1% of baseline for 13 rounds. Switching between bucket paths
must not leak counters, flags or buffers; ranks with ragged token counts must make a consistent decision.

## Honest ceiling

Perfectly hiding the entire worst-case combine wait was 13.5% of e2e on the measured operator; a cumulative **2–5%**
rank-max gain from fully fusing a well-tuned distributed operator is a good outcome. Gains should track exposed
wait per guard; a result far outside that band is more likely an attribution or path-marker error. Under skew the
bottleneck moves to the producer ranks holding hot work, which fusion cannot shorten.

## Traps established on gfx950 (FlyDSL MegaMoE)

- A host-toggled double-buffer parity is frozen at graph capture: use a device epoch/parity counter.
- A producer publish spans `num_n_blocks` blocks; a per-token consumer must expect `topk × num_n_blocks` arrivals.
- Threading a new producer → consumer argument may require the host op wrapper (e.g.
  `flydsl_dispatch_combine_intranode_op.py`), not only the kernel file.
- An in-kernel meter's host readback is illegal during capture; validate the meter eagerly.
