# Report contents

Deliver model notes (Step 0), a report with these sections, and the machine-readable candidate list in the
caller's format.

1. **Workload characterization** — concurrency, batch/token distribution, prefill/decode split, parallelism,
   dominant bottleneck, average kernel duration, launch overhead, memory traffic, communication, utilization.
2. **Metric response** — the Step 1 table per step kind, the source of every `s_k`, unknown ones (also under
   missing information).
3. **Boundary ledger** — per-phase kernel sequences; per adjacent boundary, the covering candidate or the reason
   (Requirement 5).
4. **Candidate fusion patterns**

   | Rank | Level | Fusion region | Kernels (trace names) | Launches before → after | Expected gain (target metric %, lower / expected / upper) | Shared gain (%) | Fusion-only gain (%) | Single-kernel route (expected %) | Route per M | Main risk | Conflicts / composes with | Confidence |
   |---|---|---|---|---|---|---|---|---|---|---|---|---|

5. **Fusion against the single-kernel route** — per candidate: single-kernel estimate, source of the plausible
   speedup, route per M (Step 5); candidates sent to the single-kernel route and why.
6. **Attribution** — per recommended candidate: shared gain, fusion-only gain with its three terms (absorbed
   kernels, intermediates off HBM, `overlap_hideable` with η), and composing single-kernel candidates (and what
   merging needs).
7. **Calibration** — measured vs estimated per candidate and the correction applied to `s_k` or η (empty if
   nothing measured yet).
8. **Recommended fusion patterns (implementable scope)** — boundary, level, reason, bottleneck, seam; mutually
   compatible.
9. **Why not other levels** — why not smaller, why not larger, per recommended pattern.
10. **Required validation** — dependencies, shapes, VGPR/LDS, occupancy, tile config, communication, correctness,
    e2e performance.
