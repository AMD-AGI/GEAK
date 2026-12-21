# Fusion heuristics

Priors by workload regime. They order what to inspect first; they never decide a level on their own.
Gain estimation is in SKILL.md (Step 5, Estimation).

| Regime | Inspect first | Conditions and focus |
|---|---|---|
| Low concurrency | L4 MonoKernel | Only with many short kernels, significant launch/sync overhead, strong dependency chain, manageable resource pressure. |
| High concurrency | L3 Mega / MegaMoE | Token count, per-expert batch, GEMM utilization, dispatch/combine overhead, comm/compute overlap. |
| Medium concurrency | No preset level | Compare L2, L3 and partial L4; decide by benchmark. |
| Many short kernels | L1 / L2 | Remove launch overhead and HBM round trips. |
| GEMM or attention dominates | Protect the dominant operator | Keep its tile, occupancy and MFMA efficiency. |
| Communication-heavy MoE | L3 | Overlap dispatch, expert GEMM, combine and all-to-all. |
| Launch-bound region inside a captured graph | Single kernel | ~2 µs per removed node (co-optimization `01` §3). Fuse only for an HBM round trip, on-chip handover, overlap or prefetch. |
| A stage already near its hardware floor | Keep it outside | Fuse the fixed costs around it (co-optimization `01` §4.5). |
| Tail-latency target under mixed scheduling (chunked prefill, speculative steps) | The longest step kind | Compute `s_k` (SKILL Step 1); never use the device share. |
| A collective between two compute stages (TP / EP / DP / CP) | Overlap | Gain is mostly `overlap_hideable`; pipeline large shapes, keep small ones serial. |
| A small-group collective wrapped by pack/combine kernels (CP/DCP all-to-all + LSE combine, EP combine) | L3 MegaKernel (point-to-point push + combine) | Gain is the chain minus the push floor (SKILL Step 5, Communication regions), per step kind; the eager large-M kinds usually carry most of it, so a design that only fits decode buffers leaves the bulk uncovered. |
| Heavy member already has its own optimization candidate | Stacking | Build the fusion on that member's best implementation. |
| Change on a quantization / numeric path | Accuracy-test power | The verdict needs a sample size that separates the true difference from noise. |
