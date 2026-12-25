---
name: fusion-analysis
description: Choose which kernel-fusion patterns to implement for one serving workload, from its execution traces, workload weights, model configuration, deployment and framework source. Produces a ranked, quantified candidate list (fusion levels L1-L4) with a non-conflicting recommended set and a seam for each candidate. Covers analysis only; writing the fused kernels and measuring them are separate steps.
---

# Kernel-fusion analysis

Select the fusion patterns that best serve this workload; do not list every fusable pair. **Use the smallest
fusion scope that removes the dominant bottleneck**; a larger scope is not better by itself. Measured results,
not this analysis, decide what is kept.

Rules applied in every step:

1. **Metric response before gain.** Gains are in the target metric, not device time (Step 1).
2. **Shared vs fusion-only.** A gain either route reaches (tuning the heavy member alone) is `shared_gain`; route
   only on `fusion_only_gain` (absorbed light kernels, intermediates off HBM, communication/waits hidden under
   independent compute, one read shared by several consumers).
3. **Baseline before fusion.** Compare with the split chain at its best (`t_floor`), never the stock chain.
4. **Three verdicts, per M bucket:** `fusion`, `single_kernel` or `measure`. One region may route differently per M
   (a host-side shape branch graph capture accepts).
5. **Intervals:** every number has lower / expected / upper and a basis, read against the run's A/B noise floor.
6. **Calibrate:** completed A/Bs of this run (or records of the same deployment/workload) are calibration data;
   report the estimate-vs-measurement deviation and apply it to the remaining candidates.

## Inputs

| Input | Use |
|---|---|
| Trace digest (`kf_trace_digest.py` output) | Per step kind: steps, busy/span/idle, kernels/step, short-kernel share, top kernels, per-layer block, median step's ordered kernel sequence with gaps and launch frames; the **Live model code** table |
| Raw traces | Detail the digest lacks |
| Workload summary | Per-point weights (share of serving time per phase and shape) |
| Model configuration | Structural parameters |
| Server flags and environment | Parallelism, speculative decoding, graph mode, operator-library switches |
| Framework / operator-library source | Kernel ownership and seams |
| Target metric | What the ranking optimizes |
| Implementable levels, unsupported patterns | Levels the implementation step supports, and patterns inside them it does not |

## Requirements (a candidate failing any is not recommended)

1. **Evidence.** Every claim on ownership, seam, infeasibility or "already fused" cites a trace call stack, a source
   location read, or a command run here with its output.
2. **The deployed configuration decides** weights, M distribution, platform branch and the kernel actually called.
   Only the implementation in the Live model code table is live.
3. **Rank by expected gain on the target metric**; candidates that do not affect it rank last.
4. **Implementation scope.** Rank every level; recommend only implementable levels outside unsupported patterns,
   mark the rest "not implementable in this stage" with the reason. L3 stage fusion and L3 MegaKernel (unless listed
   unsupported; [fusion levels](references/fusion-levels.md)) are in scope when L3 is; a MegaKernel records its
   ranks (TP or EP size) and the collectives it absorbs. The recommended set must be mutually compatible.
5. **Boundary ledger.** For each phase driving the metric, from that phase's own trace (every path when layers
   differ): the per-layer sequence and the once-per-step head/tail sequences; every adjacent boundary gets a
   covering candidate or a reason it is not fused. Complete it before recommending.

## Procedure

### Step 0 — Model and deployment (model notes)

- From the config: layers, hidden size, attention type, MoE (experts, top-k, shared), quantization, draft/MTP
  layers, special structure.
- In the source (from `architectures` and the Live model code table) trace one layer's forward: attention,
  MLP/MoE, norms, residuals, model-specific modules; note per-layer differences.
- From flags/env: communication points and implementation; speculative step kinds and rows/step vs batch;
  prefill chunking; whether decode runs under graphs; what each operator-library switch replaces.
- Produce a module/function → kernels table; later steps use it.

### Step 1 — Workload characterization

Concurrency, batch/token distributions, prefill/decode split, TP/DP/EP/CP, kernel duration, launches per layer,
launch and sync gaps, HBM traffic, communication, utilization/occupancy; per-layer vs once-per-step parts. Class:
low (latency-sensitive), medium, or high (throughput) concurrency; concurrency alone does not pick a level.

**Launch regime per step kind.** From the digest, record `graph_replayed` and `idle_frac` for every step kind, and
the inter-kernel gaps of its median sequence. A step kind is **eager host-bound** when `graph_replayed` is false and
its idle share is above the noise floor (≥ ~5% of span, or gaps of several µs between consecutive kernels): the GPU
waits on host dispatch there, so a removed launch saves the measured gap, not the ~2 µs graph-node cost
(Estimation). Prefill/extend chunks are commonly eager even when decode runs under graphs; check each kind.

#### Metric response

One row per step kind (every prefill/extend chunk bucket, decode, target verify, draft):

| Column | Meaning | Source |
|---|---|---|
| device share | share of GPU time | workload summary, trace |
| duration distribution | p50 / p90 per step | trace, server log |
| tail exposure | share of decode token gaps containing this step kind, overall and near the target percentile | server log step timeline, or trace step order |
| queue exposure | on the path a new request waits on (admission, TTFT)? | scheduler log: running/queued, TTFT |
| sensitivity `s_k` | % metric change per 1% shorter step | computed below |

- **Tail metrics** (P90 ITL, interactivity = 1 / ITL percentile, tail TTFT): replay the logged token-gap sequence
  offline with gaps containing kind k shortened; recompute the percentile (no GPU).
- **Throughput / mean latency:** under fixed-concurrency replay (AgentX) throughput rises only if the server is
  saturated (scheduler log); if not, throughput `s_k` ≈ 0 and the gain shows in latency only.
- Logs missing: `s_k` unknown, listed as missing information. **Never substitute the device share**; a candidate
  depending on an unknown `s_k` is `measure`.

### Step 2 — Execution regions

Group kernels into regions (norm, attention, KV cache, router, dispatch, MoE, quant, communication, residual,
draft/MTP). Adjacency is not fusibility: check tensor dependencies, multiple consumers, side effects, KV-cache
mutation, collectives, shapes, precision, dispatch conditions (size guards, per-M branches, graph capture). Also
recover cross-layer boundaries, per-step glue outside the layers, and the draft path.

### Step 3 — Candidate generation

Candidates at every applicable level per hot region (A→B→C→D→E: L1 B+C, L2 A+B+C, L3 A+B+C+D, L4 whole layer).
"Hot" = weighted share. Inspect explicitly: short-kernel runs; elementwise/norm/quant/cast next to GEMM or
attention; GEMMs reading the same input; communication and its neighbours; cross-layer boundaries; per-step glue;
the draft path; redundant copy/fill/cast. List both fusion directions of every boundary. Every recommended
candidate has a smaller-scope fallback.

### Step 4 — Candidate evaluation

Per candidate: level, kernels/operators, why fusion is valid; bottleneck, gain, risks; VGPR/LDS/occupancy and tile
compromises; overlap opportunities; why not smaller, why not larger; occurrences; M range and **every phase the live
server calls the seam in** (the fused kernel serves them or is guarded off them; a guarded-off phase is priced, not
dropped — Step 5 Coverage); launches before/after; seam
(`module.function`, precise enough for a monkeypatch overlay); gain interval (Estimation); difficulty 1–5;
bit-identical or not; exclusive/stackable relations; `step_deltas` (time saved per step kind and M bucket);
`shared_gain` and `fusion_only_gain`; `per_m_route` with basis; `composes_with` (single-kernel candidates it stacks
on and what merging needs; say so if it would drop such a member's optimization).

Before declaring infeasible ("needs global sync", "already fused", "spans modules"), try redundant computation, a
common enclosing seam, or absorption into an existing fused kernel's prologue/epilogue; state why none applies.

**Sibling GEMMs reading the same input** (several projections of one activation, e.g. two weight matrices applied to
the same normalized hidden state) are a candidate member, not a reason to cut the region. Concatenating their
weights along N into one GEMM is the named rewrite for their D4 input edge: the same library GEMM is called once at
N1+N2, every output column is computed as before, and the region boundary moves past both GEMMs. Price it as one
input read saved + launches removed (graph or eager rule, Estimation) + better utilization at small M; charge
re-tuning for the merged N and, if the weights are not concatenated once at load, the copy. It is numerically
equivalent; it is bitwise only if the library picks the same kernel configuration for the merged N, so verify.
"Tuned GEMM" or "D4 reuse" alone do not exclude such a pair: a merge keeps the tuned library, it does not replace it.

### Step 5 — Fusion against the single-kernel route

Estimate the single-kernel route (tune/replace the heaviest member, leave the rest) on the same kernels and weights;
keep the fusion only if expected to win. Method: `../co-optimization/fusion_kernel_prompt.md` steps 1–2,
`../co-optimization/references/01_decide_and_order.md` §1–§3, `07_kernel_to_e2e.md` §1–§3; read them first.

- **Single-kernel gain** = heaviest member's weighted time × (1 − 1 / plausible speedup alone), plus any other member
  worth it. Derive the plausible speedup from the kernel's distance to its floor at the served shapes, not from a
  fixed tuning prior; the stage after this analysis rewrites kernels (authored Triton/HIP), it does not only tune them:
  - `t_floor` = max(bytes it must move ÷ HBM bandwidth, FLOPs ÷ peak for its dtype) from
    `../../analysis_skills/roofline/peaks.md`, plus ~2 µs launch in graph steps; count the bytes the op needs, not
    what the current kernel reads (rows or heads that share pages, a re-read of the same KV, an unused split).
  - `upper` = t_measured ÷ t_floor (capped at what the floor allows); `expected` closes half the gap:
    t_measured ÷ (t_floor + (t_measured − t_floor) / 2); `lower` = the tuning-only gain (config/tile/split sweep of
    the current kernel, typically 1.0–1.2×).
  - Use the tuning-only number as `expected` only with evidence the kernel is already near its floor (≥ ~70% of the
    roofline at the served shapes) or is a vendor library tuned for exactly these shapes. A heuristic/fallback
    config in the server log, a generic path, redundant reads across rows, or a kernel far from its roofline means
    the gap is the opportunity.
  - The 1.07–1.34× in `07` §1 are mega kernels replacing tuned blocks on another model; they are not a prior for a
    single kernel far above its floor.
  State `t_measured`, `t_floor` with its byte/FLOP count, and the evidence class in the basis.
- **Floor first:** `t_floor = min(chain as served, members optimized alone)`; fusion counts only below `t_floor`.
- **Fusion-only upper bound** per occurrence, each term with basis:
  ```
  absorbed light kernels      measured time of absorbed light members (node cost + own time)
+ intermediates off HBM        intermediate bytes no longer written+read ÷ streaming bandwidth
+ overlap_hideable             min(T_wait_on_critical_path, T_independent_compute) × η
  ```
  × occurrences × phase weight. In a captured graph a removed launch is ~2 µs. `T_wait_on_critical_path` = the wait
  the step actually incurs (collective on the slowest rank, spin included). `T_independent_compute` = same-step
  compute with no dependency on it. `η` measured for this overlap kind in this run or a same-deployment record;
  else a range and `measure`. Check a point-to-point replacement of a collective against the summed bandwidth of
  all concurrent paths.
- **Shared vs fusion-only:** the heavy member's own headroom is `shared_gain`, removed from both sides before routing.
- **Per edge:** classify D0 local, D1 recomputable, D2 small-group reduction, D3 global reduction, D4
  broadcast/reuse, and check the three conditions of `01` §2. A D3 or D4 edge counts only with a named rewrite
  (other algorithm, fewer splits, last-arriver, algebraic split, moved boundary); none: split the region there or
  route `single_kernel`.
- **Launch-only regions** (no HBM round trip, on-chip handover, overlap or prefetch under a wait): `single_kernel`
  in graph-replayed steps. In an **eager host-bound** step kind (Step 1) removed launches carry the measured gaps;
  rule out the cheaper lever first (capturing that step kind, `01` §3 rung 4) by citing the flags or source that
  keep it eager (dynamic shapes, chunked prefill outside the graph runner); if it stays eager, price the gaps and
  route on them.
- **Coverage:** weight by the region's GPU-time share per phase and the served batch/width distribution (`07` §3).
  Measure the share **per step kind** from that kind's own sequence (chain time ÷ step span) and weight by the
  kind's share of serving time; never quote one global device share that silently covers only some kinds.
  A step kind the first design guards off (buffer or slot cap, graph-only path, M above a tuned range) keeps its
  share: price what covering it would add, at the same per-occurrence saving scaled to its sizes, put it in
  `upper`, and state it in `gain_basis`. Before guarding a kind off, name the variant that would serve it (chunking
  over the cap, a second kernel per M range, a fallback that still drops the staging pass) and its difficulty;
  leave the kind out of `expected` only with evidence that no such variant is implementable here. When the
  guarded-off kinds carry more of the region's time than the covered ones, the scope is the wrong way round:
  redesign for them or report both designs.
- **Communication regions** (a collective with its pack/unpack/combine neighbours; L3 MegaKernel): price from the
  measured chain per step kind — summed durations of pack + collective kernel(s) + combine in that kind's sequence,
  the collective's spin on the slowest rank included — not from the global device share. Collectives often weigh
  several times more in eager prefill/extend steps (bandwidth-bound, large M) than in graph-replayed decode steps
  (latency-bound), so price each kind separately. Kernel-layer saving = chain time − t_fused, with t_fused = the
  point-to-point transfer floor (bytes per peer link ÷ link bandwidth, plus the flag round trip) + the combine
  arithmetic. Link bandwidth: `upper` from the link spec; `expected` from the bandwidth an existing custom
  collective achieves in this run's trace (its bytes ÷ its time), not an arbitrary discount; `lower` 0. An unknown
  `η` makes the route `measure`; it does not by itself push `expected` toward `lower`.
- **Route per M:** `fusion` if fusion-only gain over the best split chain ≥ max(5%, noise) of region time;
  `single_kernel` if below with complete evidence; `measure` if it depends on achievable implementation speed. One
  dominant member with small neighbours is usually `single_kernel`. If `shared_gain` dwarfs `fusion_only_gain`,
  route `single_kernel` first and record the fusion as a later stacking step (`composes_with`).

Record shared and fusion-only gains, route per M and `gain_basis` (nodes, bytes, overlap terms, edge classes,
coverage) per candidate.

**Every single-kernel hotspot too.** For each TopK hotspot (in a region or not), estimate its single-kernel gain
the same way (floor-derived speedup, lower / expected / upper), with basis. The workflow orders heads and regions by these and `est_gain_pct_expected`, so both are
e2e % of the target metric.

### Step 6 — Ranking and recommendation

Rank by expected gain on the target metric (serving layer); list at least the top 20 with lower / expected / upper.
Resolve exclusivity/stacking; state the recommended set's total gain without double counting.
Recommend only candidates whose route is `fusion` (or `measure`) at a served bucket that carries real weight.
Keep at least one high-upper-bound, uncertain candidate in the set (corrects systematic bias). Expected gain below
the A/B noise floor: `batch_only` (measured stacked, not alone).

Deliver: recommended patterns (compatible, implementable, each with a seam); fallbacks; regions not advised, with
reasons; missing information.

## Estimation

Co-optimization method (`../co-optimization/SKILL.md` §0.1 items 1–4; `01` §1–§3; `07` §1–§3), at served shapes:

1. **Kernel layer:** per M, `t_chain`, `t_floor`, an interval for `t_fused`; shared and fusion-only gains (Step 5).
2. **Serving layer:** `e2e ≈ Σ_k s_k × step_delta_k` (lower / expected / upper). Unknown `s_k`: report only the
   kernel-layer verdict, `measure`.

- **Fusion removes waiting, never work.** In a graph-replayed step one removed graph node is ~2 µs and
  launches-only removal measured ~0 (`01` §3 rung 4): do not price fusion there by launch count.
- **Eager host-bound steps are different.** Where `graph_replayed` is false and the step is host-bound (Step 1), each
  removed launch saves the gap that preceded it in the median sequence (host dispatch the GPU waited on), up to that
  measured gap; host-side Python/framework work between the fused ops (casts, views, small allocations) is removed
  with it when the fused op replaces their call sites. Use the digest's measured gaps, never an assumed launch cost;
  where the GPU queue already runs ahead (gaps ≈ 0) the saving is ≈ 0, as under graphs.
- **Upper bound** per occurrence = nodes removed × ~2 µs (graph-replayed) or Σ measured preceding gaps of removed
  launches (eager host-bound) + intermediate bytes ÷ 7 TB/s (MI355X streaming read; re-measure elsewhere),
  × occurrences per step (per-layer paths × layer count) × phase weight.
- **Expected value** = upper bound below `t_floor` after edge classes: D3/D4 without a rewrite contribute nothing;
  first fused skeletons run 0.32×–1.05× the chain, so stages at the hardware floor gain only fixed costs.
- **Cost:** lost parallelism (split-K, split-KV), replacing tuned heavy kernels (another DSL loses 5–10%), sync,
  recompute, cross-module integration.

```
net gain (fusion-only) = waits/joins removed + HBM traffic saved + overlap/prefetch gain + locality gain
                       − resource cost − occupancy loss − tile compromise − load imbalance − lost parallelism
```

## References

- [Fusion levels](references/fusion-levels.md) — L1–L4 and when each applies.
- [Heuristics](references/heuristics.md) — priors by regime, never rules.
- [Report contents](references/report.md) — report sections.

Output files, locations and the candidate format are defined by the caller.
