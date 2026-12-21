---
name: kernel-fusion-co-optimization
description: >
  How to make a kernel fusion faster than the sum of its parts (1+1>2): the order in which to fuse
  and to optimize the kernels, the levers that only exist inside a fused/persistent kernel, and how
  to attribute each gain. Distilled from six measured mega fusions on gfx950/gfx942 (MegaMoE EP8,
  Muse Spark attention block and MoE, Muse attention-output, Qwen3 MoE) and serving e2e of two.
  Use when planning or authoring any multi-stage fusion, predicting its serving gain, or shipping
  it as a library op.
version: 3
---

# Kernel fusion with kernel optimization: getting 1+1>2

## 0. The answer

**Fusion removes waiting; it never removes work.** In all six measured operators fusion alone paid
at most ~5% (three were losses until the stages were back at parity); most of the speedup came from
kernel-level optimization done *inside* the fused structure:

| case | fusion alone | after in-fusion levers | share from in-fusion levers |
|---|---|---|---|
| EP8 MoE, 8192 tok/rank (4.70 ms base) | 1.045x | ~1.22x | ~77% |
| EP8 MoE, 64 tok/rank, graph (~344 µs) | 1.05x | 1.18x | ~67% |
| Muse attention block, TP4, gfx950 | 0.685x (grid barriers) | 1.174x | all |
| Muse attention-output, TP8, gfx942 | 1.016x | 1.497x | ~97% |
| Muse MoE, TP4/EP4, gfx950 | 1.038x | 1.08x deployable | front/tail only; experts at ~91% of HBM floor |
| Qwen3 MoE EP8, gfx942, tuned / scratch baseline | 0.315x / 0.837x | 1.054x / 1.25x | all |

Order: **tune and measure each stage first (the parity bar) -> fused skeleton for correctness,
carrying every stage's tuned config -> restore per-stage efficiency the fusion lost -> levers only
fusion makes expressible -> re-tune constants for the new structure.** Choose the structure with
those levers in mind: a structure that cannot host them caps the gain at the launch/wait savings.

## 0.1 What all six fusions agree on

Each item holds on at least two operators (18 on one); numbers in the cited section.

**Before writing the kernel**
1. Baseline = the production path serving today, with graph capture. The same Qwen3 fusion read
   1.25x against a scratch chain, 1.05x against tuned library kernels. (`01` §3)
2. Launch count is not the cost. In a captured graph kernels run back-to-back; removing 7 launches
   saved ~1 µs where a launch model predicted ~18.5 µs; launch-only Muse MoE fusion saved nothing.
   Price fusion by waits, joins and lost overlap. (`01` §3)
3. Pick buckets from the target recipe's batch distribution. Gain follows the covered share of GPU
   time, not the kernel speedup; a recipe change can move it to ~0. (`07` §3, §6)
4. Find where time goes first: a stage production already runs at the hardware floor (expert GEMMs
   at ~91% of HBM) stays outside; fuse the fixed costs around it. (`01` §4.5)
5. Balance before fusing: ragged work across CTAs (token-balanced attention, 1.22x with no fusion)
   and across ranks (EP balance, largest MoE lever) beat any fusion lever. (`02` B11-B12)

**Building the fused kernel**
6. Expect the first skeleton below 1.0x (0.32x-1.05x in all six). Parity per stage first; only
   then do overlap levers count. (`01` §4.3)
7. No grid barriers: readiness edges with monotone counters from the start (4-6 µs per barrier at
   1 CTA/CU; 0.685x and 0.837x skeletons). Narrowest scope: agent inside a rank, system only for
   peer edges. (`02` C1, C9)
8. Do not rewrite a tuned stage in another DSL to fit it in (5-10% slower, or 13-19% of HBM). Reuse
   the tuned body or keep it outside. (`02` E6)
9. Design for 1 wave/SIMD at 256 registers; every 2-wave attempt was blocked or slower (415 regs,
   491 VGPR+AGPR). Residency is a correctness invariant; claim dependent work by ticket, never by
   program_id. (`02` E4-E5)
10. Prefetch only bytes that must be read anyway, under a wait that exists anyway. Extra early
    weight reads lost on all four operators that tried them. (`02` A7)
11. Watch the in-order `vmcnt` queue: a prefetch/push issued in the wrong place drains with the loads
    it should overlap; a conditional load can add `vmcnt(0)` per block. (`02` A5, F10)
12. Look for algebra that moves work off the critical path (router through the norms: +18 pt), and
    let reductions ride communication that runs anyway (split-K in the reduce-scatter). (`02` A10-A11)
13. Cross-rank: data as its own flag, push not pull, rotate peers, one publish per destination, no
    per-store drains to peer memory. (`02` B10, B14, C10-C11)

**Measuring and shipping**
14. Resolution: ~2-3% per pair in UT, ±3% throughput / ±1.5% P90 in serving. Stop micro-tuning
    after 2-3 rounds below it; change the structure or the bound. (`05` §J, `07` §5)
15. Confirm in serving by probe: per-forward GPU time by batch size vs a UT prediction weighted by
    the batch distribution. Explain "no gain" by the factor that went to zero. (`07`)
16. Faster kernels expose latent distributed bugs (a TP desync became a deadlock); check cross-rank
    consistency and run both arms with the same fix. (`04` trap 13)
17. A library op needs host checks every rank evaluates the same way, collective setup and close,
    bounded spins that trap with a record, UT of every output and bad input. Host checks run only
    at graph capture. (`08`)
18. Mid-fusion, measure before choosing: the largest jumps came from a region timeline, a
    bytes-fetched check (2x over-fetch) and the ISA (a hidden `vmcnt(0)`); a floor calculation
    stopped three rounds of tuning a region already at its floor. (`09`)

## 0.2 Scope: which parts apply to your fusion

| layer | where | applies to |
|---|---|---|
| method (order, per-edge test, parity bar, attribution, structural vs constant) | §0, §2, §3, `01`, `03` | any fusion, any hardware |
| multi-stage producer/consumer levers (claim order, readiness, queues, sync scope, residency) | `02` §B–§E, `04` | persistent / megakernel / cross-stage fusion with inter-block dependencies |
| concrete numbers and recipes | all tables, `05` | calibration only (six operators, gfx950/gfx942, FlyDSL/Triton/HIP) |
| mid-fusion diagnosis (timeline, floors, symptom -> lever, ISA) | `09`, `tools/` | any fused kernel that is correct but not yet fast |
| serving and shipping | `07`, `08` | any kernel meant for production serving |

Tags in `02`/`04`: `[AMD]` AMD Instinct ISA/topology (multi-XCD L2, `s_waitcnt`, SGPR/`readfirstlane`,
AGPR; not valid on NVIDIA); `[gfx950]` lowering, cache bits, limits or numbers read on MI355X
(re-dump ISA elsewhere); `[FlyDSL]` DSL-specific; `[multi-rank]` cross-GPU only; untagged =
mechanism expected to transfer, numbers to re-measure. Source marks `{attn}` `{moe}` `{attn-out}`
`{qwen}` (see `02` header).

| fusion type | examples | read | mostly skip |
|---|---|---|---|
| epilogue / elementwise | GEMM + bias/act/quant, norm + quant, RoPE + KV write | §1 items 1, 3, 6; `01` §3, §4.4; `02` §N, E1, E4, E6, §F; `03` §4–§5 | `02` §B–§D, overlap meter, multi-rank items |
| tile-internal on-chip pipeline | flash attention, fused MLP | `01`; `02` §A, §E, §F, §G; `03` §1, §4–§5 | `02` §B, §D unless persistent |
| multi-stage persistent, single GPU | GEMM -> GEMM, quant -> GEMM -> reduce, megakernel layer | everything except `[multi-rank]` | — |
| cross-rank compute + communication | MoE dispatch/combine, GEMM + all-reduce / reduce-scatter | everything | — |

Before reusing any number: same vendor/arch, DSL and compiler version, regime (fixed-cost /
bandwidth / compute + comm)? If not, keep the mechanism and re-measure the value.

## 1. Why 1+1<2 happens (check every item before blaming "fusion doesn't pay")

1. **Lost per-stage tuning**: a stage runs a default config instead of the baseline's per-shape
   tuned one (tile, waves, cache policy, persistence). No overlap recovers it.
2. **Lost block-to-tile mapping**: a linear (m-major) persistent claim order made fused GEMM2 no
   faster than standalone; column-grouped order alone moved 8192 from 1.045x to ~1.155x.
3. **One resource shape for all roles** (one VGPR budget, block size, LDS sized by the largest
   role): register unification can drop the cheaper role from 3 to 2 waves/SIMD (-33%).
4. **Sync scope too wide**: on multi-XCD gfx950 an agent/system release is an L2 writeback
   (per-CTA system release +54 µs; per-block L2 writeback instead of write-through P2P +0.41 ms).
5. **Software join instead of hardware join**: an in-kernel counter is a max-of-N over few big
   blocks; folding a 0.9 µs quant pass into the persistent kernel cost +16.5..+65 µs.
6. **Codegen regressions**: nested loop around a GEMM body (~2.6x slower); an atomic in a loop
   tail shifted register allocation and faulted elsewhere; hoisted constant addresses spilled.
7. **Overlap machinery with nothing to overlap**: skew preemption on a uniform route +0.30 ms (it
   saves 0.51 ms on skew) — gate it on a runtime skew statistic.
8. **Whole-grid join inside one kernel** (`drain_all(A) -> barrier -> drain_all(B)`): measures the
   cost of fusion, never a gain (0.685x and 0.837x skeletons).
9. **Tuned stage replaced by a compiler tile**: lost 5-10% or ran at 13-19% of HBM; charged to the
   fusion.
10. **Extra early reads**: weight prefetch adding HBM reads (+2..+10 µs; +16% on a region at its K/V floor).

## 2. Procedure

1. **Measure and tune stages separately** (`03` §1; ladder `01` §3): per-stage duration, grid,
   waves/tail occupancy, per-pipe utilization, stall class, inter-kernel gap, exposed cross-rank
   wait. Stop at the cheapest rung that closes the gap. Record each stage's **tuned config and time
   per shape bucket** = parity bar. Skip standalone-only optimizations the fused scheduler discards
   (standalone persistence / spatial remap; recreate their reuse with the fused claim order).
2. **Decide the structure per edge** (`01` §2, `06`): partial handover? idle engine during the
   producer? producer waves > 1? window vs per-edge sync cost; which levers the edge enables. Fuse
   only edges that pay or enable a lever; others stay `whole` or outside. Price the op with the
   worst resource fit; excluding it is legitimate. One structure per size regime (`01` §5).
3. **Skeleton for correctness, carrying tuned configs**: reuse the baseline numerical bodies, change
   only ownership, placement, queueing, publication. Unproven edges default to `whole`, converted one
   at a time. Tuned constants live in a per-bucket selector; only structural on/off is an env switch
   (an exported 8192 constant broke bs=512). Liveness: residency asserted from emitted metadata,
   monotone/epoch counters, reset-free arrivals, acyclic coordinator, path marker on every rank.
4. **Restore parity**: run the `09` round loop (region timeline via `tools/`, floor per region
   before the first lever, symptom table, one compile-time arm per round, ISA/metadata, paired A/B).
   A stage whose in-fusion busy time exceeds its standalone tuned time is fixed first: claim order,
   chunk, LDS by lifetime, tile widening by wave ratio, descriptors in the unit frame, codegen
   (`02` §B, §E, §F).
5. **Fusion-only levers** (`02` §0 index, §A, §C, §D), each with a paired A/B.
6. **Re-tune constants per bucket** for each structural lever before adopting or rejecting it
   (tile, waves, chunk, group size, prefetch depth, reducer count); sweep interacting constants
   together, fresh inputs per variant, fresh processes.
7. **Attribute and accept** (`03` §4–§5): same tree, fusion switch toggled, A/B/A/B; report span
   (never Σ stage timers), per-pair spread, rank-max, every guard (small/large x uniform/skew),
   fallback buckets honestly.

Lever catalog with mechanism, preconditions and numbers: `02` (§0 is the index of fusion-only levers).

## 3. Hard rules
1. Judge fusion on span (first start to last end), rank-max, paired and interleaved.
2. A fused stage slower than its standalone tuned version is a defect, not a fusion cost.
3. Evaluate every structural lever with re-tuned constants.
4. Gate overlap machinery on the condition that pays for it (skew, multi-wave producer).
5. Synchronize at the narrowest correct scope; place producer and consumer so it suffices.
6. Read emitted metadata (VGPR/AGPR/SGPR, spills, private, LDS, occupancy) after every structural
   change; profiler VGPR columns are in units of 2 on gfx950.
7. Enabling steps are judged on function; only the terminal step on speed, against the pre-chain
   baseline.
8. "One launch" is not a goal; a phase under ~1% of e2e is bookkeeping.
9. Never retry an item in `04` without a new reason.
10. After any image or recipe change, re-measure the baseline, coverage and per-step saving.
11. A kernel claim names its e2e factors (`07` §1); "no e2e gain" names the factor that went to zero.

## 4. Files
- `references/01_decide_and_order.md` — fuse-or-not test, cheaper-lever ladder, ordering, regimes.
- `references/02_in_fusion_levers.md` — lever catalog (ids A/B/C/D/E/F/G/N) with preconditions, numbers.
- `references/03_measurement_and_attribution.md` — profiling, stage meter, overlap meter, A/B.
- `references/04_rejected_and_pitfalls.md` — measured losses (L), traps (T), hang checks (H).
- `references/05_case_studies.md` — per-operator ledgers and lessons.
- `references/06_plan_template.md` — per-edge / per-lever plan and report template.
- `references/07_kernel_to_e2e.md` — coverage, UT x batch-distribution prediction, noise, recipe drift.
- `references/08_shipping_a_fused_kernel.md` — host checks, collective lifecycle, bounded spins, UT, PR.
- `references/09_mid_fusion_diagnosis.md` — round loop, region timeline, floor worksheet, symptom
  table S1-S13, ISA/metadata commands, occupancy formula, worked example, round log.
- `tools/region_stamp.h`, `tools/region_timeline.py` — per-region end stamps in a HIP kernel and the
  reducer (region table, imbalance, critical path through grid-wide waits).
