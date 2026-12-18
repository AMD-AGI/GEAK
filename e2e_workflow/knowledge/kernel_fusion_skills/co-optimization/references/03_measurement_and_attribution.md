# 03 — Measurement and attribution

## 1. Before fusing: per-stage profile

1. **Active-CU upper bound** per kernel `min(grid_blocks x blocks_per_CU, CUs)`, duration-weighted. A
   low bound is conclusive: tiny grids on the critical path pin the device.
2. **Waves and tail**: `waves = ceil(blocks/(CUs x per_CU))`, last-wave utilization
   `(blocks mod capacity)/capacity` — the bubble fusion actually fills.
3. **Per-pipe utilization** (`rocprofv3 --pmc SQ_BUSY_CYCLES SQ_INSTS_VALU SQ_INSTS_MFMA SQ_WAIT_ANY
   SQ_LDS_IDX_ACTIVE SQ_LDS_BANK_CONFLICT`; SQ counters aggregate all SEs: divide by CU count; engine
   clock under load). Classify throughput / latency / launch-bound / mixed (`02` §A diagnosis).
4. **Inter-kernel gap distribution** (median, max) — prices only the launch argument.
5. **No-payload control**: delta = exposed communication cost (ceiling of comm overlap); plus a
   peer-wait timer (rank-max p95, uniform vs skew). Large wait with flat bytes = serialization; bytes
   moved = transfer problem.
6. **Cross-stage cost asymmetry**: ns per 1e3 MFMA per stage, VALU/MFMA, LDS cycles/MFMA, bank
   conflicts; prize = `(cost_ratio-1) x stage share of e2e`.
7. **Critical path and slack** at tile granularity (edge iff output region overlaps input region;
   record scope and current enforcement). A claim above `e2e - critical_path` is wrong.
8. **Regime map per guard** (`01` §5).

## 2. Inside the fused kernel: stage meter (busy vs wait)

HIP: `tools/region_stamp.h` + `tools/region_timeline.py` (`09` §2) for region ends, imbalance and
critical path. For a busy/wait split per role build an in-kernel per-WG phase log into the first
fused candidate and keep it compiling:
- switch-gated (compiled out when off, separate JIT identity); timing only from meter-off builds;
- `s_memrealtime`, preallocated `n_wg x slots x 4` u64 + overflow counter;
- one lane per WG writes enter/leave per role tagged `stage` and `kind` (`busy`|`wait`); roles never
  nest; any role time > kernel span voids the dump;
- per rank/stage `busy_ms = Σbusy/n_wg`, `wait_ms = Σwait/n_wg`, `span_ms` = union; rank-max.

Read: busy above standalone tuned time => stage got slower inside the fusion, fix first; high wait
=> producer/consumer scheduling, not math; never add busy times or subtract them from e2e.

**Coordination term** (cheapest decomposition): `e2e - Σ(standalone stage times)`. @8192: scattered
+0.015 ms, coarse-barrier fused +1.29, faithful slow unified drain +2.27, reference fused **-0.30 ms**
(real overlap); stage compute identical in all four.

## 3. Overlap meter (only if you claim overlap)

A faster fused kernel is not evidence of overlap. If claiming it:
- `overlap_fraction = |{t: >=2 roles}| / |{t: >=1 role}|` **only over pairs on the edge under
  test**; report off-edge pairs separately (a summed 43% hid a 0.03% edge overlap);
- `cu_fraction` (CU-time weighted; one lingering block fakes wall-clock overlap);
  `join_exit_spread_ticks` (tens of ticks over hundreds of blocks = serialized downstream);
- controls: negative (scattered path ~0), positive (forced concurrency), `clock_skew_ns` across XCDs,
  `meter_overhead_pct`; no cross-rank timestamp comparison; `measured: unknown` is valid, a
  synthesized fraction is not; overlap up with no e2e drop = contention (a finding).

## 4. A/B discipline

- Arms interleaved in one script/lease (sequential drift up to 4% at small sizes); rank-max; per-pair
  spread (15x wider spread at the same median = a max-of-N gate).
- Graph noise ~±1 µs; effects < 1 µs need >= 5 passes with consistent sign.
- Fresh inputs and output buffers per variant, then a fresh process for the winner (a BN>512 sweep
  "1.096x bit-exact" was relL2 0.708 fresh).
- Prove activation: switch exported, path marker printed on every rank. JIT cache is per machine:
  arms must compile to distinct binaries (anchor the key, separate processes, sha off-arm ISA vs pristine).
- Re-time the frozen baseline each session; never copy a denominator.
- Every guard (small/large x uniform/skew), which path ran per guard; fallback buckets reported with
  their ratio, never hidden in a geomean.

## 5. Attribution

Same lease: frozen baseline `T0`; tree fusion OFF `T_off` (kernel-efficiency gain = T0 - T_off); tree
fusion ON `T_on` (fusion gain = T_off - T_on). Shared-code edits show in both arms (kernel efficiency,
not fusion). Ablation ladder when possible: adjacent fusion -> graph -> concurrent branches ->
dependent launch -> persistent (`T4->T5` = the megakernel's worth). Report fused time raw and minus
the empty-framework cost.

## 6. Correctness and liveness gates (a fast wrong kernel is the commonest false win)

- relL2 at several sizes; bit-exact repeat on identical input;
- graph replay with changing routes/inputs 100-1000x; first call after a change vs repeated call
  (stale per-launch metadata shows only on the first call; use a moving hot source);
- smaller->larger size on one instance; ragged per-rank sizes; bucket switch test (graph and eager);
- path marker per rank, launch count per call;
- bounded timeout on every on-card run; debug hangs with instruments (`{observed, target}` per
  counter, bounded spin + failure flag, smallest repro). `observed == 0` everywhere = publish path
  never ran (wiring/gate).

## 7. Tools
- GEAK `perf_knowledge/expert_skills/expert_workflows/mega_fusion/`: `tools/mega_graph_ab.py` (paired
  rotated graph A/B, path-marker counts, relL2), `scripts/multi_rank_analysis/reduce_stage_meter.py`,
  `tools/mega_regime.py`, `knowledge/{overlap_instrument,crash_bisection,jit_arm_isolation,gfx950_lowering}.md`.
- This skill: `tools/region_stamp.h`, `tools/region_timeline.py`.
