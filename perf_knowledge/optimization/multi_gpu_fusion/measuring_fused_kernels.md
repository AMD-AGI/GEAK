---
title: measuring a fused multi-rank kernel (rank-max A/B, JIT arm isolation, overlap meter)
kind: technique
gens: [gfx942, gfx950]
regimes: [prefill, decode, both]
updated: 2026-12-01
sources:
  - GEAK kernel_workflow mode=mega runs, EP8 MoE on 8x MI355X (gfx950), 2026-09..2026-11
---

# measuring a fused multi-rank kernel

The effects hunted here (1–5%) are the same size as run-to-run drift. Every default assumption of
single-kernel benchmarking breaks somewhere. See also `[[profiling/benchmarking_methodology.md]]`.

## The A/B
- **Rank-max**, not rank-mean: the slowest rank sets the operator's time. Look at the per-rank spread.
- **Interleave base and candidate in one lease/script.** Batch-to-batch drift measured up to 4% at
  small sizes; a 1% "regression" from sequential runs became 3 of 4 paired wins interleaved.
- **Null arm** (frozen vs frozen, ≥5 pairs) in the same lease; without it a candidate cannot be ranked.
- **Report spread with every median.** Measured: separate-launch arm spread 1.7 µs, fused-join arm
  25.6 µs. Slower *and* noisier = a gate paying max-of-N; slower with equal spread = less throughput.
  Opposite fixes.
- **Every guard**: small/large × uniform/skew. A win at large uniform can lose at small skew.
- **Fresh inputs and output buffers per variant, then a fresh process.** A variant that skips work can
  read the previous variant's correct output from a reused buffer and look correct and fast. Measured
  trap: a sweep over block sizes showed BN>512 correct because the previous variant had filled the
  buffer; a fresh run showed BN>512 dropped columns.
- **Re-time the frozen baseline** before believing a surprising number: a whole-run shift in the
  baseline is a machine problem (clocks, power state, a neighbour on the GPUs), not a code effect.
- **Two denominators**: vs the frozen upstream ("how much faster") and same tree with only the fusion
  flag toggled ("what fusion bought"). On a branch with other work these differ by several times.

## Activation: two failure layers
| | symptom | fix |
|---|---|---|
| inactive | the fused host path never ran | make the kernel print a path marker once per process; refuse any number without the marker **on every rank** of that run |
| one binary | both arms ran the same compiled code | anchor the switch in the JIT cache key, run each arm in its own process |

An opt-in fast path that silently falls back (env var **and** a config predicate) gets measured in its
slow form; a full closeout was once filed against the wrong path. A variant name or config string is
not evidence the fusion ran.

## JIT arm isolation
- **The cache is per machine, not per tree** (FlyDSL `~/.flydsl/cache`). Separate checkouts isolate
  source, not the binary. One audit found an all-on arm, an all-off arm and the unpatched tree on one
  disk key: three arms, one binary, a "well-powered null" that closed an axis falsely.
- **What enters the key** (FlyDSL tracer collects the outer traced function's names): a closure scalar
  or a module constant read in the outer function does; an env var or global read inside a nested /
  inner-JIT body does not; a kernel rename does not. Triton keys on JITFunction source plus
  specialization constants; a global read in a helper does not key. Check your framework.
- **Remedy:** read the switch in the factory/outer function into a local the tracer captures; the inner
  body reads that local.
- **A correct anchor still collapses in a warm process:** import-time `os.environ` reads run once, and
  in-memory compile memos keyed on declared params return the first dose's launcher for every later
  dose (symptom: new cache dirs at the first dose, zero after). **One process per arm and per dose.**
- **Prove it before the lease:** in two processes, build the launcher and print its resolved key for
  `switch=0` and `switch=N`; require `0 ≠ N` and `0 == 0` across processes. Report base/candidate
  key or name-normalized ISA hash; a null arm must match canonical.
- **Identical ISA settles a guard for free.** If both arms emit byte-identical ISA for a guard's
  shape, its measured delta is noise by construction (measured: a −2.5% small-guard reading closed this
  way). Shape-driven JITs compile different configs per guard (e.g. persistent BM=128 at large,
  non-persistent BM=64 at small); list the config per guard before attributing per-guard results.

## Positive control
Before ranking anything, prove the harness can see a known slowdown: a calibrated device-side delay
(e.g. a side-effecting `s_sleep` loop at kernel entry) behind a switch that enters the JIT key, each
dose in its own process, effect sized ≥4× the worst null pair. `s_sleep` overlaps across co-resident
workgroups, so doses are in the hundreds of units. A control that reads flat usually means one binary,
not a blind harness: check distinct keys first.

## Fused-kernel timing traps
- **Never sum per-stage timers across a fusion.** An early-starting stage charges its waiting to
  itself; concurrent stages contend. Published case: summed kernel time 62.4 → 102.9 µs while the e2e
  span fell 61.6 → 37.0 µs. Compare the span (critical path). A stage timer that rises while the span
  falls is evidence of overlap.
- **Fusing a phase deletes its instrument.** A wait timer in a kernel no longer called reads 0.0,
  which looks like "the wait went away". Prove the instrumented path still runs.
- **Aggregation unit.** Per-item waits: compare the per-launch total with a barrier, not the mean.
  Per-block accumulators sum concurrent waves (one read 8470 µs of wait in a 5.4 ms kernel): any wait
  exceeding the kernel's wall time is an aggregation error.
- **A latency win with no measured overlap change is suspicious**, and a faster fused kernel is not
  evidence of overlap (launch removal, L2 reuse and tail filling are also wins).

## Overlap meter (when overlap must be proven)
- Per-workgroup phase log: constant-rate counter (`s_memrealtime`; in FlyDSL emit
  `llvm.amdgcn.s.memrealtime` directly), preallocated `n_wg × slots` buffer plus overflow counter, one
  lane writes `(role, t)` on entering and leaving each role, compiled out when off.
- Report `overlap_fraction` (wall time with ≥2 roles active) **and** a CU-weighted fraction (one
  lingering block can push the wall-time fraction to 1.0).
- Partition role pairs **on** the fused edge vs **off** it (pre-existing concurrency, queueing at a
  barrier). Measured: a whole-join arm read 43% composite overlap; the fused edge's pair was 0.03%.
  Emit the barrier exit spread: tens of ticks across hundreds of blocks means strictly serialized.
- Controls: the unfused baseline must read ~0 (else the meter is broken); forced concurrency must
  read what was constructed (else the meter is dead). Measure cross-XCD clock skew (read the counter
  right after a grid barrier); timestamps are not comparable across ranks or launches. Report
  meter overhead; latency always comes from a meter-off run.
- `measured: "unknown"` is a valid answer; a guessed fraction is not.

## Sources
- GEAK `mode=mega` EP8 MoE runs on 8x MI355X (gfx950): drift, spread signature, stale-buffer sweep,
  JIT-key audit, positive-control recipe, meter readings.
- Public task-graph ablation (summed kernel time vs span), quoted for shape.
