# Measuring, validating and debugging a persistent kernel

A kernel trace shows one record per launch, so it cannot say which stage is slow, whether anything overlapped, or
where a fault happened. Every question below needs an in-kernel instrument or a controlled arm.

## Time the device step

- Capture one graph per device on its own stream, warm all ranks, replay identical inputs for baseline and
  candidate, and bracket replay with events on each device. Measure any input-restore copy separately.
- **Rank-max is the number**; one slow rank sets the operator's time. Under a profiler a kernel that waits on peers
  absorbs launch skew: take the minimum over ranks per sample, then the median, for device execution; time through
  completion of all ranks for user-visible latency.
- **Interleave arms in one script**; batch-to-batch drift reached 4% at small sizes. Report per-rep spread with every
  median: a fused path that is slower **and** much noisier (25.6 µs vs 1.7 µs spread) is paying a max-of-N gate,
  which needs a different fix than a throughput loss.
- Measure the task's own A/A band (run the unmodified kernel as the candidate). A gain under about twice that band
  is not evidence yet; three rounds each under 2–3% is a plateau.
- The oracle's ratio includes a fixed graph-launch/flush part in both legs (a fifth to a quarter of a tuned layer);
  use kernel-trace time for what the kernel itself costs. A lane gain is not a serving gain: other widths and mixed
  prefill can dominate serving.

Example (8× MI355X, Muse Spark target verify, 8/16 rows, read-evict 512 MiB flush per sample, call-weighted): 266.9 →
205.9 µs at concurrency 6 (1.30×), 326.1 → 248.2 µs at concurrency 10 (1.31×).

## Find the slow stage: an in-kernel timeline

Look for an existing switch before building one (HIP: a trace pointer in the argument struct and a stamp helper;
FlyDSL/sgl-amd-mono: `stamps.py` `stamp(c, point)` with a timeline-only scratch region; FlyDSL `flydsl.expr.ktrace`).
Otherwise: a separately named profiling variant with one extra buffer of workgroups × events u64; thread 0 stores
`s_memrealtime` (100 MHz, constant rate) at kernel entry, stage start/end and around each wait; replay ~20× and take
medians. In FlyDSL emit `llvm.amdgcn.s.memrealtime` directly (no rocdl binding). Never ship the buffer argument.

| Observation | Conclusion |
| --- | --- |
| a stage far above its byte floor | that stage's interior → stage levers |
| stages near their floors, layer slow | structure: imbalance, waits, barriers, all-reduce |
| a wait dominates a stage | the producer's tail or the hand-off granularity |
| large entry skew | too many workgroups or heavy setup before stage 1 |
| a gap between layers | a per-layer completion counter |

Compare ticks only within one launch on one device; check cross-XCD clock skew (read the counter right after a grid
barrier in a throwaway kernel) before comparing workgroups on different XCDs.

To find the last producer across ranks, stamp stage entry, publish and the end of each consumer wait on every rank;
align finish times to a common phase boundary. In an MI355X TP8 Muse trace the first-to-last rank spread at expert
down projection was 20.1 µs (8 rows) / 21.3 µs (16 rows), plus 9.7 / 11.7 µs to finish the cross-rank reduction.

## Floors

floor(stage) = ramp + bytes this rank must read ÷ **marginal** stream rate. Effective fraction of MI300X peak by
transfer size (idle GPU): tuned 64 MB in-kernel stream ~58%; generic 1 GiB read ~75%, 256 MB ~60%, 64 MB ~31%,
16 MB 8–10%. The fixed part is 60–80% of the time at 16–64 MB. Measure your own: an all-CU stream read after the
oracle's cache flush at two sizes; slope = marginal rate, intercept = ramp. On MI355X MegaMoE the HBM read ceiling
measured ~6.9 TB/s only with per-workgroup contiguous chunks and nontemporal loads; flush with reads, never `fill_`.
In the tuned FlyDSL MiMo layer the byte floor was about half the achieved time and hand-offs another 15–22%.

## Overlap needs its own meter

Once stages share a launch, a faster kernel is not evidence of overlap, and **summed per-stage timers move the wrong
way**: an early-starting consumer charges its waiting to itself (one published case: summed kernel time 62.4 →
102.9 µs while the span fell 61.6 → 37.0 µs). Compare spans, never sums.

Build a per-workgroup phase log (one lane writes `(role, t)` on entering/leaving each role into a preallocated
buffer) and report:

- `overlap_fraction` (wall time with ≥ 2 roles active) **and** a CU-weighted fraction — one lingering workgroup
  can make the first read 1.0;
- only pairs **on** the fused edge; pre-existing intra-producer concurrency and barrier queueing are off-edge (one
  arm read 43% overall and 0.03% on its edge);
- the exit-time spread of the join (tens of ticks across hundreds of blocks = strictly serialized);
- a negative control (the unfused path must read ~0) and a positive control (forced concurrency), plus meter
  overhead from a paired meter-off run. Quote latency only from meter-off runs.

A rise in overlap with no fall in rank-max latency is contention, not overlap. `unknown` is a valid result.

## Correctness that catches persistent-kernel bugs

- **Replay N, not once.** Buffers zeroed at allocation plus identical inputs hide premature reads on replay 1; they
  return the previous generation on replay 2. Run ≥ 100–1000 graph replays with alternating inputs.
- **First call after an input change vs a repeated call**, at tight tolerance: a consumer reading per-launch metadata
  before it is published is wrong only on the first call and heals on repeat (measured relL2 0.045–0.107 against a
  0.10 gate). Symmetric inputs hide it; use a hot source rank that moves every call.
- **A baseline that is not bit-exact on repeated input has a bug** (one shared LDS control word overwritten without a
  barrier gave relL2 0.04–0.08 between repeats). Give each wave its own copy of control words read after a barrier.
- **Poison hand-off inputs** (NaN or a sentinel) before launch and let the wait copy tiles in: a read before the
  wait, or outside the waited range, shows up. Count publishes per tile (exactly once per launch).
- **Races**: on the state you finally save after a sync or LDS change, repeat correctness 3× (a 1-in-N race needs
  ~3N runs for 95%). Stress with a large copy on a second stream.
- **Fresh buffers and fresh processes per sweep variant**: a variant that skips work can read the previous
  variant's correct output and look correct and fast.
- **Prove the path ran**: an opt-in fast path that falls back silently gets measured in its slow form. Print a
  path marker once per process on every rank and refuse to report a number without it. A launch counter that
  advances only when the kernel ran is a direct effect proof; also check kernels per decode step ÷ layers.
- **Hollow check**: with every kernel body emptied, correctness must fail.
- **Decoder-layer comparison**: compare `residual_out` on what the layer adds (`Δ = residual_out − stream_in`) with
  `|d| ≤ tol·(|Δ_ref| + RMS(Δ_ref)) + ulp(res_ref)`; compare the branch to within an ulp of `branch + residual`.
  Router near-ties (top-k boundary gap below a tie band) may route either way: compare against the native output
  with the k-th and (k+1)-th choices swapped, or skip and count them. Index-set outputs: canonical order, compare as
  sets. KV-cache writes on the framework's rounding path must match exactly.
- **Derive bounds, don't fit them**: per-stage bounds from formats, accumulation precision and reduction length;
  a stage with a collective includes every rank's stored-partial rounding plus the sum's rounding (a bound that
  assumed an exact sum failed on the native op itself). Include a multi-step case from an empty cache.

## A/B arms must be two binaries

Flag- or env-gated arms of a caching JIT can execute one identical cached binary: the marker fires, the null
behaves, and the A/B reads ~1.000 — a false null that closes an axis.

- FlyDSL keys only on the **outer** traced function's names and closure scalars; an env var or global read inside a
  nested body does not enter the key. Read the switch in the outer function (or a factory-local referenced by the
  nested kernel) so it becomes a closure value.
- Import-time env reads and in-process compile memos freeze the first value: run **every arm and dose in a fresh
  process**.
- Prove it before spending GPU time: in two processes print the resolved cache key for switch=0 and switch=N
  (must differ) and for switch=0 twice (must match). Report name-normalized ISA hashes per arm.
- Identical ISA for a guard shape proves that guard **cannot** have moved — cheaper and stronger than more reps.
  Enumerate the compiled config each guard resolves to before attributing per-guard results.
- In FlyDSL a compile-time toggle must be `const_expr(FLAG)`; a bare `if PYCONST:` lowers to a device `scf.if` and
  changes the kernel.

## Debugging a fault or a hang in one launch

- **Compile-time truncation ladder**: numbered cut points at semantic boundaries (after role assignment, index
  computation, first load, first barrier, first wait, first publish, epilogue), each a `return` under a compile-time
  constant, so each rung is a different binary. ~33 s per rung in one case. A rung that hangs vs faults answers
  differently; a rung that passes below a failing one means later code masks the fault.
- **Watchdog sized to a healthy run** (3–5× its time, or kill after W seconds of stdout silence), never to the lease
  length.
- **Deterministic vs race**: re-run one failing cut; a stable hang at the same point is usually a wait target that is
  never reached (expected count vs tiles published) — print `{observed, target}` per counter. `observed == 0`
  everywhere means the publish path is not running at all.
- **Confirm before fixing**: a probe printed `num_valid=52864, total_work=4956` and disproved the stale-read theory
  in one run.
- **A publish that "causes" a fault may only expose one**: replace it with a constant store to scratch (`0xBEEF`); if
  it faults identically, a pre-existing address/predicate bug moved with register allocation. Diff the ISA against
  the clean cut; pin wave-uniform bases/predicates to SGPRs with `readfirstlane` before divergent branches; bind
  buffer resources to their real byte extent so a wild index clamps instead of faulting.
- **Static ISA screens** (VGPR, LDS, scratch, instruction counts, with `COMPILE_ONLY`) settle resource hypotheses
  and compile-legality; they cannot refute a latency or overlap hypothesis. Kernels that call a peer runtime at
  trace time (e.g. mori shmem waits) cannot be compiled without live peers — find that out on day one.
- The profiler's VGPR count on gfx950 is in units of 2; read `.vgpr_count` from the ISA.
