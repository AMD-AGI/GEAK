# Small-kernel formal measurement — dev log

Problem: every formal session of the ≈13–19 µs kernels (FlyDSL rmsnorm m32n4096, FlyDSL preshuffle m512, HIP
wvSplitK c2) ended `unstable` (`environment`: batches rejected by `median_to_min` 1.6–1.8 > 1.15) or
`infrastructure_unhealthy` (fclk drift 250/500 MHz), including real candidates with tight CIs (HIP r2_d0 1.110x
[1.109, 1.112]); long kernels (≈0.39 ms GEMMs) were fine. See `ir_multilang_dev_log.md` "Open issues".

Node: container `avo-kernel-001`, ROCm 7.2, MI300X gfx942, GPUs 0–3 only, DPM `power_dpm_force_performance_level=auto`
(nothing was changed; all clock data below is read-only sysfs / `rocm-smi --show*`).

## Step 1 — diagnosis

Tools (dev only, not part of the product): `/home/liuji/GEAK_lowlevel_dev/small_kernel_dev_run/diag/`
- `aa_raw.py <verify_hsaco> <capture> <tag> [blocks] [iters]` — runs the work dir's generated persistent runner
  (the formal backend) with K0 as both modules (`--paired-hsaco capture/kernel.hsaco`, warmup 20, 300 iterations,
  `KERNCAP_RESTORE_MODE` default = device: D2D restore + idle max(2 ms, 2×(kernel+restore)) + 512 MiB flush fill)
  and summarizes every observation's raw per-launch `raw_ns` (min/p1/p5/p25/median/p95/max, median/min,
  median/p5, fraction of launches < 0.9×median).
- `first_obs.py` (positions of > 2×median launches), `clk_sampler.sh` / `decay.sh` (sysfs `pp_dpm_fclk/mclk/sclk`,
  `gpu_busy_percent`), `health_after.py` (`gpu_lock.formal_health_snapshot` right after a replay),
  `bgload.py` + `with_load.sh` (looping torch bf16 matmul on the locked GPU, optional duty cycle).
All on GPU 2 under `gpu_lock.sh 2`, GPU otherwise idle.

### How the runner times a launch (`tools/kerncap/src/replay.cpp`, HIP path, paired mode)
Per timed launch: `restore_memory()` (synchronous `hsa_memory_copy` of every region from the pristine VRAM copy) →
`restore_module_variables()` → `settle_after_restore()` (host sleep max(2000 µs, 2×(last kernel + restore)),
then a synchronous 512 MiB `hsa_amd_memory_fill`) → `hipEventRecord(start, null stream)` →
`hipModuleLaunchKernel` → `hipEventRecord(end)` → `hipEventSynchronize(end)` → `hipEventElapsedTime`.
Restore/idle/flush are outside the timed window; the window is "start marker → kernel → end marker", i.e. it
includes the CP dispatch latency and the wake-up from the idle gap (sclk sits at 132 MHz between launches).
Timer granularity is 40 ns (values are multiples of 0.04 µs) — irrelevant at µs scale.
Per process: `--paired-warmup 20` interleaved warm-up pairs (40 launches), then the blocks (4 observations ×
300 launches each).

### A/A per-launch distribution on an idle GPU (device restore, defaults)
4 processes × (2–3 blocks × 4 observations) per kernel, 300 launches each:

| kernel | obs | median | min | median/min (range, median) | median/p5 (range) | launches < 0.9×median | median − min |
|---|---|---|---|---|---|---|---|
| FlyDSL rmsnorm m32n4096 | 44 | 14.26 µs | 8.61 | [1.147, 1.659], 1.531 | [1.063, 1.084] | ≤ 3.7 % | 4.99 µs |
| FlyDSL preshuffle m512 | 44 | 19.27 µs | 14.66 | [1.153, 1.312], 1.289 | [1.055, 1.072] | ≤ 2.3 % | 4.29 µs |
| HIP wvSplitK_hf_sml c2 | 44 | 18.06 µs | 10.09 | [1.133, 1.798], 1.435 | [1.048, 1.074] | ≤ 3.0 % | 5.48 µs |
| Gluon GEMM (long) | 8 | 395.7 µs | 379.0 | [1.016, 1.038], 1.020 | [1.010, 1.013] | 0 | 7.81 µs |

Per-process medians: rmsnorm 14.19–14.38, preshuffle 19.15–19.31, HIP 16.82–18.14 µs (the persistent harness's
per-process level shift that the reciprocal role-swap cancels).

Findings
1. **median/min ≈ 1.3–1.8 is intrinsic to short kernels on this node**: present in A/A on a quiet GPU, in
   every observation, in every process/batch, stable over time. It is the same in the earlier formal sessions'
   A/A blocks (rmsnorm A/A 1.31–1.63, HIP A/A 1.12–1.82) as in their rejected and their kept batches.
2. **Its source is a sparse fast tail of fixed absolute size**: ≈1–4 % of launches, scattered at random positions
   (no periodicity, not at process start), complete 3–6 µs faster than the median. median − min is ≈4–8 µs for
   *every* kernel, including the 395 µs GEMM; it only dominates the ratio when the kernel is ≈15 µs. Because a
   min over 300 launches is the extreme order statistic of that tail, median/min measures the tail, not the
   batch. median/p5 (immune to a < 5 % tail) is 1.05–1.08 for the short kernels and ≈1.01 for the GEMM.
3. **It is not the idle restore gap, the flush or the restore** (rmsnorm, 1 process each):

   | variant | median | median/min | median/p5 |
   |---|---|---|---|
   | default (idle 2 ms + 512 MiB flush) | 14.3 | 1.39–1.64 | 1.067–1.080 |
   | `KERNCAP_RESTORE_IDLE_US=0 IDLE_RATIO=0` | 17.5–17.8 | 1.13–1.38 | 1.028–1.037 |
   | `KERNCAP_RESTORE_FLUSH_BYTES=0` | 13.3–13.4 | 1.24–1.59 | 1.064–1.081 |
   | no idle, no flush | 17.1–17.5 | 1.23–1.52 | 1.019–1.033 |
   | idle 20 ms | 18.6–20.7 | 1.16–1.55 | 1.071–1.191 (p95 ≈ 80 µs: deeper power state) |

   The fast tail survives every variant, so it is not a clock ramp after the idle gap: it is jitter in the fixed
   launch/dispatch/event-timestamp overhead inside the event-timed window. (The restore conditions move the
   median — duty-cycle/power-state effects already documented in `replay.cpp` — but not the tail.)
4. **A real disturbance looks different** (A/A rmsnorm with a matmul loop on the same GPU):

   | background load | median | median/min | median/p5 | p95 |
   |---|---|---|---|---|
   | none (above) | 14.3 | 1.15–1.66 | 1.063–1.084 | 15.7–18 |
   | 4096² bf16 matmul, 100 % | 27.6–27.7 | 1.60–1.75 | 1.32–1.41 | 30–44 |
   | 4096² matmul, 30 % duty | 14.2–14.4 | 1.41–1.66 | 1.10–1.12 | 29–30 |
   | 1024² matmul, 10 % duty | 14.1–14.3 | 1.33–1.66 | 1.07–1.10 | 19 |

   median/min cannot tell a fully loaded GPU (1.60–1.75) from a quiet one (1.15–1.66): the ceiling 1.15 is
   both always-firing and blind for short kernels. median/p5 separates them (quiet ≤ 1.084, 30 % duty ≥ 1.10,
   full load ≥ 1.32); the full load also doubles the median (caught by the existing baseline-drift check vs A/A).
5. **Second, independent artifact — process start-up**: in the *first* observation of every runner process,
   every 16th launch (indices 15, 31, 47, …) takes ≈ 40–60 µs, for the first ≈ 330–340 launches of the process
   (rmsnorm and HIP alike). It is count-based, not time-based (same end point with a 6 ms idle gap, and with
   100 warm-up pairs it ends at index ≈127 of the first observation = launch ≈ 327). With 20 warm-up pairs (40
   launches) ≈ 6 % of the first observation's launches are hit, so p95/median ≈ 3.1–4.5 > 3 and the runner flags
   the observation `contaminated` (seen in the old rmsnorm sessions: `contaminated_observations=6`, one per
   process). With 200 warm-up pairs (400 launches) it is gone (first-observation p95/median 1.17). The GEMM is
   not affected (its first-observation p95 is normal): a ≈30 µs hiccup is hidden behind a 0.4 ms kernel.

### fclk preflight
What is sampled: `gpu_lock.formal_health_snapshot()` runs `rocm-smi --showuse --showmemuse --showclocks
--showtemp --json` (+ KFD process list), ≈0.43 s per call, at every batch boundary (before and after, 2
consecutive clean samples, up to 8 attempts, 0.25 s apart); the first stable sample after the precondition run is
the session reference; later samples must have **exactly** the reference fclk and mclk (`GEAK_GPU_FORMAL_MAX_CLOCK_DRIFT_MHZ=0`).
The sample is taken with the GPU idle.

Data
- DPM levels: fclk {1300, 1550, 1800} MHz, mclk {900, 1100, 1300} MHz, perf level `auto`. Idle = 1300/900.
- During any replay (short kernels included: restore copies + 512 MiB flush fill per launch) fclk/mclk go to
  1800/1300 within 0.3 s of process start and **stay there for the whole timed run**; they decay to 1300/900
  ≈ 0.26 s after the process ends (`decay.sh`, 50 ms sampling). On GPU 2 during my A/A runs: 311 of 363 samples
  at 1800/1300; the 1300 samples are the gaps between processes.
- On GPUs 0/1/3 (not used by me, 15 min, 0.25 s sampling): fclk was elevated (1550/1800) for 32–34 s each,
  31 of those seconds simultaneously on all three, always with a small busy% (≈ 2–6 %, below the 5 % "use"
  gate at times): system-wide transient activity from other processes in the container (e.g. a HIP runtime
  initializing every visible GPU), not a property of the GPU under test.
- `health_after.py`: right after a replay, the first health sample lands ≈0.43 s later — after the decay — and
  reads 1300 (4/4 reps). So the failures are (a) a reference or later sample that lands on such a transient
  co-tenant burst (or the tail of the decay) and (b) the exact-equality rule turning one stale idle reading into
  a session-wide failure (a reference taken at 1550 makes every later idle 1300 sample "drift 250").

Does fclk drift correlate with measured kernel time? No mechanism and no evidence: the timed launches always
run at the DPM level our own replay drives (1800/1300), regardless of the idle level between batches; per-process
medians are stable (rmsnorm 14.19–14.38 µs) while idle readings between processes alternate between levels.
The idle equality check samples a DPM state that the measurement never runs in. Real clock-policy changes
(someone pinning clocks / perf level / DPM table) would show up in `power_dpm_force_performance_level` and the
`pp_dpm_*` level tables, and a real in-batch clock change would show up in the in-batch telemetry and the
baseline-drift check.

### Conclusions for the fix
- The `median_to_min` batch detector must not use the min for kernels whose own A/A spread already exceeds the
  ceiling; a robust low quantile (p5) carries the information (findings 2, 4). Keep the absolute min-based rule
  unchanged where A/A shows it is meaningful (long kernels).
- Warm-up must cover the ≈340-launch start-up artifact in formal sessions (finding 5).
- The fclk gate should check the clock *policy* at idle, and clocks *under load* during each batch, instead of
  exact equality of an idle DPM level.

## Step 2 — fix (harness + gpu_lock only; the kerncap runner is unchanged)

1. **Calibrated batch spread detector** (`geak_asm_harness._batch_spread_policy`, `_batch_environment_shift`).
   Per observation the harness now also computes p5 from the runner's `raw_ns` (`timing.p5`, nearest rank
   `sorted[ceil(0.05 n) − 1]`, same convention as the runner's p95). After the A/A calibration:
   - every A/A observation has median/min ≤ `GEAK_REALCAP_MAX_BATCH_MEDIAN_TO_MIN` (1.15, long kernels) or
     per-launch samples are missing → **legacy rule, unchanged**: batch median/min > 1.15 is a shift;
   - otherwise (the kernel's own A/A already exceeds 1.15: the fast-tail regime) → **median/p5 rule**: a batch
     is shifted when any observation's median/p5 > min(`GEAK_REALCAP_MAX_BATCH_MEDIAN_TO_P5` = 1.20,
     A/A worst median/p5 + `GEAK_REALCAP_BATCH_SPREAD_EXCESS` = 0.05). An observation without samples is judged
     by its median/min (fail closed). An A/A observation above 1.20 marks the session `unstable`
     (`environment`) — the calibration itself was disturbed (new; the old code did not check A/A spread).
   Defaults from the data: quiet per-observation median/p5 1.05–1.13 (diagnosis + the first formal sessions:
   one quiet rmsnorm batch at 1.127 was discarded by a first-try ceiling of 1.12, so 1.12/0.03 was too tight);
   full co-tenant matmul 1.32–1.41 (+ doubled median → also `baseline_drift`). A 30 %-duty co-tenant (1.10–1.12,
   no median shift) is not separable from quiet noise by spread; it also did not move the median.
   Baseline drift (`GEAK_REALCAP_MAX_BATCH_BASELINE_DRIFT` 0.1), re-measure budget, cooldown unchanged.
2. **Formal warm-up floor** `GEAK_HIP_ABI_FORMAL_MIN_WARMUP` = 200 pairs (400 launches) in `_hip_abi_persistent_run`
   when `formal=True` (screening keeps `GEAK_HIP_ABI_WARMUP` = 20; a larger `GEAK_HIP_ABI_WARMUP` still wins).
   Covers the ≈340-launch start-up artifact so the first observation is no longer `contaminated`. Inputs are
   still restored before every launch (warm-up included); no repetition inside a timed window was added, so
   in-place kernels keep exact semantics (an inner repetition loop would time a kernel on its own outputs
   unless a restore — itself a GPU operation — sat inside the window; rejected for that reason).
3. **Clock gates measure what matters.**
   - `gpu_lock.formal_health_snapshot`, `GEAK_GPU_FORMAL_CLOCK_GATE=policy` (default): the sysfs clock *policy*
     (`power_dpm_force_performance_level` + the fclk/mclk DPM level tables) must equal the session reference
     (`clock policy changed` → hard `infrastructure_unhealthy`, not retried). Under `auto` the idle fclk/mclk level
     is recorded but no longer equality-gated; under any other level (fixed clocks expected), if the policy
     cannot be read, or with `GEAK_GPU_FORMAL_CLOCK_GATE=idle_level`, the legacy exact equality applies.
   - In-batch: `realcap.telemetry` now samples fclk/mclk (sysfs, under load, every 0.2 s). The A/A batches'
     median fclk/mclk become the session's clock reference; an A/B batch whose median differs is a shift
     (`clock_under_load`, re-measured, then `unstable`); A/A batches that disagree → `unstable`. Without
     telemetry there is no reference and nothing changes. Observed: every batch median 1800/1300 MHz.
   Not changed: busy/process gate, temperature gates, stale-KFD handling, pre-session `preflight_gpu`.

Reported in `measurement_contract.batch_environment_policy.{spread_policy,clock_policy}`, the shift dicts
(`worst_median_to_p5`, `median_to_p5_ceiling`, `clock_reference_mhz`, `batch_clocks_mhz`) and batch telemetry.

Unit tests: `kernel_workflow/asm/backend/tests/test_small_kernel_formal.py` (20): long-kernel legacy rule kept
(with and without policy), short-kernel p5 rule (quiet passes, the old rule rejects the same batch, 30 %/100 %
loads flagged), absolute cap, disturbed A/A, missing samples fail closed, clock-under-load gate, synthetic
formal sessions (identity → `no_significant_gain`, 1.10x → `accepted`, 0.95x regression → not accepted,
persistent disturbance → `unstable/environment`, one disturbed batch re-measured, disturbed A/A → `unstable`),
formal warm-up floor and p5 robustness, health clock gate (idle DPM excursion under `auto` passes, policy
change fails, fixed level / unreadable policy / `idle_level` keep exact equality, invalid gate rejected),
telemetry fclk/mclk parsing.
