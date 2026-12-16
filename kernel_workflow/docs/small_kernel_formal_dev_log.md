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

### How the runner times a launch (`perf_knowledge/expert_skills/kerncap/src/replay.cpp`, HIP path, paired mode)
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

## Step 3 — validation

All formal runs: `ir_verify.sh . --formal` (or `asm_verify.sh`) via `gpu_lock.sh <gpu>`, GPUs 2/3 (identity),
0–2 (candidates), defaults unless stated. Reports under `ir_test_runs/t8_identity`, `t8_validate`, `t8_regress`.

### Constraint 1 — identity never accepted (candidate == K0; HIP: llc rebuild, ISA-identical, byte-different ELF)
Final defaults (1.20 / 0.05):

| session | GPU | status | estimate | CI95 | margin | rule | A/A worst med/p5 | re-measured (reason) |
|---|---|---|---|---|---|---|---|---|
| rms_g1 | 2 | no_significant_gain | 1.00038 | [0.99812, 1.00158] | 0.0151 | median_to_p5 | 1.139 | 0 |
| rms_g2 | 2 | no_significant_gain | 1.00038 | [0.99626, 1.00225] | 0.0150 | median_to_p5 | 1.104 | 1 (baseline_drift 0.106) |
| rms_g3 | 2 | no_significant_gain | 1.00265 | [1.00001, 1.00475] | 0.0151 | median_to_p5 | 1.169 | 1 (baseline_drift 0.150 + med/p5 1.253) |
| pre_f1 | 2 | no_significant_gain | 1.00131 | [0.99846, 1.00334] | 0.0103 | median_to_p5 | 1.081 | 0 |
| pre_f2 | 2 | no_significant_gain | 1.00077 | [0.99870, 1.00209] | 0.0104 | median_to_p5 | 1.080 | 0 |
| pre_f3 | 2 | no_significant_gain | 0.99897 | [0.99733, 1.00099] | 0.0104 | median_to_p5 | 1.071 | 0 |
| hip_g1 | 3 | no_significant_gain | 1.00207 | [0.99863, 1.00327] | 0.0118 | median_to_p5 | 1.073 | 1 (clock_under_load: fclk 1550 vs 1300) |
| hip_g3 | 3 | no_significant_gain | 0.99947 | [0.99807, 1.00120] | 0.0118 | median_to_p5 | 1.086 | 0 |
| hip_g4 | 2 | no_significant_gain | 0.99779 | [0.99646, 0.99999] | 0.0110 | median_to_p5 | 1.086 | 0 |
| triton_f1 (GEMM 389 µs) | 3 | no_significant_gain | 1.00021 | [1.00003, 1.00035] | 0.0005 | median_to_min | — | 0 |
| hip_g2 | 3 | infrastructure_unhealthy | pre-session preflight: GPU 3 use 9 %, no process (co-tenant) | | | | | |

Earlier sessions with the first-try defaults (1.12 / 0.03), also all `no_significant_gain`: rms_f1–f3
([0.99811, 1.00228], [0.99731, 1.00414], [0.99962, 1.00882]), hip_f1/f3 ([0.99999, 1.00225], [0.99589, 1.00191]),
gluon_f1 (GEMM, legacy rule, [0.99942, 1.00005]); hip_f2 infra (GPU 3 use 8 %). rms_f2/f3 each lost one quiet
batch to the 1.12 ceiling (1.127/1.125) — the reason the default moved to 1.20/0.05. ASM identity (patch route,
`t8_regress/asm_ws`, GPU 2): correctness pass, `no_significant_gain` 1.00005 CI [0.99970, 1.00022].
Every short-kernel identity session now ends with a verdict (before: 0 of 11 measured sessions); CIs contain
1.0 except rms_g3 / hip_g4 / triton_f1, which miss it by < 0.0001 and are not accepted because of the margin
(0.2 µs absolute ≈ 1.1–1.5 % for 13–19 µs kernels, + slot-bias charge).
Observations: in-batch clocks are GPU-specific (GPU 2 runs the replay at 1800/1300 MHz, GPU 3 at 1300/900, same
binary) — the reason the reference is the same session's A/A. Quiet A/A worst median/p5 1.07–1.17; every
re-measured batch above had a measurable cause (median +10–15 % vs A/A, or a different in-batch fclk).

### Constraint 2 — real disturbance fails closed (HIP r2_d0 candidate, a real 1.115x, `t8_validate/hip_load_ws`)
Background load = `bgload.py` 4096² bf16 matmul loop, 100 % duty, on the SAME GPU 2, started by me inside
`gpu_lock.sh 2` (`with_load.sh`), killed afterwards (checked: no `bgload.py` left).

| test | gates | status | detail |
|---|---|---|---|
| A: load for the whole session | default | `infrastructure_unhealthy` | pre-session preflight: GPU 2 use 100 %, stale/invisible KFD process |
| B: load for the whole session | `GEAK_GPU_PREFLIGHT=0 GEAK_REALCAP_BLOCK_HEALTH=0` (measurement detectors alone) | `unstable` (`environment`) | A/A spread median/p5 3.19 > 1.20 (calibration disturbed); batch 0 re-measured; estimate 1.008 [0.994, 1.018] |
| C: load starts at the first A/B batch (after a clean A/A; `after_runs.sh 4`) | same as B | `unstable` (`environment`) | A/A clean (worst med/p5 1.111); batch 0: baseline drift 10.1, med/p5 9.03 → re-measured → still shifted; estimate 1.000 [0.983, 1.011] |
(A first try of C started the load too early — a regex matched its own command line — and a second try never
started it; that clean run is a valid extra measurement of the candidate: `accepted` 1.1149 [1.1142, 1.1166],
`t8_validate/hip_r2_f2_noload.json`.)

### Constraint 3 — known regression not accepted
`t8_identity/hip_slow_ws`: `tail call void @llvm.amdgcn.s.sleep(i32 32)` at the entry of the captured
wvSplitK kernel (static gate allow, isa_diff 15) → correctness pass, `no_significant_gain` 0.94514
CI [0.94430, 0.94738] (≈5.5 % slower, measured as such). Unit tests cover 0.95x synthetic.

### Constraint 4 — long kernels unchanged
Gluon / Triton GEMM identity: legacy `median_to_min` rule selected automatically (A/A median/min ≈ 1.02–1.04),
`no_significant_gain` (above). Gluon t6 final patch on a fresh `ir_preprocess` (`t8_validate/gluon_ws`,
`patch -p1 < t6_gluon/.../final_patch.diff`, GPU 0): correctness pass, **`accepted` 1.43273 CI [1.43252, 1.43358]**
(t6: 1.4306 [1.4300, 1.4313]; t6 audit: 1.4313 [1.4287, 1.4348]).

### Constraint 5 — correctness/static gates untouched
No change to correctness, restore, poisoning, rebuild fidelity, ABI or static gates (diff: harness timing
statistics, gpu_lock clock gate, telemetry). Re-check: FlyDSL no-store candidate (`t8_regress/flydsl_nostore_ws`,
0 buffer stores) → `realcap: 4/5 regions equivalent (need all)`, `CORRECTNESS=fail`, rc 1. Every formal above:
correctness pass (generated-persistent). The kerncap runner is unchanged (no reinstall needed; `KERNCAP_READY=1`).

### Previously blocked real candidates (fresh `ir_preprocess.sh` work dirs + `patch -p1 < round_2/engineer_0/best_patch.diff`)
| candidate | preprocess | static | correctness | formal |
|---|---|---|---|---|
| HIP wvSplitK r2_d0 (`t8_validate/hip_ws`, GPU 0) | FROZEN=1, `isa_identical` | allow, ir_diff 967, isa_diff 842 | pass | **`accepted` 1.11557 CI [1.11455, 1.11750]** (+ 1.11489 [1.11420, 1.11660] on GPU 2) |
| FlyDSL rmsnorm r2_d0 (`t8_validate/flydsl_ws`, GPU 1, then 2) | FROZEN=1 | allow, ir_diff 175, isa_diff 365 | pass | **`accepted` 1.04592 CI [1.04147, 1.04646]**, 2nd session `accepted` 1.04809 [1.04380, 1.04945] |
Both match the t6 screening/formal point estimates (1.110x, ≈1.046x) that were previously refused as `unstable`.

### Regressions
```
cd kernel_workflow/asm/backend && $KPY -m pytest tests -q            # 50 passed (30 old + 20 new)
cd kernel_workflow/ir/backend && PYTHONPATH=$PWD:$PWD/../../asm/backend:<flydsl022> $KPY -m pytest tests -q   # 90 passed
cd perf_knowledge/expert_skills/kerncap && PYTHONPATH=. .venv/bin/python3 -m pytest tests/unit -q                                   # 225 passed
node kernel_workflow/scripts/test_asm_lane.js                       # PASS; all 14 test_*.js PASS; test_lane_stop.mjs rc 0
bash perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh --check-only                   # KERNCAP_READY=1
git diff 91ea5a45 -- kernel_workflow/kernel_workflow.js kernel_workflow/kernel_lane.js   # empty
```

### End-to-end IR runs (same args as t6, `exp_root` → t8; budget 4, min_improve 0.003)
```
node interface/runtime/engine/run_workflow.mjs kernel_workflow/kernel_workflow.js \
  --args-file ir_test_runs/t8_<r>/args.json --profile claude --result-file ir_test_runs/t8_<r>/result.json
```
| run | GPU | wall | agents | candidates (formal) | result |
|---|---|---|---|---|---|
| HIP wvSplitK c2 (`t8_hip`) | 1 | 56 min | 23, 0 schema fail | r1_d0 `accepted` 1.0198 [1.0180, 1.0237]; r1_d1 `no_significant_gain` 1.0059 [1.0049, 1.0074]; r1_d2 failed (no formal); r2_d0 `accepted` 1.0357 [1.0302, 1.0392] | **validated `accepted` 1.0362x CI [1.0347, 1.0369]**, correctness pass, `stopped_by=budget`, `realigned` |
| FlyDSL rmsnorm m32n4096 (`t8_flydsl`) | 3 | 36 min | 22, 0 | r1_d0 `infrastructure_unhealthy` (pre-session preflight, GPU 3 use 7 %, no process) then `unstable` 1.0187; r1_d1 `unstable` 1.0164; r1_d2 `no_significant_gain` 1.0045 [1.0021, 1.0068]; r2_d0 `accepted` 1.0484 [1.0402, 1.0492] | **validated `accepted` 1.0426x CI [1.0365, 1.0479]**, correctness pass, `stopped_by=budget`, `aligned` |
t6 (before the fix): both runs ended "validated no-op (1.0)", every candidate `unstable`/infra. Now both lanes
commit a formally accepted patch; `no_significant_gain` verdicts (1.0045–1.0059, below the ≈1.1–1.5 % margin)
show small effects are still not over-claimed.

The two FlyDSL `unstable` sessions came from the new in-batch clock rule: "A/A batches ran at different clocks"
(fclk 1300 vs 1550, 1800 vs 1300) on GPU 3. That is a real fabric-clock difference between the calibration
batches (GPU 3 has frequent co-tenant bursts — the same GPU twice failed the pre-session busy check), so it
fails closed by design. Its cost is lost verdicts on a noisy GPU; a possible follow-up is to re-measure a
disagreeing A/A batch once (as A/B batches are) instead of ending the session — not done here, to keep the
validated protocol unchanged.

## Open issues / notes
- Quiet A/A worst median/p5 reached 1.17 (rmsnorm) against the 1.20 absolute ceiling; exceeding it ends the
  session `unstable` (fail closed, never `accepted`).
- A light co-tenant (30 % duty matmul) is not separable from quiet noise by spread; it also did not move the median.
- In-batch clock rule: A/A clock disagreement ends the session (see above).
- Role prompts (`roles/ir/ir_benchmark.md`, `ir_tech_lead.md`) still say ≈10–20 µs kernels "often end `unstable`";
  left unchanged (the e2e runs were in flight, and the advice to prefer large-delta levers still holds given the
  ≈1.1–1.5 % absolute-margin floor).
- Diagnostic tools live outside the repo in `/home/liuji/GEAK_lowlevel_dev/small_kernel_dev_run/diag/`.

STATUS: DONE
