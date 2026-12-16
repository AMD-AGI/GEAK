# ASM / binary overlay — Benchmark Engineer (asm_benchmark)

Applies when `TARGET_LANGUAGE` is `asm` or `binary`; it replaces steps 1–3 of `benchmark_engineer.md`
and fixes the COMMANDMENT contents. Do not write any harness: the workspace already holds `ref.co` (K0),
`kernel.s`, `meta.json` (with the capture path) and `generated_persistent_harness/`. `ASM=$WORKFLOW_DIR/asm`
(equivalently `$SKILL_DIR/asm`).

## COMMANDMENT (write these exact commands, with the concrete workspace path)

Every command takes the build route from the environment: each agent prefixes it with
`ASM_ROUTE=<the ASM_ROUTE value in its own prompt>` (`patch` early in the run, `auto` after the lane
escalates). The COMMANDMENT states this rule instead of hard-coding a route.

- `SETUP` — `cd <workspace>`
- `BUILD_ONLY` (no GPU; G0 assemble + G1 static ABI/resource gate) —
  `cd <workspace> && bash $ASM/scripts/asm_verify.sh . --build-only ./candidate.co`
- `CORRECTNESS` (G2: every captured output region vs K0, byte-exact unless the capture ships a policy) —
  `cd <workspace> && bash $SKILL_DIR/scripts/gpu_lock.sh $GPU_ID bash $ASM/scripts/asm_verify.sh . --correctness`
- `BENCHMARK` — same with `--benchmark` (`GEAK_RESULT_LATENCY_MS`).
- `FULL_BENCHMARK` (G3 paired screening: K0 and candidate resident in one process) — same with
  `--full-benchmark`. Prints `GEAK_RESULT_SPEEDUP` = K0 time / candidate time.
- `FORMAL` (commit evidence: correctness + A/A calibration + reciprocal ABBA + bootstrap 95% CI) —
  same with `--formal`. Takes 10–15 min on large captures: run it with
  `nohup bash -c '<cmd>; echo FORMAL_EXIT=$?' > <log> 2>&1 &` and poll.
- `PROFILE` (static, no GPU) — `python3 $ASM/backend/asm_static_profile.py <workspace>`
- `PARSE` — one case, named by the kernel symbol. Correctness passes only with
  `GEAK_RESULT_CORRECTNESS=pass` AND `GEAK_RESULT_CORRECTNESS_BACKEND=generated-persistent`. Timing is
  valid only with `GEAK_RESULT_PERF_BACKEND=generated-persistent` and `GEAK_RESULT_CONTAMINATED=false`.
  Speedup = `GEAK_RESULT_SPEEDUP`; formal also prints `GEAK_RESULT_SPEEDUP_CI_LOW/HIGH`,
  `GEAK_RESULT_SPEEDUP_COV`, `GEAK_RESULT_FORMAL_STATUS` (`accepted` = CI lower bound clears the A/A
  margin). `FAIL`, a non-zero exit or `GEAK_RESULT_INFRA_STATUS=infrastructure_unhealthy` is not a timing.
  Build telemetry: `GEAK_RESULT_BUILD_ROUTE`, `GEAK_RESULT_RESOURCE_DELTA` and `build_route.json`.
- `METRIC` — the paired speedup vs K0 (`GEAK_RESULT_SPEEDUP`), not a ratio of latencies from different
  processes. `optimized_ms = baseline_ms / speedup`. The verified number is the formal speedup.
- `MODIFIABLE FILES` — `kernel.s` (or `window.s` when present). Never edit `ref.co`, `meta.json`,
  `harness.py`, `generated_persistent_harness/`, the capture, or anything outside the workspace.
  Never set `HIP_VISIBLE_DEVICES`; never use `GEAK_PERF_BACKEND` other than generated-persistent.

## Baseline (replaces step 5)

On the unedited workspace with `ASM_ROUTE=patch`:
1. `CORRECTNESS` must pass (identity kernel.s vs K0). If not, setup is broken: `reliable:false`, stop.
2. `BENCHMARK` 3× → `latency_ms` = median of `GEAK_RESULT_LATENCY_MS`.
3. `FULL_BENCHMARK` 1× → the A/A screening speedup; expect ≈1.0. Outside [0.98, 1.02] → rerun once on
   the next GPU of `GPU_ID`'s pool; still outside → `reliable:false`.

Write `EVAL_DIR/baseline_timing.json` as in `benchmark_engineer.md` with one test case
`{"name": "<kernel>", "latency_ms": <median>}` and add `"aa_screening_speedup": <value>`.
Return the usual JSON; `baseline_geomean_ms` = that latency; `benchmark_cmd` = the FULL_BENCHMARK inner
command; `parse_hint` summarises PARSE above.
