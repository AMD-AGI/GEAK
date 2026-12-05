# IR overlay — Benchmark Engineer (ir_benchmark)

Applies when `TARGET_LANGUAGE` is `ir`; it replaces steps 1–3 of `benchmark_engineer.md` and fixes the
COMMANDMENT contents. Do not write any harness: the workspace already holds `kernel.ir` (TTGIR / HIP LLVM IR /
FlyDSL LLVM-dialect MLIR per `meta.json` `ir_lang`), `ref.co` / `ref.ir` / `ref.s` (frozen baseline),
`meta.json` (capture, `ir_lang`, `triton_options` / `kernel_ir_lines` / `runtime_env`, `specialization_status`) and `generated_persistent_harness/`. `IR=$WORKFLOW_DIR/ir`
(equivalently `$SKILL_DIR/ir`). Every command re-lowers `kernel.ir` before it measures.

## COMMANDMENT (write these exact commands, with the concrete workspace path)

- `SETUP` — `cd <workspace>`
- `BUILD_ONLY` (no GPU; G0 re-lower through the language's compiler + kernarg ABI, LDS and rebuild-fidelity checks,
  G1 static feedback) — `cd <workspace> && bash $IR/scripts/ir_verify.sh . --build-only ./candidate.co`.
  `GEAK_RESULT_INFRA_STATUS=static_reject` = the IR edit lowered to identical AMDGCN (no-op).
- `CORRECTNESS` (G2: every captured output region vs K0, outputs pre-filled with 0xFF) —
  `cd <workspace> && bash $SKILL_DIR/scripts/gpu_lock.sh $GPU_ID bash $IR/scripts/ir_verify.sh . --correctness`
- `BENCHMARK` — same with `--benchmark` (`GEAK_RESULT_LATENCY_MS`).
- `FULL_BENCHMARK` (G3 paired screening: K0 and candidate resident in one process) — same with
  `--full-benchmark`. Prints `GEAK_RESULT_SPEEDUP` = K0 time / candidate time.
- `FORMAL` (commit evidence: correctness + A/A calibration + reciprocal ABBA + bootstrap 95% CI) —
  same with `--formal` (≈2 min): run it with `nohup bash -c '<cmd>; echo FORMAL_EXIT=$?' > <log> 2>&1 &`
  and poll.
- `PROFILE` (static, no GPU) — see `roles/ir/ir_profile.md`: `ir_static_feedback.json`,
  `python3 $IR/backend/ir_probe.py parse --ir-file kernel.ir --lang triton` (Triton/Gluon only), and
  `asm_static_profile.py` on `ref.s` / `candidate.s` with `--meta meta.json` (selects `meta.kernel`).
- `PARSE` — one case, named by the kernel symbol. Correctness passes only with
  `GEAK_RESULT_CORRECTNESS=pass` AND `GEAK_RESULT_CORRECTNESS_BACKEND=generated-persistent`. Timing is
  valid only with `GEAK_RESULT_PERF_BACKEND=generated-persistent` and `GEAK_RESULT_CONTAMINATED=false`.
  Speedup = `GEAK_RESULT_SPEEDUP`; formal also prints `GEAK_RESULT_SPEEDUP_CI_LOW/HIGH`,
  `GEAK_RESULT_SPEEDUP_COV`, `GEAK_RESULT_FORMAL_STATUS` (`accepted` = CI lower bound clears the A/A
  margin). `FAIL`, a non-zero exit, a build error, or any `GEAK_RESULT_INFRA_STATUS` other than `healthy`
  (`static_reject`, `abi_mismatch`, `oracle_capture_mismatch`, `infrastructure_unhealthy`) is not a timing.
- `METRIC` — the paired speedup vs K0 (`GEAK_RESULT_SPEEDUP`), not a ratio of latencies from different
  processes. `optimized_ms = baseline_ms / speedup`. The verified number is the formal speedup.
- `MODIFIABLE FILES` — `kernel.ir` only. Never edit `ref.*`, `kernel.src`, `meta.json`, `harness.py`,
  `generated_persistent_harness/`, the capture, or anything outside the workspace. Never set
  `HIP_VISIBLE_DEVICES`; never use `GEAK_PERF_BACKEND` other than generated-persistent; never pass
  `--exploratory` (the source / diff oracles are disabled and the script refuses them).

## Baseline (replaces step 5)

On the unedited workspace:
1. `CORRECTNESS` must pass (identity kernel.ir re-lowered vs K0). If not, setup is broken:
   `reliable:false`, stop.
2. `BENCHMARK` 3× → `latency_ms` = median of `GEAK_RESULT_LATENCY_MS`.
3. `FULL_BENCHMARK` 1× → the A/A screening speedup; expect ≈1.0. Outside [0.98, 1.02] → rerun once on
   the next GPU of `GPU_ID`'s pool; still outside → `reliable:false`.

Write `EVAL_DIR/baseline_timing.json` as in `benchmark_engineer.md` with one test case
`{"name": "<kernel>", "latency_ms": <median>}` and add `"aa_screening_speedup": <value>`.
Return the usual JSON; `baseline_geomean_ms` = that latency; `benchmark_cmd` = the FULL_BENCHMARK inner
command; `parse_hint` summarises PARSE above.

Languages: the commands are identical for every `ir_lang`; `ir_verify.sh` injects the task environment
(`meta.runtime_env`, e.g. FlyDSL's private `PYTHONPATH`) itself — do not add environment variables. HIP
builds re-run `llc` on the whole TU (~10 s per build). Small kernels (≈10–20 µs: wvSplitK, FlyDSL rmsnorm)
are measured normally: the formal calibrates its batch-spread check on the session's own A/A, so an
identity baseline ends `no_significant_gain`. `GEAK_RESULT_FORMAL_STATUS=unstable` now means a real
disturbance during the session (co-tenant GPU load, clock change) — that is no timing evidence, not a
failure of the workspace. `rebuild_not_faithful` / `oracle_capture_mismatch` on the baseline mean the
workspace is invalid: report `reliable:false`.
