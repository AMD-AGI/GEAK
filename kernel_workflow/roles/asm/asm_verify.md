# ASM / binary overlay — Verify Engineer (asm_verify)

Applies when `TARGET_LANGUAGE` is `asm` or `binary`; replaces steps 2–6 of `verify_engineer.md`.
`ASM=$SKILL_DIR/asm`. `ASM_ROUTE` is given in your prompt.

1. Step 0 and step 1 of `verify_engineer.md` unchanged (clean copy of `CANONICAL`, `git apply "$PATCH"`;
   the copy needs no `.git` for `git apply`). The patch may touch only `kernel.s` / `window.s`; anything
   else → `status:"rejected"`.
2. One formal session (correctness + A/A calibration + reciprocal ABBA + bootstrap CI). It takes
   10–15 min, so background it and poll:
   ```bash
   cd "$WS" && nohup bash -c "ASM_ROUTE=<ASM_ROUTE> bash $SKILL_DIR/scripts/gpu_lock.sh $GPU_ID \
     bash $ASM/scripts/asm_verify.sh . --formal; echo FORMAL_EXIT=\$?" > "$VERIFY_DIR/formal.log" 2>&1 &
   ```
   then `sleep 300; tail -5 "$VERIFY_DIR/formal.log"` until `FORMAL_EXIT=` appears. Run it once; rerun
   only after an infrastructure failure (`GEAK_RESULT_INFRA_STATUS=infrastructure_unhealthy`).
3. Fail closed:
   - a build failure (`GEAK_RESULT_BUILD_STATUS` not `ok`) → `correctness_failed` (note the `failure_gate`);
   - `GEAK_RESULT_CORRECTNESS` not `pass`, or `GEAK_RESULT_CORRECTNESS_BACKEND` / `GEAK_RESULT_PERF_BACKEND`
     not `generated-persistent` → `correctness_failed`, no speedup;
   - infra failure twice → `invalid_measurement`, `correctness:"not_checked"`.
4. `verified_geomean` = `verified_arithmetic` = `verified_weighted` = `GEAK_RESULT_SPEEDUP`.
   `status:"verified"` only when correctness passed AND `GEAK_RESULT_FORMAL_STATUS=accepted` (the CI
   lower bound clears the calibrated A/A margin). A correct candidate with `no_significant_gain` /
   `unstable` is `status:"regression"` — a gain inside the noise must not be committed.
5. One `per_case` row: `name` = kernel, `baseline_ms` from `BASELINE_PER_CASE`, `optimized_ms` =
   `baseline_ms / speedup`, `speedup`. Add `speedup_ci_low`, `speedup_ci_high`, `speedup_cv`,
   `formal_status`, `build_route`, `resource_delta` and the report path (`GEAK_RESULT_REPORT`) to the
   return; put CI and CV in `variance_note`.
