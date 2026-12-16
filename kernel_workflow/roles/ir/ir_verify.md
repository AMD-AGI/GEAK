# IR overlay — Verify Engineer (ir_verify)

Applies when `TARGET_LANGUAGE` is `ir`; replaces steps 2–6 of `verify_engineer.md`. `IR=$SKILL_DIR/ir`.

1. Step 0 and step 1 of `verify_engineer.md` unchanged (clean copy of `CANONICAL`, `git apply "$PATCH"`;
   the copy needs no `.git` for `git apply`). The patch may touch only `kernel.ir`; anything else →
   `status:"rejected"`.
2. One formal session (re-lower + correctness + A/A calibration + reciprocal ABBA + bootstrap CI), ≈2 min;
   background it and poll:
   ```bash
   cd "$WS" && nohup bash -c "bash $SKILL_DIR/scripts/gpu_lock.sh $GPU_ID \
     bash $IR/scripts/ir_verify.sh . --formal; echo FORMAL_EXIT=\$?" > "$VERIFY_DIR/formal.log" 2>&1 &
   ```
   then `sleep 60; tail -5 "$VERIFY_DIR/formal.log"` until `FORMAL_EXIT=` appears. Run it once; rerun
   only after an infrastructure failure (`GEAK_RESULT_INFRA_STATUS=infrastructure_unhealthy`).
3. Fail closed:
   - build error (Triton verifier / `llc` / FlyDSL MLIR / lowering), `GEAK_RESULT_INFRA_STATUS=static_reject`
     (IR changed, the captured kernel's ASM did not) or `abi_mismatch` → `correctness_failed` (say which);
   - `oracle_capture_mismatch` (ref.co is not the captured specialization) or `rebuild_not_faithful` (an
     unedited `kernel.ir` no longer rebuilds to the captured ISA) → `correctness_failed`, and say the
     workspace is invalid;
   - `GEAK_RESULT_CORRECTNESS` not `pass`, or `GEAK_RESULT_CORRECTNESS_BACKEND` / `GEAK_RESULT_PERF_BACKEND`
     not `generated-persistent` → `correctness_failed`, no speedup;
   - infra failure twice → `invalid_measurement`, `correctness:"not_checked"`.
4. `verified_geomean` = `verified_arithmetic` = `verified_weighted` = `GEAK_RESULT_SPEEDUP`.
   `status:"verified"` only when correctness passed AND `GEAK_RESULT_FORMAL_STATUS=accepted` (the CI
   lower bound clears the calibrated A/A margin). A correct candidate with `no_significant_gain` /
   `unstable` is `status:"regression"` — a gain inside the noise must not be committed.
5. One `per_case` row: `name` = kernel, `baseline_ms` from `BASELINE_PER_CASE`, `optimized_ms` =
   `baseline_ms / speedup`, `speedup`. Add `speedup_ci_low`, `speedup_ci_high`, `speedup_cv`,
   `formal_status`, the `GEAK_IR_STATIC_FEEDBACK` line and the report path (`GEAK_RESULT_REPORT`) to the
   return; put CI and CV in `variance_note`.
