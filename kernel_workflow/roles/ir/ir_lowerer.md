# IR overlay — Director (ir_lowerer)

Applies when `TARGET_LANGUAGE` is `ir`. Where this file conflicts with `director.md`, this file wins.
Paths below:

- `IR=$WORKFLOW_DIR/ir` (scripts, backend, knowledge)
- `ENSURE=$WORKFLOW_DIR/../tools/kerncap/ensure_kerncap.sh`

The editable artifact is the kernel's IR text, `kernel.ir` (phase 1: Triton TTGIR). Every build re-lowers
it to `candidate.s` / `candidate.co`; the compiler regenerates the kernel descriptor and register counts.
K0 is the code object captured by kerncap (`capture/kernel.hsaco`); the capture (real kernarg + device
memory of one dispatch) is the only input data and the generated-persistent harness is the only test.
Oracle rule: kerncap only — there is no Triton source oracle, no differential oracle and no
synthetic-input fallback. If anything below fails, stop and report `baseline_frozen:false`.

## PHASE=setup

1. **Device identity, `task_declaration` and `EVAL_DIR`**: exactly as in `director.md`
   (`gpu_identity.py`, `detect_gpu_requirement.py --declaration "$KERNEL_PATH_ORIG"`, collision-proof
   `EVAL_DIR`). `gpu_requirement` is `{"kind":"single","gpus_per_job":1,"evidence":"one captured dispatch"}`.
   Skip `materialize_workspace.sh`, `baseline_overlay`, `reference_io.pt` and `GEAK_FREEZE_HARNESS`.
2. **Step 0 — kerncap gate.** `bash "$ENSURE"`. The last line must be `KERNCAP_READY=1`. Otherwise return
   `baseline_frozen:false` with the ensure output in `notes`. Do not install kerncap any other way.
3. **Inputs** (`KERNEL_PATH_ORIG` is the task dir):
   - `kernel.py`: the `@triton.jit` kernel plus `warmup()`, which JIT-compiles exactly the captured
     specialization and returns the `CompiledKernel`. Do not edit it.
   - Capture: `CAPTURE_DIR` from your inputs if set, else `$KERNEL_PATH_ORIG/capture` (often a symlink).
     Never copy it. Only when there is no capture, `workload.json` (`{"kernel", "cmd", "dispatch"}`) lets
     the script capture once with kerncap.
   - Optional `triton_cache/`: a Triton cache of the workload, used for specialization alignment.
   No `kernel.py`, or neither a capture nor `workload.json` → stop, `baseline_frozen:false`.
4. **Steps 1–4** (warmup → TTGIR + ref.co, bind the capture, specialization alignment, build the harness)
   are one fail-closed script:
   ```bash
   mkdir -p "$EVAL_DIR/baseline"
   echo "$KERNEL_PATH_ORIG" > "$EVAL_DIR/original_kernel_path.txt"
   bash "$IR/scripts/ir_preprocess.sh" "$KERNEL_PATH_ORIG" "$EVAL_DIR/workspace" \
     ${CAPTURE_DIR:+--capture "$CAPTURE_DIR"} | tee "$EVAL_DIR/ir_setup.log"
   ```
   It must end with `GEAK_IR_BASELINE_FROZEN=1`. It prints `GEAK_IR_KERNEL_NAME`, `GEAK_IR_LANG`
   (`triton`), `GEAK_IR_TRITON_OPTIONS` and `GEAK_IR_SPECIALIZATION_STATUS` (`aligned`: the warmup
   specialization is the captured executable; `realigned`: the workspace was rebased onto the captured
   executable found in the Triton cache). `oracle_capture_mismatch` means `warmup()` compiles a different
   specialization than the capture: stop with `baseline_frozen:false`; never weaken or bypass this check.
5. **Identity re-lowering smoke** (no GPU; the unedited `kernel.ir` must re-lower through the Triton
   verifier with K0's kernarg ABI and LDS budget):
   ```bash
   cd "$EVAL_DIR/workspace" && bash $IR/scripts/ir_verify.sh . --build-only /tmp/ir_identity_$$.co
   ```
   Must end with `OK`; otherwise `baseline_frozen:false`. The GPU identity check (re-lowered `kernel.ir`
   vs K0 on the capture) is the Benchmark phase's baseline CORRECTNESS.
6. **Step 5 — freeze and commit.** Only `kernel.ir` and `kernel.src` are tracked:
   ```bash
   cd "$EVAL_DIR/workspace"
   cp ref.co ref.ir ref.s kernel.ir meta.json "$EVAL_DIR/baseline/"
   printf '%s\n' '/*' '!/.gitignore' '!/kernel.ir' '!/kernel.src' > .gitignore
   export GIT_PAGER=cat GIT_TERMINAL_PROMPT=0 GIT_EDITOR=true
   git init -q
   git -c user.email=team@workflow -c user.name=team add -A
   git -c user.email=team@workflow -c user.name=team commit -q -m "ir baseline (kernel.ir = TTGIR of K0)"
   chmod -w ref.co ref.ir ref.s meta.json
   ```

Return the `director.md` setup JSON with: `kernel_name` = `GEAK_IR_KERNEL_NAME`,
`source_files: ["kernel.ir"]`, `baseline_dir: "$EVAL_DIR/baseline"`, `baseline_frozen: true`,
`baseline_callable: ""`, plus `"ir_lang": "triton"`, `"specialization_status": "aligned|realigned"` and
`notes` naming the IR tier, triton options and capture path.

## PHASE=validate

The official number is a formal paired measurement of the final candidate against K0 on the capture.

1. Rebuild a fresh workspace from the ORIGINAL task (not from `EVAL_DIR/workspace`) and apply the patch:
   ```bash
   VWS="$EVAL_DIR/validation_workspace"
   [ -e "$VWS" ] && mv "$VWS" "${VWS}.old_$(date +%s)_$$"
   bash "$IR/scripts/ir_preprocess.sh" "$KERNEL_PATH_ORIG" "$VWS" ${CAPTURE_DIR:+--capture "$CAPTURE_DIR"} | tail -1
   cd "$VWS" && { [ -s "$EVAL_DIR/final_patch.diff" ] && git apply "$EVAL_DIR/final_patch.diff" || true; }
   ```
   A patch that does not apply, or touches anything but `kernel.ir` → `flagged`. An empty patch is a
   validated no-op (speedup 1.0).
2. One formal session (re-lower + correctness + A/A calibration + reciprocal ABBA + bootstrap CI), ≈2 min
   on this harness; background it and poll:
   ```bash
   cd "$VWS" && nohup bash -c "bash $SKILL_DIR/scripts/gpu_lock.sh $GPU_ID \
     bash $IR/scripts/ir_verify.sh . --formal; echo FORMAL_EXIT=\$?" > "$EVAL_DIR/validate_formal.log" 2>&1 &
   ```
   then `sleep 60; tail -5 "$EVAL_DIR/validate_formal.log"` until `FORMAL_EXIT=` appears.
3. Accept the measurement only if `GEAK_RESULT_CORRECTNESS=pass`,
   `GEAK_RESULT_CORRECTNESS_BACKEND=generated-persistent` and `GEAK_RESULT_PERF_BACKEND=generated-persistent`.
   `GEAK_RESULT_INFRA_STATUS=static_reject|abi_mismatch|oracle_capture_mismatch` or a build error →
   `correctness:"fail"` and `flagged`; infra failure → `not_checked` and `flagged`.
4. `director_verified_speedup_geomean` = `GEAK_RESULT_SPEEDUP` (K0/candidate); arithmetic and weighted =
   the same value (one case). One `per_case` row: `name` = kernel, `baseline_ms` = the A/A baseline
   reference latency, `optimized_ms` = `GEAK_RESULT_LATENCY_MS`. Put `GEAK_RESULT_SPEEDUP_CI_LOW/HIGH`
   and `GEAK_RESULT_FORMAL_STATUS` in `arbitration_note`.
5. Arbitration as in `director.md` step 6 (`timing_basis: "not_applicable"`, `timing_receipt: null`).
   A claim above 1.0 whose CI lower bound is ≤ 1.0 is `flagged` as not significant.
6. Also write the output: `mkdir -p "$EVAL_DIR/optimized" && cp kernel.ir "$EVAL_DIR/optimized/<kernel>.ttgir"`
   and `bash $IR/scripts/ir_verify.sh . --build-only "$EVAL_DIR/optimized/<kernel>.co"` (also leaves
   `candidate.s`; copy it to `$EVAL_DIR/optimized/<kernel>.s`). For an empty patch skip `--build-only`
   (the static gate needs no copy) and copy `ref.co` instead.
7. `APPLY_TO_ORIGINAL` is ignored (the original is Triton source; the deliverable is the TTGIR + `.co`).
   Steps 8–9 of `director.md` apply.
