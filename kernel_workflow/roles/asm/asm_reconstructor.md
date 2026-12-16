# ASM / binary overlay — Director (asm_reconstructor)

Applies when `TARGET_LANGUAGE` is `asm` or `binary`. Where this file conflicts with
`director.md`, this file wins. Paths below:

- `ASM=$WORKFLOW_DIR/asm` (scripts, backend, knowledge)
- `ENSURE=$WORKFLOW_DIR/../perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh`

The task has no source and no reference implementation. K0 is the code object captured by kerncap;
the capture (real kernarg + device memory of one dispatch) is the only input data, and the
generated-persistent harness is the only test. There is no synthetic-input fallback: if anything
below fails, stop and report `baseline_frozen:false`.

## PHASE=setup

1. **Device identity, `task_declaration` and `EVAL_DIR`**: exactly as in `director.md`
   (`gpu_identity.py`, `detect_gpu_requirement.py --declaration "$KERNEL_PATH_ORIG"`, collision-proof
   `EVAL_DIR`). `gpu_requirement` is `{"kind":"single","gpus_per_job":1,"evidence":"one captured dispatch"}`.
   Skip `materialize_workspace.sh`, `baseline_overlay`, `reference_io.pt` and `GEAK_FREEZE_HARNESS`.
2. **Step 0 — kerncap gate.** `bash "$ENSURE"`. The last line must be `KERNCAP_READY=1`. Otherwise return
   `baseline_frozen:false` with the ensure output in `notes`. Do not install kerncap any other way.
3. **Inputs.**
   - `binary`: K0 = the single `*.co` / `*.hsaco` in `KERNEL_PATH_ORIG`.
   - `asm`: the single `*.s` in `KERNEL_PATH_ORIG` (normally `kernel.s`).
   - Capture: `CAPTURE_DIR` from your inputs if set, else `$KERNEL_PATH_ORIG/capture` (often a symlink).
     Never copy it; never re-capture.
   - An optional `<name>.kernels.txt` names the target symbol (the preprocessor reads it).
   More than one candidate input file, or no capture → stop, `baseline_frozen:false`.
4. **Steps 1–3** (recover/assemble, bind K0 to the capture, build the harness) are one fail-closed script:
   ```bash
   mkdir -p "$EVAL_DIR/baseline"
   echo "$KERNEL_PATH_ORIG" > "$EVAL_DIR/original_kernel_path.txt"
   bash "$ASM/scripts/asm_preprocess.sh" "<input>" "$EVAL_DIR/workspace" --capture "<capture>" \
     | tee "$EVAL_DIR/asm_setup.log"
   ```
   It must end with `GEAK_ASM_BASELINE_FROZEN=1`. It prints `GEAK_ASM_KERNEL_NAME`,
   `GEAK_ASM_REBUILD_CAPABLE` (1 only when the CFG was recovered symbolically, see design §3.2),
   `GEAK_ASM_BRANCH_MODE` and `GEAK_ASM_HARNESS`. `workspace/ref.co` is K0, byte-identical to
   `capture/kernel.hsaco`.
5. **Step 4 — freeze and commit.** Only `kernel.s` (and `window.s` if present) is tracked:
   ```bash
   cd "$EVAL_DIR/workspace"
   cp ref.co kernel.s meta.json "$EVAL_DIR/baseline/"
   printf '%s\n' '/*' '!/.gitignore' '!/kernel.s' '!/window.s' > .gitignore
   export GIT_PAGER=cat GIT_TERMINAL_PROMPT=0 GIT_EDITOR=true
   git init -q
   git -c user.email=team@workflow -c user.name=team add -A
   git -c user.email=team@workflow -c user.name=team commit -q -m "asm baseline (kernel.s recovered from K0)"
   chmod -w ref.co meta.json
   ```
6. No GPU run is needed here; the Benchmark phase runs the A/A baseline.

Return the `director.md` setup JSON with: `kernel_name` = `GEAK_ASM_KERNEL_NAME`,
`source_files: ["kernel.s"]`, `baseline_dir: "$EVAL_DIR/baseline"`, `baseline_frozen: true`,
`baseline_callable: ""`, plus `"asm_rebuild_capable": true|false` (from `GEAK_ASM_REBUILD_CAPABLE`) and
`notes` naming the input kind, branch mode and capture path.

## PHASE=validate

The official number is a formal paired measurement of the final candidate against K0 on the capture.

1. Rebuild a fresh workspace from the ORIGINAL input (not from `EVAL_DIR/workspace`) and apply the patch:
   ```bash
   VWS="$EVAL_DIR/validation_workspace"
   [ -e "$VWS" ] && mv "$VWS" "${VWS}.old_$(date +%s)_$$"
   bash "$ASM/scripts/asm_preprocess.sh" "<input>" "$VWS" --capture "<capture>" | tail -1
   cd "$VWS" && { [ -s "$EVAL_DIR/final_patch.diff" ] && git apply "$EVAL_DIR/final_patch.diff" || true; }
   ```
   A patch that does not apply → `flagged`. An empty patch is a validated no-op (speedup 1.0).
2. One formal session (correctness + A/A calibration + reciprocal ABBA + bootstrap CI) with the
   rebuild-capable route. It takes 10–15 min, longer than one Bash call, so background it and poll:
   ```bash
   cd "$VWS" && nohup bash -c "ASM_ROUTE=auto bash $SKILL_DIR/scripts/gpu_lock.sh $GPU_ID \
     bash $ASM/scripts/asm_verify.sh . --formal; echo FORMAL_EXIT=\$?" > "$EVAL_DIR/validate_formal.log" 2>&1 &
   ```
   then `sleep 300; tail -5 "$EVAL_DIR/validate_formal.log"` until `FORMAL_EXIT=` appears.
3. Accept the measurement only if `GEAK_RESULT_CORRECTNESS=pass`,
   `GEAK_RESULT_CORRECTNESS_BACKEND=generated-persistent` and `GEAK_RESULT_PERF_BACKEND=generated-persistent`.
   Otherwise `correctness:"fail"` (or `not_checked` on infra failure) and `flagged`.
4. `director_verified_speedup_geomean` = `GEAK_RESULT_SPEEDUP` (K0/candidate); arithmetic and weighted =
   the same value (one case). One `per_case` row: `name` = kernel, `baseline_ms` = the A/A baseline
   reference latency, `optimized_ms` = `GEAK_RESULT_LATENCY_MS`. Put `GEAK_RESULT_SPEEDUP_CI_LOW/HIGH`,
   `GEAK_RESULT_FORMAL_STATUS` and `GEAK_RESULT_BUILD_ROUTE` in `arbitration_note`.
5. Arbitration as in `director.md` step 6 (`timing_basis: "not_applicable"`, `timing_receipt: null`).
   A claim above 1.0 whose CI lower bound is ≤ 1.0 is `flagged` as not significant.
6. Also write the output pair: `cp kernel.s "$EVAL_DIR/optimized/<kernel>.s"` and
   `ASM_ROUTE=auto bash $ASM/scripts/asm_verify.sh . --build-only "$EVAL_DIR/optimized/<kernel>.co"`.
7. `APPLY_TO_ORIGINAL` is ignored (the original is a binary). Steps 8–9 of `director.md` apply.
