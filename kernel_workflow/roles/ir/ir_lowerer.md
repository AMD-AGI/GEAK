# IR overlay — Director (ir_lowerer)

Applies when `TARGET_LANGUAGE` is `ir`. Where this file conflicts with `director.md`, this file wins.
Paths below:

- `IR=$WORKFLOW_DIR/ir` (scripts, backend, knowledge)
- `ENSURE=$WORKFLOW_DIR/../perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh`

The editable artifact is the kernel's IR text, `kernel.ir` (Triton/Gluon TTGIR, HIP device LLVM IR, FlyDSL
LLVM-dialect MLIR — see "Languages" below). Every build re-lowers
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
3. **Inputs** (`KERNEL_PATH_ORIG` is the task dir; do not edit anything in it):
   - A GEAK task dir: `config.yaml` (`source_file_path[0]` is the source, `task_type`) plus optional
     `ir_capture.json` (`ir_lang`, `kernel_name`, `case`, `dispatch_index`, `application_command`,
     `env`) that tells the script how to capture with kerncap; or the phase-1 layout `kernel.py`
     (`@triton.jit` + `warmup()`) + `capture/` / `workload.json`.
   - Capture: `CAPTURE_DIR` from your inputs if set, else `$KERNEL_PATH_ORIG/capture` (often a symlink).
     Never copy it. Without one, `ir_capture.json` (or phase-1 `workload.json`) captures once with kerncap
     into `$EVAL_DIR/capture`; a later run (Validate) reuses that capture.
   - Optional `triton_cache/` (Triton/Gluon): used for specialization alignment.
   - Language: `IR_LANG` from your inputs if given (pass it as `--lang`), else the script decides
     (`ir_capture.json` → `config.yaml task_type` → source). Never guess differently from the script.
   No source, or neither a capture nor `ir_capture.json`/`workload.json` → stop, `baseline_frozen:false`.
4. **Steps 1–5** (lower → kernel.ir + ref.co, bind the capture, alignment, rebuild fidelity, build the harness)
   are one fail-closed script:
   ```bash
   mkdir -p "$EVAL_DIR/baseline"
   echo "$KERNEL_PATH_ORIG" > "$EVAL_DIR/original_kernel_path.txt"
   bash "$IR/scripts/ir_preprocess.sh" "$KERNEL_PATH_ORIG" "$EVAL_DIR/workspace" \
     ${CAPTURE_DIR:+--capture "$CAPTURE_DIR"} ${IR_LANG:+--lang "$IR_LANG"} | tee "$EVAL_DIR/ir_setup.log"
   ```
   It must end with `GEAK_IR_BASELINE_FROZEN=1`. It prints `GEAK_IR_KERNEL_NAME` (HIP: the dispatched
   mangled symbol), `GEAK_IR_LANG` (`triton|gluon|hip|flydsl`), `GEAK_IR_SOURCE_LANG`, `GEAK_IR_TIER`,
   `GEAK_IR_TRITON_OPTIONS` (Triton/Gluon), `GEAK_IR_KERNEL_IR_LINES` (HIP), `GEAK_IR_REBUILD_FIDELITY`
   and `GEAK_IR_SPECIALIZATION_STATUS` (`aligned`: the lowered reference is the captured executable;
   `realigned`: an ISA-identical capture became `ref.co` (HIP/FlyDSL) or the workspace was rebased onto
   the captured executable found in the Triton cache). Stop with `baseline_frozen:false`, never weaken or
   bypass, on `oracle_capture_mismatch` (the lowered reference is not the captured binary: wrong
   specialization / case / compile flags), `rebuild_not_faithful` (the unedited `kernel.ir` does not
   rebuild to the captured ISA — every speedup would be measured against the wrong baseline) or
   `abi_mismatch`. The script may take minutes for HIP (task build) — let it finish.
5. **Identity re-lowering smoke** (no GPU; the unedited `kernel.ir` must re-lower ISA-identically with
   K0's kernarg ABI and LDS budget):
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
   git -c user.email=team@workflow -c user.name=team commit -q -m "ir baseline (kernel.ir = IR of K0)"
   chmod -w ref.co ref.ir ref.s meta.json
   ```

Return the `director.md` setup JSON with: `kernel_name` = `GEAK_IR_KERNEL_NAME`,
`source_files: ["kernel.ir"]`, `baseline_dir: "$EVAL_DIR/baseline"`, `baseline_frozen: true`,
`baseline_callable: ""`, plus `"ir_lang"` = `GEAK_IR_LANG`, `"specialization_status": "aligned|realigned"`
and `notes` naming the language, IR tier, triton options / kernel IR lines and capture path.

## PHASE=validate

The official number is a formal paired measurement of the final candidate against K0 on the capture.

1. Rebuild a fresh workspace from the ORIGINAL task (not from `EVAL_DIR/workspace`) and apply the patch:
   ```bash
   VWS="$EVAL_DIR/validation_workspace"
   [ -e "$VWS" ] && mv "$VWS" "${VWS}.old_$(date +%s)_$$"
   bash "$IR/scripts/ir_preprocess.sh" "$KERNEL_PATH_ORIG" "$VWS" ${CAPTURE_DIR:+--capture "$CAPTURE_DIR"} \
     ${IR_LANG:+--lang "$IR_LANG"} | tail -1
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
   `GEAK_RESULT_INFRA_STATUS=static_reject|abi_mismatch|oracle_capture_mismatch|rebuild_not_faithful` or a build error →
   `correctness:"fail"` and `flagged`; infra failure → `not_checked` and `flagged`.
4. `director_verified_speedup_geomean` = `GEAK_RESULT_SPEEDUP` (K0/candidate); arithmetic and weighted =
   the same value (one case). One `per_case` row: `name` = kernel, `baseline_ms` = the A/A baseline
   reference latency, `optimized_ms` = `GEAK_RESULT_LATENCY_MS`. Put `GEAK_RESULT_SPEEDUP_CI_LOW/HIGH`
   and `GEAK_RESULT_FORMAL_STATUS` in `arbitration_note`.
5. Arbitration as in `director.md` step 6 (`timing_basis: "not_applicable"`, `timing_receipt: null`).
   A claim above 1.0 whose CI lower bound is ≤ 1.0 is `flagged` as not significant.
6. Also write the output: `mkdir -p "$EVAL_DIR/optimized" && cp kernel.ir "$EVAL_DIR/optimized/<kernel>.<ext>"`
   (`<ext>`: `ttgir` Triton/Gluon, `ll` HIP, `mlir` FlyDSL; `<kernel>` = a short name, not the mangled symbol)
   and `bash $IR/scripts/ir_verify.sh . --build-only "$EVAL_DIR/optimized/<kernel>.co"` (also leaves
   `candidate.s`; copy it to `$EVAL_DIR/optimized/<kernel>.s`). For an empty patch skip `--build-only`
   (the static gate needs no copy) and copy `ref.co` instead.
7. `APPLY_TO_ORIGINAL` is ignored (the original is source; the deliverable is the IR + `.co`).
   Steps 8–9 of `director.md` apply.

## Languages (from `GEAK_IR_LANG`)

| `ir_lang` | `kernel.ir` | rebuild | alignment | notes |
|---|---|---|---|---|
| `triton` | TTGIR from `warmup()` | Triton `IRSource` with `meta.triton_options` (incl. `schedule_hint` etc.) | semantic sha / Triton cache rebase | dynamic LDS ≤ captured `group_segment_size` |
| `gluon` | TTGIR from the Gluon source's `warmup()` (`meta.lang=triton`, `source_lang=gluon`) | same as Triton | same as Triton | `num_stages` has no effect on Gluon |
| `hip` | device LLVM IR of the whole translation unit (task build flags, use-lists; MBs, 100+ kernels) | `llc` + `ld.lld` | ISA sections equal → capture becomes `ref.co` (`realigned`) | only `meta.kernel` (mangled) is timed; `meta.kernel_ir_lines` / read-only `kernel.focus.ll`; never `cat` the whole `kernel.ir` |
| `flydsl` | LLVM-dialect MLIR before `gpu-module-to-binary` (incl. the host launcher) | FlyDSL's own MLIR `PassManager` (needs the private flydsl>=0.2 from `meta.runtime_env`, injected by `ir_verify.sh`) | ISA sections equal | kernel symbol `<name>_<n>`; dynamic LDS (launcher `dynamic_shared_memory_size`) ≤ captured size |

