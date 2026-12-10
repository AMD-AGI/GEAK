# GEAK IR multi-language — implementation guide

Derived from `ir_multilang_design.md` (approved), from reading upstream
`PerfSkills-avo@35193b4` (`feat/multilevel-multilang`, base `5304212`) and the current GEAK code on
`geak_ir_asm_binary`. Progress / results go to `ir_multilang_dev_log.md`; deviations found while
implementing are recorded in both files (section "Deviations" at the end of this guide).

Notation: `G=/home/liuji/GEAK_lowlevel_dev/GEAK`, `UP=/home/liuji/ml_avo_multilang/PerfSkills-avo`
(read-only), `IR=$G/kernel_workflow/ir`, `ASM=$G/kernel_workflow/asm`,
`RUNS=/home/liuji/GEAK_lowlevel_dev/ir_test_runs`, `TASKS=/home/liuji/GEAK_lowlevel_dev/ir_test_tasks`,
`LOCK=$G/kernel_workflow/scripts/gpu_lock.sh`, `KPY=$G/perf_knowledge/expert_skills/kerncap/.venv/bin/python3`.
Upstream file at a commit: `git -C $UP show 35193b4:<path>`; hunks: `git -C $UP show <sha>` or
`git -C $UP diff 5304212 35193b4 -- <path>`.

## 0. Starting point (measured, not assumed)

| GEAK file | vs upstream base `5304212` | consequence |
|---|---|---|
| `ir/backend/{capture_provider,geak_ir_preprocess,ir_static_feedback}.py`, `ir2co/{hip_lower,triton_lower}.py` | byte-identical | upstream hunks apply cleanly (`patch`), still applied hunk by hunk per commit |
| `ir/backend/geak_ir_harness.py` | +GEAK local: `_check_dynamic_lds`, `kernarg_abi`/`abi_mismatch` (+ their call sites in `build_candidate` and `main`) | 3-way merge by hand; both local guards stay |
| `asm/backend/{geak_asm_harness,hotwindow}.py` | byte-identical | `7d1f19f`, `0d91d62`, `29794ce` apply cleanly |
| `asm/backend/asm_static_profile.py` | GEAK-only | kernel label comes from `hotwindow._kernel_span` → fixed by `29794ce` |
| `asm/backend/tests/` | only `test_restore_contract.py` | upstream `test_realcap_paired.py` / `test_hotspot_kernel_regex.py` are ported (minus parts needing modules GEAK does not have) |
| `perf_knowledge/expert_skills/kerncap/kerncap/pair_harness.py` | identical to base | `377a8bb`/`41651db`; see D1 |
| `ir/scripts/*.sh`, `roles/ir/*.md` | GEAK-only (phase 1) | rewritten in place, interfaces kept |

GEAK local additions that MUST survive every merge (grep after each milestone):
`_check_dynamic_lds`, `kernarg_abi`, `abi_mismatch`, `GEAK_RESULT_INFRA_STATUS=abi_mismatch`,
`oracle_capture_mismatch`, and the kerncap-only fail-closed entry points (`ir_verify.sh` refusing
`--exploratory/--perf-backend/--profile/--emit-realcap-cmd/--benchmark-protocol`, non
generated-persistent backends, missing capture; `ir_preprocess.sh` refusing to run without a capture
source). `ir_verify.sh`/`ir_preprocess.sh` remain the only entry points the roles use.

## 1. Milestone file-by-file change list

### M0 — upstream sync (design §6) + test S

| file | action | upstream hunk(s) |
|---|---|---|
| `asm/backend/geak_asm_harness.py` | port | `7d1f19f` (slot-bias drift margin `d/2` below tolerance); `0d91d62` (`_elf_text`, `_baseline_capture_mismatch`, call in `main()` before `run_realcap_session` → `rebuild_not_faithful`, rc 2) |
| `asm/backend/hotwindow.py` | port | `29794ce` (`_kernel_span`: comment-stripped label, end at `.Lfunc_end`/`.size`) |
| `asm/backend/tests/test_realcap_paired.py` | new (port of `35193b4` version) | drop `import compare_hsaco_backend_variance` and the one test using it (module not in GEAK) |
| `asm/backend/tests/test_hotspot_kernel_regex.py` | new (partial port) | only `KernelSpanTest` (`29794ce`) + `BaselineCaptureGuardTest` (`0d91d62`); `KernelRegexTest` needs `hotspot.py` (not in GEAK, non-goal: rocprof) |
| `perf_knowledge/expert_skills/kerncap/kerncap/pair_harness.py` | port, fixed | `377a8bb` (`copy_function=_link_or_copy`) with `_link_or_copy` at **module level** (D1) |
| `ir/backend/capture_provider.py` | port | `377a8bb`+`41651db` (`_link_or_copy` at top, `copy_function=` in `_copy_to_durable`) |
| `ir/backend/geak_ir_preprocess.py` | port | `d90ead2` (`_TTGIR_RELOWER_EXTRA`, `relower_extra_options`, `_relower_options` update) |
| `ir/backend/capture_provider.py` | port | `d90ead2` (same table + `options.update(relower_extra_options(metadata))` in `align_triton_specialization`) |
| `ir/backend/geak_ir_harness.py` | merge | `d90ead2` (`_rebuild_fidelity_error` + call after build → `rebuild_not_faithful`, rc 2); keep ABI check first, then fidelity, then static gate |
| `ir/backend/tests/test_relower_extra.py` | port | `d90ead2` |
| `ir/scripts/ir_verify.sh` | GEAK | `--build-only` path gets the same `_rebuild_fidelity_error` check (it is the Setup identity smoke) |
| `roles/ir/ir_profile.md` | GEAK | drop the `sed` comment-strip workaround (asm_static_profile now accepts `k: ; @k`) |
| `perf_knowledge/expert_skills/kerncap` reinstall | — | `bash perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh` (non-editable reinstall on stamp change; `share/` assets unchanged — `pair_harness.py` is not a `share/` asset), then `--check-only` → `KERNCAP_READY=1` |

Not synced: `9a47340`, engine/policy/planner/lineage/binary-set/deploy, `ir_finalize.sh` (not in GEAK).

### M1 — IR backend multi-language routes (design §4.1) + unit tests; T1

| file | action | upstream |
|---|---|---|
| `ir/backend/hip_task_build.py` | new, verbatim | `922452f` (+later) as of `35193b4` |
| `ir/backend/ir2co/flydsl_lower.py` | new, verbatim | `a19f53e` as of `35193b4` |
| `ir/backend/ir2co/hip_lower.py` | port | `922452f` (uselistorder variants), `fa7cad9` (`write_asm_sidecar`); GEAK: record which uselist variant was used (`uselistorder: kept|asm_stripped|all_stripped`) in the sidecar so Step 4 can require "not degraded" (design §3.1) |
| `ir/backend/ir2co/triton_lower.py` | port | `c32ea14` (`_write_launch_sidecar`) |
| `ir/backend/geak_ir_preprocess.py` | port | `922452f` (`_resolve_kernel_symbol`, `prepare_hip(task_dir, task_source)`), `a19f53e` (`prepare_flydsl`, `_flydsl_dump_dirs`, `_stage_file`), `58bd0d7`/`b223679` (gluon `--lang`, `source_lang`, `--task-dir` on `sys.path` + `ML_SOURCE_TASK_DIR`). GEAK: `--case` passed to `warmup(case)` (FlyDSL/Gluon task hooks take a case; upstream always used the default case), and an explicit `flydsl>=0.2` check with a clear message (T4) |
| `ir/backend/capture_provider.py` | port | `922452f`/`538ca5b`/`58bd0d7`: `elf_sections`, `hip_isa_equal`, `_is_hip_workspace`, `_function_line_span`, `align_hip_code_object`, alignment call in `prepare_capture`; GEAK: `--language` choices unchanged (`hip|triton`) |
| `ir/backend/geak_ir_harness.py` | merge | `a19f53e` (flydsl dispatch in `build_candidate`), `58bd0d7` (HIP/FlyDSL ISA-equal accepted in the oracle check); keep `_check_dynamic_lds` on the Triton branch |
| `ir/backend/ir_static_feedback.py` | GEAK | kernel-scoped HIP feedback (design §3.1): when `meta.lang==hip`, IR counts/diff over the `@kernel` function (span recomputed in each text), ISA counts/diff/resources over the kernel's symbol range in `.s`; the gate compares *whole* `kernel.ir` change with the *kernel-scoped* ISA change (an edit to an uncaptured kernel is a `lowering_noop`) |
| `ir/backend/ir_task.py` | new (GEAK) | task resolution: `config.yaml` (`source_file_path`, `task_type`), `ir_capture.json`, language detection (§2 priority), placeholder rendering, `env` merge (`"X:"` = prepend) |
| `ir/drivers/{hip_task_driver,flydsl_task_driver,gemm_a16w16_driver}.py` | port | `$UP/multilevel-avo-workflow/scripts/kerncap_drivers/*`; HIP driver imports `hip_task_build` from `kernel_workflow/ir/backend` |
| tests: `test_hip_task_build.py`, `test_flydsl_route.py` + `fixtures_flydsl/`, `test_capture_provider.py` (hunk `58bd0d7`) | port | `35193b4` |
| tests: `test_ir_task.py`, additions to `test_scripts_smoke.py`/`test_build_route.py` | new (GEAK) | detection, env, rebuild-fidelity, HIP-scoped feedback, uselist sidecar |
| `ir/scripts/ir_preprocess.sh` | rewrite in place | §2 language detection + `ir_capture.json`; per-language Step 1/3/4; prints `GEAK_IR_LANG`, `GEAK_IR_SOURCE_LANG`, `GEAK_IR_KERNEL` |
| `ir/scripts/ir_prepare_capture.sh` | small | unchanged interface (`--language` passes through); env is exported by the caller |
| `ir/scripts/ir_verify.sh` | small | inject `meta.runtime_env` (FlyDSL `PYTHONPATH`), `TRITON_CACHE_DIR` default under the work dir |

`ir_preprocess.sh` flow (all languages; every failure → `GEAK_IR_BASELINE_FROZEN=0`, rc 1):

```
Step 0  ensure_kerncap.sh → KERNCAP_READY=1
        resolve task: <task>/config.yaml source_file_path[0] (else kernel.py); ir_capture.json
        lang = --lang → ir_capture.json.ir_lang → task_type (hip2hip→hip, flydsl2flydsl→flydsl,
               triton2triton→triton family) → source features (.cu/.hip→hip; gluon import +
               @gluon.jit → gluon; flydsl import → flydsl; else triton)
        env: ir_capture.json.env exported for this script and its children; recorded in meta.runtime_env
        caches: TRITON_CACHE_DIR (warmup) = <work>/.triton_warmup_cache (deleted after);
                ML_HIP_TASK_CACHE default <work>/../hip_task_cache
Step 2a capture source: --capture | $GEAK_CAPTURE_DIR | <task>/capture | ir_capture.json (kerncap into
        --capture-dest, default <work>/../capture; reused as "existing" when it exists) | workload.json
        (phase-1 legacy) | abort
Step 1  geak_ir_preprocess.py <src> -o <work> --lang <lang> --task-dir <task> [--task-source rel]
        [--kernel K] [--case C]
Step 2b ir_prepare_capture.sh existing|kerncap (--language triton for triton/gluon, none for hip/flydsl)
Step 3  triton/gluon: semantic sha (cache rebase as phase 1)
        hip/flydsl: capture_provider.align_hip_code_object (aligned|realigned|isa_mismatch|kernel_ir_edited)
        still different → GEAK_RESULT_INFRA_STATUS=oracle_capture_mismatch
Step 4  rebuild fidelity: build_candidate(unedited) → hip_isa_equal(candidate.co, ref.co) and (HIP)
        uselistorder not all-stripped; triton/gluon: dynamic-LDS + ABI as phase 1
        else GEAK_RESULT_INFRA_STATUS=rebuild_not_faithful
Step 5  generated-persistent harness (unchanged)
```

### M2 Gluon / M3 FlyDSL / M4 HIP

Code changes are all in M1; these milestones prepare tasks and run T2–T4 per language, fixing what
reality shows. HIP-specific: `kernel_ir_lines` written by `align_hip_code_object`, kernel-scoped
static feedback (M1 code, exercised in M4), `ML_HIP_TASK_CACHE` under `RUNS`.

### M5 — roles / knowledge / lane

| file | action |
|---|---|
| `roles/ir/ir_lowerer.md` | inputs = GEAK task dir (+`ir_capture.json`) or phase-1 layout; language detection; `GEAK_IR_LANG/SOURCE_LANG/KERNEL`; `aligned/realigned`; `rebuild_not_faithful` = stop; return `ir_lang` |
| `roles/ir/ir_engineer.md` | language section from upstream `538ca5b` addendum (HIP `kernel_ir_lines`, uselistorder, Gluon TTGIR, FlyDSL LLVM-dialect, no ROCm `opt/llc` for FlyDSL) |
| `roles/ir/ir_tech_lead.md` | per-language lever lists |
| `roles/ir/ir_profile.md` | `.s` source per language; HIP: kernel-scoped `asm_static_profile` (meta.kernel); FlyDSL `.s` from ISA serialization |
| `roles/ir/{ir_benchmark,ir_verify,ir_integrator}.md` | only where language changes a command (FlyDSL env is injected by `ir_verify.sh`, nothing to do) |
| `ir/knowledge/languages/{gluon,flydsl}_multilevel_notes.md` | port of `kernel_knowledge/languages/*/multilevel_notes.md` (paths adapted, deploy/Source-level parts trimmed) |
| `ir/knowledge/languages/hip_ir_notes.md` | HIP IR notes (from `538ca5b` addendum + design §3.1) |
| `kernel_lane.js` | optional: `IR_LANG=<args.ir_lang>` appended inside `lowLevelBlock` only when `IR_MODE && A.ir_lang` (1 line); `test_asm_lane.js` G (byte-identity of other languages) + new IR_LANG case |

## 2. Environment per language

| lang | env |
|---|---|
| all | kerncap venv python first on `PATH` (scripts do it); ROCm 7.2; GPUs 0–3 only through `$LOCK <id>`; `TRITON_ALWAYS_COMPILE=1` |
| triton / gluon | `TRITON_CACHE_DIR` isolated: warmup → `<work>/.triton_warmup_cache` (removed), verify → `<work>/.triton_cache` unless set; kerncap capture uses its own temp cache (capture_provider) |
| hip | `ML_HIP_TASK_CACHE=<work>/../hip_task_cache` (under `RUNS` / the run's EVAL_DIR); same value for preprocess and the capture driver (`__FILE__` strings) |
| flydsl | `PYTHONPATH=/home/liuji/ml_avo_multilang/pydeps/flydsl022:` from `ir_capture.json.env` (never pip install; `/opt/venv` has 0.1.5); `FLYDSL_DUMP_DIR` = `<work>/flydsl_dump`; FlyDSL runtime cache env (if any) pointed under the work dir |

## 3. Test task preparation (`$TASKS`, copied with `rsync -a --exclude build --exclude __pycache__`)

| task dir | source | `ir_capture.json` |
|---|---|---|
| `_gemm_a16_w16_kernel` | phase 1 (unchanged; `kernel.py` + `capture` symlink) | none (regression) |
| `gemm_a16w16_gluon` | `kernels/_gemm_a16_w16_kernel_gluon` | `{"ir_lang":"gluon","kernel_name":"_gemm_a16_w16_gluon","case":"c2","dispatch_index":0,"application_command":["python3","$G/kernel_workflow/ir/drivers/gemm_a16w16_driver.py","{case}","{kernel_path}","{task_dir}"],"timeout_s":900}` |
| `rmsnorm_flydsl` | `kernels/rmsnorm_kernel` | `{"ir_lang":"flydsl","kernel_name":"rmsnorm_kernel","case":"m32n4096","dispatch_index":0,"application_command":["python3","$G/kernel_workflow/ir/drivers/flydsl_task_driver.py","{case}","{kernel_path}","{task_dir}"],"timeout_s":900,"env":{"PYTHONPATH":"/home/liuji/ml_avo_multilang/pydeps/flydsl022:"}}` |
| `wvSplitK` | `kernels/wvSplitK` | `{"ir_lang":"hip","kernel_name":"wvSplitK_hf_","case":"c2","dispatch_index":0,"application_command":["python3","$G/kernel_workflow/ir/drivers/hip_task_driver.py","{case}","{kernel_path}","{task_dir}","{task_source}"],"timeout_s":900}` |

`{kernel_path}` = absolute source file, `{task_dir}` = task dir, `{task_source}` = task-relative
source, `{case}` = `ir_capture.json.case`, `{work}` = work dir. Negative-test task copies are made
next to them (`t4_*`).

## 4. Tests and pass criteria

Common commands (`W` = a work dir under `$RUNS/<milestone>/`):
```
bash $IR/scripts/ir_preprocess.sh <task> $W [--capture-dest $RUNS/<m>/<lang>_capture]   # → GEAK_IR_BASELINE_FROZEN=1
bash $IR/scripts/ir_verify.sh $W --build-only /tmp/x.co                                  # → OK (identity, faithful)
cd $W && bash $LOCK <gpu> bash $IR/scripts/ir_verify.sh . --correctness                  # → GEAK_RESULT_CORRECTNESS=pass
cd $W && bash $LOCK <gpu> bash $IR/scripts/ir_verify.sh . --formal                       # → CI95 ∋ 1.0
```
Unit tests:
```
cd $IR/backend && PYTHONPATH=$PWD:$PWD/../../asm/backend:/home/liuji/ml_avo_multilang/pydeps/flydsl022 $KPY -m pytest tests -q
cd $ASM/backend && $KPY -m pytest tests -q
```

| test | pass criteria |
|---|---|
| **S** | IR + ASM backend unit tests all pass (incl. d/2, baseline-capture guard, kernel span, relower extra); ASM identity formal (patch route, `asm_preprocess.sh` on `_gemm_a16_w16_kernel.co` + capture) and IR phase-1 identity formal (`_gemm_a16_w16_kernel`) both: correctness pass, `FORMAL_STATUS` ≠ accepted, CI95 ∋ 1.0, A/A calibration passed |
| **T1** | `ensure_kerncap.sh --check-only` → `KERNCAP_READY=1`; ported tests (`hip_task_build`, `flydsl_route` incl. the flydsl≥0.2 rebuild-fidelity case, `relower_extra`, capture_provider) + GEAK tests pass; all four routes import |
| **T2** (Gluon, FlyDSL, HIP) | preprocess `GEAK_IR_BASELINE_FROZEN=1`; status Gluon `aligned`, HIP/FlyDSL `realigned` or `aligned`; `--build-only` identity `OK` (faithful); correctness pass (generated-persistent); formal CI95 ∋ 1.0 |
| **T3** | an IR edit that does not change ISA → `static_reject` (`lowering_noop`), rc 1, no GPU; HIP: an edit in a non-captured kernel → `static_reject`, and the feedback JSON's ISA counts equal the captured kernel's only |
| **T4** | every language: output store deleted → correctness fail; no capture source → abort `GEAK_IR_BASELINE_FROZEN=0`; Triton: post-TTGIR option dropped from `meta.triton_options` → `rebuild_not_faithful`; HIP: different compile options (task copy with `-O1`) vs original capture → `oracle_capture_mismatch`; FlyDSL without `flydsl>=0.2` → abort with explicit message; ASM: `ref.co` ≠ capture `.text` → `rebuild_not_faithful` |
| **T5** | `node kernel_workflow/scripts/test_asm_lane.js` PASS (G: other languages byte-identical); new IR_LANG case if `kernel_lane.js` changes; all `kernel_workflow/scripts/test_*.js` and `interface/runtime/engine/test_lane_stop.mjs` pass |
| **T6** | `run_workflow.mjs ... target_language=ir` for Gluon, HIP, FlyDSL (budget 4–6, GPUs ⊂ 0–3, `min_improve` 0.003): `ok=true`, Setup frozen with the right `ir_lang`/status, Benchmark uses only `ir_verify.sh`, every gate fires correctly; speedup not required |
| **T7** | IR Triton phase-1 Setup+Benchmark; ASM identity; `examples/tasks/knn` Setup/Benchmark unchanged |

## 5. Risks and mitigations

| risk | mitigation |
|---|---|
| HIP TU is MBs / 100+ kernels — agent context | roles require `kernel_ir_lines` + `sed -n` reads; preprocess writes a read-only `kernel.focus.ll` (captured function only) |
| HIP task build takes minutes | digest-keyed cache under the run dir; built once per Setup; candidates only run `llc` + `ld.lld` |
| `uselistorder` fallback hides an unfaithful rebuild | sidecar records the variant; Step 4 rejects `all_stripped` on the unedited IR |
| kerncap symbol matching for HIP templates (`wvSplitK_hf_` prefix of `_sml_/_big_`) | capture's `dispatch.json.mangled_name` rebinds `meta.kernel`; Step 3 then requires ISA equality of the whole code object |
| FlyDSL version drift (0.1.5 in /opt/venv) | env from `ir_capture.json` recorded in `meta.runtime_env`, re-injected by `ir_verify.sh`; explicit ≥0.2 check; `meta.flydsl_version` |
| FlyDSL dynamic LDS | check KD `group_segment_fixed_size` vs capture `group_segment_size` on the real kernel; extend `_check_dynamic_lds` if dynamic |
| merge drops GEAK guards | grep checklist (§0) after every milestone; unit tests for ABI / dynamic LDS / oracle mismatch exist |
| shared container (other agents) | only GPUs 0–3 via `gpu_lock.sh`; all caches/captures under `RUNS`; kill only own processes |
| upstream `41651db` defect | D1 |

## 6. Deviations (kept in sync with the dev log)

- **D1** `41651db` moved `_link_or_copy` into the *generated runner template string* of
  `pair_harness.py` (inside `_write_runner`'s `r'''...'''`), so `generate_pair_harness(capture_mode="copy")`
  would raise `NameError`. GEAK ports `377a8bb`'s intent with the helper at module level (as `41651db`
  did correctly for `capture_provider.py`).
- **D2** `d90ead2`'s `_rebuild_fidelity_error` needs `capture_provider.hip_isa_equal` (upstream `922452f`);
  without it the check silently passes, so `elf_sections`/`hip_isa_equal` are ported in M0.
- **D3** `triton2triton` does not imply Triton: the Gluon task keeps that `task_type`, so `ir_task.py` lets the
  source features (gluon import + `@gluon.jit`) decide inside the Triton family.
- **D4** (M3) the generated-persistent correctness was blind to "writes nothing" when outputs share a pooled
  capture region with inputs (FlyDSL rmsnorm). `perf_knowledge/expert_skills/kerncap/kerncap/pair_harness.py` runner now also
  poisons per-pointer output spans; strictly additive (`ee50bf20`). Not in the original plan; required by
  the fail-closed rule.
- **D5** (M3) FlyDSL can use dynamic LDS (preshuffle); `_check_flydsl_lds` added to the FlyDSL build route
  (KD static + launcher `dynamic_shared_memory_size` ≤ captured `group_segment_size`).
- **D6** (M4) `asm/backend/resource_model.py` read the first kernel descriptor of a multi-kernel `.s`; now the
  named kernel's block (only when the `.s` has >1 kernel). Part of the "asm_static_profile kernel label" item.
- **D7** `ir_preprocess.sh` prints `GEAK_IR_ROUTE` (meta.lang) in addition to the planned outputs, and runs the
  Step-4 identity rebuild for Triton/Gluon too (cheap, catches dropped post-TTGIR options at Setup).
- **D8** the formal identity criterion (CI ∋ 1.0) is only reachable with a clean session; ≈10–20 µs kernels
  (rmsnorm m32, preshuffle m512, wvSplitK c2) end `unstable` (environment noise) on this node in every session
  tried. They were never `accepted`; the CIs reported in those sessions are recorded in the dev log.
