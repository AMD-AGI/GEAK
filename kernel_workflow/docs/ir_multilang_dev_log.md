# IR multi-language (Triton / Gluon / HIP / FlyDSL) — dev log

Design: `ir_multilang_design.md`; implementation guide: `ir_multilang_dev_guide.md`.
Branch `geak_ir_asm_binary`. Container `avo-kernel-001` (root), ROCm 7.2, MI300X gfx942, Triton 3.6.0,
torch 2.9.1; `/opt/venv` has flydsl 0.1.5, the private flydsl 0.2.2 is used via `PYTHONPATH` only.
Upstream: `PerfSkills-avo@35193b4` (read-only). GPUs 0–3 only, through `gpu_lock.sh`.
Run dirs: `/home/liuji/GEAK_lowlevel_dev/ir_test_runs/<milestone>/`, tasks in `ir_test_tasks/`.

Notation: `G=GEAK`, `R=ir_test_runs`, `L=$G/kernel_workflow/scripts/gpu_lock.sh`,
`KPY=$G/perf_knowledge/expert_skills/kerncap/.venv/bin/python3`.

## Step 0 — guide (DONE)
`ir_multilang_dev_guide.md` written from the design + upstream diffs + GEAK code; committed with the
design doc (`d9286dcf`). Finding while reading: GEAK `ir/backend` (except `geak_ir_harness.py`) and
`asm/backend/{geak_asm_harness,hotwindow}.py` are byte-identical to upstream base `5304212`, so the
upstream hunks apply mechanically; only `geak_ir_harness.py` needs a hand merge.

## M0 — upstream sync (DONE)

What was done (hunk by hunk, `git show <sha> -- <path> | patch -p3`):
- `asm/backend/geak_asm_harness.py`: `0d91d62` (`_elf_text`, `_baseline_capture_mismatch`; `main()` fails
  `rebuild_not_faithful`, rc 2, when `ref.co` `.text` ≠ capture `kernel.hsaco`), `7d1f19f` (sub-tolerance
  slot-bias drift charged at d/2).
- `asm/backend/hotwindow.py`: `29794ce` (`_kernel_span` accepts `k: ; @k`, ends at `.Lfunc_end`/`.size`).
  This is the `asm_static_profile.py` kernel-label fix: it resolves the span through `hotwindow`, so
  `asm_static_profile.py candidate.s` now works on raw Triton/compiler `.s` (checked on the phase-1 `ref.s`).
  `roles/ir/ir_profile.md`: the `sed` comment-strip workaround removed.
- `asm/backend/tests/test_realcap_paired.py` (port of `35193b4`, minus the one test that needs
  `compare_hsaco_backend_variance`, which GEAK does not ship) and `test_hotspot_kernel_regex.py`
  (`KernelSpanTest` + `BaselineCaptureGuardTest` only; `KernelRegexTest` tests `hotspot.py`, not in GEAK).
- `perf_knowledge/expert_skills/kerncap/kerncap/pair_harness.py`: `377a8bb` only (deviation D1 below). kerncap reinstalled
  non-editable by `ensure_kerncap.sh` (stamp changed; installed `pair_harness.py` == source; `share/`
  assets unchanged — `pair_harness.py` is not one of them).
- `ir/backend/capture_provider.py`: `377a8bb`+`41651db` (`_link_or_copy` at module top, `copy_function`
  in `_copy_to_durable`), `d90ead2` (`_TTGIR_RELOWER_EXTRA`, `relower_extra_options`, used in
  `align_triton_specialization`).
- `ir/backend/geak_ir_preprocess.py`: `d90ead2` (`_relower_options` replays `schedule_hint`,
  `enable_fp_fusion`, `allow_flush_denorm`, `num_ctas`, `launch_cooperative_grid`).
- `ir/backend/geak_ir_harness.py`: `d90ead2` merged (`_rebuild_fidelity_error`; called after the GEAK
  ABI check, before the static gate → `rebuild_not_faithful`, rc 2). GEAK `_check_dynamic_lds`,
  `kernarg_abi`/`abi_mismatch` kept.
- `ir/backend/tests/test_relower_extra.py` (port) + GEAK `TestRebuildFidelity` in `test_build_route.py`.
- `ir/scripts/ir_verify.sh --build-only` (the Setup identity smoke) runs the same fidelity check.

Deviations
- **D1** upstream `41651db` moved `_link_or_copy` *into the generated runner template string* of
  `pair_harness.py`, so `generate_pair_harness(capture_mode="copy")` would raise `NameError`. GEAK keeps
  `377a8bb`'s module-level helper (as `41651db` did correctly for `capture_provider.py`).
- **D2** `d90ead2`'s `_rebuild_fidelity_error` imports `hip_isa_equal` from `capture_provider`, which upstream
  added earlier in `922452f` (HIP route). Without it the check silently passes (`except: return ""`), so
  `_HIP_ISA_SECTIONS` / `elf_sections` / `hip_isa_equal` (verbatim from `35193b4`) were ported in M0 already.

Commands / results (test S)
```
cd $G/kernel_workflow/asm/backend && $KPY -m pytest tests -q                                   # 29 passed
cd $G/kernel_workflow/ir/backend && PYTHONPATH=$PWD:$PWD/../../asm/backend $KPY -m pytest tests -q  # 66 passed
bash $G/perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh --check-only                                           # KERNCAP_READY=1
# ASM identity (patch route), same inputs as phase-1 T7
bash asm_preprocess.sh $S/asm_task/_gemm_a16_w16_kernel.co $R/m0/asm_ws --capture $S/capture_artifact/capture
cd $R/m0/asm_ws && ASM_ROUTE=patch bash $L 0 bash asm_verify.sh . --formal
# IR phase-1 identity
bash ir_preprocess.sh ir_test_tasks/_gemm_a16_w16_kernel $R/m0/ir_ws      # aligned, FROZEN=1
bash ir_verify.sh $R/m0/ir_ws --build-only /tmp/m0_ir_id.co               # OK (faithful)
cd $R/m0/ir_ws && bash $L <gpu> bash ir_verify.sh . --formal
```
| formal | GPU | correctness | status | speedup | CI95 | A/A noise | slot-bias drift → margin (d/2) |
|---|---|---|---|---|---|---|---|
| ASM patch identity | 0 | pass | no_significant_gain | 1.00013 | [0.99917, 1.00075] ∋ 1 | [0.99906, 1.00011] | 0.00029 → 0.00014 |
| IR phase-1 identity | 0 | pass | no_significant_gain | 1.00013 | [0.99956, 1.00092] ∋ 1 | [0.99863, 1.00043] | 0.00012 → 0.00006 |
A/A calibration passed in both. The stricter margin does not break identity. `GEAK_IR_TRITON_OPTIONS` now
also lists the extra post-TTGIR options (`schedule_hint: "none"`, `enable_fp_fusion: true`, …).
IR formal attempts on GPU 1 (`live_busy 6%`, then `fclk drift 500 MHz`) and GPU 2 (`fclk drift 250 MHz`)
failed closed in the GPU-health preflight (`infrastructure_unhealthy`, the phase-1 open issue); no gate was
relaxed. (A first IR run overlapped with M1 edits of the backend; the IR S result above was re-run on a
clean M0 tree.)

## M1 — IR backend multi-language routes + T1 (DONE)

Ported (upstream `35193b4`, applied as `git diff 5304212 35193b4 | patch -N`, then compared with the
upstream file; the d90ead2 hunk that `patch` re-applied with fuzz was removed again):
- new verbatim: `ir/backend/hip_task_build.py`, `ir/backend/ir2co/flydsl_lower.py`.
- `ir2co/hip_lower.py` (uselistorder variants + `write_asm_sidecar`), `ir2co/triton_lower.py` (launch
  sidecar), `geak_ir_preprocess.py` (`prepare_hip(task_dir, task_source)`, `_resolve_kernel_symbol`,
  `prepare_flydsl`, gluon `--lang`/`source_lang`, `--task-dir`), `capture_provider.py`
  (`_is_hip_workspace`, `_function_line_span`, `align_hip_code_object`, alignment call in
  `prepare_capture`): identical to upstream `35193b4` before the GEAK additions below.
- `geak_ir_harness.py` hand-merged: flydsl route in `build_candidate` (Triton branch keeps
  `_check_dynamic_lds`), HIP/FlyDSL ISA-equal acceptance in the oracle check. GEAK guards present
  (`_check_dynamic_lds`, `kernarg_abi`, `abi_mismatch`, `oracle_capture_mismatch`).
- drivers `ir/drivers/{hip_task_driver,flydsl_task_driver,gemm_a16w16_driver}.py` (HIP driver imports
  `hip_task_build` from `kernel_workflow/ir/backend`).
- tests: `test_hip_task_build.py`, `test_flydsl_route.py` + `fixtures_flydsl/`, `test_capture_provider.py` hunk.

GEAK additions
- `hip_lower`: records the use-list variant (`none|kept|all_stripped`) in the `.asm.json` sidecar;
  `_rebuild_fidelity_error` rejects an unedited rebuild that needed `all_stripped` (design §3.1).
- `geak_ir_preprocess.py`: `--case` → `warmup(case)` (task hooks take a case; upstream always used the
  default), `_require_flydsl_02()` (explicit "flydsl>=0.2 is required, found 0.1.5 …").
- `ir_static_feedback.py`: HIP kernel scope (§3.1) — IR counts/diff over `define … @meta.kernel(`, ISA
  counts/diff/resources over the kernel's `.s` range (label → next `.globl`/`.type @function`/
  `.amdgpu_metadata`, so `; Kernel info` and `.amdhsa_kernel` are included); the gate uses "whole TU
  IR changed" vs "captured kernel ISA changed" (an edit of another kernel is a `lowering_noop`).
  Feedback JSON gains `scope`.
- new `ir/backend/ir_task.py`: task resolution (`config.yaml`, `ir_capture.json` validation, language
  priority, placeholders `{case} {kernel_path} {task_dir} {task_source} {work}`, env with `"X:"` = prepend).
  `triton2triton` defers to the source (the Gluon task keeps `task_type: triton2triton`).
- `ir_preprocess.sh` rewritten in place (steps 0–5 of the guide): lang-aware lowering, kerncap capture from
  `ir_capture.json` (reused as existing when `--capture-dest` exists), HIP/FlyDSL ISA alignment, **Step 4
  rebuild fidelity for every language** (identity build + ABI + `_rebuild_fidelity_error` + `hip_isa_equal`
  → `rebuild_not_faithful`), HIP `kernel.focus.ll` (read-only, captured function). Prints `GEAK_IR_LANG`
  (triton|gluon|hip|flydsl), `GEAK_IR_SOURCE_LANG`, `GEAK_IR_ROUTE` (meta.lang), `GEAK_IR_KERNEL`,
  `GEAK_IR_KERNEL_IR_LINES` (HIP), `GEAK_IR_REBUILD_FIDELITY`. Caches: Triton warmup cache
  `<work>/.triton_warmup_cache` (removed), `ML_HIP_TASK_CACHE=<work>/../hip_task_cache`, FlyDSL
  `FLYDSL_RUNTIME_CACHE_DIR=<work>/.flydsl_cache` for lowering and a separate `.flydsl_capture_cache` for
  the capture (a FlyDSL cache hit would skip the IR dump; the capture is an independent compile).
- `ir_verify.sh`: exports `meta.runtime_env` (merged with `ir_task.merge_env`), `TRITON_CACHE_DIR` default
  `<work>/.triton_cache`.
- tests: `test_ir_task.py` (9), fidelity/uselist tests in `test_build_route.py`, 2 new smoke tests
  (HIP task without capture source aborts before lowering; invalid `ir_capture.json` aborts).

T1
```
bash perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh --check-only                       # KERNCAP_READY=1
cd kernel_workflow/ir/backend
PYTHONPATH=$PWD:$PWD/../../asm/backend:/home/liuji/ml_avo_multilang/pydeps/flydsl022 $KPY -m pytest tests -q
                                                                         # 88 passed (FlyDSL rebuild fidelity runs)
PYTHONPATH=$PWD:$PWD/../../asm/backend $KPY -m pytest tests -q          # 87 passed, 1 skipped (needs flydsl>=0.2)
$KPY -c "import hip_task_build, ir_task; from ir2co import hip_lower, triton_lower, flydsl_lower"  # ok
HIP_VISIBLE_DEVICES=0 bash ir_preprocess.sh ir_test_tasks/_gemm_a16_w16_kernel $R/m1/triton_ws
  # phase-1 regression: lang=triton (source features), aligned, GEAK_IR_REBUILD_FIDELITY=isa_identical, FROZEN=1
bash ir_verify.sh $R/m1/triton_ws --build-only /tmp/m1_t.co             # OK
```

## M2 — Gluon (`_gemm_a16_w16_kernel_gluon` c2) T2–T4 (DONE)

Task `ir_test_tasks/gemm_a16w16_gluon` = `rsync -a --exclude build --exclude __pycache__` of
`ml_avo_multilang/kernels/_gemm_a16_w16_kernel_gluon` + `ir_capture.json`:
```json
{"ir_lang": "gluon", "kernel_name": "_gemm_a16_w16_gluon", "case": "c2", "dispatch_index": 0,
 "application_command": ["python3", "<GEAK>/kernel_workflow/ir/drivers/gemm_a16w16_driver.py",
                         "{case}", "{kernel_path}", "{task_dir}"], "timeout_s": 900}
```
No code change was needed for Gluon (the source's `_Launcher.warmup` forwards to `GluonJITFunction.warmup`;
`warmup("c2")` compiles the dispatched specialization).

Commands (`V=$G/kernel_workflow/ir/scripts`, run dir `$R/ml_m2`)
```
cd $R/ml_m2 && bash $L 0 bash $V/ir_preprocess.sh ir_test_tasks/gemm_a16w16_gluon $R/ml_m2/gluon_ws \
    --capture-dest $R/ml_m2/gluon_capture                       # 20 s incl. kerncap capture
bash $V/ir_verify.sh gluon_ws --build-only /tmp/ml_gluon.co      # OK
cd gluon_ws && bash $L 0 bash $V/ir_verify.sh . --correctness   # pass
bash $L <g> bash $V/ir_verify.sh . --formal
```
T2: `GEAK_IR_LANG=gluon` (from ir_capture.json), `SOURCE_LANG=gluon`, `ROUTE=triton`, kernel
`_gemm_a16_w16_gluon`, `triton_options` {num_warps 4, num_stages 2, waves_per_eu 2, matrix_instr_nonkdim 0,
kpack 1, schedule_hint "none", …}, **specialization `aligned`** (warmup binary semantic-sha-equal to the
fresh kerncap capture), rebuild fidelity `isa_identical`, identity `candidate.co` byte-identical to `ref.co`.
Dynamic LDS: `metadata.shared` 49152 B = captured `group_segment_size` 49152 B (guard passes at the limit).
| formal (identity) | GPU | status | speedup | CI95 | A/A noise interval | margin |
|---|---|---|---|---|---|---|
| #1 | 0 | no_significant_gain | 0.99961 | [0.99925, 0.99991] | [0.99945, 0.99976] | 0.00052 |
| #2 | 3 | no_significant_gain | 0.99987 | [0.99948, 1.00041] ∋ 1 | [0.99995, 1.00010] | 0.00052 |
Both correctness pass, A/A calibration passed. #1's CI misses 1.0 by 0.0001 although `candidate.co` ==
`ref.co` byte for byte: that session's own A/A interval shows the same ~0.04 % slot bias (A/A slot bias
0.99964, A/B 0.99944) and the calibrated margin (0.00052) absorbs it, so the verdict is correct
(never `accepted`). An independent second session contains 1.0. Nothing was relaxed.

T3: rename `%xcd` → `%xcd_renamed` (4 uses) → `--build-only`: `decision=reject reason=lowering_noop
ir_diff=8 isa_diff=0`, `GEAK_RESULT_INFRA_STATUS=static_reject`, rc 1, no GPU.

T4
| test | result |
|---|---|
| output store deleted (`amdg.buffer_store` of C, kernel.ir line 149) | builds (allow, isa_diff 1732); `--correctness`: `realcap: 7/8 regions equivalent (need all)`, `CORRECTNESS=fail`, rc 1 |
| no capture source (task copy without `ir_capture.json`, `ir_test_tasks/t4_gluon_no_capture`) | lang still `gluon` (`task_type=triton2triton + source`), "synthetic inputs are not allowed", `FROZEN=0`, rc 1 |
| post-TTGIR option dropped (`waves_per_eu` removed from `meta.triton_options`), Gluon and Triton phase-1 work dirs | `--build-only`: "IR rebuild is not ISA-faithful …", `rebuild_not_faithful`, rc 2; harness `--correctness` on the Gluon one: `rebuild_not_faithful`, rc 2 before any GPU work |
Note: copying a work dir with `cp -a` breaks the copied harness' cmake cache (`infrastructure_unhealthy`); the
test copies delete `generated_persistent_harness/` (the lane never copies work dirs).
Optional `fused_moe_kernel` (schedule_hint) not run: its `warmup(B=2)` takes an int (the shared `case` is
"c2") and it needs the specialised `fused_moe_kernel_driver.py` (design: generic drivers only). The
schedule_hint replay itself is covered by `test_relower_extra.py`, the fidelity guard by the cases above.

## M3 — FlyDSL (`rmsnorm_kernel` m32n4096; + optional `preshuffle_gemm_v2` m512) T2–T4 (DONE)

Tasks (copied without `build/`, `__pycache__`): `ir_test_tasks/rmsnorm_flydsl`, `ir_test_tasks/preshuffle_flydsl`:
```json
{"ir_lang": "flydsl", "kernel_name": "rmsnorm_kernel", "case": "m32n4096", "dispatch_index": 0,
 "application_command": ["python3", "<GEAK>/kernel_workflow/ir/drivers/flydsl_task_driver.py",
                         "{case}", "{kernel_path}", "{task_dir}"], "timeout_s": 900,
 "env": {"PYTHONPATH": "/home/liuji/ml_avo_multilang/pydeps/flydsl022:"}}
```
(preshuffle: `kernel_name` `kernel_gemm`, `case` `m512`.)
```
cd $R/ml_m3 && bash $L 0 bash $V/ir_preprocess.sh ir_test_tasks/rmsnorm_flydsl $R/ml_m3/flydsl_ws --capture-dest $R/ml_m3/flydsl_capture
env -u PYTHONPATH bash $V/ir_verify.sh flydsl_ws --build-only /tmp/ml_fly.co   # meta.runtime_env injected
```
T2
| task | kernel | status | fidelity | identity build | correctness | LDS |
|---|---|---|---|---|---|---|
| rmsnorm m32n4096 (18 s) | `rmsnorm_kernel_0` (grid 8192/256 → 32 WGs) | `aligned` | `isa_identical` | byte-identical to ref.co | pass | static: KD 32 B = dispatch 32 B |
| preshuffle m512 (24 s) | `kernel_gemm_0` (grid 1024×4) | `aligned` | `isa_identical` | ok | pass | **dynamic**: KD 0 B, launcher `dynamic_shared_memory_size` 32768 = dispatch 32768 |
`meta`: `flydsl_version 0.2.2`, `runtime_env` {PYTHONPATH: "…/flydsl022:"}, fragment
`gpu-module-to-binary{format=fatbin opts=""}`, no LLVM options. FlyDSL's embedded binary was already
semantic-sha-equal to the independent compile the capture saw (separate FlyDSL cache dirs), hence `aligned`.

Formal identity (rmsnorm ≈13 µs, preshuffle ≈19 µs in replay): see the table in "M4/M3 formal sessions".

Findings / changes
- **Correctness oracle hole (fixed in `perf_knowledge/expert_skills/kerncap`, commit `ee50bf20`)**: deleting both output
  `rocdl.raw.ptr.buffer.store`s (0 global stores in `candidate.s`) still gave `CORRECTNESS=pass`. Cause: the
  capture is taken after the kernel ran, and the generated runner finds outputs by 0xFF-filling *whole
  regions*; x, gamma and y are 256 KB tensors in ONE 2 MB caching-allocator region, so filling it breaks the
  inputs, the region is (rightly) not an output, and its captured bytes already hold y (checked: max
  |y − rmsnorm(x,γ)| = 0.0033). The runner now additionally probes each pointer's byte span
  `[pointer, next pointer | region end)` inside multi-pointer regions and poisons spans that behave as pure
  outputs (other bytes unchanged, written bytes equal to the unpoisoned run). Strictly additive (whole-region
  outputs unchanged), so no existing check got weaker. kerncap unit test added (fails on the old runner);
  kerncap reinstalled non-editable (`ensure_kerncap.sh`, stamp change), `KERNCAP_READY=1`; generated harnesses
  regenerate by themselves (the runner source is part of their identity). Upstream has the same hole.
  After the fix: no-store candidate → `realcap: 4/5 regions equivalent`, `CORRECTNESS=fail`; identity still passes.
- **FlyDSL dynamic LDS (design §3.2)**: preshuffle uses dynamic LDS, so `geak_ir_harness.build_candidate`
  now runs `_check_flydsl_lds` for FlyDSL: KD static LDS of `meta.kernel` + the dynamic size the module's
  own launcher declares (`gpu.launch_func @kernels::@<kernel> … dynamic_shared_memory_size %N`, `%N` an
  `llvm.mlir.constant`) must be ≤ captured `group_segment_size`; an unresolvable size fails closed. The
  replay grants max(KD, captured size) (`replay.cpp`), so static-only kernels (rmsnorm) are safe anyway.
  Check: launcher constant edited 32768 → 65536 → build error "needs 0 B static + 65536 B dynamic LDS but the
  captured dispatch grants 32768 B". Unit tests added.

T3: rename `%27` → `%wg_id_renamed` (2 uses) → `static_reject` (`lowering_noop`, ir_diff 4, isa_diff 0), rc 1.

T4
| test | result |
|---|---|
| both output stores deleted (kernel.ir lines 270, 282) | builds (isa_diff 360); after the kerncap fix `4/5 regions equivalent`, `CORRECTNESS=fail` (before the fix: pass — see above) |
| `flydsl>=0.2` missing (task copy without `env`, `/opt/venv` flydsl 0.1.5) | "RuntimeError: flydsl>=0.2 is required, found 0.1.5 at /opt/venv/…; put the private flydsl>=0.2 install on PYTHONPATH (ir_capture.json "env")", `FROZEN=0`, rc 1 |
| no capture source (copy without `ir_capture.json`) | lang `flydsl` (`task_type=flydsl2flydsl`), "synthetic inputs are not allowed", `FROZEN=0`, rc 1 |
| dynamic LDS over the captured grant | build error (above) |

## M4 — HIP (`wvSplitK` c2) T2–T4 (DONE)

Task `ir_test_tasks/wvSplitK` (copied without `build/`; still contains a stale hipify `skinny_gemms.hip`,
which `hip_task_build.materialize_task` strips) + `ir_capture.json`:
```json
{"ir_lang": "hip", "kernel_name": "wvSplitK_hf_", "case": "c2", "dispatch_index": 0,
 "application_command": ["python3", "<GEAK>/kernel_workflow/ir/drivers/hip_task_driver.py",
                         "{case}", "{kernel_path}", "{task_dir}", "{task_source}"], "timeout_s": 900}
```
```
cd $R/ml_m4 && bash $L 1 bash $V/ir_preprocess.sh ir_test_tasks/wvSplitK $R/ml_m4/hip_ws --capture-dest $R/ml_m4/hip_capture
```
T2: 2 min 6 s (task build in `ml_m4/hip_task_cache/wvSplitK-0189faf297176d2c`, device IR emit, `llc`,
kerncap capture through the same copy). `kernel.ir` 12.1 MB / 342 functions, `ref.s` 9.8 MB, `ref.co` 1.97 MB.
kerncap's first `wvSplitK_hf_*` dispatch for c2 is `wvSplitK_hf_sml_<bf16,64,1,16,8,4,2>` (grid 19456×16,
block 64×16, 64 KiB LDS); `meta.kernel` = `_Z16wvSplitK_hf_sml_I14__hip_bfloat16Li64ELi1ELi16ELi8ELi4ELi2EEviiiiiiPKT_S3_S3_PS1_ii`
(`configured_kernel` `wvSplitK_hf_`), `kernel_ir_lines` 118637–118969, read-only `kernel.focus.ll`.
**`realigned`** (`specialization_source=kerncap_hip_isa_equal`: llc rebuild ISA sections == capture; capture
became `ref.co`), rebuild fidelity `isa_identical` with `uselistorder: kept` (no fallback). `--build-only`
9.4 s, scoped feedback: kernel VGPR 68 (arch) / LDS 65536. Correctness (identity) pass.

GEAK changes found necessary
- `asm/backend/resource_model.py` (`asm_static_profile.py` resources): in a multi-kernel `.s` it read the FIRST
  `.amdhsa_*` descriptor in the file (wvSplitK: LDS 512 B, 6 waves — another kernel). Now, only when the `.s`
  has more than one kernel, LDS / scratch / `next_free_*` come from the named kernel's
  `.amdhsa_kernel … .end_amdhsa_kernel` block → LDS 65536, VGPR 97 (= 68 arch + 29 AGPR, `accum_offset 68`),
  4 waves/SIMD, 1 WG/CU. Single-kernel (ASM lane, Triton, FlyDSL) results unchanged (checked on the M0 ASM
  work dir: 208 VGPR / 0 LDS / 2 waves as before). Unit test `tests/test_resource_model_scope.py`.

T3 (static, no GPU)
| edit | result |
|---|---|
| comment line inside the captured function | `static_reject` (`lowering_noop`), ir_diff 1, isa_diff 0 |
| `icmp ult → uge` in a DIFFERENT kernel (`_Z12wvSplitK_hf_…`, line 118979) | whole `candidate.s` differs from `ref.s`, but the captured kernel's slice does not → `static_reject`; feedback `scope = {kind: kernel, whole_ir_changed: true}`, `isa.changed: false` |

T4
| test | result |
|---|---|
| both `store bfloat … addrspace(1)` of the captured kernel deleted | builds (allow, isa_diff 332); `realcap: 5/6 regions equivalent`, `CORRECTNESS=fail`, rc 1 |
| different compile options (task copy `t4_hip_O1`: `extra_cuda_cflags + ["-O1"]`) vs the original capture | `GEAK_RESULT_INFRA_STATUS=oracle_capture_mismatch` (`alignment=isa_mismatch`), `FROZEN=0`, rc 1 (58 s) |
| no capture source (copy without `ir_capture.json`) | "synthetic inputs are not allowed", `FROZEN=0`, rc 1 |

## M5 — roles / knowledge / lane (DONE)

- `roles/ir/ir_lowerer.md`: inputs = GEAK task dir (`config.yaml`, `ir_capture.json`) or the phase-1 layout;
  `IR_LANG` from the prompt → `--lang`; script outputs `GEAK_IR_LANG/SOURCE_LANG/KERNEL_IR_LINES/
  REBUILD_FIDELITY`; stop on `oracle_capture_mismatch`, `rebuild_not_faithful`, `abi_mismatch`; return
  `ir_lang` = `GEAK_IR_LANG`; deliverable extension per language; "Languages" table.
- `ir_engineer.md`: Languages section (Gluon TTGIR; HIP whole-TU rules: `kernel_ir_lines`, `kernel.focus.ll`,
  never read the whole file, scoped static gate, `uselistorder` rule, levers; FlyDSL LLVM-dialect ops,
  no ROCm `opt/llc`, launcher/dynamic LDS frozen).
- `ir_tech_lead.md`: `kernel_type = ir:<ir_lang>:<family>`, per-language lever lists (Gluon, HIP, FlyDSL).
- `ir_profile.md`: `.s` source per language, `asm_static_profile --meta meta.json` selects `meta.kernel`,
  occupancy validity (HIP static LDS valid; dynamic LDS not).
- `ir_benchmark.md` / `ir_verify.md` / `ir_integrator.md`: language-neutral wording, `rebuild_not_faithful`
  handled as an invalid workspace, note that ≈10–20 µs kernels often end `unstable`.
- knowledge `ir/knowledge/languages/{gluon,flydsl}_multilevel_notes.md` (upstream `35193b4`, deploy part
  trimmed, GEAK measurements added) and new `hip_ir_notes.md`.
- `kernel_lane.js` (design §4.3, optional): inside `lowLevelBlock`'s IR branch, director prompts get
  ` IR_LANG=<args.ir_lang>.` when `args.ir_lang` is set (+2/−1 lines: the existing `CAPTURE_DIR` line gained a
  `+`). Only reachable under `IR_MODE`. `kernel_workflow.js` unchanged (it forwards `...A`).

T5
```
PATH=<node-v22.23.2>/bin:$PATH node kernel_workflow/scripts/test_asm_lane.js
  # PASS; G (default/triton/hip/binary/asm prompts byte-identical to bf4c2c79) still passes;
  # new: no IR_LANG without args.ir_lang; IR_LANG=hip in every director prompt and only there;
  #      asm with args.ir_lang has no IR_LANG; triton has none
for t in kernel_workflow/scripts/test_*.js; do node $t; done   # 14/14 PASS
node interface/runtime/engine/test_lane_stop.mjs              # rc 0
```

## M3/M4 formal identity sessions (small kernels)

`ir_verify.sh . --formal` on the unedited work dirs (candidate == ref.co), via `gpu_lock.sh`, retried across
GPUs 0–3 (`ir_test_runs/ml_m3/formal_retry.sh`):
| kernel (replay median) | sessions | status | speedup CI95 per session |
|---|---|---|---|
| FlyDSL rmsnorm m32n4096 (≈13–14 µs) | 6 measured + 4 infra (fclk drift) | all `unstable` (environment: `median_to_min` batch discards / contaminated observations) | [0.99688, 1.00209], [0.99771, 1.00139], [0.99771, 1.00621], [0.99776, 1.00531], [0.99582, 0.99967], [0.99465, 1.00528] |
| HIP wvSplitK_hf_sml c2 (≈17 µs) | 3 measured + 1 infra | all `unstable` (environment) | [0.99868, 1.00032], [0.99999, 1.00304], 1 more (0.99972, CI not logged; A/A [0.99781, 1.00117]) |
| FlyDSL preshuffle m512 (≈19 µs) | 2 measured + 2 infra | all `unstable` (environment) | [0.99779, 1.00163], [0.99717, 1.00559] |
Every session: correctness pass, never `accepted`/`no_significant_gain`. 5 of the 6 rmsnorm and all HIP/preshuffle
CIs contain 1.0 (one rmsnorm CI [0.99582, 0.99967] does not, in an `unstable` session whose A/A interval is
[0.99583, 1.00557], i.e. the noise is ±0.5 %). The harness refuses a verdict, which is the required
fail-closed behaviour; a clean `no_significant_gain` identity session was obtained only for the large
kernels (Gluon GEMM 385 µs, Triton GEMM 375 µs, ASM). Nothing was relaxed (deviation D8 in the guide).

## M6 — T6 end-to-end `target_language=ir` + T7 regressions (DONE)

### T6 (three concurrent runs, one GPU each, each serialized by `gpu_lock.sh`)
Run dirs `ir_test_runs/t6_{gluon,hip,flydsl}`; args (`budget` 4, `min_improve` 0.003, `warm_start/update_experience`
off, `use_learned_kb` false; HIP/FlyDSL also pass `"ir_lang"` to exercise the lane's `IR_LANG` line):
```
cd ir_test_runs/<run> && node GEAK/interface/runtime/engine/run_workflow.mjs GEAK/kernel_workflow/kernel_workflow.js \
  --args-file <run>/args.json --profile claude --result-file <run>/result.json
```
| run | GPU | wall | agents | Setup | kernel_type | rounds | outcome |
|---|---|---|---|---|---|---|---|
| Gluon `gemm_a16w16_gluon` | 0 | 40 min | 23, 0 schema fail | lang `gluon` from `ir_capture.json`, `aligned`, `isa_identical`, capture into EVAL_DIR | `ir:gluon:latency(lds-occupancy+exposed-vmem)` | 2 (budget 4/4) | **validated 1.4306x**, formal `accepted`, CI [1.4300, 1.4313] |
| HIP `wvSplitK` c2 | 1 | 69 min | 20, 0 | lang `hip` via `IR_LANG` (`--lang`), `realigned`, fresh task build in `EVAL_DIR/hip_task_cache` | `ir:hip:latency` | 2 | validated no-op (1.0): no candidate reached `accepted` |
| FlyDSL `rmsnorm` m32n4096 | 3 | 38 min | 20, 0 | lang `flydsl` via `IR_LANG`, `aligned`, `isa_identical` | `ir:flydsl:latency-bound-row-reduction` | 2 | validated no-op (1.0) |
All three: `ok=true`, `stopped_by=budget`, result carries `ir_lang` + `specialization_status`; COMMANDMENTs use
only `ir_verify.sh` (`--build-only/--correctness/--benchmark/--full-benchmark/--formal`); Benchmark
`reliable=true` (Gluon baseline 0.38339 ms). No new files in `~/.flydsl/cache`; HIP task cache and captures
under the run dirs.

Gating observed
- Gluon: r1_d1 (`#shared1` vec=8) verified 1.0063; r1_d2 (GROUP_M tile order, screening 1.37) and r1_d0 hit
  `invalid_measurement` (GPU-0 fclk preflight); kWidth=8 (1.015 screening) failed the byte-exact oracle; r2_d0
  stacked GROUP_M=8 order after the XCD remap + K-half LDS ping-pong + vec=8 → `accepted`. Validate (fresh
  preprocess + `git apply`): correctness pass (generated-persistent), `accepted` 1.4306. Same store/MFMA counts as
  K0 (8 / 128), LDS 49152 B (= captured), −35 VGPR. **Independent re-check** (`ir_test_runs/t6_audit`: my own
  fresh `ir_preprocess.sh` + `git apply final_patch.diff`, GPU 2): correctness pass, `accepted` **1.4313x CI
  [1.4287, 1.4348]**. The gain is the tile order (L2 reuse of B panels within each XCD); like phase 1 it is
  measured on the single captured dispatch.
- HIP: r1_d1 correct, 1.032x but formal `unstable`; r1_d0/r1_d2 `infrastructure_unhealthy` (preflight); r2_d0
  correct, **1.110x with CI [1.1090, 1.1119] but `unstable`** → not committed (`verified` requires `accepted`).
  Static feedback ran kernel-scoped (`ir_diff` 967/1047 lines of the captured function).
- FlyDSL: three round-1 candidates `invalid_measurement`; r2_d0 (single-barrier reduce + DPP + gamma hoist)
  correct, ≈1.046x, formal `unstable` → not committed. Fast-math flags were stripped by the engineer to keep the
  byte-exact oracle.
Real speedup was not required; every gate fired as designed (byte-exact oracle, static gate, formal
`accepted`-only commit, infra fail-closed). The cost is that ≈15 µs kernels cannot be certified on this node
(see open issues).

### T7 regressions
| check | result |
|---|---|
| IR Triton phase-1 task (`ir_test_runs/t7_ml/ir_ws`, GPU 2): preprocess / correctness / benchmark / formal | FROZEN=1 (`aligned`, `isa_identical`); pass; 0.39179 ms; `no_significant_gain` 0.99980, CI [0.99929, 1.00048] |
| ASM identity (patch route, `t7_ml/asm_ws`, GPU 2, regenerated harness with the new runner) | correctness pass, `no_significant_gain` 0.99988, CI [0.99847, 1.00072] |
| `examples/tasks/knn` workflow (no `target_language`, budget 1, GPU 2, `t7_knn`) | Setup 26 s → Analyze `kernel_type=hip` → Benchmark 15 cases, baseline geomean 0.3055 ms (phase 1: 0.30526), `reliable=true` → stopped by me at Optimize (own processes only); no `roles/ir`, `roles/asm`, `ASM_ROUTE`, `ir_verify`, `IR_LANG` text in its exp dir |
| `test_asm_lane.js` + 13 other lane tests + `test_lane_stop.mjs` | PASS |

Final checks
```
bash perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh --check-only                                   # KERNCAP_READY=1
cd kernel_workflow/ir/backend && PYTHONPATH=$PWD:$PWD/../../asm/backend:/home/liuji/ml_avo_multilang/pydeps/flydsl022 $KPY -m pytest tests -q   # 90 passed
cd kernel_workflow/asm/backend && $KPY -m pytest tests -q                            # 30 passed
cd perf_knowledge/expert_skills/kerncap && PYTHONPATH=. .venv/bin/python3 -m pytest tests/unit -q            # 225 passed
node kernel_workflow/scripts/test_asm_lane.js                                        # PASS
git diff d9286dcf -- kernel_workflow/kernel_workflow.js                              # empty
```

## Open issues
- **Small kernels cannot be certified on this node.** Every formal session of the ≈13–19 µs kernels (FlyDSL
  rmsnorm m32, preshuffle m512, HIP wvSplitK c2) ends `unstable` (`environment`: `median_to_min` batch
  discards) or `infrastructure_unhealthy` (fclk drift preflight), including real candidates with tight CIs
  (HIP 1.110x [1.109, 1.112], FlyDSL ≈1.046x). Fail-closed by design; nothing was relaxed. Options for a later
  change (not done here): more iterations per block for short kernels, or a cleaner/isolated node.
  **Resolved later** in `small_kernel_formal_dev_log.md` (A/A-calibrated median/p5 batch spread, formal warm-up
  floor, clock-policy + in-batch clock gates): identities now end `no_significant_gain`, HIP r2_d0 `accepted`
  1.1156 [1.1145, 1.1175], FlyDSL r2_d0 `accepted` 1.0459 [1.0415, 1.0465].
- GPU-health preflight (`fclk drift`) fails frequently on GPUs 0–3 (phase-1 issue, still present). **Resolved
  later**: idle fclk is DPM state under `auto`; see `small_kernel_formal_dev_log.md`.
- The oracle is one captured dispatch (all languages); IR winners may specialize to it.
- The generated-runner fix (pooled input/output regions, D4) lives in GEAK's `perf_knowledge/expert_skills/kerncap`; upstream
  `PerfSkills-avo` has the same hole.
- HIP `kernel_name` is a prefix; kerncap binds the first matching dispatch (c2 → `wvSplitK_hf_sml_`). A task that
  needs a specific instantiation must name it more precisely in `ir_capture.json`.
- `fused_moe` schedule_hint end-to-end check (design optional) not run (int `warmup(B)`, specialised driver).

STATUS: DONE
