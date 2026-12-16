# aka8 — 8 AgentKernelArena kernels as GEAK IR-lane tasks (preparation log)

Date 2026-12-09, container `avo-kernel-001` (root), ROCm 7.2, MI300X gfx942, Triton 3.6.0, FlyDSL 0.2.2 (private,
`ir_capture.json env.PYTHONPATH` only). GEAK branch `geak_ir_asm_binary` @ `c3e32e74`, **no GEAK code change**.
Scope: preparation only. No optimize campaign was launched.

Paths: tasks `aka8_ir_tasks/<id>`, prep work dirs / captures / gate logs `aka8_ir_prep/<id>/{ir_ws,capture,
preprocess.log,build_only.log,correctness.log,formal_<n>.{log,json}}`, run dirs `aka8_ir_runs/<id>` (all under
`/home/liuji/GEAK_lowlevel_dev`). Prep-local helpers: `aka8_ir_prep/{run_pre.sh,run_gate.sh,chain.sh}`; kernel timing
probes for the case choice: `aka8_ir_prep/explore/{time_*.py,*_time.log}` (torch.profiler, warm L2, 20–50 iters).

## Gate commands (per id, `P=aka8_ir_prep/<id>`, `L=gpu_lock.sh`, `V=kernel_workflow/ir/scripts`)
```
bash perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh --check-only                     # KERNCAP_READY=1
cd $P && HIP_VISIBLE_DEVICES=<g> GEAK_GPU_SETTLE_S=120 bash $L <g> bash $V/ir_preprocess.sh aka8_ir_tasks/<id> $P/ir_ws --capture-dest $P/capture
env -u PYTHONPATH bash $V/ir_verify.sh $P/ir_ws --build-only /tmp/<id>_identity.co
cd $P/ir_ws && bash $L <g> bash $V/ir_verify.sh . --correctness
cd $P/ir_ws && bash $L <g> bash $V/ir_verify.sh . --formal          # one retry on infrastructure_unhealthy / unstable
```
All gates ran on GPUs 0–3 (see "Environment"). After the gates, `aka8_ir_tasks/<id>/capture -> aka8_ir_prep/<id>/capture`
(Step 2a binds `<task>/capture` first, so the optimize Setup reuses exactly these captures). Checked on
`triton_gemm_a16w16` with a fresh work dir: existing capture, `aligned`, `isa_identical`, `FROZEN=1`.

## Sources
Task trees were copied with `rsync -a --exclude build --exclude __pycache__ --exclude '.*.original_pin.json'`
(pin files are ml_avo bookkeeping that point at ml_avo paths). Each ml_avo base dir was diffed against the pristine
AKA original first:

| id | copied from | vs pristine AKA |
|---|---|---|
| flydsl_preshuffle_gemm | `ml_avo_multilang/kernels/preshuffle_gemm_v2_kernel` | `kernel.py` = pristine + appended `warmup(case)` hook (ml_avo multi-level contract); `original/kernel.py` == pristine; == `ir_test_tasks/preshuffle_flydsl` |
| flydsl_rmsnorm | `…/rmsnorm_kernel` | same pattern (hook only); == `ir_test_tasks/rmsnorm_flydsl` |
| gluon_fused_moe | `…/fused_moe_kernel_gluon` | Gluon seed (no AKA counterpart): `source/` = Gluon port with `warmup`, `original/` and `source/source_golden/` = pristine Triton source; harness/runtime/test_cases == pristine |
| gluon_gemm_a16w16 | `…/_gemm_a16_w16_kernel_gluon` | Gluon seed; == `ir_test_tasks/gemm_a16w16_gluon` |
| hip_paged_attention | `…/paged_attention_large` | identical to pristine (only a pin file) |
| hip_wvsplitk | `…/wvSplitK` | identical to pristine (only a pin file); == `ir_test_tasks/wvSplitK` |
| triton_fused_moe | **pristine** `AgentKernelArena/tasks/head_kernels/fused_moe_kernel` | **deviation**: the ml_avo base `fused_moe_kernel/source/triton_fused_moe_kernel.py` is NOT the original (it carries an M-coarsening optimization, 57 KB vs 10 KB; its `original/` copy == pristine), and its `harness_run.py` has a stricter correctness check. The pristine tree was used. |
| triton_gemm_a16w16 | `…/_gemm_a16_w16_kernel` | identical to pristine |

Triton originals have no `warmup()` (needed by `geak_ir_preprocess.prepare_triton`). The two Triton task sources
therefore got an appended hook (marked "GEAK IR-lane contract (aka8 prep)"). The kernel bodies are untouched and
`source_golden` stays pristine. The hook mirrors the Gluon seeds' hooks: it loads `scripts/harness_run.py`, injects the
same helpers `harness_run._load_kernel` injects (`write_zeros_to_output` / `remap_xcd`, `pid_grid`), builds the case
with `build_inputs(…, seed=42)` and calls `kernel.warmup(…)` with the harness META. Every Triton/Gluon case came out
`aligned` (warmup binary semantic-sha-equal to the independent kerncap capture), which confirms the hook compiles
exactly the dispatched specialization.

## Drivers (new, prep-local in `aka8_ir_prep/drivers/`, not in GEAK)
- `fused_moe_driver.py CASE KERNEL_PATH TASK_DIR`: Triton task + Gluon port. Uses the task harness (`_load_kernel`,
  `build_inputs(B, seed=42)`, `launch`), modelled on `ir/drivers/gemm_a16w16_driver.py` (the ml_avo_head2 driver used
  seed 0 and a hard-coded task path). It calls `torch.cuda.empty_cache()` after input construction: `build_inputs`
  stages ~7 GB of fp32 copies that are freed again, and without this the caching allocator kept them and kerncap
  captured 8.1 GB per case (first captures, discarded). With it the capture is 993 MB, and the live tensors and
  kernel arguments are unchanged.
- `hip_case_driver.py CASE KERNEL_PATH TASK_DIR TASK_SOURCE_REL`: a thin wrapper over GEAK `hip_task_driver.py` (same
  materialized copy, build and `rt.build_inputs(tc, seed=42)`). Only the case lookup is wider: runner cases → task
  `test_cases.json` → `perf_L<L>_S<S>_h<H>kv<KVH>`, built by the task's own `scripts/gen_perf_cases.build_case`
  without editing the task.
- HIP `ir_capture.json` sets `env.ML_HIP_TASK_CACHE=aka8_ir_prep/<id>/hip_task_cache`. Preprocess, capture and the
  later optimize Setup then use the same materialized path, so the `__FILE__` strings in `.rodata` (compared by
  `hip_isa_equal`) match the capture.

## Case choice (kernel times: torch.profiler, warm; `aka8_ir_prep/explore/*_time.log`)
| id | options measured | chosen | why |
|---|---|---|---|
| flydsl_preshuffle_gemm | m512 8.8 µs, m2048 34.9 µs | **m2048** | > 20 µs, the hook's default/representative case; prior `ir_test_tasks` used m512 (launch-bound) |
| flydsl_rmsnorm | m32n4096 3.3, m128n8192 3.9, m256n8192 4.8, m512n8192 5.4 µs | **m256n8192** | the task offers nothing near 20 µs; the largest case the warmup hook defines (its default), 8× the work of the prior m32n4096; m512n8192 would need a hook edit for +0.6 µs |
| gluon_fused_moe | c2 745 µs, c32 12.5 ms | **c2** | far above 20 µs; c32/c64 are 16–32× bigger captures |
| gluon_gemm_a16w16 | c2 ≈385 µs | **c2** | prior validated case |
| hip_paged_attention | the 8 recorded cases: QKV 6.0–7.8 µs (+ reduce 4.5–5 µs); task sweep perf_L1024_S1024 156 µs, perf_L4096_S1024 763 µs, perf_L4096_S2048 1556 µs | **perf_L1024_S1024_h16kv1** | every recorded case is launch-bound; this is the smallest entry of the task's own default memory-bound sweep (`gen_perf_cases.DEFAULT_CONFIGS`, the "large" variant's purpose), KV ≈0.5 GB |
| hip_wvsplitk | regime c2 4.4 µs, c32 6.7 µs; test_cases sig_ae3e… 35.9, sig_c423… 46.5, sig_a6f8… 68.4, sig_f97e… 139.7, sig_6688… 281.8 µs | **sig_c423f8c6d387** | regime cases are launch-bound; DeepSeek-R1 16160×7168 is well above 20 µs with a moderate capture (692 MB) |
| triton_fused_moe | c2 1819 µs, c32 16.8 ms | **c2** | as Gluon |
| triton_gemm_a16w16 | c2 ≈375 µs | **c2** | phase-1 case (same shape/META), now as an AKA task |

## Per-id results
`ir_capture.json` common fields: `dispatch_index 0`. FlyDSL `env.PYTHONPATH=/home/liuji/ml_avo_multilang/pydeps/flydsl022:`.
Drivers: FlyDSL `ir/drivers/flydsl_task_driver.py`, GEMMs `ir/drivers/gemm_a16w16_driver.py`, fused_moe
`aka8_ir_prep/drivers/fused_moe_driver.py`, HIP `aka8_ir_prep/drivers/hip_case_driver.py` (args `{case} {kernel_path}
{task_dir}` (+ `{task_source}` for HIP)).

| id | ir_capture kernel_name / case | captured symbol (`dispatch.json`) | preprocess | build-only | correctness | formal identity (replay median ms; speedup; CI95) | result |
|---|---|---|---|---|---|---|---|
| flydsl_preshuffle_gemm | `kernel_gemm` / m2048 | `kernel_gemm_0` (LDS 32768, dynamic) | `aligned`, `isa_identical`, FROZEN=1 | OK, byte-identical | pass | `no_significant_gain` 0.04601; 0.99957; [0.99808, 1.00139] (GPU 1) | **PASS** |
| flydsl_rmsnorm | `rmsnorm_kernel` / m256n8192 | `rmsnorm_kernel_0` | `aligned`, `isa_identical`, FROZEN=1 | OK, byte-identical | pass | `no_significant_gain` 0.01596; 0.99997; [0.99875, 1.00314] (GPU 0) | **PASS** |
| gluon_fused_moe | `_fused_moe_gluon` / c2 (timeout 1800) | `_fused_moe_gluon` (grid 2097152×1, block 512, LDS 18432) | `aligned`, `isa_identical`, FROZEN=1 | OK, byte-identical | pass | `no_significant_gain` 0.88064; 0.99979; [0.99954, 1.00012] (GPU 1) | **PASS** |
| gluon_gemm_a16w16 | `_gemm_a16_w16_gluon` / c2 | `_gemm_a16_w16_gluon` | `aligned`, `isa_identical`, FROZEN=1 | OK, byte-identical | pass | `no_significant_gain` 0.38541; 1.00032; [0.99911, 1.00055] (GPU 1) | **PASS** |
| hip_paged_attention | `paged_attention_ll4mi_QKV_mfma16_kernel` / perf_L1024_S1024_h16kv1 (+ `ML_HIP_TASK_CACHE`) | `_Z39paged_attention_ll4mi_QKV_mfma16_kernelI14__hip_bfloat16S0_LN4vllm18Fp8KVCacheDataTypeE0ES0_Li16ELi128ELi256ELb0ELi16EL8MFMAType0E…` (grid 1024×4×1 WGs, LDS 8192), `kernel_ir_lines` 754170–755149 | `realigned`, `isa_identical`, FROZEN=1 | OK (ISA-equal) | **infrastructure_unhealthy ×2** | not run | **BLOCKED** |
| hip_wvsplitk | `wvSplitK_hf_sml_` / sig_c423f8c6d387 (+ `ML_HIP_TASK_CACHE`) | `_Z16wvSplitK_hf_sml_I14__hip_bfloat16Li64ELi2ELi16ELi8ELi2ELi1EEviiiiiiPKT_S3_S3_PS1_ii`, `kernel_ir_lines` 103596–103867 | `realigned`, `isa_identical`, FROZEN=1 | OK (ISA-equal) | pass | #1 `unstable` 0.06351; 0.99993; [0.99883, 1.00204]; #2 `unstable` 0.06395; 0.99960; [0.99906, 1.00015] (GPU 2) | **BLOCKED** |
| triton_fused_moe | `fused_moe_kernel` / c2 (timeout 1800) | `fused_moe_kernel` (LDS 18432) | `aligned`, `isa_identical`, FROZEN=1 | OK, byte-identical | pass | `no_significant_gain` 0.91882; 1.00001; [0.99958, 1.00065] (GPU 0) | **PASS** |
| triton_gemm_a16w16 | `_gemm_a16_w16_kernel` / c2 | `_gemm_a16_w16_kernel` (grid 327680, LDS 49152) | `aligned`, `isa_identical`, FROZEN=1 | OK, byte-identical | pass | `no_significant_gain` 0.38089; 1.00030; [0.99955, 1.00124] (GPU 0) | **PASS** |

All formal sessions above: infra `healthy`, A/A calibration passed, correctness pass. The 6 PASS ids needed no retry.
Triton/Gluon options recorded by preprocess: GEMM `num_warps 4, num_stages 2, waves_per_eu 2, matrix_instr_nonkdim 16`
(Gluon: 0), fused_moe `num_warps 8, num_stages 2, schedule_hint "none"`. The pristine harness passes no `schedule_hint`,
so the dev-log "schedule_hint dropped on rebuild" issue does not arise here, and `isa_identical` confirms it.
For HIP, `--build-only` identity is not byte-equal to `ref.co`: `ref.co` is the realigned capture object, and the
gate accepts on `hip_isa_equal` (`.text/.rodata/.note`), as in M4.

### BLOCKED: hip_wvsplitk — formal identity gate
Both sessions (the allowed retry used) ended `FORMAL_STATUS=unstable`, `unstable_cause=environment`. Neither was ever
`accepted`, and both CIs contain 1.0. In each session exactly one A/B batch was discarded for `median_to_min` (1.168,
1.174 > threshold), re-measured (2 remeasured blocks) and still flagged. GPU 2 showed no excess use in session #2
(health snapshots 0 %), and the replay distribution has rare fast replays (min 56.6 µs vs median 63.5 µs), so this looks
like a property of this case's replay timing, not a co-tenant. Gates passed: preprocess (`realigned`, `isa_identical`),
build-only, correctness. Not done on purpose: a third session, or switching the case to get past the gate. Options for
the user: accept a different case (e.g. the previously certified regime c2, 4.4 µs warm / ≈17 µs replay,
launch-bound; or sig_a6f816730e0a 68 µs) and re-run the identity gate.

### BLOCKED: hip_paged_attention — correctness gate (generated-persistent)
Both `ir_verify.sh --correctness` attempts ended `GEAK_RESULT_INFRA_STATUS=infrastructure_unhealthy`: `verify_hsaco`
died with `Memory access fault by GPU … on address 0x7f71622{88,72}000`. Diagnosis (GPU 3, all via `gpu_lock.sh`):
- every kernarg pointer lies inside a captured region; the faulting addresses lie outside all of them (one fault at
  exactly `k_cache − 16 GiB`), i.e. computed addresses from wrong data;
- the fault is intermittent and **also occurs without any poisoning**: an instrumented `run_harness.correctness()` run
  faulted on its first (unpoisoned base) replay; plain loops faulted 2 of the first 3 runs in one window, then
  0/24 (verify_hsaco HIP/HSA launch, device/host restore, kerncap-replay), 0/8 on fresh isolated views, 0/20 with
  GPU telemetry, 0/4 after hashing the capture;
- it does not coincide with my other GPU jobs, and the restore copies are synchronous (`hsa_memory_copy`).
Root cause undetermined: either an intermittent out-of-bounds read in this kernel/case that the real process masks
(the torch caching allocator maps the surrounding VA), or a replay-runtime issue. Because the optimize lane's
candidates would hit the same random `infrastructure_unhealthy`, the case is blocked. No gate was relaxed. The capture
dir was restored to what kerncap wrote: a debug `--dump-output` replay had added `capture/output/` and it was removed.
Options: pick a recorded (launch-bound, 6–8 µs) case or another sweep entry and re-run the gates, or root-cause the
fault (e.g. `rocgdb`/`HSA_TOOLS_REPORT_LOAD_FAILURE`, `AMD_LOG_LEVEL`) before using this case.

## Environment notes
- This node's GPUs carry foreign load from outside the container that comes and goes. At 09:52 GPUs 4–7 showed
  ≈27 GB VRAM and 15–30 % busy; at times all 8 GPUs read 7–32 % busy; at 10:00 everything was idle. `gpu_lock.sh`'s
  shell gate (absolute 5 % busy, 30 s settle) refused GPUs 0–5 several times, so all prep commands used
  `GEAK_GPU_SETTLE_S=120` (the documented knob; the gate itself is unchanged). Before the optimize launch, check GPUs
  4–7 (map: hip_paged_attention→4, hip_wvsplitk→5, triton_fused_moe→6, triton_gemm_a16w16→7).
- The fused_moe captures are 993 MB each, the HIP captures 692 MB (wvSplitK) and 1.2 GB (paged attention); disk had 526 GB free.

## Run dirs (written, not launched)
`aka8_ir_runs/<id>/{args.json,launch.sh}` for the 6 PASS ids (args exactly as specified: `target_language ir`,
`ir_lang`, `budget 12`, `min_improve 0.003`, `max_no_improve 3`, `agent_timeout_ms 10800000`, warm start / experience
/ learned KB off, `gpu_ids` per the map). `launch_all.sh` starts those 6, 45 s apart. `README.md` has the table.
Blocked ids: `launch.sh` removed, `args.json` parked as `args.json.blocked`, `BLOCKED.md`. The engine has no dry-run
mode, so validation = JSON parses, `kernel_path`/`workflow_dir` exist, `bash -n` on every script.

PREP: READY (6/8) — missing: hip_paged_attention: correctness gate infrastructure_unhealthy ×2 (intermittent GPU memory-access fault in the generated-persistent replay); hip_wvsplitk: formal identity FORMAL_STATUS=unstable ×2 (environment / median_to_min; CIs ∋ 1.0)
OPTIMIZE: NOT LAUNCHED (awaiting user)
