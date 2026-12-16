# IR lane (Phase 1: Triton TTGIR) — dev log

Design: `kernel_workflow/docs/ir_lane_design.md`. Branch `geak_ir_asm_binary`.
Environment: container `avo-kernel-001` (root), ROCm 7.2, MI300X gfx942, Triton 3.6.0
(editable `/sgl-workspace/triton-custom`), torch 2.9.1. Only GPUs 0-3 are used.
Source: `PerfSkills-avo` @ 755bd79 (read-only).

## M1 — minimal IR backend + scripts in `kernel_workflow/ir/` (DONE)

What was done
- Copied from `PerfSkills-avo/ir-workflow/backend`: `geak_ir_preprocess.py geak_ir_harness.py
  capture_provider.py ir_probe.py ir_static_feedback.py ir2co/{__init__,triton_lower,hip_lower}.py`.
  No asm code copied: every script puts `kernel_workflow/asm/backend` on `PYTHONPATH`
  (`co2s.toolchain`, `realcap.session`, `geak_asm_harness` formal infra, `gpu_lock`, `diffverify` import-only).
  Not taken (non-goals): `semantic_rewrite.py`, `run_avo_ir.sh`, `config/`, `examples/`,
  `ir_build.sh`, `ir_profile.sh`, `ir_formal_retest.sh`, `ir_screening_evaluate.sh`, `ir_finalize.sh`,
  `schema/`, `ir_oracle_selection.md`.
- `geak_ir_harness.py` — one addition (design §3 "kernarg ABI checked by G1 / harness"):
  `kernarg_abi()` / `abi_mismatch()`; after re-lowering, a candidate whose kernel symbol, kernarg
  segment size or arg layout differs from `ref.co` fails with `GEAK_RESULT_INFRA_STATUS=abi_mismatch`
  before any GPU work. The triton_source / diff code paths stay in the file (unreachable from the
  entry scripts).
- `scripts/ir_verify.sh` (mirrors `asm_verify.sh`): `--build-only <out.co>` (re-lower + ABI gate + static
  feedback, no GPU; `GEAK_RESULT_BUILD_ROUTE=relower-triton`), `--correctness`, `--benchmark`,
  `--full-benchmark`, `--formal` (= correctness + paired-ABBA, 5 paired + 3 A/A blocks, fresh session id).
  Fails closed (`FAIL`, rc 2): no complete capture in meta / `GEAK_CAPTURE_DIR`; `GEAK_PERF_BACKEND`
  other than generated-persistent; `--exploratory` (the triton_source / diff oracles), `--perf-backend`,
  `--benchmark-protocol`/`paired-abba` (use `--formal`), `--profile`, `--emit-realcap-cmd`.
  `TRITON_ALWAYS_COMPILE=1`, capture symlinked into the generated harness.
- `scripts/ir_prepare_capture.sh`: unchanged interface; kerncap from `perf_knowledge/expert_skills/kerncap/.venv`.
- `scripts/ir_preprocess.sh` = Setup steps 0–4 (same deviation as the ASM lane: deterministic script,
  the role only calls it): kerncap gate → capture source decided before any work (`--capture`,
  `$GEAK_CAPTURE_DIR`, `<task>/capture`, else `<task>/workload.json` → kerncap mode into
  `--capture-dest` / `<work>/../capture`; neither → abort) → `warmup()` under a throw-away
  `TRITON_CACHE_DIR` → capture binding via `ir_prepare_capture.sh` → specialization alignment
  (semantic sha equal → `aligned`; else `align_triton_specialization` from `--triton-cache` /
  `<task>/triton_cache` → `realigned`; still different → `GEAK_RESULT_INFRA_STATUS=oracle_capture_mismatch`,
  abort) → `meta.specialization_status` → generated-persistent harness build. Prints `GEAK_IR_*` and
  `GEAK_IR_BASELINE_FROZEN=1|0`.
- Knowledge: `ir_diagnostics.md ir_optimization.md ir_foundations.md ir_static_feedback_playbook.md
  ir_anti_patterns.yaml`, `skills/ir/SKILL.md` → `ir_skill.md`, `skills/ir/docs/{layout_pipeline_scheduling,
  gfx942_gfx950_gates}.md`. Edited only path references and the oracle paragraphs (kerncap only).
- Tests ported to `ir/backend/tests`: `test_capture_provider.py` (asm backend path; the
  `run_avo_ir.sh` config tests dropped), `test_relower_options.py`, `test_ir_probe.py`,
  `test_build_route.py`, `test_warmup_capture.py` verbatim; new `test_scripts_smoke.py` (wrapper syntax,
  every fail-closed path of `ir_verify.sh` / `ir_preprocess.sh`, harness contract incl.
  `oracle_capture_mismatch` and `abi_mismatch`).

Deviation: `perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh`
- The private venv linked `/opt/venv` site-packages with a plain path `.pth`, which does not execute that
  directory's own `.pth` files, so the editable `triton` (and `aiter`) were not importable from the
  kerncap venv python (the IR lane needs triton + kerncap in one interpreter). The link is now
  `import site; site.addsitedir('/opt/venv/lib/python3.10/site-packages')` (still appended after the
  private site-packages, so the private kerncap wins; `/opt/venv` has no kerncap `.pth`). It is
  (re)written on every non-`--check-only` run; `--check-only` reports a stale link as `KERNCAP_READY=0`.

Commands / results (T1)
```
bash perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh --check-only   # stale .pth → READY=0 (expected, before fix-up)
bash perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh                # → KERNCAP_READY=1 (rewrites the .pth)
bash perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh --check-only   # → KERNCAP_READY=1
cd /tmp && perf_knowledge/expert_skills/kerncap/.venv/bin/python3 -c 'import kerncap, triton'   # kerncap from .venv, triton OK
env PATH=/opt/venv/bin:/usr/bin:/bin ROCM_PATH=/nonexistent bash perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh  # READY=0
cd kernel_workflow/ir/backend && PYTHONPATH=$PWD:$PWD/../../asm/backend \
   ../../../perf_knowledge/expert_skills/kerncap/.venv/bin/python3 -m pytest tests -q   # 61 passed (0 skipped)
cd kernel_workflow/asm/backend && ../../../perf_knowledge/expert_skills/kerncap/.venv/bin/python3 -m pytest tests -q  # 8 passed
```

## M2 — `_gemm_a16_w16_kernel` IR task, specialization alignment, T2–T4 (DONE)

Task dir `/home/liuji/GEAK_lowlevel_dev/ir_test_tasks/_gemm_a16_w16_kernel/`: `kernel.py` +
`capture -> asmevo_seeds/.../_gemm_a16_w16_kernel/capture_artifact/capture` (symlink, nothing copied).
- Kernel body = `capture/triton_sources/triton__gemm_a16_w16_kernel.py` verbatim. That file references
  `remap_xcd` / `pid_grid` without defining them (the shipped `reproducer.py` cannot JIT it as is).
- First attempt (helpers from aiter `pid_preprocessing.py`, launch `{num_warps 4, num_stages 2,
  waves_per_eu 2}` from `name_map.json`): `oracle_capture_mismatch` (ref 214 VGPRs vs capture 206; ISA
  differs from the prologue on). The capture's DWARF line table names a third file, `harness_run.py`
  (`.../source_task/scripts`); its copy (`ml_avo_multilang/kernels/_gemm_a16_w16_kernel/scripts/
  harness_run.py`, md5 identical to AgentKernelArena's) injects its own un-annotated `remap_xcd` /
  `pid_grid` and launches with `matrix_instr_nonkdim=16` (absent from `name_map.json` launch attrs and
  from `reproducer.py`, which also omits `waves_per_eu`). Using those helpers verbatim + that option:
- `warmup()` = `_gemm_a16_w16_kernel.fn.warmup(...)` (bypasses `@triton.heuristics`; EVEN_K=False,
  GRID_MN=1280 passed explicitly) with real-size bf16 tensors (B as the transposed view, stride [1, K]),
  scalars from `kernarg_raw.bin` (M 2048, N 5120, K 2880, strides 2880/1/1/2880/0/5120/1), constexprs from
  `name_map.json`, `num_warps=4, num_stages=2, waves_per_eu=2, matrix_instr_nonkdim=16, grid=(1280,1,1)`.
  → `specialization_status=aligned` (semantic sha equal without the cache); `triton_options =
  {kpack 1, matrix_instr_nonkdim 16, num_stages 2, num_warps 4, waves_per_eu 2}`.
  No Triton cache / reproducer run was needed. `capture_quality`: no hook for this kernel, nothing is
  written into the (read-only) capture.

Commands (`V=GEAK/kernel_workflow/ir/scripts`, `L=GEAK/kernel_workflow/scripts/gpu_lock.sh`)
```
HIP_VISIBLE_DEVICES=0 bash $V/ir_preprocess.sh ir_test_tasks/_gemm_a16_w16_kernel ir_test_runs/m2/t2_ws
  # GEAK_IR_SPECIALIZATION_STATUS=aligned ... GEAK_IR_BASELINE_FROZEN=1
bash $V/ir_verify.sh t2_ws --build-only /tmp/ir_t2.co       # 1 s; candidate.co byte-identical to ref.co
cd t2_ws && bash $L 0 bash $V/ir_verify.sh . --correctness  # pass, generated-persistent
            bash $L 0 bash $V/ir_verify.sh . --formal       # 96 s
```

T2 (identity kernel.ir, re-lowered, GPU 0): the re-lowered `candidate.co` is byte-identical to `ref.co`
(semantically identical to K0), so no systematic bias is possible from re-lowering (design §7 risk
does not materialise for this kernel; baseline stays K0).
| correctness | FORMAL_STATUS | speedup | CI95 | A/A noise interval | CV | restore | wall |
|---|---|---|---|---|---|---|---|
| pass (generated-persistent) | no_significant_gain | 0.99987 | [0.99833, 1.00020] ∋ 1.0 | [0.99885, 1.00086] | 0.00068 | device, consistent, 0 contaminated | 96 s |
A/A calibration passed, A/A slot bias 0.9990, A/B slot bias 1.0001, latency 0.3755 ms.

T3 (static): `ir_probe parse --lang triton` on kernel.ir → ok, tier ttgir, num_warps 4, convert_layout 0,
mma_used true. SSA rename (`%accumulator_92` → `%k_iv_renamed`, 4 uses) → `--build-only`:
`GEAK_IR_STATIC_FEEDBACK=decision=reject reason=lowering_noop ir_diff=8 isa_diff=0`, `FAIL`,
`GEAK_RESULT_INFRA_STATUS=static_reject`, rc 1 (no GPU used).

T4 negatives (all fail closed as required)
| test | result |
|---|---|
| wrong specialization (`num_warps=8` in warmup, task `ir_test_tasks/t4_wrong_spec`) | `ir_preprocess`: `GEAK_RESULT_INFRA_STATUS=oracle_capture_mismatch`, `GEAK_IR_BASELINE_FROZEN=0`, rc 1 |
| same, `ir_verify.sh --correctness` on that (capture-bound) work dir | harness `oracle_capture_mismatch`, rc 2, before any build/GPU |
| same + `--triton-cache` holding the captured binary (cache from the correct warmup) | `GEAK_IR_SPECIALIZATION_STATUS=realigned`, kernel.ir == the aligned TTGIR, `specialization_source=kerncap_triton_cache`, num_warps 4 |
| syntax error (`amdg.buffer_store` → `amdg.buffer_storx`) | `--build-only`: "custom op 'amdg.buffer_storx' is unknown … Parse MLIR file failed", `FAIL`, rc 1 |
| output store deleted (TTGIR line 198) | builds (static gate allow, isa_diff 1816, 0 buffer_store); `--correctness` (GPU 1): `realcap: 10/11 regions equivalent`, `GEAK_RESULT_CORRECTNESS=fail`, rc 1 |
| no capture, no workload.json (`ir_test_tasks/t4_no_capture`) | "no kerncap capture … synthetic inputs are not allowed", `GEAK_IR_BASELINE_FROZEN=0`, rc 1, no work dir |

## M3 — `roles/ir/*.md` (DONE)

Seven overlays, same shape as `roles/asm/` (condensed from `ir-workflow/roles/ir_*_addendum.md` +
`skills/ir`; triton_source / diff oracle, `IR_SEED_WORKSPACE`, AVO formal orchestration, `ir_profile.sh`
runtime profiling removed; paths → `$WORKFLOW_DIR/ir`, `$SKILL_DIR/scripts/gpu_lock.sh`):
`ir_lowerer` (director: kerncap gate → `ir_preprocess.sh` (steps 1–4, must end `GEAK_IR_BASELINE_FROZEN=1`;
`oracle_capture_mismatch` → `baseline_frozen:false`, never bypassed) → GPU-free identity re-lowering smoke
(`--build-only`) → git tracks only `kernel.ir` / `kernel.src`; returns `ir_lang`, `specialization_status`;
validate = fresh preprocess + `git apply` + `--formal` + `--build-only optimized/<kernel>.co` +
`<kernel>.ttgir`/`.s`), `ir_benchmark` (COMMANDMENT = `ir_verify.sh` modes, PARSE treats every
`GEAK_RESULT_INFRA_STATUS` other than healthy as no timing, A/A baseline), `ir_engineer` (edit only
`kernel.ir`; frozen signature / num-warps / triton_options; LDS budget; expected vs observed lowering delta
from `ir_static_feedback.json`; one transform at a time), `ir_verify` (one backgrounded formal; build error /
static_reject / abi_mismatch / oracle_capture_mismatch / non generated-persistent → `correctness_failed`;
`verified` only with `FORMAL_STATUS=accepted`), `ir_profile` (`--build-only` → `ir_probe combine` +
`ir_static_feedback.json` + `asm_static_profile.py` on the comment-stripped `.s`), `ir_tech_lead` (TTGIR
levers per specialty, no escalation, no host_runtime/deep_explore), `ir_integrator` (stack `kernel.ir`
diffs; TTGIR conflicts → keep the single best).

Deviations / additions found while writing the roles
- Setup has no `GPU_ID` in GEAK's director prompt, so the design's Step 4 "identity smoke" is split: GPU-free
  re-lowering smoke in Setup, GPU identity correctness = the Benchmark baseline CORRECTNESS (as in the ASM lane).
- `asm_static_profile.py` cannot find the kernel label in Triton `.s` (`_gemm_a16_w16_kernel:  ; @...`
  trailing comment), so `ir_profile.md` strips `;` comments first (asm backend left unchanged). Its occupancy
  is wrong for Triton (dynamic LDS, reports 0 waves): the role takes VGPRs from `ir_static_feedback.json`,
  occupancy from the `; Occupancy:` line, LDS from `dispatch.json`.
- New fail-closed guard in `geak_ir_harness.build_candidate` (`_check_dynamic_lds`): Triton LDS is dynamic
  (KD `group_segment_fixed_size 0`) and the replay grants max(KD, captured `group_segment_size`=49152 B),
  so a TTGIR edit needing more shared memory (e.g. deeper buffering) would run under-allocated. The build now
  fails when `CompiledKernel.metadata.shared` > the captured `group_segment_size`. Unit test added
  (`test_build_route.py`, 62 tests pass); baseline `shared` = 49152 → identity still builds.

## M4 — `kernel_lane.js` overlay generalisation + T5 (DONE)

`kernel_lane.js`: +14 lines, 2 changed, exactly design §4.1: `IR_MODE` (`target_language === 'ir'`),
`IR_ROLE` map, `lowLevelBlock(role)` (`ASM_MODE` → the unchanged `asmBlock`; `IR_MODE` → "Also Read
roles/ir/<role>.md …", director also gets `CAPTURE_DIR` from `args.capture_dir` (the existing
`ASM_CAPTURE_DIR` constant is reused, not renamed); '' otherwise). The two hooks (`roleAgent()` and the inline
engineer prompt) call `lowLevelBlock` instead of `asmBlock`. The return gains
`ir_lang` + `specialization_status` (from Setup) only under `IR_MODE` (conditional spread). The ASM escalation
controller is untouched and still gated on `ASM_MODE`, so `ir` has no `ASM_ROUTE` and never escalates.
`kernel_workflow.js` unchanged. Deviation: the return also carries `specialization_status` (design lists only
`ir_lang`), so the alignment verdict is visible in the lane result.

T5: extended `kernel_workflow/scripts/test_asm_lane.js` (same stubbed-globals harness):
- G) `default`, `triton`, `hip`, `binary` (patch stall → escalation), `asm` (TechLead stop → escalation),
  `binary` with `asm_rebuild_capable=false`: prompts, return and logs byte-identical to the last
  kernel_lane.js without `const IR_MODE` (found via `git log`, here bf4c2c79; `GEAK_IR_BASELINE_REF` overrides),
  and no `roles/ir/` text anywhere.
- H) `ir`: director/benchmark/engineer/verify/tech_lead prompts carry their `roles/ir/*.md`; no `ASM_ROUTE` /
  `roles/asm/`; `CAPTURE_DIR` only in director prompts; `asm_patch_stall=1` causes no escalation; ends on
  `no_improve`; a TechLead stop ends the run; return has `ir_lang`/`specialization_status` and no `asm_*` keys;
  a triton run returns no `ir_*` keys.
- Mutation check: `IR_MODE = TARGET_LANGUAGE !== 'asm'` → 18 failures.
```
PATH=<node-v22.23.2>/bin:$PATH node kernel_workflow/scripts/test_asm_lane.js     # PASS (A–H, 75 ok)
for t in kernel_workflow/scripts/test_*.js; do node $t; done                      # all 14 PASS
node interface/runtime/engine/test_lane_stop.mjs                                  # pass, rc 0
```

## M5 — end-to-end + regressions

### T6 — `target_language=ir`, `_gemm_a16_w16_kernel` (PASS)
Run dir `ir_test_runs/t6_ir`; args `{"mode":"optimize","target_language":"ir","kernel_path":
".../ir_test_tasks/_gemm_a16_w16_kernel","gpu_ids":"0,1,2,3","budget":6,"min_improve":0.003,
"warm_start":"off","update_experience":"off","use_learned_kb":"false"}`, `GEAK_REALCAP_ITERS=100`,
```
node interface/runtime/engine/run_workflow.mjs kernel_workflow/kernel_workflow.js \
  --args-file ir_test_runs/t6_ir/args.json --profile claude --result-file ir_test_runs/t6_ir/result.json
```
ok=true, 31 agents, 0 schema failures, 52 min (01:14:53 → 02:07:07), `stopped_by=budget` (6/6, 3 rounds),
`ir_lang=triton`, `specialization_status=aligned`.
- Setup (39 s): `ir_preprocess.sh` → `GEAK_IR_BASELINE_FROZEN=1`; workspace git tracks only `kernel.ir`,
  `kernel.src`. Analyze: `kernel_type=ir:triton:lds`. Benchmark: COMMANDMENT uses only `ir_verify.sh`
  (`--build-only/--correctness/--benchmark/--full-benchmark/--formal`), baseline 0.37228 ms, A/A screening
  1.00025, reliable.
- Round 1: `r1_d1_lds_double_buffer_k64` (BLOCK_K 128→64 with two LDS buffers per operand inside the
  captured 48 KiB, one barrier per tile, global prefetch) — formal `accepted` 1.0386, CI [1.0360, 1.0393].
  `r1_d2` (kWidth 4→8) failed the byte-exact oracle (MFMA K-reduction order changes); `r1_d3`
  invalid_measurement (formal infra, see below).
- Round 2: `r2_d1_dbuf_first_half_mfma_overlap` (`rocdl.sched.barrier` / `sched.group.barrier` pinning) — 1.121x.
- Round 3: `r3_d1_full_group_schedule_reads_vmem_tail` — 1.147x. Final candidate: 168 VGPRs (from 206),
  `; Occupancy: 2`, +151/−67 TTGIR lines.
- Validate (fresh `ir_preprocess.sh` + `git apply final_patch.diff`): first formal `infrastructure_unhealthy`
  (GPU-health preflight: "GPU 0 fclk drift 250 MHz"), retry: static gate allow (ir_diff 218, isa_diff 2521),
  `GEAK_RESULT_CORRECTNESS=pass` (generated-persistent), `FORMAL_STATUS=accepted`, **speedup 1.14632,
  CI95 [1.14473, 1.14701]**, A/A noise [0.99876, 0.99925], CV 0.00076, device restore consistent, not
  contaminated. `validation_status=accepted`; `optimized/_gemm_a16_w16_kernel.{ttgir,s,co}` written.
Real speedup was not required; the point is that every gate fired as designed (static gate, byte-exact
correctness rejecting kWidth reordering, formal CI gate, infra fail-closed + single retry).

### T7 — ASM regression (PASS)
`test_asm_lane.js` passes (see M4). ASM identity smoke on a fresh `asm_preprocess.sh` work dir
(`ir_test_runs/t7/asm_ws`, `_gemm_a16_w16_kernel.co` + the same capture, GPU 3):
`ASM_ROUTE=patch gpu_lock.sh 3 asm_verify.sh . --formal` → correctness pass (generated-persistent),
`FORMAL_STATUS=no_significant_gain`, speedup 0.99965, CI95 [0.99938, 1.00069] ∋ 1.0, FORMAL_EXIT=0.
(The first attempt exited 127 from a typo in my command path, not a lane issue.)

### T8 — non-low-level regression, `examples/tasks/knn` (PASS)
Same args as the ASM lane's T8 (no `target_language`, budget 1), run dir `ir_test_runs/t8_knn`:
Setup (22 s) → Analyze (`kernel_type=hip`) → Benchmark (15 cases, baseline geomean 0.30526 ms, reliable=true;
ASM-era run: 15 cases, 0.3047 ms) → stopped by me at the start of Optimize (only my own node/claude processes).
No `roles/ir/`, `roles/asm/`, `ASM_ROUTE`, `ir_verify` or `TARGET_LANGUAGE=ir` text anywhere in its eval dir
(prompt byte-identity for other languages is covered by T5/G).

Final checks
```
cd kernel_workflow/ir/backend && PYTHONPATH=$PWD:$PWD/../../asm/backend ../../../perf_knowledge/expert_skills/kerncap/.venv/bin/python3 -m pytest tests -q  # 62 passed
node kernel_workflow/scripts/test_asm_lane.js   # PASS;  node interface/runtime/engine/test_lane_stop.mjs  # pass
bash perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh --check-only   # KERNCAP_READY=1
```

## Open issues
- Formal sessions on this node sometimes fail the GPU-health preflight ("GPU 0 fclk drift 250 MHz", 3 of ~8
  formal runs in T6). It fails closed and the roles retry once; shared ASM infrastructure, not IR-specific.
- The oracle is one captured dispatch, so winners may specialize to it: T6's final TTGIR drops the K masks and
  hard-codes 45 K-tiles (K=2880). Correct for the capture (byte-exact), wrong for other K. Same limitation as the
  ASM lane; the deliverable is the TTGIR/.co for this specialization, not a source change.
- `asm_static_profile.py` needs comment-stripped Triton `.s` and its occupancy model ignores dynamic LDS; the IR
  profile role works around both (asm backend unchanged).
- The lane's `kb:write` step still writes a KB card under `GEAK/kb_artifacts/` (git-ignored) with
  `update_experience=off`, as for other languages; left unchanged.
- HIP LLVM-IR (design phase 2) not started: `ir_preprocess.sh` accepts only Triton `.py`.

STATUS: DONE
