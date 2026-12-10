# ASM / Binary lane — Phase 1 dev log

Design: `kernel_workflow/docs/asm_binary_lane_design.md`. Branch `geak_ir_asm_binary`.
Environment: container `avo-kernel-001` (root), ROCm 7.2, MI300X gfx942. Only GPUs 0-3 are used.

## M1 — kerncap in `perf_knowledge/expert_skills/kerncap` (DONE)

What was done
- Copied `PerfSkills-avo/asm-workflow/perf_knowledge/expert_skills/kerncap` → `perf_knowledge/expert_skills/kerncap` (C++ src, vendor, Python
  package, `share/pair_harness`, templates, tests, docs, skill), excluding the prebuilt
  `kerncap/bin/kerncap-replay*` (built by CMake at install time).
- Copied `docs/AVO_CAPTURE_SPECIFIC_HSACO_PAIR_HARNESS_DESIGN.md` and
  `docs/AVO_ASM_CORRECTNESS_PERF_BACKEND_DESIGN.md` → `perf_knowledge/expert_skills/kerncap/docs/`.
- `pyproject.toml`: removed `extend = "../ruff.toml"`. Install uses `SETUPTOOLS_SCM_PRETEND_VERSION=0.1.0`.
- New `perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh`: deps (hipcc, cmake, `hsa.h`, rocprofiler-sdk) → install if
  needed → self-test (`kerncap --version`, `import kerncap.pair_harness`, `libkerncap.so` +
  `kerncap-replay` exist, `kerncap generate-pair-harness --help`, install origin == this dir) →
  `KERNCAP_PYTHON=...` + `KERNCAP_READY=1|0` (exit 0/1). `--check-only` never installs.

Deviation: private venv
- The container's shared `/opt/venv` already holds a kerncap installed by another, concurrently
  running agent from a *different* checkout (`/home/liuji/multilevel-avo-dev/...`; its
  `pair_harness.py`/`replay.cpp` differ). My first `pip install` overwrote it; I immediately
  reinstalled theirs from their path (checked byte-identical afterwards).
- `ensure_kerncap.sh` therefore installs into a private venv `perf_knowledge/expert_skills/kerncap/.venv`
  (`--system-site-packages` + a `.pth` pointing at the base venv's site-packages for numpy/jinja2/
  click/...; `pip install --ignore-installed --no-deps` so the shared copy is never uninstalled).
  Consumers put `$KERNCAP_VENV/bin` first on `PATH`. The self-test also asserts kerncap resolves
  inside that venv. `.venv/` is git-ignored by `perf_knowledge/expert_skills/kerncap/.gitignore`.

Commands / results (T1)
```
bash perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh              # → installing ... KERNCAP_READY=1 (≈10 s build)
bash perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh --check-only # → KERNCAP_READY=1
cd perf_knowledge/expert_skills/kerncap && .venv/bin/python3 -m pytest tests/unit -q   # 224 passed
env PATH=/opt/venv/bin:/usr/bin:/bin ROCM_PATH=/nonexistent bash perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh
                                                  # → KERNCAP_READY=0, rc=1
```

## M2 — minimal backend in `kernel_workflow/asm/` (DONE)

What was done
- Copied from `PerfSkills-avo/asm-workflow/backend`: `co2s/ regen/ realcap/ diffverify/`,
  `geak_asm_preprocess.py geak_asm_harness.py hotwindow.py resource_model.py gpu_lock.py`.
  Removed `realcap/{loop,cli,__main__}.py` and `diffverify/{cli,__main__}.py` (they import the
  non-goal `patchloop` / are CLI entry points); `realcap/__init__.py` no longer imports `loop`.
  `diffverify` stays import-only (`geak_asm_harness` imports it; never reached, see below).
- `gpu_lock.py`: `_REPO_ROOT = parents[3]` (new depth) so the lock dir stays
  `/home/liuji/GEAK_lowlevel_dev/.avo_gpu_locks`, outside the repo.
- Knowledge: `asm_optimizer_hints.md asm_optimization.md asm_optimization_techniques.md
  asm_diagnostics.md isa/` + `skills/asm/rebuild-asm/SKILL.md` → `knowledge/rebuild_asm_skill.md`.
- New `scripts/asm_preprocess.sh` = Setup steps 0–3, fail closed: `ensure_kerncap.sh` gate →
  capture completeness (`capture_complete dispatch.json kernarg.bin kernel.hsaco memory_regions.json
  memory/`) → `geak_asm_preprocess.py --branch-policy auto` → K0 binding (binary: input byte-identical
  to `capture/kernel.hsaco`; asm: `kernel.s` must round-trip (text/KD/metadata) to it) →
  `ref.co := capture/kernel.hsaco`, `meta.capture`, `meta.asm_rebuild_capable` (branch mode
  `symbolic_cfg|no_numeric_branches` and no forced patch route) → materializes the
  generated-persistent harness (cmake build only, no GPU). Prints `GEAK_ASM_*` lines.
- New `scripts/asm_verify.sh`: requires meta.json capture (or `GEAK_CAPTURE_DIR`) with
  `capture_complete` → else `FAIL`, rc 2 (never reaches diffverify); forces
  `GEAK_PERF_BACKEND=generated-persistent` (any other value is rejected); default
  `GEAK_GENERATED_HARNESS_CAPTURE_MODE=symlink` (never copies the capture); adds `--formal`
  (= correctness + paired-ABBA with A/A calibration, reciprocal role swap and bootstrap CI, 5 paired +
  3 A/A blocks, fresh `GEAK_FORMAL_SESSION_ID`) instead of migrating `asm_formal_retest.sh`.

Deviation: Setup steps 0–3 live in `asm_preprocess.sh` (deterministic, testable) rather than being
spelled out as agent steps; the role only calls it. Step 4 (git) stays in the role.

Commands / results (T2, `_gemm_a16_w16_kernel`, identity kernel.s, GPU 0/1 via GEAK `gpu_lock.sh`)
```
S=/home/liuji/asmevo_node_kit/asmevo_seeds/avo-asm-seeds/_gemm_a16_w16_kernel
A=GEAK/kernel_workflow/asm/scripts
bash $A/asm_preprocess.sh $S/asm_task/_gemm_a16_w16_kernel.co t2_patch --capture $S/capture_artifact/capture
  # branch_mode=symbolic_cfg numeric=6 roundtrip=PASS, REBUILD_CAPABLE=1, work dir 2.6 MB (capture symlinked)
bash $A/asm_verify.sh t2_patch --build-only /tmp/x.co      # route=patch resource_neutral
cd t2_patch && ASM_ROUTE=patch bash GEAK/kernel_workflow/scripts/gpu_lock.sh 0 bash $A/asm_verify.sh . --correctness
  # GEAK_RESULT_CORRECTNESS_BACKEND=generated-persistent, GEAK_RESULT_CORRECTNESS=pass
ASM_ROUTE=patch   ... gpu_lock.sh 0 ... --formal   (12m23s)
  # FORMAL_STATUS=no_significant_gain, SPEEDUP=0.99941, CI95=[0.99837, 1.00071] ∋ 1.0,
  # A/A noise interval=[0.99881, 1.00199] ∋ 1.0, AA_CALIBRATION_PASSED=true, CV=0.00082
ASM_ROUTE=rebuild ... gpu_lock.sh 1 ... --formal   (fresh work dir t2_rebuild; candidate.co relinked, 11240 B)
  # BUILD_ROUTE=rebuild, CORRECTNESS=pass (generated-persistent), FORMAL_STATUS=no_significant_gain,
  # SPEEDUP=1.00092, CI95=[0.99909, 1.00268] ∋ 1.0, A/A noise interval=[0.99987, 1.00223] ∋ 1.0,
  # AA_CALIBRATION_PASSED=true, A/A slot bias 1.0012, CV=0.00146
```
Open issue (resolved by the sync below: ≈1.6 min with the device restore mode): a formal session took ~12 min on this 151 MB capture (sys time dominated by restoring
captured memory before every timed launch). Roles therefore background `--formal` and poll.

## M3 — `asm_static_profile.py` (DONE)

`kernel_workflow/asm/backend/asm_static_profile.py <kernel.s|work_dir> [--meta] [-o]`: instruction
classes (vmem/smem/lds/mfma/valu/salu/waitcnt/nop/branch/barrier), loops from backward branches to
symbolic labels, innermost hot loop composition (waitcnt density, vmcnt(0) waits, MFMA gap),
`resource_model.analyze_resources` (VGPR/SGPR/AGPR/LDS, waves/SIMD, resident WG/CU, next residency
target), coarse family (first matching rule: occupancy → compute → lds → memory → latency; all fired
rules listed), and `GEAK_PROFILE_WINDOW_BEGIN/END` anchors. Writes JSON, prints `GEAK_*=` lines.

T3 on `_gemm_a16_w16_kernel`: 1 loop `.Lco2s_00002284` lines 557–747 (191 insns: 64 MFMA, 36 LDS,
12 VMEM, 16 waitcnt; density 0.084), VGPR 208 → 2 waves/SIMD, 2 WG/CU → family `occupancy`
(also fired: lds, latency). Anchors verified with `hotwindow.extract` + byte-exact `splice` round trip.

T4 negative tests (all pass)
| test | result |
|---|---|
| one instruction changed (`v_add_u32 v56, 0x8000` → `0x8040` in the hot loop), patch route | `GEAK_RESULT_CORRECTNESS=fail`, rc 1 |
| task dir without capture | `asm_preprocess`: "no kerncap capture … synthetic inputs are not allowed", `GEAK_ASM_BASELINE_FROZEN=0`, rc 1, no work dir |
| `KERNCAP_READY=0` (`ROCM_PATH=/nonexistent`, no hipcc on PATH) | "KERNCAP_READY!=1; aborting Setup", rc 1 |
| `asm_verify.sh` on a work dir whose meta has no capture | `FAIL` "synthetic verification is disabled", rc 2 |
| K0 with one byte flipped vs the capture | "not byte-identical … capture is for another binary", rc 1 |
| asm input whose kernel.s does not reassemble to captured K0 | "does not reassemble to the captured K0 (text_match=False)", rc 1 |

## M4 — `roles/asm/*.md` (DONE)

`asm_reconstructor` (director: setup steps via `asm_preprocess.sh`, git tracks only kernel.s/window.s,
returns `asm_rebuild_capable`; validate = fresh preprocess + `git apply` + `ASM_ROUTE=auto --formal`),
`asm_benchmark` (COMMANDMENT = asm_verify.sh modes incl. FORMAL, PARSE/METRIC fail-closed rules, A/A
baseline), `asm_engineer` (git baseline in the private copy — `materialize_workspace.sh` drops `.git`;
route contract patch/auto; build-only → correctness → screening; returns build telemetry),
`asm_verify` (one backgrounded formal; `verified` only when correctness passes on
generated-persistent AND `FORMAL_STATUS=accepted`, i.e. the CI lower bound clears the A/A margin;
otherwise `regression`), `asm_profile` (static profile only), `asm_tech_lead` (patch-only directions
in patch; resource/structural in auto with 2–4 single-knob variants; stop in patch = escalation
signal; no host_runtime/deep_explore), `asm_integrator` (stack kernel.s diffs, recheck waitcnts,
rebuild + re-verify correctness).

Deviation: verify maps "correct but not significant" to `regression` so the lane's commit gate never
commits noise (design §7 accepts GEAK's gate; this keeps it conservative without touching the lane).

## M5 — `kernel_lane.js` (DONE)

40 added lines, 1 changed, all behind `ASM_MODE` (`target_language` asm|binary):
`ASM_ROLE` map + `asmBlock(role)` (appended to the roleAgent `base` text — the existing
`test_gpu_request.js` pins the `return base + expertSkillsBlock(role) + multiGpuBlock(role);` line — and
to the inline engineer prompt; carries `ASM_ROUTE=patch|auto` and, for the director, `CAPTURE_DIR`
from `args.capture_dir`), `asmEscalate(why)` (one-way patch → rebuild, `noImprove = 0`,
`asmEscalatedAt = round`; `asm_rebuild_capable === false` logs `rebuild_unavailable` once and returns
false), the stall hook right after the `noImprove` update (`asm_patch_stall`, default
`max_no_improve`), the stop hook (`continue` instead of `break` when the TechLead stops in patch and the
stop was not the unknown-peaks filter), and `asm_route_final` / `asm_escalated_at_round` in the return
(conditional spread: non-ASM returns have no new keys). `kernel_workflow.js` unchanged.

T5: `kernel_workflow/scripts/test_asm_lane.js` (same stubbed-globals pattern as
`test_rdna4_policy.js`, real pipeline semantics so engineer/verify prompts are produced):
- A) default/triton/hip: all 16 prompts and the return byte-identical to `git merge-base HEAD main`'s
  kernel_lane.js (mutation check: making the overlay fire for every language → 7 failures).
- B) `asm_patch_stall=1`: plan/engineer/verify routes `patch,auto,auto`, one escalation at round 1,
  ends `no_improve`.
- C) TechLead stop in patch → escalation, stop in auto → `tech_lead_stop`.
- D) `asm_rebuild_capable=false`: stop ends the run; stall keeps patch; `rebuild_unavailable` logged once.
All existing `kernel_workflow/scripts/test_*.js` and `interface/runtime/engine/test_lane_stop.mjs` pass.

## M2 addendum — kerncap D2D restore + 0xFF output fill sync (multilevel 5304212)

### Host-restore-mode baseline (before the sync; kerncap from PerfSkills-avo 755bd79)
Restore mode was the old (and only) host H2D restore before every timed launch.
| T2 run | correctness | FORMAL_STATUS | speedup | CI95 | A/A noise interval | CV | wall |
|---|---|---|---|---|---|---|---|
| ASM_ROUTE=patch (t2_patch) | pass | no_significant_gain | 0.99941 | [0.99837, 1.00071] | [0.99881, 1.00199] | 0.00082 | 12m23s |
| ASM_ROUTE=rebuild (t2_rebuild) | pass | no_significant_gain | 1.00092 | [0.99909, 1.00268] | [0.99987, 1.00223] | 0.00146 | ≈13m10s (15:30:22→15:43:32) |
The first M6/T6 end-to-end run (started 15:43:58, still in Analyze) was stopped when the sync began;
it used the stale kerncap and is redone below under the device restore mode.

### Sync
Source: `/home/liuji/multilevel-avo-dev/PerfSkills-avo` `multi-level-avo-fast` @ 5304212 (ad7e022 D2D
restore + 5304212 0xFF output fill). Staged files in `asm_dev_run/kerncap_sync` were checked
byte-identical to `git show 5304212:<path>`; the GEAK copies being replaced were checked
byte-identical to `git show 755bd79:<path>`. Taken verbatim:
`perf_knowledge/expert_skills/kerncap/{src/replay.cpp, kerncap/pair_harness.py, README.md, tests/unit/test_pair_harness.py,
tests/integration/test_restore_modes.py (new)}`, `kernel_workflow/asm/backend/geak_asm_harness.py`,
`kernel_workflow/asm/backend/tests/test_restore_contract.py` (new, no edits; run from `backend/`
with `python -m pytest`, which puts the backend dir on `sys.path`).
`perf_knowledge/expert_skills/kerncap/kerncap/share/pair_harness/replay.cpp` := the new `src/replay.cpp` (multilevel still
ships the 755bd79 copy there; a non-editable install only has `share/`, so it would have built
harnesses from the old host-restore replay). Not taken: the avo-workflow `.mjs` change,
`backend/tests/test_realcap_cache.py` (no backend test suite was migrated).

`ensure_kerncap.sh` additions:
- every `kerncap/share/pair_harness/*` must be byte-identical to `src/<name>` (`json.hpp`:
  `vendor/nlohmann/json.hpp`), else `KERNCAP_READY=0` (fail closed, no install attempted);
- self-test: every `_SOURCE_ASSETS` file that the *installed* `pair_harness._source_asset` resolves
  must equal its source-tree counterpart (exit 4 → reinstall);
- a source stamp (sha256 over `src vendor kerncap CMakeLists.txt pyproject.toml`, excluding
  caches/built `bin`/`lib`) is written to `$KERNCAP_VENV/.kerncap_source_stamp` at install; a
  mismatch → exit 4 → reinstall (`--check-only` → `KERNCAP_READY=0`);
- fix: the self-test Python now runs with `-I`. Before, running the script with cwd `perf_knowledge/expert_skills/kerncap`
  imported the source-tree `kerncap/` instead of the venv's copy, so the self-test failed.

Commands / results
```
bash perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh --check-only   # after sync: "installed pair-harness asset .../replay.cpp differs" → READY=0
bash perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh                # reinstalls (≈10 s) → KERNCAP_READY=1
# negative: append to share/pair_harness/replay.cpp → "share asset ... is not byte-identical" READY=0
# negative: append to kerncap/cli.py → --check-only "sources changed since install (stamp mismatch)" READY=0
cd perf_knowledge/expert_skills/kerncap && .venv/bin/python3 -m pytest tests/unit -q                     # 224 passed
gpu_lock.sh 0 ... pytest tests/integration/test_restore_modes.py -q              # 7 passed (GPU 0)
cd kernel_workflow/asm/backend && python -m pytest tests/test_restore_contract.py  # 8 passed
```
Stale generated harnesses were deleted (`asm_scratch/{t2_patch,t2_rebuild,t4_broken,t7_pre}`, the
stopped T6 workspace). T2 re-run from fresh preprocess dirs `t2d_patch` / `t2d_rebuild`
(harness manifest `replay_source_sha256` = sha256 of the new `src/replay.cpp`).

### T2 under the default device restore mode
measurement_contract (both): `restore_requested_mode=device`, `restore_mode=device`,
`restore_consistent=true`, no fallback, flush 512 MiB, idle 2000 us, 0 contaminated observations.
| T2 run | correctness | FORMAL_STATUS | speedup | CI95 | A/A noise interval | CV | wall (correctness + formal) |
|---|---|---|---|---|---|---|---|
| patch, GPU 0 | pass | no_significant_gain | 0.99943 | [0.99849, 1.00275] | [0.99764, 1.00008] | 0.00170 | 96 s |
| rebuild, GPU 1 | pass | no_significant_gain | 0.99967 | [0.99871, 1.00129] | [0.99907, 1.00182] | 0.00084 | 97 s |
vs host mode: formal wall 12m23s / ≈13m10s → ≈1.6 min (≈8x faster), and the conclusions match (CI
and A/A intervals contain 1.0). CI widths are similar: patch 0.0043 vs 0.0023 host, rebuild 0.0026 vs
0.0036 host. The patch A/A interval only just reaches 1.0 (upper bound 1.00008), noted as noise. The
"formal takes ~12 min" open issue in M2 is resolved.

### T4f — candidate that writes no output must fail
`t4f_nostore`: all 8 `buffer_store_dwordx2` in kernel.s replaced by two `s_nop 0` (same 8 bytes).
`ASM_ROUTE=patch` and `ASM_ROUTE=rebuild` `--correctness` → `realcap: 10/11 regions equivalent (need
all)`, `GEAK_RESULT_CORRECTNESS=fail`, rc 1 (the output region is pre-filled with 0xFF, so an
untouched output no longer matches the reference).
Also re-checked after the sync: T4 (one changed hot-loop instruction) → `realcap: 10/11 regions
equivalent`, `CORRECTNESS=fail`. T5 `test_asm_lane.js` → PASS.

## M6 — end-to-end runs (DONE, default device restore mode)

Common: `node interface/runtime/engine/run_workflow.mjs kernel_workflow/kernel_workflow.js
--args-file <run>/args.json --profile claude --result-file <run>/result.json` with node from
`asmevo_node_kit/.../.tools/node/bin`, `GEAK_REALCAP_ITERS=100`, `gpu_ids "0,1,2,3"`, `budget 4`,
`min_improve 0.003`, `asm_patch_stall 1`, `warm_start/update_experience off`, `use_learned_kb false`.
Task dirs under `asm_test_tasks/` symlink the .co / kernels.txt / capture (nothing copied).

T6 — `target_language=binary` (`asm_test_runs/t6_binary`, the host-mode attempt kept as
`exp_aborted_hostmode/`): ok=true, 21 agents, 0 schema failures, 30 min.
Round 1 (patch): winner `r1_compute_dsread_order_setprio` (ds_read order + A-load placement), verified
1.0043x. Round 2 (patch): no gain → `[asm] escalating build route patch -> rebuild (ASM_ROUTE=auto)
at round 2: no_improve`; the budget (4/4) was spent, so no rebuild round ran. Result:
`final_geomean 1.0028` (director validation formal: device restore, consistent, `accepted`, A/A
[0.99871, 1.00003]), `asm_route_final=rebuild`, `asm_escalated_at_round=2`, `stopped_by=budget`.

T7 — `target_language=asm`, input = recovered `kernel.s` (`asm_test_runs/t7_asm`): ok=true, 22 agents,
0 schema failures, 59 min. Round 1 (patch, 3 directions): no verified gain → escalation at round 1.
Round 2 (auto/rebuild): `r2_d0` = drop `nt` from the 16 B-tile `buffer_load`s (the non-temporal hint
defeated L2/MALL reuse of B across 16 M-tiles; ≈1.21x alone) + pipelined LDS write phase interleaved
into the MFMA stream (+≈6%; needs `s_nop 7; s_nop 7; s_nop 3` at loop exit for MFMA→VALU wait states,
which the engineer found through a 10/11-region correctness failure). Validation formal:
`BUILD_ROUTE=rebuild`, correctness pass (generated-persistent, 0xFF output fill), `FORMAL_STATUS=accepted`,
speedup 1.2812, CI95 [1.27878, 1.28164], A/A [0.99919, 1.00051], device restore consistent, not
contaminated. `asm_route_final=rebuild`, `asm_escalated_at_round=1`, `stopped_by=budget`.

T8 — non-ASM regression check on the only example task, `examples/tasks/knn` (HIP; GEAK has no small
Triton task), with no `target_language`: Setup → Analyze (`kernel_type=hip`) → Benchmark (15 cases,
baseline geomean 0.3047 ms, reliable=true) as before; stopped at the start of Optimize. No
`ASM_ROUTE` / `roles/asm` text appears anywhere in its eval dir (prompt byte-identity is covered by T5).

Open issues
- T6 `r1_mem_bload_interleave` ended `invalid_measurement`: formal aborted with `infrastructure_unhealthy:
  GPU 1 contaminated between blocks (live_busy): use=6.0%, processes=[]` (a fail-closed health gate;
  load from outside this container). Not a restore-mode issue.
- The lane log says "engineer return failed" when an engineer honestly returns `status=failed` (no
  variant beat K0); existing GEAK wording, unchanged.
- `kb:write` appended a champion record to the KB store although `update_experience=off`
  (existing GEAK behavior; nothing was written inside the repo).
- With `budget 4`, T6 spent its budget before running a rebuild round; T7 exercised one.

STATUS: DONE
