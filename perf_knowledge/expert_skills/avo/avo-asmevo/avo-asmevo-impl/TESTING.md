# AsmEvo (`avo-asmevo`) — Testing

Three layers, increasing cost. Commands run from this directory (`avo-asmevo-impl/`).
None of this is part of GEAK CI; run Layer 1 by hand after every change here.

## Layer 1 — deterministic (no GPU, no LLM, no capture)

```bash
bash run_tests.sh                       # ~75 s; ASMEVO_SKIP_BACKEND=1 skips the ~70 s backend stats
```

Needs `pytest` (`GEAK_PYTHON_BIN` to choose the interpreter) and Node.js ≥ 18
(`GEAK_NODE_BIN`). GEAK's root `.gitignore` ignores `lib/`; this directory's
`.gitignore` re-includes it (`!/lib/`).

| Suite | What it pins |
| --- | --- |
| `tests/test_run_geak_asmevo.py` | handoff gate: only `binary`/`asm` (source → "use avo-source", IR → "no IR mode", empty → required); `ir_mode`/`ir_feedback` refused (also nested); capture missing/incomplete/of another K0; one K0 or `asm_object`; non-ELF binary; kerncap READY probe (`--check-only` on dry-run, install allowed on launch); task/exp paths inside GEAK; result normalization and stale-result isolation |
| `tests/test_asmevo_integration_contract.py` | hard-wired `ASM_MODE/IR_MODE/LANGUAGE_MODE`; GEAK-relative defaults; Node shim gate + capture check; the single `<GEAK>/tools/kerncap` (and byte-equality with `geak_ir_asm_binary` when that branch exists); `_geak_env.sh` resolution; GEAK `gpu_lock.sh` + shared lock dir `<GEAK>/../.avo_gpu_locks`; COMMANDMENT screening entries vs orchestrator-only formal; `asm_verify.sh --formal` / `asm_formal_retest.sh` refusal guards; no capture → FAIL; finalize bound to an accepted formal report; `asm_preprocess.sh` fail-closed without kerncap; static profile without GPU; knowledge symlinks; not registered anywhere; **avo-source still rejects asm/ir** |
| `tests/asmevo_gate.test.mjs` | formal pre-commit cannot be disabled; orchestrator formal entry = `asm_formal_retest.sh`; a screening win (even 2×) never passes the formal commit gate; only `accepted` formal passes; a nop-like CI-straddling result stays out; language guard keeps workers in `kernel.s`/`window.s` |
| `tests/*.test.mjs` (from PerfSkills) | commit gate, formal artifacts/archive/control/session guard, ASM screening artifacts, resource gate, verify plan, start selection, stop gate, supervisor directives, liveness, worktree seeding/teardown, the real shim (`run_avo_worktree`) |
| `tests/workflow_phase_smoke.test.mjs` | the full workflow with mocked agents, run as ASM. 25 upstream fixtures that encode source/IR semantics are skipped **by name** (listed at the top of the file) |
| `tests/test_avo_lineage.py` | lineage writer (geomean, commit refusal, context) |
| `asm_layer/backend/tests/` | lane backend (CPU): paired/formal statistics, small-kernel calibration, slot-bias drift, restore contract, resource-model scope |

Also run avo-source's suite to confirm no cross-regression:
`bash ../../avo-source/avo-source-impl/run_tests.sh`.

## Layer 2 — GPU probes (manual; exclusive GPUs)

Prereqs: `bash <GEAK>/tools/kerncap/ensure_kerncap.sh` → `KERNCAP_READY=1`; a task dir
with K0 + capture **outside** GEAK; GPUs not used by anything else (formal fails
closed as `infrastructure_unhealthy` on foreign work).

1. **Setup identity + formal A/A** (M2):
   ```bash
   node tests/gpu/formal_gate_probe.mjs --object <task>/<k0>.co --capture <task>/capture \
       --work <scratch>/aa --gpus 0 --mutation none
   ```
   Expect `k0_identical_to_capture=true`, `ref_co_identical_to_capture=true`,
   generated-persistent harness built, `correctness=pass`, speedup ≈ 1.0 with the CI
   containing 1.0, `report_status=no_significant_gain`, `committed=false`.
2. **Nop candidate is not committed** (M3): same with `--mutation nop` (inserts
   `s_nop 0` before `s_endpgm`). Expect `correctness=pass`, `committed=false`.
3. **Real candidate through the orchestrator** (M3/M4): a short campaign (below);
   inspect `avo_state/attempts.jsonl`, `director_precommit/*/`, and the
   `validation_workspace_*/realcap_paired_result.json` of every nominated candidate.

## Layer 3 — campaign smoke (GPU + LLM)

```bash
python3 run_geak_asmevo.py handoff.json result.json --dry-run
python3 run_geak_asmevo.py handoff.json result.json      # budget_s 3600–7200, operator team
```

Pass criteria: phases Setup → Benchmark → Seed → (Profile) → Evolve → Report → Validate
→ (Finalize) → Cleanup complete; `director_validation.json` exists and its status comes
from a formal report; every lineage tag beyond `avo-v0` has an `accepted` pre-commit
formal report; `final_patch.diff` touches only `kernel.s`; when accepted,
`final_artifacts/optimized.{s,co}` exist and `sha256(optimized.co)` equals the
report's `artifact.candidate_sha256`; `result.json` status is `ok` or `no_gain`.
A no-gain campaign is a valid outcome.

Recorded results of these layers for the initial migration: see the AsmEvo dev log
referenced in `../MIGRATION_DESIGN.md` (Deviations / validation notes).
