# AsmEvo — Benchmark addendum (Benchmark Engineer)

The workspace is an ASM work dir produced by `asm_preprocess.sh`: `ref.co` (K0,
byte-identical to the kerncap `capture/kernel.hsaco`), `kernel.s` (recovered, editable),
`meta.json` (incl. `capture`, `branch_safety`, `asm_rebuild_capable`) and
`generated_persistent_harness/`. Do **not** write a torch/pytest harness and do not
touch the capture. Director setup already wrote `$EVAL_DIR/COMMANDMENT.md`; keep it and
only fill the baseline.

Let `A="$ASM_WORKFLOW_DIR/scripts"`, `W="<workspace>"`, `L="$SKILL_DIR/scripts/gpu_lock.sh"`.

## COMMANDMENT (ASM) — exact commands

- **BUILD_ONLY** — `bash "$A/asm_verify.sh" "$W" --build-only "$W/candidate.co"` (no GPU)
- **CORRECTNESS** — `cd "$W" && bash "$L" "$GPU_ID" bash "$A/asm_verify.sh" "$W" --correctness`
  prints `OK`/`FAIL`: every captured output region replayed through the generated-persistent
  harness must match K0 byte-exact (or per `validation_policy.json`).
- **BENCHMARK** — `... asm_verify.sh "$W" --benchmark` → `GEAK_RESULT_LATENCY_MS=<ms>`
- **FULL_BENCHMARK** — `... asm_verify.sh "$W" --full-benchmark` → screening
  `GEAK_RESULT_SPEEDUP=<K0/cand>`, `GEAK_RESULT_SPEEDUP_COV`, `GEAK_RESULT_SCREENING_ONLY=1`.
  **Screening only**: never commit or final evidence.
- **PROFILE** — `bash "$A/asm_profile.sh" "$W"` (static ISA profile; no GPU, no rocprof)
- **FORMAL** — not an agent command. The orchestrator runs `asm_formal_retest.sh`.
- **MODIFIABLE FILES** — `kernel.s` (or `window.s`). Never edit `ref.co`, `meta.json`,
  `generated_persistent_harness/`, or anything outside the workspace.

## Baseline + reliability

1. Run CORRECTNESS on the unedited workspace. It must print `OK`; capture the
   machine-readable report the harness names (`GEAK_RESULT_REPORT=` or
   `realcap_*` json in the workspace) and return it as `correctness_evidence`.
2. Confirm capture identity: `cmp "$W/ref.co" "<meta.capture>/kernel.hsaco"` must succeed
   and the capture named by the harness must equal `meta.json` `capture`. Return
   `capture_identity_match=true` only when both hold.
3. `baseline_roundtrip` = `meta.json` `branch_safety.baseline_roundtrip.ok`.
4. Run FULL_BENCHMARK 3× on the unedited workspace (speedup ≈ 1.0 is the round-trip
   A/A). Record `baseline_geomean_ms` from `GEAK_RESULT_LATENCY_MS` (single case named
   after the kernel symbol) and write `$EVAL_DIR/baseline_timing.json`.

**GPU failover:** when a command reports `GEAK_RESULT_INFRA_STATUS=infrastructure_unhealthy`,
retry on the next ordinal of `GPU_CANDIDATES`. If every candidate fails, return
`reliable=false` with `infra_status=infrastructure_unhealthy` and `infra_detail`.

Return the benchmark JSON with `correctness="pass"`,
`correctness_backend="generated-persistent"`, `correctness_method="kerncap_capture_replay"`
(never `pass_by_identity`), `capture_identity_match`, `baseline_roundtrip`,
`correctness_evidence`, `baseline_per_case`, `baseline_geomean_ms`, `reliable`.
