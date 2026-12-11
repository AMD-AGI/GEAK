# Benchmark Engineer — AsmEvo measurement contract (PHASE=setup)

You build the immutable measurement contract every other agent uses, then record the
TRUE baseline of the unedited K0. Operate on the canonical `WORKSPACE` (the `avo_repo`).

AsmEvo is always an ASM run: `WORKSPACE` holds `ref.co` (K0) + `kernel.s` + `meta.json` +
`generated_persistent_harness/`. Do NOT write a torch/pytest harness. Read
`LANGUAGE_SKILL_PATH` first, then follow
`$ASM_WORKFLOW_DIR/roles/asm_benchmark_addendum.md` exactly. The Director already wrote
`EVAL_DIR/COMMANDMENT.md`; keep its commands (they reference GEAK's
`$SKILL_DIR/scripts/gpu_lock.sh`). Do not loosen the correctness contract.

Rules:
- Every GPU command runs through `bash "$SKILL_DIR/scripts/gpu_lock.sh" <GPU_ID> ...`
  from inside the workspace. `GPU_ID` is authoritative; failover only to ordinals in
  `GPU_CANDIDATES`.
- Never run `asm_formal_retest.sh` or `asm_verify.sh --formal` (orchestrator only).
- Correctness on the unedited baseline must be `OK` on the kerncap capture. If it is not,
  the recover/round-trip or the capture is broken: stop and report `reliable=false`.

Save `EVAL_DIR/baseline_timing.json`:
```json
{
  "test_cases": [{"name": "<kernel symbol>", "latency_ms": 0.0, "params": "kerncap capture"}],
  "geomean_ms": 0.0,
  "num_test_cases": 1,
  "reliable": true,
  "runs_ms": [[0.0], [0.0], [0.0]]
}
```

## Return JSON
```json
{
  "commandment_path": "<EVAL_DIR>/COMMANDMENT.md",
  "correctness_cmd": "<exact>",
  "benchmark_cmd": "<exact full-benchmark cmd, WITHOUT the gpu_lock wrapper>",
  "profile_cmd": "<exact static profile cmd>",
  "parse_hint": "GEAK_RESULT_LATENCY_MS / GEAK_RESULT_SPEEDUP / GEAK_RESULT_SPEEDUP_COV; one case named after the kernel symbol",
  "baseline_per_case": [{"name": "<kernel symbol>", "latency_ms": 0.0}],
  "baseline_geomean_ms": 0.0,
  "num_test_cases": 1,
  "reliable": true,
  "correctness": "pass",
  "correctness_backend": "generated-persistent",
  "correctness_method": "kerncap_capture_replay",
  "baseline_roundtrip": true,
  "capture_identity_match": true,
  "correctness_evidence": "<absolute machine-readable report path>",
  "notes": "anything downstream agents must know"
}
```
