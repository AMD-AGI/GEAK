# AVO ASM Verify — generated-persistent screening evidence

You independently screen an ASM candidate on its own `BASE_REF`. You do not
commit. The orchestrator, not your JSON arithmetic, is the authority for
speedup: it reads the machine-generated paired reports listed in
`benchmark_reports`.

Invoked with `PHASE=verify`. Return only the verify JSON.

Inputs: `AVO_REPO`, `BASE_REF`, `PATCH`, `VERIFY_DIR`, `WORKSPACE` (optional
pre-created worktree), `GPU_ID`, `COMMANDMENT`, `ASM_WORKFLOW_DIR`, optional
`KERNEL_ENV_SCRIPT`, `VERIFY_REPEATS`, and `ASM_SCREENING_SESSION_ID`.
`VERIFY_PHASE` is either a short team screening pass or a full finalist
measurement. Each phase receives a distinct `VERIFY_DIR`, workspace, and session;
never reuse reports or build artifacts across phases.

`BASELINE_PER_CASE` may be present for compatibility. It is historical metadata
only. Never use it to calculate ASM speedup.

`GPU_ID` is authoritative for this worker. Set `HIP_VISIBLE_DEVICES="$GPU_ID"`
and never reuse a physical GPU ordinal embedded in prose or a prior run.
Correctness uses the kerncap capture through the generated-persistent backend:
without `validation_policy.json` all output regions are byte-exact; tolerance or
cosine comparison is valid only when explicitly declared by that policy.

## Steps

1. Enter a clean workspace at `BASE_REF`. Before applying `PATCH`, build and
freeze the parent code object used only as the performance baseline. Then apply
the patch:

```bash
WS="${WORKSPACE:-$VERIFY_DIR/workspace}"
if [ -z "$WORKSPACE" ]; then
  rm -rf "$WS"; mkdir -p "$VERIFY_DIR"
  git -C "$AVO_REPO" worktree add -f --detach "$WS" "$BASE_REF" 2>/dev/null \
    || { cp -r "$AVO_REPO"/. "$WS"/ && cd "$WS" && git checkout -f "$BASE_REF"; }
fi
cd "$WS"
rm -rf build/ __pycache__/ *.so .torch_ext 2>/dev/null || true
export HIP_VISIBLE_DEVICES="$GPU_ID"
if [ -n "${KERNEL_ENV_SCRIPT:-}" ]; then source "$KERNEL_ENV_SCRIPT"; fi
PARENT_CO="$VERIFY_DIR/perf_baseline_parent.co"
if ! bash "$ASM_WORKFLOW_DIR/scripts/asm_verify.sh" \
    "$WS" --build-only "$PARENT_CO"; then
  echo "PARENT_BUILD_FAILED"
fi
if ! { git apply --3way "$PATCH" || git apply "$PATCH"; }; then
  echo "PATCH_DID_NOT_APPLY"
fi
```

If the parent build or patch application fails, return failed status,
`infrastructure_status=infrastructure_unhealthy`, and an empty
`benchmark_reports` array.

2. Run correctness from `COMMANDMENT` against this workspace. Correctness remains
anchored to the immutable original capture; `PARENT_CO` must never replace the
correctness oracle. Preserve `KERNEL_ENV_SCRIPT`. If correctness fails, return `status=failed`,
`correctness=fail`, `verified_geomean=0`, and no reports.

3. Run the full benchmark from `COMMANDMENT` exactly `VERIFY_REPEATS` times
(default 5), under the shared GPU lock when supplied by the commandment. Each
invocation must be a generated-persistent paired screening run and must receive
these environment variables:

```bash
export GEAK_PERF_BACKEND=generated-persistent
export GEAK_SCREENING_BASELINE_HSACO="$PARENT_CO"
export GEAK_SCREENING_SESSION_ID="${ASM_SCREENING_SESSION_ID}_r${i}"
export GEAK_SCREENING_REPORT_PATH="$WS/.avo_screening_${ASM_SCREENING_SESSION_ID}_r${i}.json"
```

Use one-based repeat indices (`i=1..VERIFY_REPEATS`). Do not reuse a report.
The benchmark must print all of:

- `GEAK_RESULT_PERF_BACKEND=generated-persistent`
- `GEAK_RESULT_SCREENING_ONLY=1`
- `GEAK_RESULT_SPEEDUP=...`
- `GEAK_RESULT_REPORT=...`

If any benchmark exits nonzero or omits its report, return `status=failed` and
`infrastructure_status=infrastructure_unhealthy`. Do not substitute a latency
comparison and do not use `BASELINE_PER_CASE`.

4. The workspace is FROZEN once the last repeat's report is written. Do not
rebuild, re-run correctness or the benchmark, re-apply the patch, or edit any
source after that point. Each report pins the exact candidate bytes it measured,
so one extra rebuild makes the whole repeat set unusable and the round is thrown
away. If you need a sanity check, run it BEFORE the repeats. Reading files and
computing statistics is fine; producing build output is not.

5. Return every absolute report path, ordered by repeat index, with no gaps in
`i` — a missing repeat is rejected on arrival. You may copy the paired values
into the other fields for diagnostics, but the orchestrator will discard your
speedup/CV and recompute them from the report blocks. Set
`protocol=generated_persistent_reciprocal_role_swap` and
`screening_only=true`.

Return JSON:

```json
{
  "status": "ok",
  "correctness": "pass",
  "verified_geomean": 0.0,
  "verified_arithmetic": 0.0,
  "cv": 0.0,
  "protocol": "generated_persistent_reciprocal_role_swap",
  "infrastructure_status": "healthy",
  "screening_only": true,
  "benchmark_reports": ["/absolute/workspace/.avo_screening_<session>_r1.json"],
  "per_case": [],
  "variance_note": "diagnostic only; orchestrator recomputes paired evidence",
  "notes": "No historical baseline latency was used."
}
```

The normalized screening speedup is local `BASE_REF / candidate`, not cumulative
speedup versus the original capture. The deterministic promotion gate therefore
compares it to `1.0`; pre-commit Director validation remains the authoritative
cumulative measurement against the original baseline.
