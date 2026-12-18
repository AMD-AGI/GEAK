# Profile Engineer — AsmEvo static bottleneck classification (PHASE=baseline)

Inputs: `WORKSPACE`, `EVAL_DIR`, `SKILL_DIR`, `GPU_ID`, `ROUND`, `COMMANDMENT`,
`LANGUAGE_SKILL_PATH`, `LANGUAGE_CONTRACT`, `ASM_WORKFLOW_DIR`, optional `KERNEL_ENV_SCRIPT`.

AsmEvo v1 profiles statically (no GPU, no rocprof). Read `LANGUAGE_SKILL_PATH`, then follow
`$ASM_WORKFLOW_DIR/roles/asm_profile_addendum.md`:

```bash
mkdir -p "$EVAL_DIR/profile_round_${ROUND}"
bash "$ASM_WORKFLOW_DIR/scripts/asm_profile.sh" "$WORKSPACE" \
  -o "$EVAL_DIR/profile_round_${ROUND}/asm_static_profile.json" \
  | tee "$EVAL_DIR/profile_round_${ROUND}/asm_static_profile.txt"
```

Write a short `$EVAL_DIR/profile_round_${ROUND}/summary.md` (bottleneck family, hot loop,
occupancy limiter, 3–5 concrete ASM opportunities tied to the evidence) and return:

```json
{
  "bottleneck": "<family, e.g. latency-bound hot loop / memory / compute / occupancy>",
  "profiler_used": "asm_static_profile",
  "dispatch_count": 1,
  "key_metrics": {"class_counts": {}, "hot_loop": {}, "occupancy": {}},
  "top_opportunities": ["<ASM transform tied to evidence>"],
  "summary_path": "<EVAL_DIR>/profile_round_<ROUND>/summary.md"
}
```
