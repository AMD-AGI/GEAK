# AsmEvo — Profile addendum (Profile Engineer)

AsmEvo v1 profiles statically (no GPU, no linex/metrix/rocprofv3):

```bash
bash "$ASM_WORKFLOW_DIR/scripts/asm_profile.sh" "<workspace>"
```

It reads `kernel.s` + `meta.json` and prints `GEAK_*=` lines: instruction-class counts,
the innermost hot loop (waitcnt density, MFMA spacing), the gfx942 resource/occupancy
model (`resources_after`), a coarse bottleneck family, and hot-window anchors
(`GEAK_PROFILE_WINDOW_BEGIN/END`). The JSON goes to `<workspace>/asm_static_profile.json`.

Map the family to actions with `$ASM_WORKFLOW_DIR/knowledge/asm_diagnostics.md` and
`asm_optimizer_hints.md` (counter-based sections there describe opt-in profilers that
AsmEvo v1 does not ship; use the static evidence instead).

Return the profile JSON: `bottleneck`, `profiler_used="asm_static_profile"`,
`dispatch_count=1`, `key_metrics` (class counts, hot-loop stats, occupancy),
`top_opportunities` (3–5 concrete ASM transforms tied to the evidence), `summary_path`.
