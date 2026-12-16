# ASM / binary overlay — Profile Engineer (asm_profile)

Applies when `TARGET_LANGUAGE` is `asm` or `binary`; replaces steps 1–5 of `profile_engineer.md`.
Profiling is static: no GPU, no rocprof / metrix / linex. `ASM=$SKILL_DIR/asm`.

1. `python3 $ASM/backend/asm_static_profile.py $WORKSPACE -o $EVAL_DIR/asm_static_profile[_rN].json`.
   It prints `GEAK_BOTTLENECK_FAMILY` (`memory|latency|compute|lds|occupancy`), instruction-class
   counts, the innermost hot loop (lines, waitcnt density, MFMA spacing), VGPR/SGPR/AGPR/LDS, waves per
   SIMD and resident workgroups per CU (gfx942 model), and `GEAK_PROFILE_WINDOW_BEGIN/END` anchors.
2. Read the hot loop in `kernel.s` yourself and map the family to concrete actions with
   `$ASM/knowledge/asm_diagnostics.md`. Name the route each action needs: `patch` (resource-neutral,
   no `.text` growth) or `rebuild` (registers/occupancy/LDS/structure). Use `next_residency_target` in
   the JSON for occupancy opportunities (how many VGPRs to shed for one more workgroup per CU).
3. Write `EVAL_DIR/profiling_summary.md` (reprofile: `round_N_shift_analysis.md` comparing with the
   previous JSON). The dispatch count is 1 (one captured dispatch).

Return the `profile_engineer.md` JSON with `profiler_used:"asm_static"`, `bottleneck` = the family,
`dispatch_count: 1`, `key_metrics` = the counts/resources, and `top_opportunities` each tagged
`[patch]` or `[rebuild]` with the hot-window anchors.
