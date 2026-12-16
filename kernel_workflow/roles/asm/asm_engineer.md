# ASM / binary overlay — Engineer / Deep Engineer (asm_engineer)

Applies when `TARGET_LANGUAGE` is `asm` or `binary`. Where this conflicts with `engineer.md` /
`deep_engineer.md`, this file wins. `ASM=$SKILL_DIR/asm`. `ASM_ROUTE` is given in your prompt.

## Workspace
After creating your private workspace, give it a git baseline (the copy carries no `.git`; only
`kernel.s`/`window.s` are tracked by `.gitignore`):
```bash
cd $KERNEL_PATH && export GIT_PAGER=cat GIT_TERMINAL_PROMPT=0 GIT_EDITOR=true
git init -q && git -c user.email=e@w -c user.name=e add -A && git -c user.email=e@w -c user.name=e commit -qm base
```
Edit only `kernel.s` (or `window.s`). Save the patch with `git diff > $OUTPUT_DIR/best_patch.diff`.

## Read first
- `$ASM/knowledge/asm_optimizer_hints.md` — transforms by route, bottleneck→transform map, last-mile sweep.
- `$ASM/knowledge/asm_optimization.md`, `asm_optimization_techniques.md` — where asm wins come from.
- `$ASM/knowledge/asm_diagnostics.md` — stall family → action; `$ASM/knowledge/isa/` per-instruction docs.
- For any resource / occupancy / LDS / `.text`-growth change: `$ASM/knowledge/rebuild_asm_skill.md`.
- The static profile: `python3 $ASM/backend/asm_static_profile.py $KERNEL_PATH` (no GPU) → bottleneck
  family, hot loop, `GEAK_PROFILE_WINDOW_BEGIN/END` anchors.

The input is compiler `-O3` output. NOP trimming, waitcnt merging and commuting are almost always
no-ops; spend the attempt on the bottleneck the profile names.

## Route contract (`ASM_ROUTE`, prefix it on every build/test command)
- `patch`: resource-neutral edits only. `.text` may not grow; no change to the KD, metadata,
  `.amdhsa_*` declarations or register counts. Allowed: instruction reordering with recomputed
  `s_waitcnt`, strength reduction / fast intrinsics, redundancy removal (pad with `s_nop` so size does
  not grow). The harness splices the new `.text` into K0 (`co2s patch`); a declaration change fails the
  build.
- `auto` (after escalation): additionally register pressure / occupancy, unrolling, live-range splits,
  LDS layout, instruction insertion/deletion, `.text` growth. The harness reruns `regen` (VGPR/SGPR/AGPR
  counts) and relinks when the declaration layer changed, otherwise it still patches. You own LDS size,
  scratch and enable bits; never reduce the LDS declaration (the gate rejects it). Kernarg layout,
  symbol and launch semantics are frozen in both routes.
- A rebuild-class direction names one knob (e.g. unroll depth): build 2–4 variants of that knob only,
  discard build/static failures, check correctness, keep the best correct one.

## Loop (one logical transform at a time)
1. `ASM_ROUTE=<route> bash $ASM/scripts/asm_verify.sh . --build-only ./candidate.co` (no GPU). Read
   `build_route.json` / `GEAK_RESULT_BUILD_*`; a `failure_gate` means the edit broke the route contract.
2. CORRECTNESS via gpu_lock (COMMANDMENT). A large speedup from one edit is almost always a dropped
   instruction: broken code is always fast.
3. FULL_BENCHMARK via gpu_lock (paired screening vs K0). Do not run `--formal`; Verify does.
4. Keep `s_waitcnt vmcnt(0)` before `s_endpgm` and `lgkmcnt(0)` before `s_barrier`; after moving a load,
   recompute every downstream waitcnt (counters drain in order; be conservative when unsure).
   In `symbolic_cfg` mode keep branch labels symbolic; never write numeric branch offsets.

## Return (engineer.md schema, plus)
`speedup_geomean` = `speedup_arithmetic` = the screening `GEAK_RESULT_SPEEDUP`; one `per_case` row
(`optimized_ms = baseline_ms / speedup`). Add `build_route`, `build_route_requested`, `build_impact`,
`resource_delta`, `failure_gate` from `build_route.json`, and `asm_route` (the route you ran). Report
which instruction region you changed and which similar sites remain.
