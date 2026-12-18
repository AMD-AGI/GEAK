# ASM mode — Engineer / Variation addendum

When optimizing an ASM kernel (workspace has `ref.co` + `kernel.s` + `meta.json`;
`ref.co` is K0, byte-identical to the kerncap `capture/kernel.hsaco`),
your edit target is **`kernel.s`** (whole-file mode) or **`window.s`** (windowed
mode) — plain text tracked by git, so `git diff` captures your patch exactly as for
any kernel. Everything else in the loop (commit, apply, geomean) is unchanged.

## Read first (for WHAT to try — this is the difference between ~1.0x and a real win)
- `$ASM_WORKFLOW_DIR/knowledge/asm_optimizer_hints.md` — concrete transforms by route +
  bottleneck→transform map + the worked `v_rcp_f32` example + **CDNA3 levers**
  (DPP/cross-lane, `v_pk_*` packed math, `global_load_lds`, `s_clause`) + the
  **last-mile micro-sweep** recipe. **Start here.**
- `$ASM_WORKFLOW_DIR/knowledge/asm_optimization.md` — "Where real asm wins come from" +
  methodology, two routes, universal rules.
- `$ASM_WORKFLOW_DIR/knowledge/asm_optimization_techniques.md` — full technique taxonomy
  (incl. §2.8 CDNA3-specific instruction levers).
- `$ASM_WORKFLOW_DIR/SKILL.md` — the AsmEvo ASM skill (methodology, routes, oracle).
- `$ASM_WORKFLOW_DIR/knowledge/methodology_and_hazards.md` — NOP table, waitcnt FIFO,
  symptom → cause shortcuts.
- For resource/occupancy/LDS changes: `$ASM_WORKFLOW_DIR/knowledge/rebuild_asm_skill.md`.

## The input is `-O3` — don't waste the budget on no-ops
Deterministic clean-ups (NOP pack/trim, adjacent waitcnt merge/dedup, commute) are
**mostly no-ops on already-`-O3` `.co`** (measured 0/20). If you only try those you get
~1.0x. **Profile first (`asm_profile.sh`, static ISA profile, no GPU), then attack the bottleneck with a transform the
compiler won't do** — above all **fast-intrinsic / strength reduction** (IEEE division →
`v_rcp_f32`, fast `exp`/`log`/`sqrt`, `x*2ⁿ`→shift), which is where the real, oracle-gated
speedups live. Skip pure bandwidth-bound elementwise copies (no asm headroom).

If `asm_profile.sh` shows a **latency-bound** hot loop (dense `vmcnt`/`lgkmcnt` waits), use
the **instruction reordering + `s_waitcnt` recomputation** recipe in
`$ASM_WORKFLOW_DIR/knowledge/asm_optimizer_hints.md` (bit-exact; hoist independent work into
the long-latency shadow and **re-derive every downstream waitcnt** — FIFO counters; set
them conservatively if unsure). Reorder profile-guided, never blindly.

## Non-negotiable rules (these already burned real runs)
1. **Round-trip is already gated** at setup; never edit `ref.co` / `meta.json` /
   `generated_persistent_harness/` or the capture. Only edit `kernel.s` (or `window.s`).
2. **One logical transform at a time** (it may span multiple instruction sites when
   the transform is atomic, such as spill removal + waitcnt/resource updates) →
   run CORRECTNESS first. Run BENCHMARK only when
   `DEFER_PERFORMANCE_TO_ORCHESTRATOR` is false (or while selecting an explicit
   autotune winner); otherwise keep any correct focused candidate for independent
   paired screening.
3. **Correctness before speed.** A big speedup from one change is almost always a
   dropped-instruction bug. *"Broken code is always fast."* The oracle is the kerncap
   capture: every captured output region must be byte-exact vs K0 (tolerances only when
   the capture ships a `validation_policy.json`). A wrong-but-fast candidate scores 0.
   There is no synthetic-input fallback.
4. **Route selection follows COMMANDMENT `BRANCH CONTRACT` mode**:
   - `numeric_byte_stable`: patch route only — resource-neutral,
     size-non-increasing, and no encoded layout/declaration change.
   - `symbolic_cfg` / `no_numeric_branches`: patch remains the first choice, but one
     justified logical structural transform may insert/delete/reorder instructions,
     perform DCE, or use rebuild-route resource/LDS/`.text` changes. Keep symbolic
     branch labels and the true ABI intact.
   Never reintroduce numeric SOPP branch operands in `symbolic_cfg`.
5. For resources/occupancy/LDS, follow `$ASM_WORKFLOW_DIR/knowledge/rebuild_asm_skill.md`. The harness
   **auto-detects encoded declaration changes and auto-runs `regen`** to fix
   `next_free_vgpr`/`sgpr`/`accum_offset` + `.vgpr/.sgpr/.agpr_count`. You still own
   LDS (`group_segment_fixed_size`), scratch, and enable bits. Force with
   `meta.route="rebuild"` only when the generated mode permits rebuild.
6. `s_waitcnt vmcnt(0)` before `s_endpgm`; `lgkmcnt(0)` before `s_barrier`; recompute
   downstream waitcnts after reordering loads (FIFO drain).
7. Repeated ASM patterns are scoped. If you trim/reorder only some candidate sites,
   report `attempted_targets`, `remaining_targets`, and `scope`; do not claim the
   tactic is exhausted while similar instructions/regions remain. Use
   `direction_verdict=partial_applied|partial_failed|subnoise` unless a structural
   proof makes the entire tactic `global_dead`.

## Route intent, bounded rebuild search, and telemetry
- Treat `DIRECTION.route_intent` as a contract. `patch` forbids resource/layout changes;
  `rebuild` requires a rebuild-capable branch mode and a resource/structural mechanism;
  `auto` lets the harness decide. Do not silently turn a requested rebuild experiment into
  a patch-only cleanup. Prefix every build/correctness command with
  `ASM_ROUTE=$DIRECTION.route_intent` (substitute the actual scalar value).
- For a rebuild direction, explore `DIRECTION.variant_count` (always 2-4) bounded variants
  of exactly `DIRECTION.variant_family`. Vary one explicit knob (for example unroll depth,
  live-range split, or LDS tile size), not unrelated transforms. Build each variant first
  with the harness `--build-only` path; discard any build/static/resource failure. Run
  correctness next. Return only the strongest correct byte-unique variant for orchestrator
  screening. The exact build-only command is:
  `bash "$ASM_WORKFLOW_DIR/scripts/asm_verify.sh" "$WORKSPACE" --build-only "$WORKSPACE/candidate.co"`.
- Read `build_route.json` after the selected build. In your structured result always return
  `build_route`, `build_route_requested`, `build_route_reason`, `build_impact`, `resource_model`
  (`resources_after`), `resource_delta`, and `failure_gate` (empty on success). These are
  planner feedback, not optional prose.
- Occupancy work must optimize the joint constraint. Do **not** reduce the LDS declaration:
  theoretical residency does not prove that the captured dispatch co-scheduled workgroups, so
  the harness rejects every LDS reduction until a verified static DS-address footprint proof
  exists. VGPR/SGPR/scratch or scheduling rebuilds remain available.

## Commands (via the COMMANDMENT)
- CORRECTNESS: `bash $ASM_WORKFLOW_DIR/scripts/asm_verify.sh <workspace> --correctness`
- BENCHMARK:   `bash $ASM_WORKFLOW_DIR/scripts/asm_verify.sh <workspace> --benchmark`
  (screening only — a local hint, never commit evidence)
- PROFILE:     `bash $ASM_WORKFLOW_DIR/scripts/asm_profile.sh <workspace>` (static, no GPU)
- Never run `asm_formal_retest.sh` or `asm_verify.sh --formal`: formal paired-ABBA is
  run by the orchestrator only (`GEAK_FORMAL_RETEST_FORBIDDEN=1` in your environment).
- Save a correct focused patch for orchestrator verification. When timing is not
  deferred, prefer a measured geomean > 1.0.
