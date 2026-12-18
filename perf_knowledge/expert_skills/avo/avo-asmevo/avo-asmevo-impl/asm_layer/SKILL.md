---
name: asmevo-asm
description: >
  The AsmEvo language skill: optimizing an AMDGCN code object (.co/.hsaco) or its
  recovered kernel.s with NO source. Covers the capture-once oracle (kerncap), the
  recover → transform → reassemble (patch / rebuild) → verify loop, and the split
  between screening (agents) and formal paired evidence (orchestrator only).
---

# AsmEvo ASM skill

Read this before planning or editing. The input is a compiled gfx942 code object
**K0** with no source. Correctness comes from one real dispatch captured once with
kerncap; every candidate is replayed on that capture.

## Layout (`$ASM_WORKFLOW_DIR` = `avo-asmevo-impl/asm_layer`)

| Path | Use |
|---|---|
| `scripts/asm_preprocess.sh` | Setup: kerncap gate → recover/assemble `kernel.s` → bind K0 to the capture → build the generated-persistent harness |
| `scripts/asm_verify.sh` | build-only / correctness / benchmark / full-benchmark (**screening**) |
| `scripts/asm_build.sh` | build the candidate `.co` only (debug) |
| `scripts/asm_profile.sh` | static ISA profile (no GPU) |
| `scripts/asm_formal_retest.sh` | **formal** paired ABBA — orchestrator only |
| `scripts/asm_finalize.sh` | emit `optimized.s` + `optimized.co` bound to the accepted formal artifact |
| `backend/` | co2s (recover/patch/round-trip), regen (rebuild declarations), realcap (capture replay), `geak_asm_harness.py`, `resource_model.py`, `gpu_lock.py` |
| `knowledge/` | `asm_optimizer_hints.md` (start here), `asm_optimization.md`, `asm_optimization_techniques.md`, `asm_diagnostics.md`, `methodology_and_hazards.md`, `rebuild_asm_skill.md` |
| `<GEAK>/perf_knowledge/expert_skills/kerncap` | the one kerncap (shared with the kernel_workflow binary/asm lane) |

## Methodology (non-negotiable)

1. **Start from the recovered `kernel.s`.** Setup already proved it round-trips
   byte-exact to K0 (S0 gate). Never write a kernel from scratch.
2. **One logical transform per step**; build, then CORRECTNESS, then (only if
   timing is not deferred) BENCHMARK.
3. **Correctness before speed.** Every captured output region must be byte-exact
   vs K0 (tolerances only when the capture ships `validation_policy.json`).
   "Broken code is always fast."
4. **The input is -O3.** NOP trims and waitcnt merges are mostly no-ops. Profile
   (`asm_profile.sh`), then attack the hot loop with transforms the compiler did not
   do: scheduling into long-latency shadows with recomputed waitcnts, strength
   reduction, instruction upgrades, register/occupancy rebuilds.
5. **Screening ≠ formal.** Your measurements only nominate a candidate. The
   orchestrator re-builds it from the TRUE original in a fresh workspace and runs
   the formal paired session; only an `accepted` formal report is committed.

## Routes (the COMMANDMENT `BRANCH CONTRACT` decides what is legal)

- **Patch** (default first try): resource-neutral, size-non-increasing; the harness
  swaps `.text` into K0 and reuses KD/metadata. The only route under
  `numeric_byte_stable`.
- **Rebuild** (`symbolic_cfg` / `no_numeric_branches`): one justified structural
  transform that may change resources/LDS/`.text` size. The harness auto-runs
  `regen` to recompute register counts; you own LDS/scratch/enable bits. See
  `knowledge/rebuild_asm_skill.md`. Never reintroduce numeric SOPP branch operands.
- The true ABI (kernel symbol, kernarg layout, launch geometry) is frozen in every mode.

## Universal rules

- `s_waitcnt vmcnt(0)` before `s_endpgm` (or stores leak); `lgkmcnt(0)` before `s_barrier`.
- `vmcnt`/`lgkmcnt` drain oldest-first (FIFO): recompute every downstream waitcnt after
  reordering memory ops.
- `next_free_vgpr = accum_offset + num_agprs`; VGPRs ≥ `accum_offset` alias AGPRs.
- Do not reduce the LDS declaration (the harness rejects LDS reductions without a static
  footprint proof).
