# Distilled hazards, thresholds & methodology

> **AsmEvo note.** In AsmEvo the correctness oracle is the kerncap capture (captured output regions byte-exact vs K0 through the generated-persistent harness; tolerances only via `validation_policy.json`). Mentions of `cos_sim`/`diffverify` below describe the legacy synthetic oracle, which AsmEvo does not use. Profiling in v1 is static (`asm_profile.sh`); linex/metrix/rocprofv3/roofline scripts referenced below are not shipped. Long-form `docs/…` and `isa/…` references point to PerfSkills `asm-workflow/` and are not vendored.

Self-contained distillation of the empirical AMDGCN knowledge in
`asm-workflow/knowledge/isa/` (intellikit-asm-skills, validated on gfx950/MI355X)
plus `asm-workflow/docs/` (gfx942/MI300 main line). Read the source files for full
detail; the arch caveat in `SKILL.md` applies to every number below.

## "Broken code is always fast" (the cautionary tale)

A reassembled kernel measured **28% faster** — because reassembly silently
**dropped 608 instructions** (DPP shuffles + MFMAs). The GPU does not crash on
wrong results; it produces garbage fast. Therefore:

- ALWAYS run correctness before trusting any speedup.
- Be suspicious of any single-change speedup > 5–10%; it usually means dropped
  instructions. Diff instruction counts of reassembled vs reference.
- `co2s verify` byte-compares `.text` precisely; treat a mismatch as fatal.

## NOP hazard cheat-sheet

| Hazard | Required gap | Violation effect |
|---|---|---|
| VALU → MFMA (src dependency) | 2 NOPs or 2 independent insns | MFMA reads stale VALU result |
| MFMA → `v_accvgpr_read` | drain per variant (e.g. 4×`s_nop 15`; bf16 vs f8f6f4 differ) | reads incomplete MFMA result |
| transcendental (`v_exp`,`v_rcp`) → read result | `s_nop 3` | reads stale value (no HW interlock) |
| `v_readlane` after VALU write | `s_nop 1` | stale lane value |
| `s_waitcnt` → MFMA | 0 NOPs | none (waitcnt fully interlocks) |
| MFMA → MFMA (same AGPR) | 0 NOPs | none (HW interlocked) |

Under-NOPping is a **silent** wrong-result bug, not a crash. Start conservative,
then trim and re-validate.

## `s_waitcnt` FIFO rules

- `vmcnt(N)`/`lgkmcnt(N)` = "wait until ≤ N outstanding"; they drain **oldest
  issued first**. After hoisting/reordering loads, ALL downstream waitcnt values
  must be recomputed, or you consume an in-flight load → silent corruption.
- Issue data loads BEFORE prefetches so the FIFO drain order matches intent.
- `buffer_load` writes its destination **on arrival**, not on waitcnt (WAW
  hazard) — only load into dead registers.

## Kernel-descriptor / register rules

- `next_free_vgpr = accum_offset + num_agprs`. If `next_free_vgpr == accum_offset`
  → 0 AGPRs allocated → MFMA output goes nowhere (output all-zeros).
- VGPRs ≥ `accum_offset` alias AGPRs; a `ds_read` into that range clobbers
  accumulators.
- `.args` metadata is required or launch fails (ROCm error 701).
- Occupancy gains come from the **declared** counts: lowering VGPR (e.g. 135→128
  for an extra wave) only helps if the KD count changes → rebuild route.

## Correctness thresholds (cos_sim)

| cos_sim | Meaning | Action |
|---|---|---|
| == 1.000000 | bit-identical (round-trip) | required for an unmodified `.s` |
| ≥ 0.9999 | scheduling-level diff | acceptable; verify `max_diff < 1/32` (BF16 1 ULP) |
| ≥ 0.999 | minor numeric divergence (FP8 / reorder) | acceptable, investigate if unexpected |
| 0.95–0.99 | structurally buggy | localize with per-tile cos_sim |
| ~0.0 | random | wrong register map / stub kernel / bad kernarg |

Persistent kernels have a non-determinism floor (~0.990–0.997); establish it by
running the same kernel twice and treat any cos_sim above the floor as correct.

## Symptom → cause shortcuts (from the debugging playbook)

| Symptom | Likely cause |
|---|---|
| output all zeros | `next_free_vgpr == accum_offset` (0 AGPRs) or store path skipped (missing `vmcnt(0)` before `s_endpgm`) |
| output all NaN | flat/global coherence mismatch; manual BF16 packing instead of `v_cvt_pk_bf16_f32` |
| cos_sim ~0.71 / ~0.96 | a `ds_read_b128` clobbered a live scale/offset VGPR |
| half magnitude (cos~0.5) | K-loop runs K/2 (off-by-one in bound/stride) |
| non-deterministic garbage | vmcnt/lgkmcnt FIFO miscount; missing `s_barrier` in LDS double-buffer |
| hang | unbalanced `s_barrier` across control-flow paths; missing `s_endpgm` |

## High-value transforms (rough priority)

| Transform | Typical gain | Route |
|---|---|---|
| MFMA opcode upgrade (e.g. 16x16x16→16x16x32) | 20–80% | rebuild / may need source |
| direct-to-LDS (`buffer_load … lds`) | 10–17% | rebuild |
| register-pressure reduction crossing an occupancy step | 3–33% | rebuild |
| software pipelining (double/triple buffer) | 10–30% | rebuild |
| NOP scheduling / co-execution | 2–5% | patch |
| `s_setprio 3` around MFMA blocks | 0.5–1% | patch |

> The biggest wins (opcode upgrade, data-layout) often exceed pure asm-level
> reach. The patch route captures the small/medium scheduling wins; the rebuild
> route unlocks occupancy/LDS/pipelining.
