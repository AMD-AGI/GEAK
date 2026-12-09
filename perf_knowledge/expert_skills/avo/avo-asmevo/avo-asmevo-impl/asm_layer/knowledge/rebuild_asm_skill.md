---
name: rebuild-asm
description: >
  Use for the REBUILD route of .co/.s optimization — when a transform changes
  resource usage (VGPR/SGPR/AGPR/LDS/scratch/occupancy) or grows code, so the
  patch route (verbatim KD/metadata reuse) is unsafe. Covers reassembling an
  edited .s into a loadable .co AND regenerating the kernel-descriptor + metadata
  resource fields from .text so they stay self-consistent, while freezing only
  the true ABI. Pairs with `asm-optimization`.
---
> **AsmEvo note.** In AsmEvo the correctness oracle is the kerncap capture (captured output regions byte-exact vs K0 through the generated-persistent harness; tolerances only via `validation_policy.json`). Mentions of `cos_sim`/`diffverify` below describe the legacy synthetic oracle, which AsmEvo does not use. Profiling in v1 is static (`asm_profile.sh`); linex/metrix/rocprofv3/roofline scripts referenced below are not shipped. Long-form `docs/…` and `isa/…` references point to PerfSkills `asm-workflow/` and are not vendored.

# Rebuild `.s` → loadable `.co` (rebuild route)

The patch route (`co2s patch`) swaps only `.text` and reuses the reference
KD/metadata verbatim — correct ONLY for resource-neutral, size-non-increasing
edits. The moment a transform changes register/LDS/scratch usage or grows the
code, verbatim reuse is wrong: too-small a declaration → undeclared registers
overlap (silent wrong values); a stale-but-too-large declaration → you lose the
occupancy you were trying to gain. The rebuild route fixes this by regenerating
the declaration layer **from the new `.text`**, freezing only the true ABI.

**Harness wiring (as-built):** the harness auto-selects the rebuild route whenever
your edit changes the declaration layer (regen'd register counts differ from the
reference, or you edited an LDS/scratch/enable-bit directive) — not only when `.text`
grows — and **runs `regen` before linking** to recompute the register-count fields
(`next_free_vgpr`/`next_free_sgpr`/`accum_offset` + `.vgpr/.sgpr/.agpr_count`) from
your new `.text`. So for a pure register/occupancy change you do **not** need to
hand-edit those counts. You still own the slots `regen` cannot derive and freezes —
**LDS `group_segment_fixed_size`, scratch `private_segment_fixed_size`, system/user
SGPR enable bits** — edit those directives yourself. Force the route explicitly with
`meta.route="rebuild"` (or `meta.force_rebuild`).

## True ABI vs resource accounting (what you may change)

| FREEZE — true ABI (host/loader contract) | REGENERATE — resource accounting (must match `.text`) |
|---|---|
| `.args` offset/size/kind/access, `.kernarg_segment_size` | `next_free_vgpr` / `.vgpr_count` |
| symbol names (`k`, `k.kd`) | `next_free_sgpr` / `.sgpr_count` |
| `.reqd_workgroup_size`, wavefront size | `accum_offset` / `.agpr_count` |
| launch semantics | `group_segment_fixed_size` (LDS), `private_segment_fixed_size` (scratch) |
| | system SGPR/VGPR enable bits (only if newly used) |

Knowledge basis: `asm-workflow/docs/03_declaration_layer/06_instr_kd_coupling.md`,
`asm-workflow/docs/05_consistency_and_runnable/01_static_consistency_rules.md`,
`asm-workflow/docs/08_isa_quickref.md` §6.

## Procedure

1. **Scan `.text`** for the resource facts the declaration must cover:
   - highest `vN` → `next_free_vgpr ≥ N+1`; highest `sN` (+reserve) → SGPR count;
     highest `aN` → AGPR count and a valid `accum_offset`.
   - max `ds_*` offset → `group_segment_fixed_size` must cover it.
   - any `scratch_*`/spill → `private_segment_fixed_size > 0` + `flat_scratch_init`.
   - new implicit-input reads (workitem_id_y/z, workgroup_id_*) → matching enable bits.
2. **Recompute KD fields** keeping `accum_offset` consistent
   (`next_free_vgpr = accum_offset + num_agprs`), and **mirror** the readable
   counts in the metadata note (`.vgpr_count`/`.sgpr_count`/`.agpr_count`/
   `.group_segment_fixed_size`). Do NOT touch `.args` / symbol names / launch fields.
3. **Static consistency check** (`asm-workflow/docs/08_isa_quickref.md` §6): every instruction
   fact ⊆ its declaration requirement. Fail fast here (no GPU needed) before
   spending a run.
4. **Assemble + link** to a loadable `.co`:
   ```bash
   llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=$ARCH -filetype=obj kernel.s -o kernel.o
   ld.lld -shared kernel.o -o candidate.co
   ```
5. **Differential-verify** against the original `.co` (oracle): same inputs + same
   launch spec, `cos_sim` ≥ threshold (see `asm-optimization`).

## Two ways to get a correct declaration layer in the `.s`

- **Author it in the `.s`**: write the `.amdhsa_kernel` directives (the assembler
  computes the granulated KD) and the `.amdgpu_metadata` block. `llvm-mc` is the
  source of truth — keep the `.args`/symbol/launch fields byte-identical to the
  reference (recover them with `python -m co2s recover --full`).
- **Regenerate programmatically**: derive the resource fields from a `.text` scan
  and patch the directive/metadata block — this is what the vendored `regen` /
  `rebuildloop` backend does. Cross-check with `python -m co2s inspect`.

## Hard guards (silent-bug avoidance)

- `next_free_vgpr == accum_offset` → 0 AGPRs → MFMA output vanishes (all-zeros).
- VGPRs ≥ `accum_offset` alias AGPRs — never use them as scratch.
- Bumping LDS without updating `group_segment_fixed_size` → out-of-bounds / cross-talk.
- Adding spill without `flat_scratch_init` → fault.
- Never change `.args` / `.kernarg_segment_size` / symbol names — that breaks the
  host's ability to launch (ABI), which is the one thing both routes must preserve.

## When NOT to use the rebuild route

If the edit is resource-neutral and does not grow `.text` (pure scheduling,
waitcnt tightening, NOP trimming, in-budget remap), stay on the **patch route**
(`co2s patch`) — it is faster and cannot accidentally desync the declaration layer.
