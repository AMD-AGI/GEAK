# `regen` — rebuild-route declaration-layer regenerator

When a transform changes resource usage (or frees registers to lift occupancy),
the **patch route** no longer applies — the KD/metadata must be regenerated from
the new `.text` (asm_opt_agent.md §4). Per `kd_metadata_completion.md` §2 the
register-accounting fields are **deterministically derivable**, and this is the
rule-based deriver for them.

## What it does

1. Attribute instructions to their kernel and **scan the max `v`/`s`/`a` register
   index** (incl. `v[a:b]` ranges; vcc/exec/m0 etc. are naturally excluded).
2. Recompute `.amdhsa_next_free_vgpr` / `next_free_sgpr` / `accum_offset` and the
   metadata `.vgpr_count` / `.sgpr_count` / `.agpr_count`
   (`next_free_sgpr = max_s + 1`; metadata `sgpr_count = next_free_sgpr + 6`
   reserves on gfx942; `accum_offset = align_up(next_free_vgpr, 4)`).
3. **Freeze the true-ABI fields** (`.args`, `.kernarg_segment_size`, symbol names,
   `.reqd_workgroup_size`, wavefront) and the currently-undecidable ones
   (LDS / scratch) at their original values.

Then reassemble + relink (`llvm-mc` → `ld.lld`) to a self-consistent `.co`.

## Usage

```bash
cd design/src
# recompute resource fields from an edited .s
python3 -m regen rebuild edited.s -o rebuilt.s

# static consistency report (G2): declared vs scanned-used
python3 -m regen check edited.s
```

Typical rebuild route: `co2s recover --full` → edit `.text` → `regen rebuild` →
`llvm-mc` + `ld.lld` → `diffverify check` (G3).

## Validated (gfx942)

- **Invariance** (scanner correctness): `regen` on an unmodified recovered `.s`
  recomputes the same counts; reassembly is **KD byte-identical** (round-trip OK).
- **Tighten** (occupancy): an inflated baseline (`vgpr_count=64`) is regenerated
  down to the true `8`; the rebuilt `.co` is **G3-equivalent** (`cos=1.0`).
- **G2 under-declaration**: a `.s` with `next_free_vgpr` below actual usage is
  flagged as a silent bug.

## Limitations / next (the undecidable slots, → LLM)

- LDS (`group_segment_fixed_size`) when sized dynamically; scratch; system/user
  SGPR enable bits; `.args` offset/size/kind semantics. These are kept at their
  original values here and are the LLM-completion targets in
  `kd_metadata_completion.md` §3.
- Reserve constant (6) and granule are gfx942-specific.
