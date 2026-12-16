# IR layout, pipeline and scheduling playbook

This playbook distills transferable methods from the gfx950 Gluon optimization
journey. It is for choosing and validating IR changes; target-specific constants
must pass `gfx942_gfx950_gates.md`.

## Shared-layout decision

Evaluate a shared layout as a tensor-level contract, not one instruction:

1. **Bank conflicts** — infer from target traces/counters and steady-state
   `ds_read` issue spacing.
2. **Base VGPRs** — count address bases required across all reads of the tile.
3. **LDS footprint** — include padding and all pipeline buffers; recompute
   occupancy.
4. **Offset reach** — `ds_read` uses a 16-bit byte offset; large layouts may
   require additional base addresses.
5. **Lowering overhead** — inspect address VALU, `ds_bpermute`, layout
   conversions and register copies in `candidate.s`.

Candidate behavior:

- Raw/linear: minimal address overhead but may create bank conflicts.
- Swizzled: often removes conflicts with less padding, but can require more
  address work/base VGPRs.
- Padded: can preserve regular offsets and remove conflicts, but increases LDS.

On gfx942, 64 KiB LDS makes padding materially more expensive than on gfx950.
Never copy a tutorial padding tuple without recomputing the target mapping and
occupancy.

## Pipeline depth has two jobs

Keep latency hiding and throughput scheduling separate.

### Global prefetch

Use additional stages/double buffering to issue future global loads before their
consumers. Confirm:

- the loads move earlier in `candidate.s`,
- buffers do not alias,
- waits move consistently,
- added live state does not create spills or lose occupancy.

### Local prefetch

Read the next LDS tile while MFMA consumes the current tile. This creates
independent LDS and compute streams, but the backend may still emit them as two
clusters. A deeper pipeline without final interleaving can improve little while
raising registers.

### Validate the composition

After each IR edit inspect:

- memory operations per loop region,
- maximum consecutive `ds_read*` and `buffer_load*`,
- MFMA count between memory operations,
- `v_accvgpr_*` copy count at loop boundaries,
- VGPR/AGPR/scratch/LDS changes.

If memory and MFMA remain clustered, do not keep increasing `num_stages`.
Restructure the loop into smaller independent regions, use a compatible compiler
scheduling hook, or route final scheduling to ASM.

## Throughput-model diagnostic

The gfx950 tutorial measured approximately:

- one `ds_read_b128` per SIMD per 16 cycles at full-CU conflict-free load,
- one `buffer_load_dwordx4` per wave per 64 cycles in TCP steady state,
- therefore one 16-cycle MFMA between LDS reads and four between dwordx4 VMEM
  loads as useful initial interleaving ratios.

Use these ratios to recognize clustering and formulate a candidate, not as a
gfx942 truth. Target traces and paired timing decide.

## Register-budget feedback

Pipeline and schedule edits extend live ranges. A transform can improve local
MFMA spacing but lose globally through:

- more base VGPRs for a shared layout,
- AGPR↔VGPR copies around the loop/epilogue,
- scratch spills,
- occupancy crossing below the waves needed for latency hiding.

When this occurs, try one lever:

- lower stage depth,
- reduce unroll,
- slice M/N live tiles,
- select a different shared layout,
- alter accumulator placement only through a supported target/compiler option.

Do not enable `TRITON_FORCE_MFMA_AGPR` globally. Treat it as an ABI/version-gated
experiment and compare copy count, epilogue cost and occupancy.

## Attention and mixed compute

For dot + softmax/elementwise kernels, the scheduling objective is not simply
memory between MFMAs. Independent VALU can execute in MFMA latency shadows.
Confirm that:

- VALU does not lengthen the MFMA dependency chain,
- softmax reductions and LDS visibility remain correct,
- waits/fences stay outside compute clusters where possible,
- register pressure does not erase the overlap.

## Required validation

For every retained IR lever:

1. IR verifier/build passes.
2. Correctness oracle passes.
3. Expected ISA signature appears.
4. Resources remain acceptable.
5. Fresh benchmark improves; formal paired evidence is required for promotion.
