---
name: ir-optimization
description: >
  Optimizes captured AMD GPU LLVM IR or Triton TTGIR (`kernel.ir`, `.ll`,
  `.ttgir`) through numeric, vectorization, layout, pipeline, occupancy and
  scheduling levers. Use for AVO/Team IR-edit runs, when IR profiling reports
  convert-layout traffic, missing MFMA, spills, scalar memory, shallow
  pipelines, or when verifying that an IR edit survives lowering to AMDGCN.
---

# AMD GPU IR optimization

Load this skill when the editable artifact is `kernel.ir` rather than source or
hand-written assembly. The workflow recompiles every candidate and regenerates
its descriptor/register allocation. Correctness and benchmark commands in the
COMMANDMENT remain authoritative.

## Non-negotiable loop

1. Confirm the oracle: the kerncap capture on the generated-persistent harness (`ir_verify.sh`); nothing else counts.
2. Profile baseline IR and the lowered `candidate.s`.
3. Make one semantic lever change.
4. Build and run correctness.
5. Verify the intended ISA marker survived lowering.
6. Run the COMMANDMENT benchmark; retain only a fresh measured win.

Do not spend iterations renaming SSA values or reordering operations the backend
will canonicalize. A large speedup without matching work in `candidate.s` is a
wrong-code or dropped-work signal.

## Choose the correct tier

### HIP LLVM IR

Use when the compiler was conservative about a contract you can safely assert:

- strength-reduce division or transcendental sequences when accuracy permits,
- contract arithmetic under explicit fast-math intent,
- vectorize aligned/alias-safe loads and stores,
- add loop unroll/pipeline metadata,
- reduce live ranges, spills or redundant address calculations.

Preserve target triple, data layout, address spaces, calling convention, kernel
attributes and ABI.

### Triton TTGIR

Use for block-level lowering decisions:

- eliminate `convert_layout` LDS round-trips,
- choose dot-compatible blocked/MFMA layouts,
- evaluate raw, swizzled and padded shared layouts,
- tune `num-warps` and `num-stages` as an occupancy/pipeline trade-off,
- reduce `local_alloc` footprint and live tiles,
- structure global/local prefetch so memory and MFMA streams become independent.

Read `layout_pipeline_scheduling.md` before changing shared
layouts, pipeline depth or scheduling structure.

### Route to ASM instead

Use ASM when the desired change is purely final instruction placement,
`s_waitcnt`, NOP/hazard repair, `s_setprio`, or an amdgcnas-style peephole and
cannot be represented stably in IR. Use source when tile shapes/control flow are
compile-time constants absent from captured IR.

## Signal → action routing

- `convert_layout` plus heavy `ds_read`/`ds_write`:
  choose a layout that survives load→dot→store without an LDS bounce.
- Bank-conflict stalls or poor `ds_read` spacing:
  compare raw/swizzle/padding by conflict degree, base VGPR count, LDS bytes and
  offset reach.
- `num_stages=1` with load latency:
  add global prefetch depth; do not assume stage count alone interleaves ASM.
- Independent MFMA and memory streams remain clustered in `candidate.s`:
  restructure regions or use a target-compatible scheduler hook; otherwise
  route final interleaving to ASM.
- `mma_used=false` on a dot-heavy kernel:
  select a legal target-architecture MFMA layout.
- Scratch or copy storms:
  lower stage/unroll depth, slice live tiles, or revise accumulator placement.
- Low MFMA efficiency in attention:
  inspect whether independent VALU/softmax work can occupy MFMA latency shadows
  without extending critical dependencies.

## Evidence required

For each candidate record:

- the changed IR construct,
- the expected AMDGCN marker,
- whether that marker appears in `candidate.s`,
- VGPR/AGPR/scratch/LDS deltas,
- correctness result,
- fresh measured speedup and variance/protocol.

Thread traces and MFMA efficiency diagnose scheduling; they do not replace
paired end-to-end evidence.

## Architecture gate

The local `gfx950-gluon-tutorials` corpus is a high-value reference, not a gfx942
recipe book. Read `gfx942_gfx950_gates.md` before importing its
layouts, cycles, plugins or launch parameters.

In particular, gfx942 has 32 LDS banks and 64 KiB LDS/CU, while gfx950 has
64 banks and 160 KiB. The tutorial's `kWidth`, scaled-MFMA, `ds_read_tr`,
llirSched and amdgcnas assumptions are not portable defaults.

## References

All under `kernel_workflow/ir/knowledge/`:
- `ir_diagnostics.md`, `ir_optimization.md`, `ir_foundations.md`, `ir_static_feedback_playbook.md`
- `layout_pipeline_scheduling.md`, `gfx942_gfx950_gates.md`
