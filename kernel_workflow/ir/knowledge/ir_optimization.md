# IR optimization — where real IR-tier wins come from

Editing IR sits between editing source (coarse, the compiler re-decides everything) and
editing asm (surgical, but you own every register/waitcnt). The IR tier is the sweet
spot for **lowering decisions the compiler makes conservatively**: numeric contracts,
vectorization, pipelining, and (Triton) layout/occupancy — while still letting the
backend (`llc` / Triton's AMDGPU pipeline) regenerate the descriptor, register
allocation, and scheduling for you.

## The two routes

1. **Numeric / arithmetic route (LLVM-IR, HIP)** — the highest-yield, like the asm
   `v_rcp_f32` story one tier up:
   - `fdiv` → `@llvm.amdgcn.rcp.f32` + reciprocal multiply (replace a ~20-cycle divide
     with a fast reciprocal when the kernel's accuracy budget allows).
   - `fmul`+`fadd` → `@llvm.fmuladd.f32` (single rounding, one MAC).
   - `exp`/`log`/`pow` → `@llvm.amdgcn.exp2`/`log2` compositions.
   - These are *legal only under fast-math intent you assert*, which is exactly why the
     stock `-O3` build left them as IEEE ops — so they are real, oracle-gated headroom.

2. **Data-movement / occupancy route**:
   - **Vectorize** memory and math: scalar `load`/`store`/`fadd` → `<4 x float>` packed
     ops → wider `global_load_dwordx4` / `v_pk_*` at the ISA tier (fewer instructions,
     better coalescing).
   - **Pipeline / unroll**: `!llvm.loop` metadata (HIP) or `num-stages` (Triton) to hide
     global-load latency behind compute.
   - **Layout (Triton)**: kill `convert_layout` round-trips that bounce tensors through
     LDS; keep one layout from load → compute → store.
   - **Occupancy (Triton)**: `num-warps` / LDS (`local_alloc`) trade-offs; on dot-heavy
     kernels, force an MFMA layout so `tt.dot` lowers to `v_mfma_*`.

## Layout/pipeline/scheduling are separate levers

The measured `gfx950-gluon-tutorials` progression adds an important discipline:

- A shared layout is judged by bank conflicts, base VGPR count, LDS footprint
  and generated address overhead—not by one `ds_read` in isolation.
- Pipeline depth hides latency by creating independent future work.
- Final scheduling controls whether independent MFMA/LDS/VMEM streams actually
  co-execute. A deeper pipeline whose generated ASM still clusters all memory
  operations may add registers without improving utilization.

After a layout or pipeline edit, inspect `candidate.s`: count consecutive LDS/
VMEM operations, MFMA spacing, accumulator copies, scratch and resource deltas.
If the backend erases the intended schedule, restructure the IR into smaller
regions or route final instruction placement to ASM.

Read `ir_skill.md` and
`layout_pipeline_scheduling.md`. Tutorial cycle/layout/plugin
details are gfx950 references and must pass the gfx942 transfer gate.

## Universal rules
- **Profile-guided, one lever at a time.** Cosmetic IR churn is a no-op — the backend
  re-canonicalizes SSA naming and independent-instruction order.
- **Correctness is the gate.** Every speedup is invalid until the oracle says `OK`
  (differential vs `ref.co` for HIP; the source `@jit` reference for Triton).
- **Verify the lever survived lowering** by reading `candidate.s`. If the marker you
  intended isn't in the AMDGCN, the edit didn't take — revert it.
- **Coarser but safer than asm**: because `llc`/Triton re-emit the kernel descriptor and
  register allocation, you don't hand-maintain VGPR/SGPR counts or `s_waitcnt` — an
  invalid edit fails the *build*, not silently mis-executes.

## Cheat sheet
| Symptom (profile) | IR edit | Expect in candidate.s |
|---|---|---|
| `v_rcp`/divide stalls, `fdiv_count>0` | rcp + reciprocal mul | `v_rcp_f32` |
| `vmcnt` waits, scalar loads | `<4 x float>` packing | `global_load_dwordx4` |
| latency-bound loop | `!llvm.loop` / `num-stages++` | interleaved loads/compute |
| Triton LDS bounce | drop `convert_layout` | fewer `ds_read`/`ds_write` |
| dot not using matrix cores | `#mma` layout | `v_mfma_*` |
| spill (`spill_bytes>0`) | cut live state / lower unroll | `ScratchSize: 0` |
