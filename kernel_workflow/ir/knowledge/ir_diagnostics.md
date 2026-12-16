# IR diagnostics — signal → IR-edit decision tree

The point of profiling at the IR tier is to turn a vague "it's slow" into a **specific
edit on `kernel.ir`**. In GEAK there is no runtime profiler: read the static `ir_probe` vector, `ir_static_feedback.json`
and `asm_static_profile.py` on `ref.s` / `candidate.s` (see `roles/ir/ir_profile.md`), then walk the tree below.

## Decision tree

```
START: static profile of <workspace> (ir_probe + asm_static_profile.py)
│
├─ Hot ISA dominated by v_rcp_f32 / v_div / long FP chains?
│    └─ PROFILE_IR fdiv_count > 0  (LLVM)         -> LEVER A: strength-reduce division
│                                                    fdiv -> @llvm.amdgcn.rcp.f32 + reciprocal mul
│                                                    (or contract a*b+c -> @llvm.fmuladd)
│
├─ Hot ISA dominated by global_load / vmcnt waits (memory latency)?
│    ├─ PROFILE_IR max_vector_width is null/1     -> LEVER B: vectorize memory
│    │                                               scalar load/store -> <4 x float> packed
│    └─ PROFILE_IR has_loop_md == False           -> LEVER C: software-pipeline the loop
│                                                    add !llvm.loop unroll/pipeline metadata
│
├─ (Triton) PROFILE_IR convert_layout > 1 with high ds_read/ds_write?
│    └─ LEVER D: remove the LDS round-trip — choose a layout that avoids the bounce
│       (often: keep the blocked layout the dot/store wants, drop the convert)
│
├─ (Triton) LDS reads have bank stalls or poor steady-state spacing?
│    └─ LEVER D2: compare raw/swizzle/padding at tensor level:
│       bank conflicts + base VGPRs + LDS footprint + offset/address overhead
│
├─ (Triton) low occupancy / few waves in flight?
│    ├─ PROFILE_IR num_warps small               -> LEVER E: raise num-warps (more parallelism)
│    └─ PROFILE_IR num_stages == 1               -> LEVER F: deepen the pipeline (num-stages++)
│                                                    then confirm loads moved early in candidate.s
│
├─ candidate.s has independent MFMA and memory streams but emits each as a cluster?
│    └─ LEVER F2: split the loop into smaller pipeline regions / use a compatible
│       scheduler hook; if IR cannot preserve it, route final interleaving to ASM
│
├─ PROFILE_IR spill_bytes > 0 (scratch / register pressure)?
│    └─ LEVER G: cut live state — narrower types, fewer temporaries, lower unroll;
│       (Triton) sometimes LOWER num-stages to relieve pressure
│
├─ PROFILE_IR lds_bytes high + ds bank-conflict stalls?
│    └─ LEVER H: pad/reshape the LDS allocation (local_alloc) to break conflicts
│
└─ mma_used == False on a dot-heavy kernel?
     └─ LEVER I: (Triton) select an MFMA layout so tt.dot lowers to v_mfma
```

## Levers (each maps to a concrete `kernel.ir` edit)

| Lever | Tier | Edit | Why the compiler didn't do it |
|------|------|------|-------------------------------|
| A division | LLVM | `fdiv` → `call @llvm.amdgcn.rcp.f32` + `fmul` | IEEE accuracy: only legal under fast-math you assert |
| A fma | LLVM | `fmul`+`fadd` → `@llvm.fmuladd.f32` | rounding contraction needs explicit intent |
| B vectorize | LLVM | scalar `load/store` → `<4 x T>` typed | aliasing/alignment the compiler can't prove |
| C pipeline | LLVM | add `!llvm.loop !{… !"llvm.loop.unroll.enable"}` | trip-count/cost heuristics |
| D layout | TTGIR | drop a `ttg.convert_layout`, propagate one layout | conservative layout assignment |
| D2 LDS layout | TTGIR | choose padded/swizzled shared layout | no target bank/footprint model at that tier |
| E warps | TTGIR | `ttg.num-warps = N` | default occupancy heuristic |
| F stages | TTGIR | `num-stages = N` | default pipeline depth |
| F2 schedule regions | TTGIR/LLVM | make MFMA/memory regions independent and bounded | backend clustering heuristic |
| G spill | LLVM/TTGIR | narrow types / fewer temporaries / lower unroll | scheduler chose throughput over pressure |
| H LDS | TTGIR | pad `local_alloc` shape | no bank-conflict model at that tier |
| I MFMA | TTGIR | `#mma` layout on the dot | layout legality / shape constraints |

## Always
- **Oracle first**: the only oracle is the kerncap capture replayed by the generated-persistent
  harness (`ir_verify.sh`); `GEAK_RESULT_CORRECTNESS_BACKEND` must be `generated-persistent`.
- **One lever per candidate**, then CORRECTNESS → BENCHMARK → keep/revert.
- Confirm the lever survived lowering: read `candidate.s` (the lowered AMDGCN) — e.g.
  Lever A should show `v_rcp_f32`, Lever B wider `global_load_dwordx4`, Lever I `v_mfma_*`.
- For D2/F/F2, also inspect maximum consecutive `ds_read*`/`buffer_load*`, MFMAs
  between memory operations, `v_accvgpr_*` copies, scratch and LDS/VGPR deltas.
- Read `layout_pipeline_scheduling.md` and its gfx942/gfx950 gate
  before using tutorial-derived shared layouts, issue ratios or compiler plugins.
- If a lever doesn't move the hot window, revert it; IR churn the backend re-folds is a no-op.
