---
title: superasm (ROCm Super Assembler) — authoring, translation and optimization
kind: language
gens: [gfx942, gfx950]
regimes: [both]
status: emerging
updated: 2026-12-21
sources:
  - https://github.com/ROCm/superassembler (tag rel-v0.0.5; README, AGENTS.md, samples/, tests/)
  - GEAK superasm translate and optimize validation runs on MI300X (2026-11); evidence in pitfalls.md
---

# superasm — authoring

What superasm (ROCm Super Assembler) is and how it is installed: [overview.md](overview.md). Correctness and
checks: [verification.md](verification.md). Procedure: [superasm_authoring skill](../../expert_recipes/skills/superasm_authoring/SKILL.md).

## Kernel skeleton (assembles for gfx942 with superasm 0.0.5)
```python
from superasm.gen.cdna3_isa import *            # gfx942; cdna4_isa / CDNA4 for gfx950
from superasm.std.gpr_allocator import sgpr_alloc, vgpr_alloc

WG = 256

@kernel(workgroup_size=WG, enable_tid=VGprWorkItemID.X, enable_bid=SGprWorkGroupID.X)
def scale_f32(func: Function):
    I = CDNA3(func)
    s, v = sgpr_alloc(), vgpr_alloc()
    kargptr = s.alloc(2, align=2); wg_id = s.alloc(); tid = v.alloc()   # ABI registers first
    x_srd, y_srd = s.alloc(4, align=4), s.alloc(4, align=4)
    alpha = s.alloc()
    func.ld_srsrc("x_srd", x_srd, kargptr)       # kernarg order = call order of ld_*/arg_*
    func.ld_srsrc("y_srd", y_srd, kargptr)
    func.ld_int32("alpha_bits", alpha, kargptr)
    I.s_waitcnt(lgkmcnt(0))
    base, off, val = s.alloc(), v.alloc(), v.alloc()
    I.s_mul_i32(base, wg_id, WG * 4)
    I.v_lshlrev_b32(off, 2, tid)
    I.buffer_load_dword(vdst=val, vaddr=off, srsrc=x_srd, soffset=base, offen=1)
    I.s_waitcnt(vmcnt(0))
    I.v_mul_f32(val, alpha, val)
    I.buffer_store_dword(vdata=val, vaddr=off, srsrc=y_srd, soffset=base, offen=1)
    I.s_endpgm()
```
- **Build without a GPU.** `kf = scale_f32()` returns a `KernelFile`; `str(kf)` is the assembly (write it as
  `<stem>.s` and run the checker on it). `superasm.rtc.build_utils.compile(kf, "scale_f32", arch="gfx942")` returns a
  `Program` whose `write_code_object(path)` writes the `.co`. `kf.kernels["scale_f32"].metadata` holds
  `kernarg_segment_size` and `args` (name/offset/size/kind) for a ctypes launcher.
- **Launch in process (mode a).** `module, fn = build_kernel_func(scale_f32, arch="gfx942", **build_params)`, then
  `fn(grid, block, mubuf_host(x_ptr, num_records=nbytes), mubuf_host(y_ptr, num_records=nbytes), ctypes.c_float(alpha), stream=...)`
  (`mubuf_host` from `superasm.std.cdna3.mubuf`). Build parameters go as keywords: the positional slots after the
  builder are `func_name`, `arch`, `optional_output`. From torch: `stream=hip.hipStream_t.fromObj(torch.cuda.current_stream().cuda_stream)`,
  pointers as `hip.hipDeviceptr_t.fromObj(t.data_ptr())` (`hip` from `superasm.rtc.hip_utils`).
- **Upstream samples.** `samples/cdna3/vector_add_*.py`, `hwreg.py` (`@kernel_ret`), `fmoe_block_scale_func.py`
  (large `@kernel`), `samples/cdna4/gemm_tile.py`.

## Rules that decide most first builds
- **ABI registers.** With `enable_bid=X` and `enable_tid=X`: `s[0:1]` = kernarg pointer, `s2` = workgroup id x,
  `v0` = thread id x. Allocate them first so the allocator does not hand them out. `blockDim`/`gridDim` are not in
  registers: bake them in at build time or pass them as kernargs. An SGPR the descriptor does not initialise reads
  garbage (checker `CS-USER-SGPR`).
- **Kernargs.** `arg_srsrc`/`ld_srsrc` = 16-byte buffer descriptor (V#) by value; `arg_ptr64`/`ld_ptr64` = 8-byte
  `global_buffer`; `ld_int32`/`ld_int64` = by value. Pointers sit at 8-byte offsets (`padBytes=`). Kernarg names
  that YAML reads as booleans (`y`, `n`, `yes`, `on`, ...) fail with "invalid HSA metadata" ([pitfall #13](pitfalls.md)).
- **Register budget.** Allocators default to 102 SGPR, 256 VGPR, 256 AGPR. The descriptor counts come from the
  **highest register index used**, not from what is live, so scattered hand-picked indices cost occupancy
  ([occupancy_and_registers](../../optimization/occupancy_and_registers.md)). Free temporaries with `with v.alloc() as t:`.
- **LDS.** `@kernel(lds_size=...)` or `func.set_lds_size(lds.max_allocated)` with `superasm.std.lds_allocator.LdsAllocator`;
  64 KB per workgroup on gfx942, 160 KB on gfx950. The size must cover every phase ([pitfall #25](pitfalls.md)). Any
  `ds_*` instruction, including `ds_swizzle_b32`/`ds_bpermute_b32` that touch no LDS memory, asserts at finalize when
  the kernel declares no LDS.
- **Register slices.** Generated register files slice inclusively (`v[4:5]` = two registers); a Python slice of an
  allocated array is exclusive ([pitfall #14](pitfalls.md)). 64-bit operands need even-aligned tuples (`align=2`).
- **Float mode.** `amdhsa_float_denorm_mode_32` defaults to 0 (flush); Triton and hipcc code objects use 3
  ([pitfall #15](pitfalls.md)).
- **Hazards and waits are yours.** Run the checker on every build; [verification.md](verification.md) has the numbers.
- **Wave64, workgroup size.** CDNA waves are 64 lanes; keep `workgroup_size` a multiple of 64 and 1-D unless the
  algorithm needs more. One wave per row is the default for rows up to a few thousand elements.

## Translating from HIP, Triton, FlyDSL, Gluon or a `.co`
Write the simplest correct kernel first, judged against the frozen source kernel through the task's oracle. Dump
the **source kernel's ISA** and copy its numeric recipe before optimizing:

| Source | Get its ISA | Watch for |
|---|---|---|
| HIP (torch extension) | `roc-obj -d` on the built extension `.so` | IEEE `/` and `sqrtf` are multi-instruction sequences, not bare `v_rcp_f32`/`v_sqrt_f32`; `-ffp-contract=fast` FMAs; null-stream launches |
| Triton / Gluon | the `.amdgcn` in the Triton cache, or `compiled.asm["amdgcn"]` | contraction to `v_fma_f32`, bf16 RNE conversion, masked loads; Gluon's `BlockedLayout` is the element-to-lane map to reproduce |
| FlyDSL | `FLYDSL_DUMP_IR=1` (cache off) final ISA | buffer loads with V# bounds (OOB reads 0), `exp2`/`rcp` map to `v_exp_f32`/`v_rcp_f32` |
| Hand-written `.co` | disassembly + host launch code; `python -m superasm_check check x.co` lists its own hazards and waits | kernarg layout from the notes, descriptor float mode, tie rules of selections; write structured code, never copy instruction bytes |

Map `__shfl_*` to DPP / `ds_swizzle_b32` / `ds_bpermute_b32` (edge lanes differ, see [verification.md](verification.md)),
`__syncthreads()` to `s_waitcnt` then `s_barrier`, dynamic shared memory to a static LDS size with a host check, and
host-side shape dispatch to one builder (or build parameter set) per path plus the same dispatch in the wrapper,
raising for shapes not covered. Ops that allocate their output map to an entry point that writes the caller's buffer.

## Optimization loop
1. Freeze the denominator: the **original source kernel** measured by the task's timer. A superasm-vs-superasm-seed
   speedup is not a result.
2. Measure, pick one coherent direction, edit the builder, rebuild (never edit the `.co` or `.s`), run the checker,
   re-run the oracle, then time. Many unrelated micro-edits in one round cannot be attributed.
3. Keep the instruction stream readable: build-time Python parameters (tile, rows per wave, unroll) instead of
   copy-pasted variants. A build-time specialization needs a host-side check that **raises** when its precondition
   does not hold.

## Levers, roughly in the order they paid off (GEAK runs on MI300X; priors, your benchmark decides)

| Lever | What to do | Notes |
|---|---|---|
| Memory instruction width | `buffer_load_dwordx4` / `global_load_dwordx4`, full 64-B lines per lane group | The first win on most small kernels; [vectorization_and_coalescing](../../optimization/vectorization_and_coalescing.md) |
| Buffer vs global loads | Buffer (V# from `mubuf_host` / `ld_srsrc`) when tails need bounds: out-of-range dwords read 0, stores drop | On gfx942 a `dwordx4` straddling `num_records` returns the in-range dwords and zeros the rest; raw `global_load` has no guard, mask with EXEC instead |
| Grid and workgroup shape | One wave per row up to a few thousand elements; several rows per wave/workgroup for tiny rows; one workgroup per row only for very long rows | Small kernels (2–25 µs) are near the launch floor (an empty kernel was ~1.5–2 µs under CUDA-graph timing); fewer, fatter workgroups win. [wave_and_grid_sizing](../../optimization/wave_and_grid_sizing.md) |
| Wave reductions without LDS | DPP inside a 16-lane row, then `row_bcast:15`/`row_bcast:31` across rows, `v_readlane_b32` lane 63 for a scalar; `ds_swizzle_b32`/`ds_bpermute_b32` for arbitrary lane maps | Each DPP needs 2 wait states after the VALU or load that wrote its source; `ds_*` needs a nonzero LDS size and an `lgkmcnt` wait |
| Cross-wave reduction | LDS partials + `s_waitcnt lgkmcnt(0)` + one `s_barrier`, then one wave finishes | Avoid serial wave-by-wave chains |
| `s_waitcnt` placement | Issue all independent loads, then wait with the largest legal `vmcnt(N)`; prefetch the next iteration before computing the current one | One `vmcnt` counter covers loads and stores in issue order; the checker's `WC-LOOSE` flags waits that are tighter than needed |
| Occupancy | Keep the highest used VGPR index low: reuse a region once dead, allocate with `vgpr_alloc()` and free, avoid bases such as `v[128 + i]` | One GEAK kernel went from 3 to 8 waves/SIMD by packing in the source (−3 % on the largest case, neutral on small grids). An automatic renumbering measured ×1.000; only grids larger than one full wave of the GPU gain |
| MFMA chains | Interleave ≥ 3 independent accumulators so back-to-back MFMAs need no `s_nop`; small `v_mfma_f32_4x4x4*` blocks as the dot engine for skinny GEMM (N ≤ 4) beat a VALU dot | A 2-pass MFMA accumulating into itself still needs 2 wait states ([verification.md](verification.md)) |
| Cheaper math | `v_rcp_f32`, fast division, `v_exp_f32` | Only when the oracle's tolerance allows ([pitfall #18](pitfalls.md)) |
| Kernarg preload / scalar setup | Load all kernargs with one or two `s_load_dwordx*`, one `lgkmcnt(0)` | Hide the scalar-load latency behind address math |
| XCD-aware mapping | `lw = (wg % 8) * (G / 8) + wg / 8` makes consecutive logical tiles share an XCD's L2 (dispatch is round-robin over 8 XCDs) | [xcd_l2_locality](../../optimization/xcd_l2_locality.md) |
| Cross-workgroup publish (split-K, stream-K) | Device-scope (`sc1`) stores/loads on the shared data, a flag with `sc0 sc1` | `buffer_wbl2 sc1` / `buffer_inv sc1` act on the whole XCD L2 ([pitfall #23](pitfalls.md)) |
| Store cache policy | Try `sc0 sc1` / `sc1` write-through stores; measure `nt` separately | On graph-replayed bandwidth kernels write-through helped and `nt` was slower because outputs stay resident across replays; gains near noise did not always reproduce |

DPP wave sum as emitted by superasm (assembles for gfx942; the checker reports 0 errors and 0 warnings on it):
```python
I.s_waitcnt(vmcnt(0)); I.s_nop(1)            # load / VALU write -> DPP src0: 2 wait states
for sh in (1, 2, 4, 8):
    I.v_add_f32_dpp(acc, acc, acc, row_shr=sh, bound_ctrl=1); I.s_nop(1)
I.v_add_f32_dpp(acc, acc, acc, row_bcast=15, row_mask=0xA); I.s_nop(1)
I.v_add_f32_dpp(acc, acc, acc, row_bcast=31, row_mask=0xC); I.s_nop(0)   # VALU -> v_readlane: 1
I.v_readlane_b32(total, acc, 63)             # wave sum in an SGPR
I.s_nop(1)                                   # VALU-written SGPR -> VALU reads it: 2 (spec; warn level)
```

## Resource evidence
`superasm.experimental.kernel_tracker.KernelTracker` (with `LDSConfig.cdna3()`/`.cdna4()` and
`VMemConfig.cdna3()`/`.cdna4()`) records register and LDS allocation per kernel line to a JSONL trace
(`publish_to_viewer=False`, `jsonl_trace_path=...`); see upstream `samples/cdna4/resource_tracking.py`. The checker's
`python -m superasm_check resources x.s` prints occupancy and the limiting resource. The tracker API is experimental.

## Timing pitfalls
- **Device time vs host time.** GEAK's primary metric was CUDA-graph device time (100 launches, ABAB rounds, median).
  A Python ctypes launcher costs about 17–18 µs per call against 12–15 µs for a torch HIP extension, so under an
  event-per-launch timer two kernels that were 1.6–2.3× faster in device time read 0.9–1.0×. Pre-pack kernarg bytes
  and cache grids if host time counts; see [geak_wrapper_optimization](../../optimization/geak_wrapper_optimization.md).
- **Null-stream sources.** HIP extensions launching on stream 0 are silently dropped from a graph capture; such
  tasks time both sides with the profiler's kernel time. The superasm side must still launch on the current stream.
- **Cache residency, clocks, in-kernel probes**: pitfalls [#19](pitfalls.md), [#22](pitfalls.md), [#24](pitfalls.md).
  `s_memrealtime` (100 MHz) and `s_memtime` give cycle counts (`superasm.std.cdna3.lib.StdLib.memrealtime_region` wraps a region).
- `superasm.rtc.hip_utils.bench(callable, warmup, rounds)` times with HIP events per round; fine for quick A/B, but
  the task's timer is the one that counts. [benchmarking_methodology](../../profile_bottleneck/benchmarking_methodology.md).
