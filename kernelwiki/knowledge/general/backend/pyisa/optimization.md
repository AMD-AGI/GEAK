---
title: PyISA (`superasm`) — optimization levers and timing
kind: language
gens: [gfx942, gfx950]
regimes: [both]
status: emerging
updated: 2026-12-21
sources:
  - https://github.com/ROCm/superassembler (tag rel-v0.0.5; AGENTS.md, samples/, tests/test_hazards.py)
  - GEAK PyISA_kernel_workflow knowledge cards (pitfalls, patterns, knobs, 2026-11)
  - GEAK PyISA_kernel_workflow docs/multilang_to_pyisa_summary.md, docs/multilang_validation_report.md
---

# PyISA — optimization

Authoring basics: [overview.md](overview.md). Every lever below is a prior from GEAK workflow runs on MI300X (gfx942)
unless marked otherwise; your benchmark decides.

## Loop
1. Freeze the denominator: the **original source kernel** measured by the task's timer. A PyISA-vs-PyISA-seed speedup
   is not a result.
2. Measure, pick one coherent direction, edit the builder, rebuild (never edit the `.co` or `.s`), re-run the
   oracle, then time. Many unrelated micro-edits in one round cannot be attributed.
3. Keep the instruction stream readable: build-time Python parameters (tile, rows per wave, unroll) instead of
   copy-pasted variants. A build-time specialization needs a host-side check that **raises** when its precondition
   does not hold.

## Levers, roughly in the order they paid off

| Lever | What to do | Notes |
|---|---|---|
| Memory instruction width | `buffer_load_dwordx4` / `global_load_dwordx4`, full 64-B lines per lane group | The first win on most small kernels; see [vectorization_and_coalescing](../../optimization/vectorization_and_coalescing.md) |
| Buffer vs global loads | Buffer (V# from `mubuf_host` / `ld_srsrc`) when tails need bounds: out-of-range dwords read 0, stores drop | On gfx942 a `dwordx4` straddling `num_records` returns the in-range dwords and zeros the rest; raw `global_load` has no guard, mask with EXEC instead |
| Grid and workgroup shape | One wave per row up to a few thousand elements; several rows per wave/workgroup for tiny rows; one workgroup per row only for very long rows | Small kernels (2–25 µs) are near the launch floor (an empty kernel was ~1.5–2 µs under CUDA-graph timing); fewer, fatter workgroups win. See [wave_and_grid_sizing](../../optimization/wave_and_grid_sizing.md) |
| Wave reductions without LDS | DPP inside a 16-lane row, then `row_bcast:15`/`row_bcast:31` across rows, `v_readlane_b32` lane 63 for a scalar; `ds_swizzle_b32`/`ds_bpermute_b32` for arbitrary lane maps; 16-lane max with `row_ror:8/4/2/1` leaves the result in every lane | Each DPP needs 2 wait states after the VALU that wrote its source; `ds_*` needs a nonzero LDS size and an `lgkmcnt` wait |
| Cross-wave reduction | LDS partials + one `s_barrier`, then one wave finishes | Avoid serial wave-by-wave chains |
| `s_waitcnt` placement | Issue all independent loads, then wait with the largest legal `vmcnt(N)`; prefetch the next iteration before computing the current one | One `vmcnt` counter covers loads and stores in issue order: a wait for a load also waits for older stores, so a store burst at tile end stalls the next tile's first wait |
| Occupancy | Keep the highest used VGPR index low: reuse a region once dead, allocate with `vgpr_alloc()` and free, avoid bases such as `v[128 + i]` | The descriptor's VGPR count is set by the highest index; one GEAK kernel went from 3 to 8 waves/SIMD by packing (−3 % on the largest case, neutral on small grids). Only grids larger than one full wave of the GPU gain. [occupancy_and_registers](../../optimization/occupancy_and_registers.md) |
| MFMA chains | Interleave ≥ 3 independent accumulators so back-to-back MFMAs need no `s_nop`; small `v_mfma_f32_4x4x4*` blocks as the dot engine for skinny GEMM (N ≤ 4) beat a VALU dot | Wait states for MFMA results: [verification.md](verification.md) |
| Cheaper math | `v_rcp_f32`, fast division, `v_exp_f32` | Only when the oracle's tolerance allows. Multiply-by-reciprocal flipped fp8 codes in a quant kernel; keep the exact path unless an exhaustive check over the real input domain proves equality |
| Kernarg preload / scalar setup | Load all kernargs with one or two `s_load_dwordx*`, one `lgkmcnt(0)` | Hide the scalar-load latency behind address math |
| XCD-aware mapping | `lw = (wg % 8) * (G / 8) + wg / 8` makes consecutive logical tiles share an XCD's L2 (dispatch is round-robin over 8 XCDs) | [xcd_l2_locality](../../optimization/xcd_l2_locality.md) |
| Cross-workgroup publish (split-K, stream-K) | Device-scope (`sc1`) stores/loads on the shared data, a flag with `sc0 sc1` | `buffer_wbl2 sc1` / `buffer_inv sc1` act on the whole XCD L2 and serialize the GPU |
| Store cache policy | Try `sc0 sc1` / `sc1` write-through stores; measure `nt` separately | On graph-replayed bandwidth kernels write-through helped and `nt` was slower because outputs stay resident across replays; gains near noise did not always reproduce |

DPP reduction step as emitted by `superasm` (checked to assemble for gfx942):
```python
I.s_nop(1)                                   # VMEM/VALU write -> DPP read: 2 wait states
for sh in (1, 2, 4, 8):
    I.v_add_f32_dpp(acc, acc, acc, row_shr=sh, bound_ctrl=1); I.s_nop(1)
I.v_add_f32_dpp(acc, acc, acc, row_bcast=15, row_mask=0xA); I.s_nop(1)
I.v_add_f32_dpp(acc, acc, acc, row_bcast=31, row_mask=0xC); I.s_nop(1)
I.v_readlane_b32(total, acc, 63)             # wave sum in an SGPR
```

## Resource evidence
`superasm.experimental.kernel_tracker.KernelTracker` (with `LDSConfig.cdna3()`/`.cdna4()` and
`VMemConfig.cdna3()`/`.cdna4()`) records register and LDS allocation per kernel line to a JSONL trace
(`publish_to_viewer=False`, `jsonl_trace_path=...`); see upstream `samples/cdna4/resource_tracking.py`. Use it for
before/after occupancy claims; the API is experimental.

## Timing pitfalls
- **Device time vs host time.** GEAK's primary metric was CUDA-graph device time (100 launches, ABAB rounds, median).
  A Python ctypes launcher costs about 17–18 µs per call against 12–15 µs for a torch HIP extension, so under an
  event-per-launch timer two kernels that were 1.6–2.3× faster in device time read 0.9–1.0×
  (docs/multilang_to_pyisa_summary.md). Pre-pack kernarg bytes and cache grids if host time counts; see
  [geak_wrapper_optimization](../../optimization/geak_wrapper_optimization.md).
- **Null-stream sources.** HIP extensions launching on stream 0 are silently dropped from a graph capture; such
  tasks time both sides with the profiler's kernel time. The PyISA side must still launch on the current stream.
- **Cache residency.** Replaying the same few hundred MB lets Infinity Cache serve it; tune bandwidth kernels on the
  largest case.
- **Clocks.** Under the MI300X power cap a kernel timed right after a hot one runs at lower clocks; compare within
  one process, alternate ABAB, short bursts. [benchmarking_methodology](../../profile_bottleneck/benchmarking_methodology.md).
- **In-kernel probes.** `s_memrealtime` (100 MHz) and `s_memtime` give cycle counts (`StdLib.memrealtime_region`
  wraps a region); with 2 waves/SIMD and no barriers one wave's timestamps undercount.
- `superasm.rtc.hip_utils.bench(callable, warmup, rounds)` times with HIP events per round; fine for quick A/B, but
  the task's timer is the one that counts.

## Reported outcomes (GEAK, MI300X, n = 1 run each, not reproduced here)
Device-time speedups over the frozen source: layer norm (HIP) ×1.63, skinny GEMM wvSplitK (HIP) ×2.07, MXFP4
silu-and-mul (FlyDSL) ×1.17, causal conv1d update (Gluon) ×1.56, top-k softmax (AITER `.co`) ×1.39, fp8 per-token-group
quant (Triton) ×5.26, bf16 GEMM a16w16 (Triton) ×3.11 (docs/multilang_to_pyisa_summary.md,
docs/multilang_validation_report.md). Named sources of the gains: DPP reductions, fast division where allowed,
split-row decomposition, shape dispatch, kernarg preload and XCD-aware split-K.
