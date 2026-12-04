# Debugging FlyDSL kernels

## Always first

1. Clear caches: `rm -rf ~/.flydsl /tmp/flydsl*` or `FLYDSL_RUNTIME_ENABLE_CACHE=0`; `build_fn.cache_clear()` on any
   `functools.lru_cache` builder.
2. Restart Python after editing a helper or rebuilding FlyDSL.
3. Dump: `FLYDSL_DUMP_IR=1`, `FLYDSL_DEBUG_AST_DIFF=1`.

## Symptoms

| Symptom | Likely cause |
|---|---|
| All NaN | `-inf - (-inf)` in softmax, divide by zero, uninitialized buffer, fp8 `e4m3fnuz` -0 (clamp tiny negatives to +0) |
| All zeros | Wrong output address/stride, output never written, wrong partition slot |
| > 50% mismatch | Layout or grid mismatch (grid smaller than the work), wrong thread-value mapping |
| 1–5% mismatch | Scale granularity (per-row vs per-tensor), scale applied twice, fp8 rounding |
| Compile error | Type mismatch, loop-carried state type, `range` vs `range_constexpr`, variable defined only in a branch |
| `Mismatched ranks in intTupleZip2By` | Build fragments from `thr_mma.partition_*`, not wrong `make_fragment_A/B/C` args |
| `coordinate leaf 0 must be i32` | gfx1250 TDM: byte offset passed where a tile index is expected |
| SSA dominance error in an epilogue | LDS view created inside a loop: create views at the kernel top |
| `init=` ignored, loop unrolled | Python-int loop bounds: use `fx.Int64(...)` |
| Hang | Infinite loop (`step = 0`, unsigned `stop < start`), barrier not reached by all threads, OOB, TDM warp layout ≠ `num_warps` |
| OOB fault on gfx950 | Masked store of scales: use a runtime `if` (scf.if) |

## Numerical mismatch workflow

Clear caches → all-ones inputs (pass ⇒ data-dependent bug) → smallest config (one partition/block/wave) → host
prints (shapes, strides, NaN/inf counts, min/max; sentinel-fill outputs, e.g. -999) → compare intermediates one at
a time → hand-trace tid 0 addresses, check MFMA operand order (LHS → M, RHS → N) → `fx.printf` under
`if lane == c0:`. Tolerance: ~0.03 max error for fp8 vs bf16 reference; bf16 elementwise within bf16 ulps.

## GPU recovery

`amd-smi monitor`; `sudo amd-smi reset -G -g <index>` only on a GPU you own; in a shared run report the hang.
