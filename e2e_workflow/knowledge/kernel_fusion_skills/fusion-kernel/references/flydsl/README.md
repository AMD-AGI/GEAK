# FlyDSL kernel authoring, fusion and optimization

For the fusion-kernel skill (`../../SKILL.md`) when a fused kernel, or a member tuned before fusing, is written in
FlyDSL: a Python DSL + MLIR stack (Fly dialect → ROCDL → LLVM → HSACO, JIT in seconds) with explicit layouts,
thread → value mapping, LDS, copy/MMA atoms and scheduling hints. Source: ROCm/FlyDSL (`docs/`,
`.claude/skills/*`, `kernels/*`). The API evolves: check every name against the installed `flydsl`.

## When to use

| Choose | When |
|---|---|
| **FlyDSL** | Needs an exact MFMA/WMMA atom, LDS layout/swizzle, OOB-checked buffer loads, cross-lane shuffles, scheduling hints, a resident/persistent design; or a FlyDSL reference kernel exists for the op family. |
| **Triton** | Block-level elementwise/reduction fusion Triton expresses directly, already near the memory roofline. |
| **HIP / CK / aiter** | Production already uses a tuned library kernel and the change is a configuration of it. |

Measurement decides.

## Rules

1. Correct on every served shape (edge widths, tails) before tuning; compare at the region boundary.
2. Deployed regime: shapes, dtypes (fp8 is `e4m3fnuz` on gfx942, `e4m3fn` on gfx950), arch, graph capture.
3. Graph-capture safe: current torch stream, no host sync, no `.item()`, no Python branch on a GPU value, no
   allocation in the captured region.
4. Benchmark a compiled handle: every `@flyc.jit` call retraces before the cache lookup, so use
   `compiled = flyc.compile(launch, *args)` then `compiled(...)`.
5. One knob per experiment, re-verify, re-measure. gfx950 noise ≈ ±14%: 60–80 iterations, median of 7 runs.

## Procedure

1. Arch: `gfx942` (MI300X, LDS 64 KB), `gfx950` (MI350/MI355X, LDS 160 KB), `gfx1250` (wave32, LDS 320 KB, TDM async
   copy), `gfx1201` (RDNA4, LDS 64 KB). gfx9xx waves are 64 lanes.
2. Class: elementwise, reduction (norm, softmax), tiled copy, GEMM, attention, fused.
3. Start from the nearest reference kernel (below); never write GEMM/attention/MoE from scratch when one exists.
4. Skeleton: `@flyc.kernel` + `@flyc.jit` launcher; compile-time `fx.Constexpr[int]`, runtime `fx.Int32`; keep M
   runtime so one kernel serves every batch.
5. Test vs native on every served shape, fresh random inputs, then graph replay.
6. Profile, then tune (`tuning.md`). 7. Integrate via the overlay with a stock fallback.

## Reference kernels (ROCm/FlyDSL `kernels/`)

| Need | Start from |
|---|---|
| RMSNorm / LayerNorm, fused residual add, fused int8 quant | `kernels/norm/rmsnorm_kernel.py`, `layernorm_kernel.py` |
| Softmax | `kernels/norm/softmax_kernel.py` |
| QK RMSNorm + RoPE (+ fp8 group quant) | `kernels/attention/qk_norm_rope_quant.py` |
| RoPE + paged KV-cache write (+ fp8) | `kernels/attention/fused_rope_cache_kernel.py` |
| FP8/INT8/INT4/BF16/FP4 GEMM, fused epilogues | `kernels/gemm/` (preshuffle GEMM), `examples/04-preshuffle_gemm.py` |
| MoE GEMM and reduce | `kernels/moe/` |
| Paged / flash / MLA / SWA attention | `kernels/attention/pa_*.py`, `flash_attn_*.py`, `mla_fwd_decode*.py`, `swa_gfx950.py` |
| All-reduce, comm | `kernels/comm/`, `kernels/monokernel/symmetric_allreduce.py` |
| L3 MegaKernel (MoE + dispatch/combine) | `kernels/mega_moe/`, `kernels/mega_moe_tp/` |
| L4 MonoKernel (resident decoder layer) | `kernels/monokernel/` (README, `glm/`, `k3/`) |
| Shared helpers (buffer ops, DPP, layouts) | `kernels/common/` |
| Teaching examples | `examples/01-vectorAdd.py`, `02-tiledCopy.py`, `03-tiledMma.py` |

GEAK cards: `perf_knowledge/operators/*/backends/flydsl.md` (rmsnorm, gemm_epilogue_fused, grouped_gemm_moe,
layout_shuffle, mla_attention).

## Files

- `api.md`: API cheat sheet. `fusion-recipes.md`: fused-kernel patterns. `tuning.md`: knobs and profiling loop
  (GEMM hot-loop targets: MFMA ≥ 40%, VGPRs ≤ 256, no spill, swizzled LDS). `debugging.md`: symptoms; first step
  always clear the cache (`rm -rf ~/.flydsl /tmp/flydsl*` or `FLYDSL_RUNTIME_ENABLE_CACHE=0`).
