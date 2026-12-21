# Fused-kernel recipes in FlyDSL

Copy the named shipped kernel's structure rather than re-deriving it.

## 0. Rules for every fused kernel

1. **Region boundary**: list the crossing tensors (inputs, outputs, KV/cache slots, scales); everything else stays
   in registers/LDS (cross-thread via `gpu.shuffle_xor` / `ds_bpermute` or LDS, never HBM). Correctness is judged
   there only.
2. **Grid ownership**: grid from the outputs (one block per row, or per (head, token)); one writer per output
   element and cache slot; extra blocks (GQA) do only owned work behind a runtime `if`, never a divergent barrier.
3. **One pass**: load inputs once into registers (`in_local.append(vec)` in `range_constexpr`) and reuse after the
   reduction. Pack two reductions sharing a pass into `fx.coop.BlockReduce[fx.Float32x2, ...]`.
4. **Row ≤ 64 × VEC** elements: `fx.coop.warp_reduce`, no LDS, no barrier; larger: `BlockReduce` with LDS.
5. **Precision**: f32 compute, convert at the store; fold quant/dequant scales in f32; clamp before fp8 (`e4m3fnuz`
   encodes -0 as NaN). Keep native op order when bit-exactness is required; else document the tolerance.
6. **Stock fallback** outside the measured envelope (phase, M range, dtype, layout).
7. **Single kernel first, then fuse**: tune a member worth it first; the fused kernel must beat the tuned chain.

## 1. Residual add + RMSNorm (+ quant) — `kernels/norm/rmsnorm_kernel.py`

- Grid `(M, 1, 1)`, `block=(BLOCK_THREADS,)`; N ≤ 2048: multi-row kernel, a lane group of `THREADS_PER_ROW` per row,
  `fx.coop.warp_reduce(x, ADD, width=THREADS_PER_ROW)`.
- Loads: `make_buffer_tensor` + `logical_divide(row, make_layout(VEC_WIDTH, 1))` + `BufferCopy128b` (8 × bf16/lane);
  scalar tail path.
- Pass 1: `x = in + residual` (store if needed), accumulate `x*x`. Pass 2: `y = x * rsqrt(sumsq / N + eps) * gamma`.
- Quant: `gpu.barrier()` then `BlockReduce(..., MAX)` of `|y|`, `scale = max / qmax`, guard `scale == 0`, store
  `y / scale` packed.
- Large M on gfx95: non-temporal input (`BufferCopy128b(cache_modifier)`) past the LLC; pick between two compiled
  variants in the `@flyc.jit` by `m_in`.

## 2. QK norm + RoPE (+ fp8 group quant) — `kernels/attention/qk_norm_rope_quant.py`

- Grid `(H + 1, tokens)`, one wave/block; `bid_x < H` a Q head, `bid_x == H` the KV row. Grid Y ≤ 65535: wrapper
  loops token chunks.
- Lane owns `VEC = D // 64` (8 bf16 at D = 512); NOPE passes through after the norm; the last `RD` dims rotate
  (lanes `NOPE // VEC` onward).
- Norm: `sq = warp_reduce(sum x², ADD, width=64)`, `rstd = rsqrt(sq / D + eps)`.
- RoPE (GPT-J pairs): `e*c - o*s`, `e*s + o*c`; row `fx.slice(cos_buf, (pos, None))`, one `BufferCopy(64)` per lane.
- fp8: group abs-max `warp_reduce(MAX, width=group/8)`; clamp tiny negatives to +0 before `cvt_pk_fp8_f32`; only
  group leaders write scales, under `scf.if` (masked store faulted on gfx950).
- `waves_per_eu = 8`; fold the per-token offset into the descriptor base so offsets stay i32.

## 3. RoPE + paged KV-cache write (+ fp8) — `kernels/attention/fused_rope_cache_kernel.py`

- Grid `(max(QH, KH), T)`, one wave/block; Q work if `head < QH`, K/V if `head < KH`.
- `VEC_WIDTH = ceil(D / WARP_SIZE)`; `cos/sin` loaded once per block for Q and K; rotary partner via `ds_bpermute`
  (`pair_lane = tid ^ vecs_per_half`).
- `slot = slot_mapping[t]` (skip `slot < 0`), `page = slot // block_size`, `off = slot % block_size`; load V right
  before its store.
- Flash layout `[nb, bs, KH, D]`: vector store into `fx.slice(cache, (page, off, head, None))`; non-flash (ATOM):
  element stores.
- fp8 cache: `rcp(scale)` once, pack 4 values per i32 with two `cvt_pk_fp8_f32`.
- `mark_layout_dynamic(leading_dim=0)` on token-indexed tensors.

## 4. GEMM + epilogue (bias, activation, dequant, quant, split-K) — `kernels/gemm/` preshuffle

GEAK card `perf_knowledge/operators/gemm_epilogue_fused/backends/flydsl.md`.
- Built-in `epilogue="bias" | "bias_relu" | "bias_silu" | "bias_gelu"`.
- Accumulator row (MFMA 16×16): `row = bx_m + mi*16 + lane_div_16*4 + ii`.
- Row epilogue for small tiles; CShuffle via LDS for `tile_n ≥ 128` (`e_vec = 4 if tile_n % 128 == 0 else 2`),
  global store or atomic (split-K).
- Tune the GEMM alone (tiles, `lds_stage`, scheduler, `xcd_swizzle`, epilogue mode) first, then fuse the next op
  keeping its tile config; beat "tuned GEMM + separate op".

## 5. Activation + gate (SwiGLU / GeGLU) + quant

`[M, 2N]` → `[M, N]`; one block per row or `BLOCK_DIM × VEC_WIDTH` tiles; same per-thread `logical_divide` for gate
and up; `out = act(gate) * up` in f32 (`kernels/common/act.py`), then convert/quantize as in recipe 1.

## 6. Router / small GEMV + top-k + reduce

Decode router (M ≤ ~150, E experts): one block (or lane group) per row; GEMV via MFMA for wide K, else vector FMA +
`warp_reduce`; top-k by repeated wave max + mask; softmax over k in registers. Measure the GEMV alone first: if it
dominates, fusing neighbours saves little (measured 1.02×); optimize the GEMV.

## 7. L3 MegaKernel / L4 MonoKernel

Start from `kernels/mega_moe/`, `kernels/mega_moe_tp/`, `kernels/monokernel/` (README: resident grid schedule,
tagged-pair mailbox protocol, phase-overlaid LDS arena), not an elementwise recipe.

## 8. Checklist

Correct at the boundary on every served shape, fresh inputs and graph replay; perturbed-output control fails;
timed with a compiled handle against the current (possibly tuned) baseline; envelope recorded; `waves_per_eu`,
VGPRs, LDS read from the profile, no spill.
