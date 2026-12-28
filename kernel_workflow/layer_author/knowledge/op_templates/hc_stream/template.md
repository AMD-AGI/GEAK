# op template `hc_stream`

A hyper-connection (mHC) stream mix as one fused-stage device function: the previous sub-block's **post** (the
`n` residual streams mixed by the incoming comb plus the branch output weighted by the incoming post mix), this
sub-block's **pre** (the mixing projection over the `n * H` new stream values, sigmoid pre / post weights, a
Sinkhorn-normalised `n x n` comb) and, optionally, the **RMSNorm folded in** on the pre-weighted collapse of the
streams -- the four outputs of a fused post + pre call (new streams, new post mix, new comb, the normed row).

`stage_hc_stream.py` is the device code (FlyDSL 0.4.0), `mk_stage.py` the host launcher, `params.py` derives the
parameter block from the stage's `op_spec.json` + backend facts, `op_model.py` is the synthetic bench
`template_gate.py` verifies it on. Backend rules: `knowledge/backends/vllm/aiter_mhc.json`, op `hc_stream`.

## Does it fit this stage?

| the stage | fits? |
|---|---|
| one fused post + pre call: inputs `x [rows, H]` bf16, streams `[rows, n, H]` bf16, post mix `[rows, n, 1]` fp32, comb `[rows, n, n]` fp32 (this order); outputs new streams, new post mix, new comb, the (normed) collapsed row (this order) | yes |
| the norm folded into the call (a norm weight among the stage's weights; `fused_norm` true) or not (the output is the stored collapse) | yes, both |
| the before-attention and the before-FFN call of a layer | yes: the same computation; they differ by facts only (which fn / base / scale / norm weight -- the stage's `weights` -- and the eps); nothing keys on the stage id |
| bf16 stores rounding to nearest even or truncating; the mixes reading the fp32 new streams or the stored bf16 ones; the norm's variance over the fp32 or the stored collapse; a separate norm that rounds `lay * inv` to bf16 before the weight | yes (`store_round`, `mix_from`, `norm_var`, `norm_fmt`) |
| `n` = 1 .. 8 streams, `H` a multiple of 16, widths 1 .. 16 (the owner task reduces the rows serially and its LDS / scratch records grow with the width; widths 1 .. 4 ran on a GPU), any skeleton thread count that is a multiple of 64 | yes |
| fn stored fp32 row-major with contiguous columns and any row stride >= `n * H` | yes (`mix_weight_strides`) |
| the first layer's bare `hc_pre` (no post: the layer input expanded to the streams) | no (a different call; not modelled) |
| `sinkhorn_iters` 0 (aiter's `hc_mult3 == hc_mult` form: pre mixes only) | no: refused |
| fn in another format (aiter's packed bf16 hi / lo `w_preshuffle_bf16`), a pre-shuffled residual (`res_preshuffle`, gfx1250) | no: refused (`mix_weight_fmt`) / not modelled |
| a falsy / unknown `norm_fmt` (None, False, 0, 'fp16'): only '' (fp32) and 'bf16' are values | no: refused |
| `n > 8` | no: refused (the `2n + n^2` mix accumulators and the Sinkhorn matrix are per-lane registers) |
| a norm weight of another type than bf16 / fp32 | no: refused |
| tp > 1 (the call is replicated per rank on the DeepSeek-V4 deployment) | not modelled (tp 1 stages only) |

`ok: false` is a statement that the stage is outside the template; nothing is approximated.

## Parameters

From `op_spec`: `HIDDEN` (x's last dim), `HC` (the streams' dim 1), the widths, the eight port names (positional:
the call's order) and kinds (`op_spec.skeleton`), the attribute paths `FN_PATH` / `BASE_PATH` / `SCALE_PATH` (the
weights whose last name component is `fn` / `base` / `scale`) and `NORM_PATH` (the remaining weight, with
`fused_norm`), `THREADS` (the skeleton's).

From `op_params` (backend facts; no defaults, a missing one is a refusal; `REQUIRED` plus, with
`fused_norm: true`, the `NORM_KEYS` -- `CONDITIONAL_REQUIRED`):

| key | values | the backend fact |
|---|---|---|
| `rms_eps` | > 0 | eps of the mixes' RMS: `rsqrt(sum v^2 / (n H) + rms_eps)` (config rms_norm_eps on DSv4) |
| `pre_eps` | >= 0 | added to `sigmoid()` of the pre mixes (config hc_eps) |
| `sinkhorn_eps` | >= 0 | Sinkhorn eps (config hc_eps) |
| `post_mult` | finite | multiplier of `sigmoid()` of the post mixes (DSv4: `hc_post_alpha = 2.0`, a model-source constant read from the captured call) |
| `sinkhorn_iters` | int >= 1 | Sinkhorn rounds (config hc_sinkhorn_iters) |
| `store_round` | `rne` / `trunc` | how the kernel converts fp32 -> bf16 (aiter's opus default truncates on gfx94x) |
| `mix_from` | `unrounded` / `stored` | whether the mix GEMV and its RMS read the fp32 new streams (aiter fused) or the stored bf16 ones (torch fallback) |
| `mix_weight_fmt` | `fp32` | fn's element type |
| `mix_weight_strides` | `[row >= n H, 1]` | fn's strides in elements (Freeze weight index) |
| `fused_norm` | bool | the call folds the sub-block's RMSNorm (vLLM `fuse_mhc_rmsnorm`); must agree with the stage's weights |
| `norm_eps` | > 0 | its eps |
| `norm_var` | `exact` / `rounded` | its variance over the fp32 collapse (aiter fused) or the stored bf16 one (a separate norm) |
| `norm_fmt` | `""` / `bf16` | `bf16`: `lay * inv` rounded to bf16 (to nearest) before the weight (vLLM IR `rms_norm` native: `x.to(weight.dtype) * weight`); needs `norm_var rounded` and `store_round rne` |
| `norm_weight_fmt` | `bf16` / `fp32` | the norm weight's element type |

Optional (W8, U3; never required -- absent or `""` = the fp32 order is not modelled, the behaviour before W8; see
"Reduction order" below):

| key | values | the backend fact |
|---|---|---|
| `post_order` | `""` / `x_first` / `s0_first` | the fp32 order of the new stream: `x_first` = `rnd(x * post)`, then one FMA per stream (template v1); `s0_first` = `fma(x, post, rnd(res0 * comb0))`, then FMA for streams 1 .. n-1 (aiter `mhc_fused_post_pre`, gfx942; one instance read, see "Reduction order") |
| `collapse_order` | `""` / `fma_seq` / `aiter_dpp4` | the fp32 order of `sum_j pre_j * s_j`: `fma_seq` = `rnd(pre0 * s0)`, then one FMA per stream (template v1); `aiter_dpp4` = `fma(s0, pre0, rnd(s1 pre1)) + fma(s2, pre2, rnd(s3 pre3))` (aiter `mhc_pre_big_fuse_rmsnorm`, gfx942, one instance read; n = 4 only, other n refused) |

## The switches, and how much they matter

Measured on the bench (`<dev>/op_tpl_dev_v3/A4/check_op_model.py`, log `logs/check_op_model_v1.log`): each switch
flipped in the native only, the worst error over the contexts in units of the stage tol.

| switch | flipped on | worst err / tol | refuted? |
|---|---|---|---|
| `store_round` rne -> trunc | torch-fallback shape (mixes from the stored streams) | post mix 2.9, comb 6.1 | yes |
| `store_round` (either way) | the other three shapes (mixes from fp32 streams) | <= 0.83 | no there: a 1-ulp move of each bf16 store is inside the stores' own tolerance term; refuted where the mixes read the stored streams |
| `mix_from` | all four shapes | post mix 1.6 .. 17.8, comb 5.7 .. 60 | yes |
| `sinkhorn_iters` +-1 | the three foreign shapes (7, 20, 12 iterations) | comb 1.05 .. 34 | yes |
| `sinkhorn_iters` +-1 | the DeepSeek-V4-like shape (20 iterations, its weight distribution) | comb 0.31 | no there (converged) |
| `fused_norm` | DeepSeek-V4-like | out 4840 | yes |
| `norm_var` exact <-> rounded | two shapes | <= 0.22 | **no** (known limit: the variance of the fp32 and of the stored collapse differ by ~u_bf16 / sqrt(H) relative) |
| `norm_fmt` bf16 -> "" | torch-fallback shape | 0.18 | **no** (known limit: one extra rounding, inside the tol term it adds) |

The switches that do not separate are still facts the backend table states (they are read off the kernel source and
the captures); a wrong value moves the output by at most an ulp, which the stage tol already admits.

Tolerances (`op_model._numerics`, PG 5: only roundings whose two inputs differ count): new streams `dot(n+1)` + the
store (a whole ulp `2u` when truncating, `u` to nearest); post mix / comb: the mix GEMV and the RMS sum of squares
(`dot(n H)` each), rsqrt / scale, sigmoid / post multiplier (3 u32) or the `2 iters + 2` Sinkhorn divisions, the fp32
store, and with `mix_from stored` the flips of the stored stream (`requant_flip_bound`); the row: the collapse
`dot(n)`, the collapse store (2u), the norm `dot(H)`, rsqrt + weight, `norm_fmt` (2u), the output store; all x2.
The DeepSeek-V4-like shape's tolerances equal the gold contract's (`hc_ffn` / `hc_attn`) to the last digit.

## Reduction order (W8)

The v1 switches cover the roundings (store, mix source, norm variance / format) but not the fp32 ORDER of the sums.
Two orders move a bf16 store directly and are switches now; the device builds every declared value (an unknown value
or `aiter_dpp4` with n != 4 is refused by `derive` and, belt and braces, by the stage module at import), and the CPU
reference (`ref_stage_lib.hc_post` / `hc_pre`) emulates each value exactly in fp32 (`fma32`: one rounding, exact).

| key | value | what native it matches (source) |
|---|---|---|
| `post_order` | `s0_first` | aiter `mhc_fused_post_pre_gemm_sqrsum_kernel` (`aiter_meta/csrc/kernels/mhc_kernels.cu` :3041-3050, aiter 0.1.26 = 0.1.29.post1): the source writes `res = x * post; res += res_h * comb_h`; the compiled gfx942 code (prebuilt `module_mhc.so`, byte-identical gfx942 ISA in both versions) is `v_pk_mul_f32 res0 * comb0`, `v_pk_fma_f32 x * post + that`, `v_pk_fma_f32` for h >= 1; the hand-written gfx1250 path (:3000-3039, "Match the existing compiler contraction") copies it. The stored stream (`residual` out) truncates |
| `post_order` | `x_first` | template v1 (`_new_stream` before W8) |
| `collapse_order` | `aiter_dpp4` | aiter `mhc_pre_big_fuse_rmsnorm_kernel` (mhc_kernels.cu :2187-2188: `v_res[k] * pre_mix_shared_v`, then `multithread_reduce(.., sum_f, hc_mult)` = `hip_reduce.h` :321-336, DPP `quad_perm [1,0,3,2]` then `[2,3,0,1]`); the gfx942 ISA: `v_pk_mul_f32` (own product), DPP move, `v_pk_fma_f32` (the first DPP add contracted with the own product: `fma(s0, pre0, rnd(s1 pre1))`), DPP move, `v_pk_add_f32`. The norm variance reads that fp32 sum (`norm_var exact`), the collapse store truncates |
| `collapse_order` | `fma_seq` | template v1 (`_collapse_vals` before W8) |

Scope of the citations: the gfx942 ISA was read for one instance of each kernel only -- K1
`mhc_fused_post_pre_gemm_sqrsum_kernel<bf16, 4, 4, 16, 16, 64, store_nt 0, bf16w 0, decode_direct 0, res_shuf 0>`
and K2 `mhc_pre_big_fuse_rmsnorm_kernel<bf16, 5, 4, num_rows 1, 4096, 1024, 1024, 0>` (H 4096, hc_mult 4, the
DeepSeek-V4 decode dispatch). Not checked: the other module_mhc.so instances (bf16w 1 = bf16 mix weights, res_shuf 1,
other tiles, num_rows 2, H 7168 with split 56), gfx950 (vLLM may take the Triton seam there) and other gfx. There
the aiter values are fit candidates (the capture decides), not documented facts.

How a Contract uses them: fit-params varies a CANDIDATES key only when the stage's op_params holds it, so a Contract
opts in by stating `"post_order": ""` / `"collapse_order": ""` (same semantics as absent: same derive, same render,
same reference bytes -- tests/test_orders.py) and runs fit-params on the stage (`--all --stages <id>`: a stage whose
checks pass is not fitted in auto mode). The aiter values are the same on vLLM 0.32 / aiter 0.1.26 and vLLM 0.34 /
aiter 0.1.29.post1 (same gfx942 code): the switches close a template-vs-aiter gap, not a version change.

Not switches (fp32-level, they reach a bf16 store only through `pre` / `inv`; the reference keeps float64 there):
aiter's split-K mix GEMV (MFMA 16x16x4: its internal 4-product sum is hardware-defined, not in the source), its
sum-of-squares order (rounded squares, sequential adds, a DPP tree over the splits), Sinkhorn's `v_rcp_f32` after the
first round (approximate, not emulable bit for bit) and the norm statistic's per-thread / block order. With these
unmodelled a fitted Contract can still differ from aiter by one bf16 ulp on rare elements (inside the tol).

## Shape of the code

Tasks (a task waits only for tasks of lower index, so it is correct for any `n_blocks >= 1`; block `b` runs tasks
`b, b + n_blocks, ...` in increasing order):

1. **column tasks** `t = 0 .. NT-1` (`NT = H / 16`): the 16 columns `16t ..` of every stream of every row. Wave
   `r mod 4` takes row `r`; lane `L` holds stream values `e = L + 64 i` (stream `e / 16`, column `e mod 16`):
   `new = x * post[j]` then one FMA per input stream, the bf16 store, and its `M` partial dot products with fn and
   its share of `sum v^2` (`M + 1 = 2n + n^2 + 1` accumulators per lane); an XOR butterfly (`ds_bpermute`) reduces
   them over the wave; lane `k` stores partial `k` to the stage scratch (`mix_part`, agent-coherent stores); the
   task posts its flag (`mk_runtime.scratch.post`: drain, barrier, epoch).
2. **owner** `t = NT`: thread `j` polls the flags `j, j + THREADS, ...`; per row the partials are summed (threads
   over tasks, the wave butterfly, the waves in index order through LDS -- a fixed order, so the result is the same
   for every `n_blocks`); thread-uniform code forms the mixes, pre and post; Sinkhorn runs one comb element per
   lane (lane `L < n^2` holds element `(L / n, L mod n)`; its row / column sums are gathered from the lanes of its
   row / column with `ds_bpermute` in index order; an `scf.for` over the `iters - 1` rounds with one loop-carried
   register); thread 0 stores post', wave 0's lanes `L < n^2` comb'; with a folded norm the whole row's collapse is
   recomputed (an `scf.for` over `H / (8 THREADS)` steps of one 16-byte load per stream and thread) for the norm
   statistic. Rows are `scf.for` loops (not unrolled). It stores `pre` and `inv` to the scratch, posts its flag and
   publishes the stream / post / comb tiles (one per stream; the column tasks drained their stream stores before
   their flags).
3. **norm tasks** `t = NT + 1 + c`: wait for the owner's flag; thread `T` takes column `16c + T mod 16` of row
   `T / 16`; recompute the stored streams at that column (the column tasks' exact helper), collapse, store
   (`lay`), norm, store; publish the 16-column tile `c`.

Hand-off units (= `skeleton_spec.default_unit` for these shapes, so a rule-based and a template-driven skeleton
agree): `[rows, H]` ports one 16-column tile (`{dim 1, size 16}`), `[rows, n, *]` ports one stream
(`{dim 1, size 1}`). Column task `t` waits for x tile `t`; the owner for all of x; every task for all of the
streams and both input mixes (`wait_all`, before the task loop). Each output tile is published exactly once
(owner: the `3n` stream / mix tiles; norm task `c`: normed tile `c`).

The owner and the norm tasks recompute the stored streams from the inputs rather than reading the stream output,
which may be a layer output written with plain stores by another CTA.

## Resources

- VGPRs (estimate, `params.estimate`, an upper bound of the measured ISA counts): `96 + 6 (M + 1)` -- 246 at n = 4,
  150 at n = 2, 192 at n = 3 (the M + 1 per-lane partial accumulators of the column task and the owner, their
  butterflies, the per-lane fn loads). Measured (resources leg, gfx942, the v2 code with the scalar Sinkhorn): 222 /
  90 / 244 / 141 for the DeepSeek-V4-like (n 4, w 1) / torch-fallback (n 2, w 2) / no-norm (n 4, w 3) / n 3 (w 4)
  shapes; the final counts are in the final gate json (`<dev>/op_tpl_dev_v3/A4/logs/tg_final.json`, resources leg). The rows are `scf.for` loops, so the count does not grow with the
  width (the first version unrolled them: 466 at width 3).
- LDS: `4 * (THREADS / 64) * (M + 2) * width` bytes (the owner's per-row wave partials and norm statistic):
  416 B at the DeepSeek-V4 shape.
- Stage scratch `mix_part` (u32, declared in `estimate.scratch`, allocated by the skeleton or mk_stage.py):
  `width * (M + 1) * NT` partials + `width * (n + 1)` owner values + `2 (NT + 1)` flag words -- 27680 u32
  (108 KB) at the DeepSeek-V4 shape.
- Tasks: `2 NT + 1` (513 at H = 4096).

## Known limits and where the speed is

- `norm_var` and `norm_fmt` are not refutable at the stage tol on the bench (see the switch table): stated by the
  backend table from the kernel source and the captures, not by a bench measurement.
- The owner is one block: the mix reduction, the Sinkhorn rounds and the norm statistic (a pass over the whole row's
  collapse) are serial per launch and per row; the column tasks and the norm tasks are spread over the blocks, and
  the three phases are chained by scratch flags. Standalone at the DeepSeek-V4 shape (graph replay, gfx942) the
  template takes ~36 us, aiter's fused kernel pair ~11.5 us (A4/aiter_time.py; the bench's speed denominator is its
  torch native, not aiter). Where the time goes, not measured further: the flag round trips between the phases and
  the owner's per-row serial work (it grows with the width: ~89 us at width 3, H 7168).
- Rounding-order differences against aiter (aiter's GEMV uses MFMA 16x16x4 and a split-K reduction, its Sinkhorn
  normalisations multiply by `rcp`) are fp32-level; they can move a bf16 store by an ulp where the fp32 value sits on
  a boundary -- inside the tol (the gold contract's derivation, same numbers).
- tp > 1 not modelled (DeepSeek-V4 runs the call replicated on every rank; the stage is tp 1).
- gfx950 / gfx1250 not verified (the backend table puts them out of scope).

## Verification

- `tests/test_orders.py` (CPU; the reference part needs torch): the W8 switches -- absent == `""` == the off values
  (derive / render / fill identical among them; a pre-W8 fill differs in text, so a stage task built before W8 is
  re-filled, but computes the same values: PreW8FillTest), refusals, CANDIDATES; the filled stage's `_new_stream` / `_collapse_vals`
  executed with a numeric stand-in for the FlyDSL ops against a direct exact-rational model of each order; the
  reference's `fma32` / `hc_post_f32` / `hc_collapse_f32` against the same model and the device helpers element by
  element; the stages.json binding (absent -> the float64 reference bit for bit). `layer/tests/test_fit_hc_order.py`:
  fit-params selects the capture's order bit-exact at the unchanged tol. `tests/test_orders_compile.py` (flydsl,
  CPU, `COMPILE_ONLY=1`, gfx942): the DeepSeek-V4 shape builds with each of the 4 order combinations, VGPRs within
  the estimate (167 v1 / s0_first, 199 with aiter_dpp4; estimate 246).
- `tests/test_params.py` (CPU): every REQUIRED / NORM key missing, every value / port / weight / name / budget refusal,
  the fill and render, scratch / LDS agreement with the stage source, units vs `skeleton_spec.default_unit`, the
  DeepSeek-V4 shape's tolerances equal the gold contract's, and (BackendTableTest) the facts aiter_mhc.json's ops
  hc_post_pre and hc_stream share stay identical.
- `check_op_model.py` (CPU, L1): native vs ref64 for every shape / context / output, then the switch refutations.
- `template_gate.py check` (GPU 4-7): 4 shapes (1 DeepSeek-V4-like + 3 foreign), every leg; the final json is
  `<dev>/op_tpl_dev_v3/A4/logs/tg_final.json` (root `A4/tg_final`).
- The real kernel against the bench's DeepSeek-V4 model: aiter's mhc_fused_post_pre vs `op_model.ref64` on the
  same synthetic inputs, err / tol <= 0.003 (`A4/aiter_time.py`).
- Real stages: `stage_templates.match` on all 16 hc_attn / hc_ffn stages of the 8 DeepSeek-V4 gold fixtures with
  the proposed template entry derives ok (`A4/match_real.py`).
