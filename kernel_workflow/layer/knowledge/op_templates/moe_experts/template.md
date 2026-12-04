# op template `moe_experts`

Routed MoE experts after the router: for each row and each of its k picks, the gate / up GEMM on the
picked expert, the activation, the down GEMM, the routing weight and the top-k sum, as one device
function that fits one slot of a fused layer kernel. Expert weights are mxfp4 (e2m1 + e8m0 block-32,
w4a16, or -- OT-B1 -- w4a4 with both GEMM inputs quantised to mxfp4; optionally appended shared experts, OT-B4), the arch's fp8 with fp32 block scales (optionally with both GEMM inputs quantised to fp8 per
token group, w8a8), or bf16. Copy it, fill the parameter block, run the stage unittest.

## Does it fit this stage?

| It fits | It does not |
|---|---|
| hidden rows in (`[rows, hidden]` bf16), `topk_ids` int32 and `topk_weights` fp32 or bf16 (`[rows, k]`), `[rows, hidden]` bf16 out | a stage that also routes (that is `router_topk`), dispatches tokens to other ranks or sorts them by expert |
| mxfp4 expert weights: two e2m1 values per byte along k (low nibble first), one e8m0 scale per 32 k values, **any strides** with k contiguous and 16-byte aligned rows | int4 / mxfp8 / per-tensor or per-channel fp8 expert weights, the gfx950 CDNA4 scale swizzle |
| fp8 expert weights in the **arch's** format (e4m3fnuz on gfx942, e4m3 on gfx950) with fp32 block scales (`w_block` n x k, k a multiple of 32), `[E, N, K]` with k contiguous, plain strides or the 16 x 32 tile shuffle aiter's CK MoE reads | an fp8 format the arch's convert does not decode (e4m3fn bytes on gfx942) |
| bf16 expert weights `[E, N, K]`, plain strides or the 16 x 32 tile shuffle | another tile order (aiter's a16w4 / FlyDSL `is_guinterleave` shuffles) |
| optional per-token-group fp8 quant of **both** GEMM inputs (`act_q`, group 64 x 1 / 2 / 4 / 8): x before GEMM1, the intermediate before GEMM2 | a quant of only one of them, static (calibrated) activation scales, e8m0 activation scales |
| gate / up rows interleaved (`g0, u0, g1, ...`) or concatenated (all gate rows, then all up rows) | gate and up as two separate tensors |
| silu-and-mul, or swigluoai (alpha, clamp limit, `(u + 1)`), or (V14) **situ** (vLLM `MoEActivation.SITU`: `beta tanh(g / beta) sigmoid(g)` times `linear_beta tanh(u / linear_beta)`, or `u` when linear_beta is None); optionally `g`, `u` and `silu(g)` rounded to bf16 as vLLM's Triton MoE + `silu_and_mul` do (`situ_and_mul` rounds once) | gelu, relu^2 and other activations; aiter's Situv2 (MXFP4 FlyDSL kernels) |
| optional fp32 expert biases on both GEMMs' accumulators | bf16 biases, a bias on the input |
| the intermediate and the weighted expert rows stored in bf16 or kept fp32; routing weight on the second GEMM's output; the top-k sum in fp32, or a bf16 running sum (a bf16 output buffer the rows are added into), in pick order | the routing weight applied to the input of the first GEMM, an output scaled by `routed_scaling_factor` |
| hidden a multiple of 32 and at least 64, inter a multiple of 32 (of `act_group` with `act_q`), `k <= min(experts, 64)` | other sizes -- `params.py` rejects them rather than pad |
| V13: an optional **pre-expert RMSNorm** of the row (`pre_norm`: one norm, the same weight for every pick -- a per-route expansion of it is a copy), weight after the norm or first, `w + gain`, rounded to bf16 before GEMM1 | a per-expert norm weight, a norm without a weight, a LayerNorm |
| V13: an optional **post-expert norm** (`post_norm`): each pick's unweighted expert row (rounded to `expert_out_fmt`) RMS-normalised on its own, the routing weight on the normalised row (`gamma_at post_norm`), the k rows summed in fp32, the norm weight first (per row) or after the sum | the norm across TP ranks: under TP the route rows must be all-reduced before the norm, which one stage cannot do (the table refuses `tp > 1`) |
| V9: an optional bf16 **addend** port (`addend`: the shared experts' output, added in bf16 last) and the runner's **output scale** (`out_scale`: the bf16 output times the routed scale, rounded again) | shared experts held in tensors of their own computed inside this stage (OT-B4 maps the appended form only), a gate on the shared output (that belongs to the shared stage) |
| OT-A3: an **unfused** mxfp4 backend that writes the first GEMM's output to memory: `gu_fmt` bf16 (and `gate_act_fmt` bf16 when silu(g) is stored too); every mxfp4 table states both (`''` = fp32, the fused kernels) | a rounded silu(g) together with a clamp limit or a `+1` residual (as for fp8 / bf16); an mxfp4 table that does not state `gu_fmt` / `gate_act_fmt` (refused) |
| OT-A3: at `tp > 1` an addend that is **this rank's un-reduced partial** (`addend_at` "partial": a row-parallel shared expert whose output the runner adds to the routed partial before the one TP all-reduce): `bf16(bf16(routed) + addend)` is the rank's partial, then the all-reduce | an addend added to the reduced output after the all-reduce; a tp > 1 addend without `addend_at` (refused, not guessed) |
| OT-B1: **W4A4** -- mxfp4 weights with both GEMM inputs quantised to mxfp4 at run time (`act_q` "mxfp4", group 32): an e8m0 (power-of-two) scale per 32 values from the amax floored at `act_eps` (`act_scale_round` "rceil" = 2^ceil(log2(amax / 6)), or "floor" = 2^floor(log2(amax / 4)) with values over 6 saturating), the values rounded to e2m1 to nearest even; the intermediate quantised after its `inter_fmt` store | another scale rule (Quark "even", torchao "ceil"), an mxfp4 activation with fp8 / bf16 weights, a quant of only one GEMM input, static activation scales |
| OT-B1: mxfp4 bytes **tile-shuffled** in place (`w_tile` {n, k: 32 bytes}: aiter `shuffle_weight(layout=(16, 16))` on the packed bytes, dense [E, N, K/2] storage) and e8m0 scales in the **32 x 8 scale tile** over all experts' rows (`scale_swizzle` {n: 32, k: 8}: aiter `shuffle_scale` / `e8m0_shuffle`, dense [E, N, Kp] storage, Kp = K / 32 padded to 8) | the triton_kernels CDNA4 scale swizzle (`'cdna4'`), the a16w4 / FlyDSL `is_guinterleave` shuffles, a tile with k other than 32 bytes |
| OT-B4: **shared experts fused** as appended experts (`shared_fusion` "appended"): `shared_experts` extra picks per row after the k routed ones, expert ids `shared_id0 ..`, the constant routing weight `shared_score` -- vLLM's AITER fused shared experts; they take the routed picks' roundings and the same top-k sum, under TP their `INTER / tp` slice is in the rank's partial | shared experts in tensors of their own (another format or intermediate size), a per-token shared gate inside the stage (that is the router's: its ports then carry the shared picks, the plain path), shared fusion with a post-expert norm or an addend |

`params.py derive(op_spec, op_params, gfx=...)` says which of these hold and returns either the
parameters or the reasons; it never guesses a numerics switch.

## Parameters

`WIDTH` and `HIDDEN` come from the stage's input shape, `TOPK` from the routing inputs, `WT_FMT` from
the routing weights' dtype. The rest is a statement about the **backend**, which `params.py`
requires explicitly (`op_params`), because none of it is visible in the op signature and every one
of them changes the output. Which keys are required depends on the weight format
(`params.CONDITIONAL_REQUIRED` / `required_for`): the scale keys only for quantised weights, the
activation-quant keys only with `act_q`. Three backend tables produce them:

| vLLM path (ROCm) | table | weights | what differs |
|---|---|---|---|
| Mxfp4 MoE, `AiterW4A16ExpertsMonolithic` (aiter Triton a16w4) | `aiter_w4a16_moe.json` | mxfp4, transposed StridedLayout views | interleaved gate / up, fp32 combine |
| `Fp8MoEMethod` block quant, `AiterFp8BlockExperts` (aiter CK 2-stage, per_1x128) | `aiter_fp8_block_moe.json` | e4m3fnuz + fp32 128 x 128 scales, 16 x 32 tile shuffle | `act_q` on both GEMM inputs, bf16 atomic combine |
| `UnquantizedFusedMoEMethod`, AITER (`AiterUnquantizedExperts`) or TRITON (`TritonExperts`) | `unquantized_moe.json` | bf16; AITER shuffled, TRITON plain | AITER: bf16 atomic combine; TRITON: `gu_fmt` / `gate_act_fmt` bf16, fp32 `moe_sum` |
| OT-A3: Mxfp4 MoE `TRITON_UNFUSED`, `UnfusedOAITritonExperts` (triton_kernels 3.8 branch) | `triton_unfused_mxfp4_moe.json` op `moe_experts` | mxfp4, transposed StridedLayout views (the same strides as the a16w4 path) | `[gate \| up]` rows, `gu_fmt` bf16 (matmul out dtype), clamped silu in fp32 rounded once, fp32 gammas on GEMM2's fp32 output then a bf16 row, fp32 `index_add` in expert-sorted order; the shared partial added before the all-reduce (`addend_at` "partial") |
| OT-B1: a deferred-finalize MoE's MXFP4 W4A4 experts on `AITER_MXFP4_MXFP4` (aiter CK 2-stage a4w4, gfx950) | `post_norm_moe.json` (`experts_weight_fmt` 'mxfp4_w4a4') | mxfp4 [E, N, K/2] bytes tile-shuffled, e8m0 scales in the 32 x 8 tile | x and the bf16 intermediate quantised to mxfp4 (rceil), `[gate \| up]`, unweighted bf16 route rows, the post-expert norm finalize |
| OT-B4: `UnquantizedFusedMoEMethod` on AITER with `VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS` | `aiter_fse_moe.json` | bf16, 16 x 32 tile shuffle, the shared experts appended | as AITER `unquantized_moe` + `shared_fusion` 'appended' (score 1.0) when the ports hold the routed picks only |

D4 (SGLang port, 2026-11-16): SGLang's `Fp8MoEMethod` with `MoeRunnerBackend.AITER` (the MiMo experts after
the load-time MXFP4 -> fp8 block-128 dequant; table `knowledge/backends/sglang/sgl_aiter_fp8_moe.json`)
runs the same aiter CK 2-stage per_1x128 path, so it is the `aiter_fp8_block_moe` row above with no new
parameter: w13 `[E, 2I, H]` / w2 `[E, H, I]` e4m3fnuz in a dense storage permuted by aiter
`shuffle_weight(w, (16, 16))` (= `w_tile {n: 16, k: 32}` for 1-byte codes: `view(E, N/16, 16, K/32, 2, 16)
.permute(0, 1, 3, 4, 2, 5)`, aiter `ops/shuffle.py:149-205`; checked against `_logical` in
`tests/test_params.py SGLangShapeTest`), fp32 block scales `[E, 2I/128, H/128]` / `[E, H/128, I/128]`,
[gate | up] halves, `act_q` on both GEMM inputs, silu on the fp32 stage-1 result (`act_and_mul<float,
bf16, silu>`: `gu_fmt` / `gate_act_fmt` ""; stage 1's split-K only reorders its fp32 sum), bf16 expert
rows, bf16 atomic combine into a zeroed output. Bench shape `fp8blk_tiled_actq_e256_k8_h4096_i512_sglang`
(the development model's geometry at TP 4, a tp 1 stage: SGLang defers the FFN all-reduce to the next
layer).

| Parameter | Where it comes from |
|---|---|
| `WIDTH`, `HIDDEN`, `TOPK`, `WT_FMT` | the stage's port shapes and dtypes |
| `N_EXPERTS`, `INTER` | the experts this rank holds and its slice of the intermediate size (`intermediate_size / tp`, padded as the backend allocated it) |
| `W_FMT`, `SCALE_FMT`, `SCALE_SWIZZLE` | `w_fmt` (`mxfp4` / the arch fp8 / `bf16`); mxfp4: `w_group` 32, `scale_fmt` e8m0, `scale_swizzle` ""; fp8: `scale_fmt` fp32 |
| `W_BLOCK_N`, `W_BLOCK_K` | fp8: `w_block` = `quantization_config.weight_block_size` as the layer holds it (0 otherwise) |
| `W_TILE_N` | fp8 / bf16: `w_tile` `{}` (plain strides) or `{n: 16, k: 32}` -- aiter `shuffle_weight(layout=(16, 16))`, which keeps the tensor's shape and dense strides, so the strides alone **cannot** show it |
| `W13_STRIDES`, `W2_STRIDES`, `*_SCALE_STRIDES` | `w13_strides` ... as `{e, k, n}`: mxfp4 element (byte) strides of `[E, K/2, N]` / `[E, K/32, N]`; fp8 / bf16 element strides of `[E, N, K]` and of the `[E, N/bn, K/bk]` scales **as the framework holds them** (`tensor.stride()`). `mk_stage.py` checks the live tensors against them |
| `GATE_UP` | `gate_up`: `interleaved` for vLLM's aiter a16w4 path, `concat` for vLLM's `[w1; w3]` w13 |
| `ACT`, `ACT_ALPHA`, `ACT_LIMIT`, `ACT_RESIDUAL` | `act` ...: silu is `alpha 1, limit None, residual False`; swigluoai (gpt-oss) `1.702, 7.0, True`; situ `1, None, False` (anything else is refused) |
| `ACT_BETA`, `ACT_LBETA` | V14, required with `act` situ (`CONDITIONAL_REQUIRED["act"]`): `act_beta` / `act_linear_beta` = `moe_config.activation_situ_beta` / `_linear_beta` (the model's config); `act_linear_beta` None -> `ACT_LBETA` 0.0 (up not clipped); 0.0 / 0.0 for other activations |
| `GU_FMT`, `GATE_ACT_FMT` | `gu_fmt` bf16 when the first GEMM's output is stored in bf16 before the activation (vLLM Triton MoE); `gate_act_fmt` bf16 when `silu(g)` is rounded to bf16 before the multiply (vLLM `silu_and_mul`). Required for every weight format (OT-A3 fix round: for mxfp4 too, `params.MX_ROUNDINGS` in `REQUIRED_MX`; the fused a16w4 kernel is `''` / `''`) |
| `addend_at` (no parameter) | OT-A3, required with an addend at `tp > 1`: "partial" = the addend is the rank's un-reduced partial, added before the all-reduce (the only form; `AR` and `ADDEND` together are it). Ignored at tp 1 |
| `ACT_Q`, `ACT_GROUP`, `ACT_SCALE_OP`, `ACT_Q_OP`, `ACT_EPS` | `act_q` (the arch fp8 or ""), `act_group`, how the group scale and the quotient are formed (`div` / `mul_recip`) and the amax floor; aiter's HIP per_1x128 quant: 128, `mul_recip`, `mul_recip`, 1e-10, fp8 max 240 on gfx942 |
| `BIAS_FMT` | `bias_fmt`: `fp32` when the experts have biases (added to the fp32 accumulators), `""` otherwise |
| `INTER_FMT`, `EXPERT_OUT_FMT` | `bf16` when the backend stores the activated intermediate / the weighted expert row in bf16, `""` to keep fp32 |
| `COMBINE_FMT` | `fp32` (a k-row sum in fp32: aiter a16w4 reduce, vLLM `moe_sum`) or `bf16` (rows added into a bf16 buffer: aiter CK stage 2 atomics) |
| `ACC`, `GAMMA_AT`, `OUT_FMT` | `acc` fp32, `gamma_at` gemm2_out (or `post_norm` with a post-expert norm), `out_fmt` bf16 -- the only values implemented, required so a backend that differs is refused |
| `PRE_NORM*` | optional `pre_norm` "rms" + `pre_norm_eps`, `pre_norm_gain` (zero-centred gamma: the weight is `w + gain`), `pre_norm_w_first` (`norm(x * w)` instead of `norm(x) * w`), `pre_norm_w_fmt`; the weight is the op_spec weight after the experts' (and biases'). `y = bf16(x * rsqrt(sum(x^2) * (1 / H) + eps) * w)` |
| `POST_NORM*` | optional `post_norm` "rms" + the same four keys (`post_norm_w_first`: the weight multiplies each route row before its norm; else it multiplies the k-row sum). `scale = rsqrt(sum(y^2) / H + eps) * gamma` per route row, `sum_k y * scale` in fp32 |
| `OUT_SCALE` | optional `out_scale` (absent = 1.0): `bf16(bf16(out) * s)` -- vLLM's runner scaling the experts' output in place when the model passes `apply_routed_scale_to_output` |
| `ADDEND`, `ADD_PORT` | optional `addend` "bf16": a fourth input `[rows, hidden]` bf16 (the op_spec input with `"role": "addend"`, else the second `[rows, hidden]` bf16 input) added last, `bf16(out + a)` -- vLLM's `shared_output + fused_output` in the model dtype |
| `ACT_Q` "mxfp4", `ACT_GROUP`, `ACT_SCALE_OP`, `ACT_Q_OP`, `ACT_EPS`, `ACT_SCALE_ROUND` | OT-B1, optional for mxfp4 weights (absent = bf16 activations, the w4a16 backends): `act_q` "mxfp4" makes `act_group` (32), `act_scale_op`, `act_q_op`, `act_eps` (> 0), `act_scale_round` and `w_tile` required (`CONDITIONAL_REQUIRED["act_q"]["mxfp4"]`); `ACT_SCALE_ROUND` is a parameter only then. aiter's HIP quant: rceil, `mul_recip`, `div`, 1e-10 |
| `W_TILE_N`, `SCALE_SWIZZLE` (mxfp4) | OT-B1: `w_tile` {} or {n, k: 32} (k in bytes: the mxfp4 strides are byte strides); `scale_swizzle` "" or {n: 32, k: 8} -> (32, 8). Both are invisible in the strides (dense storages permuted in place): a table states them |
| `SHARED`, `SHARED_ID0`, `SHARED_SCORE` | OT-B4, optional `shared_fusion` "appended" (+ `shared_experts`, `shared_id0`, `shared_score`; `CONDITIONAL_REQUIRED["shared_fusion"]`): parameters only then. vLLM AITER fused shared experts: n_shared, n_routed (the first appended id), 1.0 |
| port kinds, `THREADS` | the skeleton |

Tables: `post_norm_moe.json` (V13) maps a deferred-finalize MoE with a post-expert norm (the runner's
`post_expert_norm_fn`), BF16 Triton experts only, tp 1; `pre_norm` only when the recipe cuts the
pre-expert norm into the experts stage (`pre_norm_in_stage`). `aiter_w4a16_moe.json` (V9) maps
`addend` (`shared_in_stage`) and `out_scale` (`apply_routed_scale_to_output`). The fp8 / unquantized
tables still state neither (their rules are filed in `<dev>/template_dev_v2/REQUESTS.md`).
OT-B1: `post_norm_moe.json` also maps the deferred-finalize stack's **MXFP4 W4A4** experts (`experts_weight_fmt`
'mxfp4_w4a4': AITER_MXFP4_MXFP4, gfx950 only; the swizzled scale strides are new deploy inputs). OT-B4: the new
`aiter_fse_moe.json` maps vLLM's AITER fused shared experts on bf16 experts (`shared_fusion` 'appended' when the
stage's routing ports hold the routed picks only, the plain path when they hold the router's combined buffer).
Both are source-read only: no checkpoint of a model using them is local.

## The switches that decide whether this stage passes

1. **The weight layout** (`*_STRIDES`, `W_TILE_N`). vLLM hands aiter's a16w4 kernel transposed views;
   aiter's CK MoE gets fp8 / bf16 weights **shuffled in place**: the tensor still reports
   `[E, N, K]` with dense strides, but the bytes are in (n1, k1, k2, n2, k3) tile order. Reading it
   through the strides alone is garbage that still looks like random numbers (err/tol 16-18 in the
   bench). The table derives `w_tile` from the backend, not from the tensor.
2. **Gate / up order** (`GATE_UP`). Interleaved vs `[gate | up]`: wrong by O(1) everywhere (err/tol 35).
3. **The activation quant** (`ACT_Q`). aiter's block-scaled fp8 MoE quantises x and the bf16
   intermediate to fp8 per 128 values. On random inputs leaving it out moves the output by about 0.6 -
   0.9 of the tolerance (which itself has to carry one fp8 rounding of the intermediate); the bench's
   context 4 (each group's amax on a zero weight column, the other values in the fp8 subnormals) makes
   it 6x the tolerance. The x quant is computed bit-exactly like the reference (`act_quant_fp8` with
   the backend's fp32 steps), so it is not a tolerance term.
4. **The fp8 format** (`W_FMT`). gfx942 loads e4m3fnuz (vLLM normalises the checkpoint's e4m3fn);
   decoding with the other format halves / doubles every weight.
5. **The bf16 roundings** (`GU_FMT`, `GATE_ACT_FMT`, `INTER_FMT`, `EXPERT_OUT_FMT`, `COMBINE_FMT bf16`).
   Each is one bf16 rounding of a vector; the bench measures their effect at 0.05 - 0.2 of the
   tolerance, because the tolerance budgets one or two bf16 ulps for every rounding whose input
   differs between kernel and reference. **The stage gate cannot tell a kernel that skips one of them
   from one that does it** -- they are read from the backend source (tables), implemented exactly in
   the template, and checked bit-for-bit only where the bench output is exact (the fp8 shape's gate
   runs report max_rel_err 0.0). See Known limits.
6. **The activation** (`ACT_*`). swigluoai clamps the gate from above only and the up symmetrically,
   uses `sigmoid(alpha g)` and multiplies by `u + 1`; silu-and-mul without those is a different
   function on every element. V14 **situ** (vLLM `situ_and_mul`, `activation.py` `SituAndMul`): in
   fp32, `beta tanh(g / beta) sigmoid(g)` times `linear_beta tanh(u / linear_beta)`, one bf16 rounding
   (the activated gate is not rounded, unlike `silu_and_mul`: `gate_act_fmt` ""). Counter-proofs on
   the latent bench shape (top-16, up rows 16x larger so |u| reaches the clip): situ -> silu 19 - 76,
   beta 4 -> 1: 8.4 - 8.9, linear_beta 25 -> None 16 - 46, concat -> interleaved 65 - 129 (x tol);
   `gate_act_fmt` bf16 (0.16 - 0.17) and `gu_fmt` "" (0.18 - 0.22) are one bf16 rounding each and not
   separable, as for silu. The kernel forms tanh as `1 - 2 / (1 + exp(2 z))` through exp2.
7. **V13: the norms and where the routing weight goes** (`PRE_NORM*`, `POST_NORM*`, `GAMMA_AT`). Read
   off vLLM f09d5e30c `models/muse_spark/amd/{model.py, muse_moe_runner.py, ops/fused_norm_expand.py}`
   and `common/ops/fused_finalize.py` (the native reference; the real ops were run in the container:
   `fused_rmsnorm_expand` is bit-equal to the bench native's formula and writes the same row for every
   route -- one weight, not per expert; `fused_post_expert_finalize` is within 1 bf16 ulp of it on
   1e-4 of the elements, `$SCR/V13/probe_real_ops.json`). Counter-proofs on the bench (err / tol of
   the native with the switch flipped): no pre norm 9 - 29, gain 0 instead of 1: 39 - 57, weight first
   instead of after 1.4 - 1.9 (rows at rms 3); no post norm 9 - 24, gain 0: 52 - 69, weight after
   instead of first 1.1 - 1.3, weight first instead of after 1.9; eps: only on context 5 (rows
   at 2^-12, where the mean square is below the eps): pre 25, post 341. The routing weight after the
   norm is part of the post-norm switch: a weight before the norm cancels in it.
8. **V9: the runner's tail** (`OUT_SCALE`, `ADDEND`): `bf16(bf16(out) * s)` then `bf16(out + shared)`
   (vLLM `runner/moe_runner.py:403-420, 765-800`). Dropping the scale: 8.0 - 8.4 x tol; dropping the
   addend: 2.9 - 12.6 x tol. Applying the scale to the fp32 sum before the first bf16 rounding (one
   rounding fewer) is one bf16 rounding and not separable.

9. **OT-A3: the unfused mxfp4 path and the addend under TP** (`GU_FMT` / `GATE_ACT_FMT` on mxfp4, `addend_at`).
   Read off vLLM f09d5e30c `fused_moe/experts/gpt_oss_triton_kernels_moe.py:1304-1386` (3.8 branch) and the
   installed triton_kernels `matmul.py:393-394` / `matmul_details/_matmul.py:535-559`: the w13 matmul stores its
   fp32 result in bf16, the clamped SwiGLU writes a bf16 buffer, the w2 matmul multiplies its fp32 accumulator by the
   fp32 router weights and stores bf16, an fp32 `index_add` sums the k rows (in expert-sorted order) and rounds to
   bf16 once. The activation (`fused_moe/utils.py:584-599`, torch.compile inductor) computes clamp, silu and product
   in fp32 and rounds ONCE: the real compiled function on gfx942 matches that on 66303 of 66304 random elements
   and differs from the two-rounding form on 15308 of them -- so `gate_act_fmt` "". The one miss is one bf16 ulp
   on an element whose fp32 value lies 3 fp32 ulps from the bf16 rounding midpoint (g = -12.8: an fp32-level exp
   difference); the first probe's automatic verdict (`A3/probe_act.json`) said "neither" because it allowed no
   fp32-level miss at all, the re-run with that allowance stated (one bf16 ulp, <= 8 fp32 ulps from the midpoint)
   says "one_rounding" (`<dev>/op_tpl_dev_v3/A3/probe_act2.json`). Under TP the runner adds the shared
   expert's un-reduced partial to the routed partial in bf16 and all-reduces the sum once (the prepare/finalize
   `MoEPrepareAndFinalizeNoDPEPModular` does not reduce: `runner/moe_runner.py:423-517, 765-800`). Counter-proofs
   on the bench (err / tol of the native with the switch flipped, `<dev>/op_tpl_dev_v3/A3/logs/check_op_model_fix.log`):
   concat -> interleaved 31 - 40, clamp 10 -> none 0.9 - 15 (context 2 puts 9 % of g over 10), clamp 7 -> none 7 - 33,
   addend dropped 13 - 18. `gu_fmt` bf16 -> "" (0.12 - 0.21), `gate_act_fmt` "" <-> bf16 (0.12 - 0.14), `inter_fmt`
   (0.13 - 0.18), `expert_out_fmt` (0.10 - 0.13), the all-reduce rounding rne <-> trunc (0.06 - 0.08) and `addend_at`
   "partial" vs vLLM's other form (the shared partials all-reduced on their own, then `shared_output + fused_output`
   in bf16: 0.07 - 0.09) are one bf16 rounding / one ulp each and not separable (known limits, as for the other
   formats). The fix round dropped an earlier counter-proof for `addend_at` (10 - 15) that added only rank 0's
   shared partial after the all-reduce -- a form no backend runs.
   `gu_fmt` / `gate_act_fmt` are required for mxfp4 too (fix round, `REQUIRED_MX`): backend facts with no default,
   since the gate cannot catch a wrong value. The fused aiter a16w4 kernel keeps both in fp32 (`''`: aiter
   `_triton_kernels/moe/moe_op_gemm_a16w4.py:303, 362-364` runs `_swiglu` on the fp32 accumulator,
   `_triton_kernels/moe/activations.py:41-59` computes `s * linear` in fp32); `aiter_w4a16_moe.json` must state
   that (`<dev>/op_tpl_dev_v3/A3/SHARED_REQUESTS.md` R6).

10. **OT-B1: the W4A4 quant and the aiter CK layout** (`ACT_Q` "mxfp4", `ACT_SCALE_ROUND`, `W_TILE_N`, `SCALE_SWIZZLE`).
   Read off vLLM f09d5e30c (`models/muse_spark/amd/muse_moe_runner.py:414-551, 598-647`,
   `fused_moe/oracle/mxfp4.py:1280-1311` e8m0_shuffle + shuffle_weights, `experts/rocm_aiter_moe.py:481-491`
   aiter quantises the inputs itself, `:673-692` gfx950 only) and the installed aiter 0.1.26 (`fused_moe.py:999-1081`
   q_dtype_a fp4x2 for silu, `:4738-4762, 4959-4972` x and the bf16 stage-1 output through
   `fused_dynamic_mxfp4_quant_moe_sort`; aiter_meta `csrc/kernels/quant_kernels.cu:2493-2640` absMax from 1e-10,
   `include/mx_quant_utils.h:130-160, 221-228` RoundUp = ceil_pow2(amax * fp32(1/6)); `ops/shuffle.py:149-211,
   343-376` the two tile orders; the CK `gridwise_moe_mx_gemm_bpreshuffle.hpp:1508-1512, 1640-1710` up rows in the
   second half, silu(gate) * up on fp32 accumulators, stage 2's routing weight on fp32). The e2m1 rounding is
   aiter's torch reference (`ops/quant.py:97-200`, `utility/fp4_utils.py:268-386`: nearest even, saturating), which
   "mirrors the HIP path" -- the gfx950 convert itself was not run. Counter-proofs on the bench (err / tol of the
   native with the switch flipped, `<dev>/op_tpl_dev_v3/B1B4/logs/check_op_model*.log`): no activation quant 1.4 -
   2.1 (W4A4 cktile) / 1.1 - 1.3 (floor shape), rceil <-> floor 1.5 - 2.1 / 1.1 - 2.0 (context 6: every group's
   amax on a dead w13 column, 6 or 7 x 2^-2, the other values between e2m1 grid points), tile shuffle dropped 5.9 -
   8.2, scale swizzle dropped 5.9 - 7.3, gate / up 6.2 - 7.7, post norm dropped 1.4 - 21. Not switches at all:
   `act_q_op` (the quotient by a power of two is exact) and `act_scale_op` -- amax / 6 and amax * fp32(1/6) take the
   same ceil power of two on **every** fp32 amax (exhaustive over two binades, 16.7 M values, 0 differ: the
   multiply's error is under half an ulp exactly where a power of two is reached); the floor rule multiplies by
   1/4. The tolerance counts the intermediate's quant as one e2m1 rounding (u = 2^-2) where kernel and reference
   intermediates differ, as the fp8 path counts its fp8 rounding: tol ~0.55 on the W4A4 shapes, which is why the
   activation-quant counter-proofs are only 1.1 - 2.1 x (known limits). The x quant is no term: both sides
   quantise the same bf16 with the same fp32 steps (two implementations, bit-identical: L1 quant selftest).
11. **OT-B4: the appended shared experts** (`SHARED`, `SHARED_ID0`, `SHARED_SCORE`). MuseSpark has none (its
   config rejects them, `transformers_utils/configs/muse_spark.py:333-334`); the form is vLLM's AITER fused shared
   experts (`experts/rocm_aiter_moe.py:63-163` constant shared ids / weights after the routed columns,
   `expert_map_manager.py:255-273, 440-452` score 1.0, local experts + n_shared; `models/deepseek_v32/amd/model.py:
   235-340` the widened shared MLP split into n_shared expert slots). Counter-proofs: shared picks dropped 1.7 - 2.3
   (W4A4 floor shape) / 9.0 - 13.2 (bf16), score 0.5 instead of 1.0 0.87 - 1.15 / 4.5 - 6.6, the first shared id
   off by two 5.3 - 6.4 / 31 - 45; the bf16 combine of the shared rows (0.06 - 0.10) is one bf16 rounding, as for
   the routed rows.

Tensor parallelism (version 5): at `tp > 1` every rank holds `INTER / tp` columns of each expert and the model
all-reduces the MoE output. `AR` / `AR_ROUND` come from `op_spec.tp` and `allreduce.round` (`rne` | `trunc`, the
`tp_all_reduce` table's `ar_round`; refused when absent; W8: `AR_ORDER` from `allreduce.order` as in the linear
template, rendered only when stated): the device function computes this rank's bf16 partial;
in a skeleton all-reduce slot it takes `partial_only=True` (the partial through `io.store`, no publish: the skeleton
sums and publishes), and the standalone launcher sums the TP group's partials with mk_runtime's all-reduce (the
linear template's code). A post-norm or an output scale at `tp > 1` is refused (the model applies them to the
summed output); an addend at `tp > 1` only with `addend_at` "partial" (OT-A3: it is the rank's partial, added
before the all-reduce -- the combine already adds it before the partial store). Weight paths may be layer_capture
deep paths (`module.path|attr.chain`). Version 6 (OT-A3) adds the multi-rank bench (template_gate U1): three tp > 1
shapes whose ranks' shards come from `(shape, rank)` seeds, the native all-reducing its bf16 partial over the
harness's process group.

## Shape of the code

```
stage_<id>(ctx, io, *, tid, bid, n_blocks, port_x, port_ids, port_wts, w13, w2, ws, port_out,
           w13_scale=None, w2_scale=None, w13_bias=None, w2_bias=None, width, partial_only=False)
```

- The ports are read and written through `io.load` / `io.store` (sc1) when they are hand-offs, plain
  loads / stores otherwise; the weights, scales and biases are stage arguments (bf16 weights have no
  scales); `ws` is the stage's scratch (`ws_bytes(width)`: fp32 `[rows, k, hidden]` accumulators and
  two arrival counters per row), zero before the first call and left zero by every call.
- One task is one **(row, pick, slice of `SLICE` intermediate columns)**: `SLICE` is 32, or
  `ACT_GROUP` with `ACT_Q` (the second GEMM's input is quantised per group, so a task needs the whole
  group). `WIDTH * TOPK * INTER / SLICE` tasks over a grid-stride loop, so the stage is correct for
  any `n_blocks >= 1`. A task stages the row of x in LDS (with `ACT_Q` one wave per group quantises
  it in place: the fp8 values are exact in bf16, the fp32 group scales sit next to the row), runs the
  first GEMM over the slice's `2 SLICE` w13 rows (lanes split k, one 32-value group per lane step:
  16 bytes + one e8m0 byte for mxfp4, 32 bytes + the block's fp32 scale for fp8, 64 bytes for bf16;
  8 rows per lane group, a reduce-scatter leaves a row's sum in one lane and its partner row's one
  exchange away), rounds `g` / `u` to `GU_FMT`, applies the activation (`silu(g)` rounded to
  `GATE_ACT_FMT`), rounds `h` to `INTER_FMT` (with `ACT_Q` wave 0 quantises the slice's `h` in LDS),
  then multiplies the slice into the matching groups of **every** w2 row and adds the partial sums to
  `ws[row, pick]` with `buffer_atomic_add_f32`.
- Tile-shuffled weights: a 32-value group of row n is `CHUNKS` 16-byte pieces at
  `e S_e + (n / 16) 16 K + g 16 * 32 + c 16 * 16 B + (n % 16) 16 B` -- the 32-value lane group is
  exactly one shuffle tile in k, so the shuffle costs one divide per row and nothing per group.
- The last of a (row, pick)'s tasks to arrive (an agent-scope counter; data read and written with
  coherent sc1 accesses) adds `b2`, multiplies by the routing weight, rounds to `EXPERT_OUT_FMT` and
  stores the expert row back in place. The last expert row of a row to finish sums the k rows in pick
  order (rounding the running sum to bf16 after each add with `COMBINE_FMT bf16`), stores the output
  row, zeroes the accumulators and counters, and publishes the output tile. Nobody waits on another
  block, so there is no deadlock at any block count and no grid barrier.
- Decodes: e2m1 in software (gfx942 has no fp4 convert: magnitude bits to bit 22 + `0x3F000000`,
  `2 f - 1` for codes 0 and 1, sign or-ed in); fp8 with `cvt_f32_fp8` (the arch's format); bf16 by
  shifting into the top half of an f32. The activation quant rounds with `cvt_pk_fp8_f32` (RNE,
  subnormals kept: bit-identical to torch's conversion on the bench).

### OT-B1 / B4 additions to the code

- W4A4 (`ACT_Q` "mxfp4"): the x row and the slice's `h` are quantised in LDS as for fp8, but a 32-value group is half a
  wave (`LPG` 32 lanes, one value each, a segmented max; `GPW` 2 groups per wave), the scale is the exponent field of
  amax op 6 (or x 1/4) plus the ceil step, and `_fp4_round` saturates at 6 and rounds q / step to nearest even
  (`math.roundeven`; step 0.5 / 1 / 2 below 2 / 4 / 6). GEMM1 multiplies each group's exact e2m1 dot by the weight's
  and x's power-of-two scales, GEMM2 by the weight's and the slice's.
- Tile-shuffled mxfp4 (`W_TILE_N`): row n's first piece at `(n / T) T K/2 + (n % T) 16`, group g at `(g / 2) 32 T +
  (g % 2) 16 T` bytes; swizzled scales (`SCALE_SWIZZLE`): row m = e N + n at `(m / 32) 32 Kp + (m % 16) 4 + (m % 32) /
  16`, group g at `(g / 8) 256 + (g % 4) 64 + ((g % 8) / 4) 2` -- one row part per GEMM row, one group part per lane
  step (aiter `mx_scale_shuffle_idx`).
- Shared picks (`SHARED`): `NPICK = TOPK + SHARED` picks per row (the `# shared-off` / `# shared-only` lines `fill`
  keeps or drops, so a stage without them renders and fills as before); a pick j >= TOPK reads routed pick 0's words
  (a valid element) and replaces them by `SHARED_ID0 + j - TOPK` and `SHARED_SCORE`. The workspace, the arrival
  counters, the combine loop and `mk_stage`'s block count use NPICK.
- `mk_stage._strided` accepts an mxfp4 byte tensor of any one-byte dtype (uint8, float4_e2m1fn_x2, float8_e8m0fnu) held
  as `[E, N, K]` as well as `[E, K, N]` (vLLM keeps the CK layout's tensors N-major).

## Resources

`params.py` estimates VGPRs per weight format -- mxfp4 200, fp8 320, bf16 192 -- (accumulators, one
group's weight words per row slot, 32 x values, the decode temporaries; fp8 with `ACT_Q` keeps the
slice's 128 quantised `h` in registers for the second GEMM), LDS `2 * HIDDEN + 4 * SLICE + 16` bytes
(+ `4 * HIDDEN / ACT_GROUP + 16` with `ACT_Q`), no scratch, and refuses a stage whose estimate is
over the skeleton's budget. The gate checks the real ISA on gfx942: 110 to 191 VGPRs over the mxfp4
shapes, 312 for the fp8 shape (H 7168, `ACT_Q`), 166 for the bf16 shape, no spills. A slot that must
stay under 128 VGPRs needs a smaller `EXPERTS_PER_PASS`. The workspace is
`4 * WIDTH * TOPK * (HIDDEN + 1) + 4 * WIDTH` bytes of device memory, held by `mk_stage.py`.

### V13 / V9 additions to the code

- `PRE_NORM`: after the x row is in LDS the block forms its sum of squares (a wave butterfly, then the
  waves' partials added in wave order from a 64-byte LDS slot), `r = rsqrt(sum * (1 / H) + eps)`, and
  rewrites the row in place as `bf16(x r w)` (or `bf16(x w r)`); every task of the row recomputes it
  (a few hundred FMAs per thread, nothing next to GEMM1).
- `POST_NORM`: the task that finishes a (row, pick) reads the accumulator row twice: once for the sum
  of squares of `round(acc + b2, EXPERT_OUT_FMT) (x w)`, once to store `y * rsqrt(sum / H + eps) *
  gamma` back as fp32; the row's last finisher sums the k rows in pick order and multiplies by `w`
  when the weight comes last.
- `OUT_SCALE` / `ADDEND`: the combine rounds to bf16, scales and rounds, adds the addend (a plain or
  hand-off bf16 load of the same element) and rounds. The addend's `io.wait_all` and argument lines end
  in `# addend-only` and are dropped by `fill` without an addend (the gate requires every io call to
  name a real port). With a norm or an addend the standalone launcher takes one argument list
  `(..., w13_bias, w2_bias, pre_norm_w, post_norm_w, addend, ws, out)`, unused slots carrying x.
- VGPRs measured on gfx942 (gate ISA, debug runs): 326 for the bf16 shape with both norms (H 4096),
  174 for the bf16 post-norm + scale + addend shape, 190 for the mxfp4 addend shape, no spills.
  `params.py` adds `PRE_NORM_VGPR` (160) to the estimate with a pre norm; a slot under ~330 VGPRs
  should take the pre norm in a separate rmsnorm stage instead (numerically the same: one norm, one
  bf16 store).

## Known limits and where the speed is

- OT-B1 / B4: **not verified on a real checkpoint** (no checkpoint of a model with W4A4 experts or fused shared experts
  is local) and **not on gfx950**, the arch the W4A4 path is deployed on (`arch_untested`): the template's numerics are
  gated on gfx942 with a software e2m1 decode and a software nearest-even e2m1 rounding; no performance claim for
  gfx950 (no scaled-fp4 MFMA here).
- OT-B1: aiter's tuned-config dispatch can send an a4w4 MoE to other kernels (FlyDSL, Opus, the inline-quant block_m 16
  kernel, a stage 1 that quantises its fp32 output directly instead of storing bf16 first): their quant and epilogues
  were not read. The mapped form is the CK 2-stage path with the separate quant kernels (`inter_fmt` bf16); a stage 1
  with a fused fp4 output would be `inter_fmt` '' -- one bf16 rounding apart (0.11 - 0.36 x tol when flipped), not
  separable.
- OT-B1: the W4A4 tolerance carries one e2m1 rounding of the intermediate (u = 2^-2, inputs differ by its bf16 store),
  so it is ~0.55: whole-activation-quant and scale-rule counter-proofs pass only at 1.1 - 2.1 x tol (on context 6);
  layout / gate-up / norm switches at 1.4 - 21 x. `act_scale_op` and `act_q_op` cannot be counter-proven (they do not
  change the arithmetic, see switch 10).
- OT-B1: VGPRs of the W4A4 path on gfx942: 207 - 212 with plain strides, and erratic (150 - 429, AGPR-assisted, no
  scratch) with the tiled weights / swizzled scales -- 429 for the bench's cktile post-norm shape, 169 without its
  post norm, 150 without its activation quant, 423 without both (`<dev>/op_tpl_dev_v3/B1B4/isa_probe/isa_probe.json`):
  the estimate takes the largest (432), so a W4A4 tiled stage with an in-stage pre norm (+160) is over a 512 budget
  and refused; take the pre norm in its own rmsnorm stage.
- OT-B1: an mxfp4 table that does not state `act_q` means bf16 activations (w4a16): `act_q` is optional for mxfp4 (the
  w4a16 tables written before B1 state neither it nor `w_tile`); filed for the integrator to state `act_q` '' and
  `w_tile` {} there so both can become REQUIRED_MX (`<dev>/op_tpl_dev_v3/B1B4/SHARED_REQUESTS.md`).
- OT-B4: only the appended form with a constant shared weight. Per-token shared gates are the router's (the ports then
  carry the shared picks: the plain path with `top_k + n_shared` picks); shared experts in tensors of their own (e.g.
  aiter `fused_moe(shared_w1=..)` with another weight format) are refused; EP (a masked sentinel slot) is out of scope
  in the table. The shared rows join the routed rows in pick order (aiter's atomics: unspecified order, one bf16
  rounding each).

- OT-A3: on the unfused mxfp4 path the bf16 stores of the first GEMM's output (`gu_fmt`), of silu(g)
  (`gate_act_fmt`), of the intermediate and of the weighted expert rows, and the all-reduce's rounding (rne vs
  trunc, one ulp of the sum) are each below the stage tolerance when flipped (0.06 - 0.21 x tol on the tp shapes):
  source-read / probe facts, implemented exactly, not separable by the gate. The fp32 k-row sum runs in pick order;
  the backend sums in expert-sorted order (`index_add` over the stable sort by expert id) -- an fp32 reordering of
  bf16 rows, inside the tolerance.
- OT-A3 (fix round): `gu_fmt` / `gate_act_fmt` are in `REQUIRED_MX`: an mxfp4 table that does not state them is
  refused ("op_params is missing"). Until `aiter_w4a16_moe.json` states `''` for both (SHARED_REQUESTS R6, not this
  template's file) the stages on that table (MiMo experts_ar) are refused and `backend_table.py check` reports the
  gap; with R6 they derive byte-identically to version 6 (`<dev>/op_tpl_dev_v3/A3/r6_check.json`).
- OT-A3: `addend_at` has one value ("partial"). A backend whose fused output is already reduced adds the shared
  output after reducing it separately (`_maybe_reduce_shared_expert_output`, `runner/moe_runner.py:429-443,
  778-790`): two all-reduces, not one stage, so derive refuses it. The two forms differ by one bf16 rounding of the
  reduced sums (0.07 - 0.09 x tol): the gate cannot tell them apart, so "partial" rests on the source read
  (`prepare_finalize/no_dp_ep.py:60-61` `output_is_reduced` False) and the server-log fact
  `Using MoEPrepareAndFinalizeNoDPEPModular` (`oracle/mxfp4.py:2303`), not on a bench counter-proof.
- OT-A3: the TRITON_UNFUSED table maps gfx942, triton_kernels 3.8, clamped SILU, no biases, no EP, router weights
  on GEMM2, the no-DP/EP prepare/finalize; everything else is out of scope there (its `out_of_scope` rows).
- OT-A3: the multi-rank bench gives each rank random weights of its own (no checkpoint shard): the reference sums
  the ranks' float64 shard references and rounds as the deployed all-reduce does; the partials are not exact, so the
  reference does not round them (`ref_partial_fmt` "") and the tolerance carries each rank's bf16 partial store.

- V13: **tp > 1 with a post-expert norm is out of scope**. The route rows are partial sums under TP and
  the backend all-reduces them (in `VLLM_ROCM_MUSE_MOE_REDUCE_DTYPE`: bf16, or fp32 by default) BEFORE
  the norm; a stage cannot. A cut "experts -> route rows -> all-reduce -> finalize" needs a route-rows
  output mode and a finalize stage (filed in REQUESTS.md). At tp 1 the reduce dtype has no effect
  (no all-reduce): `combine_fmt` stays fp32 (the finalize sums the normalised rows in fp32).
- V13: the MuseSpark-style MXFP4 experts are **W4A4** (aiter CK, gfx950; x and the intermediate
  quantised to MXFP4 per 32 at run time): out of scope until v6 -- **superseded by v7 (OT-B1)**:
  `act_q` "mxfp4" implements them and `post_norm_moe.json` maps `experts_weight_fmt` 'mxfp4_w4a4'
  (source_read only, not verified on a real checkpoint, gfx950 arch_untested; see the OT-B1 limits above).
- V13: the route row's bf16 rounding before the post norm (`EXPERT_OUT_FMT` with `POST_NORM`) is one
  bf16 rounding (0.07 - 0.12 of tol when flipped) and the post norm's eps is invisible once the experts
  read normalised rows (both are source-read; the eps is checked on the shape without a pre norm).
- V13: the backend's finalize switches to a loop kernel (`x * (1 / sqrt(var + eps))`, then `* tw`)
  above `block_k * block_h > 65536` (e.g. H > 8192 at k 8); the template forms the tiled kernel's
  `x * (rsqrt(.) * tw)`. One fp32 rounding apart, inside the tolerance.
- V9: the addend is mapped at tp 1 only (`aiter_w4a16_moe.json`, and since V14 `unquantized_moe.json`
  / `aiter_fp8_block_moe.json`): under TP the runner adds the shared output before or after the
  all-reduce depending on `_fused_output_is_reduced`, not read per backend.
- V14: **situ is mapped for vLLM's TRITON unquantized path only** (`unquantized_moe.json`). On AITER,
  vLLM sends SITU to `ActivationType.Situv2`, which aiter dispatches only for per_1x32 MXFP4 weights
  through FlyDSL a16w4 / a8w4 / a4w4 kernels (their numerics are not read; a missing linear_beta
  becomes 1.0 inside aiter, not "unset"): out of scope in `unquantized_moe` (AITER), `aiter_fp8_block_moe`,
  `aiter_w4a16_moe` (its w4a16 Triton path has no SiTU) and `post_norm_moe` (silu-only stack). A
  table for aiter's MXFP4 Situv2 path would be a new backend entry.
- V14: the fp8 `ACT_Q` uses the format's max (240 e4m3fnuz / 448 e4m3), aiter's HIP quant; there is
  no `act_max` switch here because no mapped MoE backend uses vLLM's 224 (`aiter_fp8_block_moe.json`
  requires aiter; vLLM's TRITON fp8 MoE is not a table).

- **bf16-level roundings are not separable by the stage gate** (`GU_FMT`, `GATE_ACT_FMT`, `INTER_FMT`,
  `EXPERT_OUT_FMT`, `COMBINE_FMT bf16`): flipping one in the bench's native moves err/tol from 0.03
  to 0.05 - 0.2 (template_dev_v2 V8 report). They are source-read facts (`status source_read` in the
  tables); a check of them needs a bit-level comparison of an intermediate, which the harness does
  not have.
- aiter's CK stage 2 adds the expert rows into the bf16 output with atomics, in an unspecified order;
  the template adds them in pick order with the same bf16 rounding per add. The two differ in which
  partial sums get rounded, inside the combine term of the tolerance.
- The fp8 activation quant models aiter's HIP kernel as an IEEE `1 / scale` and an RNE convert;
  vLLM's own C / Triton group quant uses fp8 max 224 on FNUZ, not 240: a backend that quantises with
  it (vLLM's TRITON fp8 MoE) is not covered by `aiter_fp8_block_moe.json` (out of scope there).
- Above 32 tokens aiter's default heuristics take a 1-stage asm kernel for block-scaled fp8 (not
  read; out of scope in the table). A tuned-config row for the exact shape can also pick other kernels.
- At one row the mxfp4 dev-model shape (256 experts, k 8, hidden 4096, inter 512) reads 24 MiB of
  expert weights and takes about 130 us on gfx942, bound by the software e2m1 decode on
  `TOPK * INTER / 32` = 128 CUs, not by HBM. With `ACT_Q` (`SLICE` 128) a fp8 row of the 7168 x 256
  shape spreads over only `TOPK * INTER / 128` = 16 CUs. Candidates, in the order they are likely to
  pay: a k-split of the first GEMM so a row uses more CUs; MFMA fp8 dot products; software pipelining
  of the weight loads.
- The k accumulators of the second GEMM are added with atomics, so the fp32 order of the partial sums
  varies from run to run (well inside the tolerance).
- Calls that share a workspace (same width, same device) must not overlap; a stream does that.
- The first call per width must run eagerly (it zeroes the workspace); `mk_stage.py` raises if it is
  inside a graph capture.
- Only mxfp4 weights with unswizzled e8m0 scales or aiter's 32 x 8 scale tile (OT-B1); the gfx950 scaled MFMA paths
  are not this kernel.
- An expert id outside `[0, N_EXPERTS)` (expert parallel: another rank's expert) is not skipped; the
  bench never produces one.

## Verification

`scripts/template_gate.py check --template moe_experts --root R` builds one synthetic stage task per
entry of `op_model.SHAPES` -- random weights laid out through each shape's strides (mxfp4: three
layouts with padding; fp8: the 16 x 32 tile shuffle with fp32 block scales; bf16: dense), three or four
routing / input patterns redrawn per seed, a float64 reference that dequantises only the routed
experts (`ref_stage_lib.moe` + `dequant_mxfp4` for mxfp4; for fp8 / bf16 `op_model._ref_wide`:
`dequant_block` of the un-shuffled codes, `act_quant_fp8` with the backend's fp32 steps, every bf16
rounding of the shape), and a vectorised torch implementation of the same backend arithmetic as the
baseline leg -- and runs the real `stage_gate` on each: oracle, shape, static, run, hollow,
blocks 1 / 7 / 304, the ISA budget and the io leg. `provenance.json` records what was taken from
upstream and what was not. V13 / V9 shapes add the float64 pre norm (rounded to bf16 at the backend's
store), the per-route post norm with the routing weight after it, and the bf16 tail (`_tail64`: output,
scale, addend, each rounded); the reference dequantises only the routed experts, one at a time. The
V14 shape (`bf16_situ_latent_e64_k16_h2048_i256_w2`: latent hidden 2048, top-16, situ beta 4 /
linear_beta 25, the TRITON roundings) adds the float64 SiTU (`op_model._situ`) at the same rounding
points.

OT-A3 (version 6) shapes run in template_gate's multi-rank mode (U1): `mxfp4_concat_clamp10_addend_ar_tp4_trunc_
e256_k6_h4096_i512` (the development model's experts_ar on the TRITON_UNFUSED backend, tp 4 over GPUs 4+5+6+7,
truncating all-reduce, shared partial addend), and two foreign tp 2 shapes on hidden axes:
`mxfp4_ilv_gu_siluround_ar_tp2_rne_nouter_e64_k4_h2048_i256_w2` (interleaved, `[N, E, K/2]` storage, unclamped silu
with silu(g) rounded, no addend, rne all-reduce, hand-off output) and
`mxfp4_concat_clamp7_addend_ar_tp2_trunc_padded_e32_k4_h1536_i384_w3` (padded rows, clamp 7, fp32 intermediate,
bf16 routing weights, shared partial addend, trunc). Every rank builds every rank's shard from `(shape, rank)` seeds
(rank 0 = the tp 1 draw); x, the ids and the routing weights are replicated, the addend is per rank; the native
all-reduces its bf16 partial over the harness's process group; the reference is `template_cases.allreduce_ref` of
the ranks' `ref64` (with `gu_round` / `act_inner_round` of `ref_stage_lib.moe` for the unfused roundings).
`x_scale` 3 - 4 puts 0.5 - 30 % of the gate / up values over the clamp limit. Gate record (fix round, all 12
shapes): `<dev>/op_tpl_dev_v3/A3/tg_final/template_gate.json`.

OT-B1 / B4 (version 7) add three foreign tp 1 shapes: `mxfp4_w4a4_cktile_swz_postnorm_e64_k8_h2048_i256_w2` (W4A4 on
the aiter CK layout: tile-shuffled bytes and the 32 x 8 scale tile, rceil, bf16 intermediate, unweighted route rows
and the post-expert norm finalize: the deferred-finalize stack's MXFP4 experts), `mxfp4_w4a4_floor_shared2_padded_
e66_k4_h1536_i384_w3` (W4A4 with the floor rule on padded strided storages, the fp32 intermediate quantised directly,
two appended shared experts, a bf16 running sum) and `bf16_cktile_fse_shared2_e34_k6_h2048_i704_w2` (bf16 experts on
the AITER tile shuffle with two appended shared experts, vLLM's fused shared experts). The W4A4 shapes' w13 has a
dead column per 32-group and context 6 puts each group's amax there (6 or 7 x 2^-2), so the scale rule decides the
codes of the other values. The float64 reference of the new mxfp4 shapes is the per-pick reference (`_ref_wide`)
with an independent e2m1 decode (`_mx_values64`) and quant (`_mxq64`: frexp scale, grid search), the tile / swizzle
undone by `_mx_logical` (checked against aiter's own shuffle formulas re-applied: 0 bytes differ). Gate record (all
15 shapes): `<dev>/op_tpl_dev_v3/B1B4/tg_final/template_gate.json`. That run and the A3 one were on the v3 tree;
SHAPES now has 16 (main's `fp8blk_tiled_actq_e256_k8_h4096_i512_sglang`, gated on main only), and a gate of all 16
together is still pending.
