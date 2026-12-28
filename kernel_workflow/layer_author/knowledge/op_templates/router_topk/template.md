# op template `router_topk`

MoE router: the gate GEMV, the scoring function, optional grouped selection and a correction bias,
top-k, renormalisation and the routed scale, as one device function that fits one slot of a fused
layer kernel. Copy it, fill the parameter block, run the stage unittest.

## Does it fit this stage?

| It fits | It does not |
|---|---|
| hidden rows in (`[rows, hidden]`, bf16) and `topk_weights` fp32 or bf16 + `topk_ids` int32 `[rows, k]` out | a router that also emits expert counts, a sorted token list or a dispatch layout -- that is the MoE dispatch, not this op |
| a gate weight `[experts, hidden]` row-major in bf16 or fp32 | a quantised gate weight, a gate with a bias term in the GEMV, a transposed gate |
| softmax, sigmoid or sqrtsoftplus (`sqrt(softplus(l))`, V-A2) scoring, an optional per-expert correction bias (bf16 or fp32) added for selection only | other scoring functions, a learned temperature, softcapped logits |
| V-A2: the token-id **table** selection (`selection "table"`): ids = an int32 / int64 `[vocab, k]` table at the row's int32 / int64 token id (a second, integer `[rows]` input port), in the table's column order (a repeated expert counted twice), weighted by the elementwise scores (sigmoid / sqrtsoftplus) of those k experts, renormalised and scaled | a table selection with softmax scores (needs every logit; no backend read does it), with a bias, with grouping; image-sentinel rows routed by a vision bias (`bias_vl`); padding rows written as id -1 (`is_padding`) |
| ungrouped top-k, or grouped top-k (`n_group` groups, `topk_group` kept, group score `top2_sum` or `max`) | a hierarchy deeper than one level of groups, node-limited routing that needs device placement |
| up to 512 experts, `k <= min(experts, 64)`, hidden a multiple of 512 (bf16 gate) / 256 (fp32 gate) | other hidden sizes -- `params.py` rejects them rather than pad |
| renormalisation on or off (with an epsilon **added** to the sum, or with the `sum > 0 ? sum : 1` zero-sum guard), any positive routed scale | shared-expert weights folded into the router output, a `max(sum, eps)` denominator |
| fp32 logits from an fp32-exact GEMM (`logits_fmt` `bf16x3`: an fp32 gate split into three bf16 planes, or any fp32 router GEMM), optionally multiplied by a constant before scoring (`logit_mul`) | a multiplier on bf16 logits (whether the product is rounded again is backend-specific and not read) |
| ties to the lower id (stable sort, `torch.topk`-style frameworks) or to the higher id (aiter's packed-key top-k), or (D4, plain top-k) by aiter's register top-k lane rank (`tie_order`); ids in pick order or sorted by expert id | an unsorted top-k whose order is an implementation accident, a min-unique (HERD) routing |

`params.py derive(op_spec, op_params, gfx=...)` says which of these hold and returns either the
parameters or the reasons; it never guesses a numerics switch.

More than 512 experts (8 per lane of one wave) is rejected by `MAX_EPL`, not extended: a router of a
1024-expert model needs a two-wave selection, which is a template change, not a parameter. (The table
selection ranks nothing, so `MAX_EPL` does not bound it; its k is at most 64, lane j = column j.)

### Which vLLM routing kernels map onto it (V7, 2026-11-14)

| vLLM router / kernel (ROCm) | routing method | op_params (table) |
|---|---|---|
| monolithic aiter w4a16 MoE, flat Triton top-k | Renormalize / RenormalizeNaive / DeepSeekV3 ungrouped | `aiter_w4a16_moe.json`: ties `higher_id`, `expert_asc`, sigmoid `unbias fp32_sub`, `renorm_eps 1e-20`, weights in the logits dtype |
| monolithic aiter w4a16 MoE, grouped Triton top-k | DeepSeekV3 grouped | mapped in `aiter_w4a16_moe.json` (`lower_id`, `score_desc`, unbiased weight, `top2_sum`) but **out of scope**: its top-2 group score drops every expert equal to the group max (exact-tie quirk) |
| `GroupedTopKRouter` + aiter `biased_grouped_topk` (opt_sort kernel: 256 experts, 8 groups, keep 4, top-8) | DeepSeekV3 | `aiter_fp8_block_moe.json` / `unquantized_moe.json`: bf16 logits and bias, `top2_sum`, `lower_id`, `expert_asc`, `fp32_sub`, no epsilon, scale inside |
| `FusedTopKRouter` + aiter `topk_gating` (gfx942/950) or vLLM `topk_softmax` | Renormalize / RenormalizeNaive / Default | same tables: softmax over all experts in fp32, `lower_id`, `score_desc`, fp32 weights, no epsilon |
| V-A2: `FusedTopKBiasRouter` + vLLM's `topk_softplus_sqrt` C++ op (`csrc/moe/topk_softplus_sqrt_kernels.cu`, ROCm generic kernel) after an fp32 router GEMM (`GateLinear`, `torch.mm(out_dtype=fp32)` of a bf16 gate) | sqrtsoftplus with an fp32 selection bias (score layers) or a token-id table (hash layers), aiter's fused MoE on | `triton_unfused_mxfp4_moe.json` op `router_topk`: `sqrtsoftplus`, `""` logits, bf16 gate, bias `fp32` + `unbias fp32_sub` (score) or `selection "table"` + `table_fmt` + `id_order "table"` (hash), `lower_id`, `score_desc`, no epsilon, routed scale in the router, fp32 weights |
| everything else (other aiter grouped kernels, torch `grouped_topk` with `sorted=False`, `FusedTopKBiasRouter`'s softmax / sigmoid paths, `dsv4_topk` (aiter MoE off), HERD) | -- | out of scope in the tables (not read, or an unsorted order) |
| V12: a model-owned router Triton kernel (vLLM f09d5e30c `models/muse_spark/common/ops/fused_routing.py`) after an fp32 router GEMM (`amd/ops/router_bf16x3.py` from 16 tokens on gfx950, else `GateLinear` in fp32) | sigmoid (or softmax) + selection-only bias | `post_norm_moe.json`: fp32 gate, `bf16x3` / `""` logits, fp32 bias, `unbias ""`, `lower_id` (`tl.argmax`), `score_desc`, `renorm_eps` = division eps (+, 1e-15), `routed_scale` = route_scale, `logit_mul` 1.0 (the multiplier is folded into the weight at load) |

## Parameters

`WIDTH` and `HIDDEN` come from the stage's input shape, `TOPK` from the output shape, `N_EXPERTS`
must match the gate weight's first dimension. The rest is a statement about the **backend**, which
`params.py` requires explicitly (`op_params`), because none of it is visible in the op signature
and every one of them changes which experts are chosen or their weights. For vLLM's monolithic aiter
MoE, `scripts/backend_table.py resolve --backend aiter_w4a16_moe --op router_topk` computes all of
them (`knowledge/backends/vllm/aiter_w4a16_moe.json`).

| Parameter | Where it comes from |
|---|---|
| `WIDTH`, `HIDDEN`, `TOPK` | the stage's input and output shapes |
| `N_EXPERTS` | the layer's routed expert count (the gate weight's rows) |
| `SCORING` | the model config's scoring function (`scoring_func`: `softmax` / `sigmoid` / `sqrtsoftplus`) |
| `SELECTION` (V-A2, only with `"table"`) | optional `selection`: `"topk"` (absent; every table written before the key states it by omission and puts hash routing out of scope) or `"table"` (the layer passes a token-id -> expert-ids table). With `"table"` the parameters `TABLE_FMT` (`table_fmt`, required then: `CONDITIONAL_REQUIRED`), `TID_FMT` / `TID_PORT` / `TID_HANDOFF` (the integer `[rows]` input port of the stage) and `TABLE_PATH` (the second `op_spec.weights` entry) exist; a top-k stage has none of them (its parameter block is unchanged; the stage source states their off values above the block) |
| `LOGITS_FMT` | the dtype the backend materialises the gate logits in: `bf16` for an `F.linear` in the activation dtype, `""` (fp32) for an fp32 router GEMM (vLLM's `gate_linear` / ROCm fp32 router GEMM), `bf16x3` for the fp32-exact split GEMM of an fp32 gate (three bf16 planes summing exactly to the weight, fp32 accumulation). The template rounds its fp32 logits only for `bf16`; `""` and `bf16x3` run the same fp32 FMA GEMV and carry the same fp32 dot term in the tolerance (both sides fp32-exact, nothing added for the split; `bf16x3` requires `WEIGHT_FMT fp32`) |
| `LOGIT_MUL` | optional `logit_mul`: a constant the fp32 logits are multiplied by before scoring (a router output multiplier the backend did not fold into the gate weight); absent = 1.0, no multiply. A backend that folds it into the weight at load (`post_norm_moe.json`) states 1.0 -- the stage then reads the folded weight |
| `WEIGHT_FMT` | the gate weight's dtype |
| `BIAS_FMT` | the correction bias's dtype (`e_score_correction_bias`), `""` for none |
| `N_GROUP`, `TOPK_GROUP` | `n_group` / `topk_group`; `GROUPED` is derived (`1 < n_group` and `0 < topk_group < n_group`), anything else is plain top-k |
| `GROUP_SCORE` | how the backend scores a group: `top2_sum` (sum of the two best, vLLM's `grouped_topk` with a bias) or `max` (vLLM without a bias) |
| `RENORMALIZE`, `RENORM_EPS` | `norm_topk_prob` / `renormalize`, and what the kernel adds to the sum (aiter's score mode: `1e-20`) |
| `RENORM_GUARD` (review fix of V-A2, only when on) | `renorm_guard`: `"nonpos_one"` when the kernel divides by 1 if the picked weights' sum is not > 0 (vLLM `topk_softplus_sqrt`: `sum > 0 ? sum : 1`), `""` when it divides by the sum as it is. Required with the table selection (`CONDITIONAL_REQUIRED`) and with `sqrtsoftplus` scoring (`required_for`; not in `CONDITIONAL_REQUIRED` because `backend_table.validate` counts every value of a computed scoring rule); absent on the older paths = `""`, what every table written before the key states by omission. With a nonzero `RENORM_EPS` it is refused (the order of guard and epsilon is not read off any backend) |
| `ROUTED_SCALE` | `routed_scaling_factor`, applied after renormalisation |
| `TIE_BREAK` | `lower_id` for a stable sort, `higher_id` for a max over a key with the score bits above the expert id (aiter) |
| `ID_ORDER` | `score_desc` when the k ids come out in pick order, `expert_asc` when the kernel returns them sorted by id (aiter) |
| `UNBIAS` | `""` when the weight is gathered from the unbiased score, `fp32_sub` when it is recovered as `fp32(s + b) - b` (aiter) |
| `W_OUT_FMT` | the weights tensor's dtype: aiter stores them in the logits dtype |
| `THREADS` | the skeleton's threads per block |
| `TIE_ORDER` | optional `tie_order` (D4): `""` (absent) = `TIE_BREAK` decides; `"aiter_lane_rank"` = equal biased scores go to the lower aiter lane rank (aiter's `topk_reg_kernel`, see below). Plain top-k with a multiple of 64 experts only |
| `SELECT_FMT` (F-24) | NOT ENABLED -- pending user decision U-9; leave it absent. Absent (or `""`) = the reference chooses on the float64 scores, the only approved selection and the behaviour of every table. `op_model.ref64` passes a stated value on to `ref_stage_lib.topk_route`, which refuses `"fp32"` unless the user has enabled it (U-9). A Contract author does not state it, try to enable it, or plan a fix on it. `params.derive` does not read it (nothing rendered; the fill sha is unchanged) |
| `IDS_FIRST` | the stage's own output order (`op_spec.outputs`): `run()` returns `(ids, weights)` when the stage lists the ids first (the `moe_routed` recipe does), else `(weights, ids)`; the harness pairs outputs by position (version 5) |

## The switches that decide whether this stage passes

A router's weights are smooth, its ids are not: one swapped expert is a failed stage. Four things
the op signature does not show decide the ids.

1. **The logits format** (`LOGITS_FMT`). A backend that computes the gate in bf16 rounds every
   logit to 8 bits of mantissa before scoring, and that rounding creates exact ties and reorders
   near-ties. Computing in fp32 and skipping the rounding is more accurate and picks different
   experts on the same input.
2. **Bias for selection, not for weights** (`BIAS_FMT`). The correction bias is added to the scores
   that choose experts; the weights are gathered from the unbiased scores. Using the biased score
   as the weight passes every id check and fails every weight.
3. **The group score** (`GROUP_SCORE`). `top2_sum` and `max` keep different groups on a large
   fraction of rows. vLLM switches between them on whether a bias exists, not on the model.
4. **Order and ties** (`TIE_BREAK`, `ID_ORDER`). The ids are compared position by position. A
   stable sort sends equal scores to the lower id and lists picks by score; aiter's top-k packs the
   score above the id, so a tie goes to the **higher** id, and returns the ids sorted ascending.
   `torch.topk` on CPU promises neither. Ties are not rare: bf16 logits produce them, and so does
   any pair of experts with identical gate rows.

Renormalisation happens before the routed scale, over the k picked weights only. With a bias, aiter's
weight is `fp32(s + b) - b`, not `s`: a few fp32 ulps of `s + b`, which matters only when `|b|` is
large next to `s` (`UNBIAS`).

### V12 (2026-11-14): the switches of a selection-bias router with a division eps

Read off vLLM f09d5e30c `models/muse_spark/common/moe.py:21-111` and `common/ops/fused_routing.py`
(the GPU path), and checked against the real op in the container (`$SCR/V13/probe_real_ops.json`:
ids equal to the bench native, weights 1.0e-7 - 1.7e-7 relative to it, on sigmoid / softmax, with and
without multiplier and eps).

- **Division eps is added, not a floor**: `score_sum + division_eps` (`fused_routing.py:114-116`,
  `moe.py:104-106`) -- `RENORM_EPS`. The bench's softmax shape uses eps 0.01 so that `+ eps` and
  `max(sum, eps)` give different weights (counter-proof: 438 - 6680 x tol); at the deployed 1e-15
  next to a sum of k sigmoid scores the eps is below the sum's fp32 ulp and cannot be told apart.
- **Select with the bias, weigh without it** (`fused_routing.py:35-43, 95-96`): `BIAS_FMT fp32`,
  `UNBIAS ""`. `fp32_sub` vs `""` is a few fp32 ulps of the weight: not separable (0.002 - 0.01 tol),
  by construction.
- **The multiplier** multiplies the fp32 logits before scoring (`fused_routing.py:88-89`), but a
  loaded model has it folded into the fp32 router weight (`amd/model.py:287-308`, called from
  `load_weights` through `materialize_residual_path_constants`): the deployed `LOGIT_MUL` is 1.0
  and the Freeze dump holds the folded weight. The softmax shape keeps an unfolded 0.5 (counter-proof
  1.5e4 - 9.8e4 x tol).
- **The fp32-exact router GEMM** (`amd/ops/router_bf16x3.py`): `hi + mid + lo == w` exactly and a
  bf16 x bf16 product is exact in fp32, so the logits are an fp32 dot; the template computes them
  with fp32 FMAs (identical code for `""` and `bf16x3`). The real op measured 6.2e-7 - 7.5e-7
  relative to float64 vs 6.6e-7 - 1.3e-6 for an fp32 `F.linear` (probe). Rounding them to bf16
  instead is caught (1.9 - 619 x tol).
- **Ties and order**: `tl.argmax` keeps the lower index (triton 3.8.0 `language/standard.py:147-160`),
  pick k is slot k: `lower_id`, `score_desc`, exercised by duplicated gate rows on both V12 shapes.
- **Not a switch**: the kernel forms `route_scale / (sum + eps)` once and multiplies each score by it;
  the template divides then scales. At most two fp32 roundings apart, inside the fp32 chain term.

### D4 (2026-11-16): SGLang's router, aiter's register top-k and its lane-rank ties

SGLang (22e1cb6d98) runs the MiMo router as `MoEGate` (bf16 x bf16 -> fp32 logits) and
`biased_grouped_topk_gpu` -> aiter `biased_grouped_topk(fp32 logits, fp32 bias, 1 group, keep 1,
renormalize, scale 1.0)` (`sglang/srt/layers/moe/topk.py:2132-2175`). aiter 285579b6 sends that call
(`topk_grp == num_expert_group`, wave 64, 64 | experts, 4 <= k <= 32) to `topk_reg_kernel<float, E/64,
biased>` (`csrc/kernels/topk_softmax_kernels_group.cu:739-1026`, gate `:1557-1575`), read here:

- score `sig = rcp(1 + exp2(-log2e * l))` in fp32 (`__builtin_amdgcn_rcpf`), selection value
  `sig + bias`, the weight the stored unbiased `sig` (`UNBIAS ""`);
- the picks: every value above a pivot and equal to it are candidates, sorted descending (bitonic), and
  each of the k slots takes the next value; **among equal values the lower `legacy_topk_tie_rank(id)`
  wins** -- `lane = (id >> 2) & 63`, `lane_rank = (~lane & 0x38) | ((lane >> 2 ^ lane >> 3) & 1) << 2 |
  (lane & 3) ^ (lane & 4 ? 3 : 0)`, `rank = lane_rank << 5 | (id >> 8) << 2 | (id & 3)` (`:310-339`). The
  fallback path (more than 64 candidates) uses the same order (`topk_candidate_better`). Pick j is
  written to column j: `ID_ORDER score_desc`, ties by rank: `TIE_ORDER "aiter_lane_rank"`. That rank
  is neither id order (across 8-lane blocks it prefers the higher id, inside one lane the lower id), so
  the bench shape `sig_bias_e256_k8_lanerank_sglang` names its twins (`dup_ids`) both ways and its test
  checks that both `lower_id` and `higher_id` route some bench row differently;
- renormalisation: `total` summed serially in pick order, then `w *= scale / total` (0 when
  `total <= 0`), no epsilon (`RENORM_EPS 0.0`).

The template packs `(0xFFFF - rank) << 16 | id` as the key's low word (`_lane_rank`), so its selection
and pick order are exactly aiter's on exact ties. **Caveats (fp32 rounding only, inside the weights'
fp32 chain term and the near-tie rule):** aiter's sigmoid uses the approximate `v_rcp_f32` and
`exp2f(-log2e * l)`, the template its own fp32 sigmoid; aiter forms `scale / total` once and multiplies,
the template divides then scales; the two sums are in different fp32 orders. None of these changes an
exact tie (both sides compute bit-equal scores for bit-equal logits), and a near tie that one fp32 ulp
can flip is what `layer_compare`'s `compare.router.tie_rel` already handles for a real stage (below).
### V-A2 (2026-11-18): sqrtsoftplus scoring and the token-id table selection

Read off vLLM f09d5e30c `csrc/moe/topk_softplus_sqrt_kernels.cu` (the ROCm generic kernel; the
`launchDsv4HashTopk` fast path at :745-760 is CUDA-only) and the Python router files cited in
`knowledge/backends/vllm/triton_unfused_mxfp4_moe.json` op `router_topk`, then checked against the real op in
the container (`$SCR/A2/probe/probe_real_op.json`: the C++ op vs `op_model.native` itself -- called with a
probe shape whose logits are the probe's, through an identity x and the logits as an fp32 gate -- on the same
fp32 logits: ids equal in 9 / 9 cases incl. exact ties, logits over [-30, 30], int32 / int64 tables and a
repeated table expert; weights 2.2e-7 - 7.6e-7 relative; on renormalised zero-sum rows (all-NaN logits,
logits of -120) the real op and the guarded native both give weights 0 and the native without the guard
NaN). Caveat: the installed vLLM that ran is a different commit (`0.32.1rc1.dev602+g5d35ce393`) from the
checkout whose source was read (f09d5e30c); the agreement shows the built kernel behaves as the read source on
these cases.

| switch | backend source | template | refutation (L1, `$SCR/A2/logs/check_op_model.log`) |
|---|---|---|---|
| `SCORING "sqrtsoftplus"`: `s = sqrt(l)` for `l > 20`, else `sqrt(log(1 + exp(l)))`, NaN -> 0 | :412-414, :498-512 | `_escore` (fp32 exp, add, log, sqrt; NaN select) | vs sigmoid 2.0e3 x tol, vs softmax 5.2e4 x tol (score shape); 3.3e3 x tol (table shape) |
| the `1 + exp(l)` add in fp32 (not `log1p`) | :502 (score rows), :425 (hash rows) `__logf(1.0f + __expf(val_b))` | same form | **blind** (0.0015 x tol): differs only where `log(1 + e^l)` cancels, i.e. for picked logits far below 0, which the bench redraws (`SP_FLOOR` -4); known limit |
| the `l > 20` switch | :412 | same | **blind**: `log(1 + e^l) == l` in fp32 above ~17; only `exp` overflow (`l > 88`) differs; known limit |
| score layers: weight = `fp32(s + b) - b` (`UNBIAS fp32_sub`) | :513-520, :582 | existing `fp32_sub` | **blind** (a few fp32 ulps of `s + b` with `|b|` ~ 0.1, as V12) -- taken from the source; known limit |
| ties -> the lower id; picks in pick order | :542, :563; picks written per round | `TIE_BREAK lower_id`, `ID_ORDER score_desc` | `higher_id` caught on the duplicated gate rows; `expert_asc` 3.3e3 x tol |
| renormalise as `w * (rsf / denom)`, no epsilon | :616-621 (score), :466-485 (table) | `w / denom * rsf` | the order (scale first vs divide first): **blind** (two fp32 roundings, as V12); known limit |
| `denom = sum > 0 ? sum : 1` (`RENORM_GUARD`, `renorm_guard "nonpos_one"`) | :469, :616 | `_finish_store`: `select(sum > 0, sum, 1)` before the divide | blind on bench rows (every bench sum is > 0); refuted on zero-sum rows (every picked score 0: all-NaN x, or sigmoid logits below -88): guard on -> weights 0 as the real op (probe), guard off -> NaN (`check_op_model.zero_sum`, DS / DH / foreign FD); on the GPU the filled stage writes 0 there (`$SCR/A2/logs/zero_sum_gpu.log`) |
| `SELECTION "table"`: ids = `tid2eid[token]`, column order, weights = the scores at those ids (no bias), a repeated expert counted twice | :417-494 | `_table_slice_experts`, `_table_store` | `selection topk` 1.3e4 x tol; ids sorted by expert 3.1e4 x tol; a repeated expert weighed once (`_dedup`) 2.2e4 x tol |
| `TABLE_FMT` / `TID_FMT` (int32 or int64; the backend casts the ids to the table's dtype) | :897-930; `fused_topk_bias_router.py:160` | 4- or 8-byte loads | int64 table read as int32 1.0e5 x tol; int64 token ids read as int32 1.1e5 x tol |
| routed scale in the router (`apply_routed_scale_to_output` False) | `layer.py:316-325`, kernel scale | `ROUTED_SCALE` | 4.3e3 x tol (score), 5.2e3 x tol (table) |
| renormalise on / off | kernel `renormalize` | `RENORMALIZE` | 1.9e5 / 1.0e5 x tol; off-shapes flipped on: 30 / 2.3e4 x tol |
| fp32 logits of a bf16 gate (`torch.mm(out_dtype=fp32)`) | `gate_linear.py:116-176` | `LOGITS_FMT ""` | rounding them to bf16: 346 x tol (score), 10.4 x tol (table) |

**The table form computes only the k table experts' logits.** A hash layer's weights need the scores of
its k table experts, nothing else: the GEMV slices are the table's columns (`SLICES = ceil(k / 4)` per row
instead of `ceil(experts / 4)`), so a 256-expert, k-6 row streams 6 gate rows instead of 256 -- the same
fp32 dots as the top-k form, in the same order, and a k / experts share of the bytes. The table entries
are loaded per task (uniform), clamped to a valid gate row for the address only. An int64 entry is
truncated to 32 bits first, as the backend does (`static_cast<int>` of the loaded value, :440-441, :475-476),
so an int64 entry that is a valid expert modulo 2^32 is that expert on both sides. An entry outside
`[0, experts)` after that is stored as read with a meaningless weight; the backend writes neither the id
nor the weight of such a slot (no lane matches it, :444-452), so the slot is undefined there (a known
limit: tables are assumed valid).

**Near ties and cancellation with sqrtsoftplus.** `d ln s / d l = sigmoid(l) / (2 softplus(l)) <= 1/2`,
so a logit error moves a score by at most half as much, relatively, as under sigmoid at large `l`; the
bench's near-tie margins (`_row_ok`) use that derivative plus the fp32 evaluation's own error
(`_sp_rel`), and the k-th / (k+1)-th, pick-order and bf16-neighbour rules are unchanged. What is new is
the evaluation's **absolute** error: `log(1 + e^l)` keeps an absolute `u` from the add, a relative
`u / softplus(l)` that grows without bound as `l` falls. Both the backend and the template compute that
form (the real op agrees with the bench native to 2.8e-7 even over logits in [-30, 30]), so it only
separates them from the float64 reference: the bench redraws rows whose **picked** experts have a logit
below `SP_FLOOR = -4` (a table pick can be any expert) and the tolerance carries the relative error at
the floor (`op_model._sp_bound`: exp `(20 log2 e + 2) u`, add `u / softplus(-4)`, log `2u`, halved by the
sqrt, plus its `u`, doubled when renormalised). A real hash-layer stage may see picked logits far below 0;
the layer comparison is RMS-floored there (`|ds| <= u / (4 s)`, at most ~`sqrt(u) / 2` absolute).
Exact ties keep the V7 conclusion: decided by the stated `TIE_BREAK` on both sides; aiter's grouped
top-k tie mis-selection stays unsupported (not this backend).

### Near ties: how the bench and a real stage handle them (re-checked for V7)

The ids are compared exactly, so the comparison must not depend on which side of an fp32 rounding a
near tie falls. The bench's rule (`op_model.make_inputs` / `_row_ok`), re-read on 2026-11-14:

1. **Redraw, never copy.** The reference routes on its own float64 logits; a row is redrawn (same
   generator, so the draw stays a function of shape / context / width / seed) when any decision is
   within the kernel's fp32 uncertainty of flipping: the order of the k picks, the k-th / (k+1)-th
   boundary, the kept-group boundary (with the group score's own uncertainty: one or two biased
   scores), and -- with `LOGITS_FMT bf16` -- a logit that can round to either bf16 neighbour. The
   margins are `8 u sqrt(H) |x . w|_2 + 4 u |l|` for a logit (the `sqrt(K)` random-sum bound times a
   safety factor), propagated through softmax / sigmoid, plus `8 u` relative for the score.
2. **Exact ties are kept on purpose.** Duplicated gate rows (with their bias) produce bit-equal
   scores; those rows are not redrawn, and the tie rule (`TIE_BREAK`) decides them on both sides.
   With bf16 logits, equal rounded logits of different experts are also exact ties.
3. **What re-reading the kernels changed.** (a) aiter's `biased_grouped_topk` opt_sort kernel
   writes the picks with a score above the k-th score in ascending id, *then* the ones equal to it:
   that is `expert_asc` except when the k-th score is tied with a higher-ranked pick. The 256-expert
   grouped shape therefore has no duplicated experts (`dup_pairs 0`): the bench does not certify an
   order the backend does not produce. (b) aiter's grouped Triton top-k (monolithic w4a16) builds the
   top-2 group score by suppressing *every* expert equal to the group max, so an exact tie at a
   group max scores the group with its third value: that path stays out of scope. (c) vLLM's
   `topk_softmax` and aiter's `topk_gating` both send ties to the lower id (lane-local strict `>`,
   then the lowest lane by ballot / the lower id in the butterfly) and write picks in order: the
   128-expert softmax shape tests that with three duplicated gate rows.
4. **A real stage cannot redraw.** Against a captured golden, the backend's logits and the stage's
   differ by fp32 noise, so a token whose k-th and (k+1)-th scores are within that noise may swap
   an expert. The layer comparison already handles that: `layer_compare` skips tokens whose k-th and
   (k+1)-th biased scores are within `compare.router.tie_rel` on the MoE output and reports them as
   `tie_tokens`, and the stage unittest accepts either routing for them
   (`knowledge/contract_reference_notes.md`, "Near ties"). This template does not change that rule;
   a grouped router adds the kept-group boundary as a second near-tie source, which the same
   tolerance covers only if the Contract computes the margin on the group scores too.

## Shape of the code

```
stage_<id>(ctx, io, *, tid, bid, n_blocks, port_x, gate_weight, port_topk_weights, port_topk_ids,
           ws, bias=None, port_tid=None, table=None, width)
           # mk_stage.slot_args returns bias when BIAS_FMT is set, table with SELECTION "table";
           # fill renames port_tid to the token-id port (a top-k stage keeps it unused and loses its wait)
```

- V-A2, the table selection: `port_tid` is the stage's integer `[rows]` token-id port (unit one row,
  waited on whole when it is a hand-off; never poisoned by the io leg, being an integer), `table` the
  `[vocab, k]` table (a stage argument, plain loads). A task reads its row's token id, then the
  table's columns `4 j .. 4 j + 3` (its slice) as the gate rows of its GEMV; the logit of column `c`
  goes to `ws[row, c]`; the last of the row's `ceil(k / 4)` tasks scores lane `c`'s logit, re-reads
  column `c`'s expert id, renormalises over the k lanes, scales and stores in column order, and
  publishes both outputs' tile `row` once -- the same arrival / publish protocol as the top-k form.

- `port_x` and both outputs are ports, read and written through `io.load` / `io.store` (sc1) when
  they are hand-offs and plain loads / stores otherwise; the gate weight and the bias are stage
  arguments and use plain loads. `ws` (v4) is the stage's workspace, a stage argument too:
  `ws_bytes(width)` = fp32 logits `[width, experts]` and one i32 arrival counter per row, zero before
  the first call (`mk_stage._workspace` zeroes it once per device and width, so that first call must
  run eagerly, not inside a graph capture) and left zero by every call. `mk_stage.slot_args` hands
  the skeleton the gate weight, the bias and `ws`.
- **v4 (U4): a row is `SLICES = ceil(experts / SLICE_EXPERTS)` tasks** (`SLICE_EXPERTS` = 4, a
  template constant that `params.py` reads from the source). Task `t` of `width * SLICES` is row
  `t // SLICES`, expert slice `t % SLICES`, owned by `bid == t mod n_blocks` through a grid-stride
  loop: correct for any `n_blocks >= 1`, and one decode row spreads over `SLICES` CUs instead of one.
  The output tile unit stays one row; the task that routes row `r` publishes both outputs' tile `r`
  exactly once.
- A task issues its first GEMV step's gate loads, then stages the row of `x` in LDS (`2 * HIDDEN`
  bytes). Every wave takes a share of the hidden dim (chunks of 64 lanes x 16 bytes, wave `v` the
  chunks `(s * NW + v) * UNROLL + q`) for all `SLICE_EXPERTS` experts, with a software-pipelined loop
  that carries the next step's gate words; a reduce-scatter leaves each expert's wave partial in one
  lane; the partials go to LDS and thread `u` adds expert `u`'s `NW` partials in wave order. That is
  the same fp32 dot as before v4 in another summation order (the only numerical change; ``LOGIT_MUL``
  and the `LOGITS_FMT` rounding are applied to the finished sum exactly as before). The logit is
  stored to `ws` agent-coherently.
- Wave 0 (whose lanes stored the slice) drains its stores and lane 0 adds 1 to the row's counter
  (one agent-scope atomic). **The last of the row's `SLICES` tasks to arrive routes the row**; nobody
  waits for another block, so any number of resident blocks makes progress (the `moe_experts`
  pattern). The verdict travels as SSA values (an `scf.if` result, then `readlane`), not through an
  LDS flag: a wave-0-only LDS flag written by lane 0 and read back by the wave was miscompiled (the
  divergent `if` let the other lanes read before lane 0's store).
- Selection runs in wave 0 alone, from registers: lane `l` loads the logits (and the bias) of
  experts `l + 64 i` straight from `ws` / the bias tensor, all before the first use. Softmax by a
  wave max and sum, or sigmoid; the bias; for grouped routing, the biased scores go to LDS (one wave,
  unconditional stores), lane `g` scores group `g` (16-byte LDS loads, all of a step issued before
  the fold), and the kept groups are those whose **rank** (groups with a larger key, `N_GROUP`
  readlanes) is below `TOPK_GROUP`, gathered with a ballot. Then `TOPK` rounds of a wave max over
  packed 64-bit keys -- the fp32 score mapped to an order-preserving unsigned word above the id
  (`higher_id`) or its complement (`lower_id`), so the key order is exactly "larger score, then the
  `TIE_BREAK` id" -- each winner leaving the race (key 0). Wave collectives are DPP over 16-lane rows
  (`quad_perm`, `row_half_mirror`, `row_ror:8`) and four `readlane`s; the fp32 sums (softmax
  denominator, renormalisation) are therefore in another order than before v4 (fp32 order only).
  Pick `k`'s weight is fetched once after the race (one `ds_bpermute` per slot). Lanes `0 .. k-1`
  store, at column `k` or (`expert_asc`) at the number of picks with a lower id.

## Resources

`params.py` estimates `VGPR ~= 240 + 4 * ceil(experts / 64)` (kept from v3: an upper bound for every
bench shape at 512 threads), LDS `2 * HIDDEN + 4 * (threads / 64) * SLICE_EXPERTS` plus
`4 * 64 * ceil(experts / 64)` when grouped, no scratch, `tasks = width * SLICES` and
`workspace_bytes = 4 * width * (experts + 1)`, and refuses a stage whose estimate is over the
skeleton's budget. The gate's ISA (v4, gfx942, 256 threads): 70 to 178 VGPRs, except the fp32-gate
H 8192 shape at 272 (256 + 16 AGPRs; the compiler's choice at 256 threads, where the cap is 512);
at 512 threads every shape fits 256 with no scratch (rocprofv3, `$SCR/U4/prof_next_t512`).

V-A2: the table selection has `tasks = width * ceil(k / 4)` and `workspace_bytes = 4 * width * (k + 1)`;
LDS and VGPRs as the top-k form with one slot per lane (`VGPR ~= 244`).

## Known limits and where the speed is

- V-A2: `log(1 + e^l)` vs `log1p`, the `l > 20` switch, `(s + b) - b` vs `s`, and `w * (rsf / sum)` vs
  `(w / sum) * rsf` cannot be separated on the bench (each blind in L1); they rest on the source read and
  the real-op probe. The backend's `sum > 0 ? sum : 1` is modelled (`RENORM_GUARD`, review fix): it
  cannot be refuted on bench rows (their sums are > 0), only on constructed zero-sum rows (see the
  switch table).
- V-A2: image-sentinel routing (`bias_vl`, vision layers), fused shared-expert slots and padding rows
  written as id -1 (`VLLM_MOE_SKIP_PADDING`) are not modelled (the table puts the first two out of scope;
  a decode stage's rows are all real).
- V-A2: a table entry outside `[0, experts)` (after the backend's own int64 -> int truncation, which the
  template repeats) is stored as read and weighed by the logit of expert 0; the backend writes neither
  the id nor the weight of that slot (undefined output). Tables are assumed valid.
- V-A2 table rules (`triton_unfused_mxfp4_moe.json` op `router_topk`): only gfx942 with a bf16 gate weight
  is in scope -- the router GEMM tiers of gfx950 (bf16 or fp32 weight) and of an fp32 gate weight on gfx942
  (`GateLinear` tiers 2 / 5 / 7) were not read and are out of scope there.
- More than 512 experts is rejected (`MAX_EPL` = 8 experts per lane).
- aiter's opt_sort grouped kernel orders a k-th-score tie after the strictly larger picks; the
  template's `expert_asc` puts it in id order. Only an exact tie at the k-th score tells them apart.
- **U4 (v4), measured** (gfx942, CUDA graph of 10 launches, median per launch; `$SCR/U4/`): before v4
  one block streamed a row's whole gate through one CU -- 33 us for 256 x 4096 bf16 (2 MiB), 53 us
  for 256 x 7168, 96 us for an 8 MiB fp32 gate: ~60-85 GB/s, one CU's load rate, proportional to the
  bytes per row and flat in the width (rocprofv3 kernel time 32 / 52 / 88 us). v4 splits the GEMV
  over `SLICES` CUs: 5.5-10 us on the eight bench shapes (rocprofv3 6.3 / 8.9 / 7.7 us on the same
  three). What is left is a fixed chain -- launch, the x row, one GEMV step, the logits store and
  its drain, the arrival atomic, the logits' reload, then the selection (about 0.25 us per top-k
  round, instruction-bound in one wave) -- not the gate's bytes.
- Against the deployed backend's real ops on the bench shapes (vLLM gate GEMM + aiter / vLLM top-k,
  two launches) v4 is 1.5-2.4x faster on the 5 shapes with fp32 logits or an fp32 gate, within 8% on
  the two 128-expert softmax shapes with bf16 logits (0.92x, 0.98x), and 0.81x on the grouped
  256-expert bf16-logits shape (a wvSplitK bf16 GEMM + aiter's opt_sort grouped kernel, 7.8 us vs
  9.6 us): there the backend's GEMM is 4.7 us and its top-k 4.1 us, below v4's fixed chain -- see
  `provenance.json` `verified_on.u4` for the table.
- A wave's selection runs in wave 0 only; the other waves of the task are idle meanwhile (they have
  nothing to do: the selection is a serial chain of rounds).
- The workspace is per (device, width) and shared by calls on one stream; an aborted launch (a
  skeleton timeout) can leave a counter non-zero, after which that row never routes until the
  workspace is zeroed again (as in `moe_experts`).
- `width * SLICES` tasks: at width 8 and 256 experts that is 512 tasks, more than the CUs; a block
  then takes several slices (correct, the grid-stride loop), and the slices of one row may run in
  sequence on one CU.
- An MFMA GEMV (`mfma_f32_16x16x16bf16_1k`) was tried before v4 and was about 2x slower at one row.
- `SLICE_EXPERTS` 4 beat 8 and 2 (and a deeper unroll of 4 or 8 chunks gained nothing) on gfx942
  (`$SCR/U4/ab2.log`, `ab8.log`).
- V12: an fp32 gate doubles the bytes per row (the 256 x 8192 fp32 gate of the bf16x3 bench shape is
  8 MiB per row); the GEMV stays fp32 FMA (no split-MFMA emulation of the backend's bf16x3 path:
  both are fp32 dots). Speedup vs the bench's torch native 1.40 there, 2.54 on the 64-expert
  softmax shape (template_dev_v2 V12 gate).
- `post_norm_moe.json` maps the deployed `division_eps` 1e-15 and `+ eps` form; at that size the eps
  is below the sum's fp32 ulp, and `UNBIAS ""` vs `fp32_sub` is a few fp32 ulps: the gate cannot see
  either (source-read and probe-checked only).

### U4 (2026-11-14): why the split is inside the stage

Two ways to spread a decode row's gate GEMV were evaluated (task book M6 / U4):

- (a) a recipe split -- the logits GEMV as a `linear` stage (N = experts) handing `[w, experts]`
  logits to a router variant that only scores and selects. **Not possible for most routers**:
  `linear` writes bf16 outputs only and reads bf16 / fp8 weights, so it cannot produce fp32 logits
  (`LOGITS_FMT ""`, the development model's router), nor read an fp32 gate (`bf16x3`, `""` over an
  fp32 weight). It would fit only bf16-logit routers, and it changes shared files (`moe_routed.json`,
  `deploy_map.json`, the skeleton's stage list) and adds a mailbox hand-off.
- (b) a stage-internal split -- **chosen**: no shared file changes, every logits format and weight
  format keeps working, the stage's ports, tile unit and publish protocol are unchanged (one publish
  per row tile, by the last slice to arrive; the io leg passes), and the cross-block step is the
  arrival counter in the stage's own workspace rather than a wait, so it cannot deadlock under any
  block count (blocks 1 / 7 / 304 pass). The task book's "row task waits" wording was implemented as
  "the last slice to arrive routes" for that reason.

## Verification

`scripts/template_gate.py check --template router_topk --root R` builds one synthetic stage task
per entry of `op_model.SHAPES` -- random rows redrawn until every selection boundary is farther than
the logits' rounding uncertainty from a tie (except the duplicate-expert twins that test the tie
rule exactly), a float64 reference, and a vectorised torch implementation of the same backend
algorithm as the baseline leg -- and runs the real `stage_gate` on each: oracle, shape, static,
run, hollow, blocks 1 / 7 / 304, the ISA budget and the io leg. `provenance.json` records what was
taken from upstream and what was not.
