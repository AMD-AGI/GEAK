# op template `linear`

A decode GEMV `y[rows, N] = x[rows, K] · W[N, K]ᵀ (+ bias)` with a bf16 weight or an fp8
block-scaled weight (with or without the backend's dynamic per-group activation quant), as a device
function that fits one slot of a fused layer kernel. The output is one `[rows, N]` port, or several
ports that split `N` contiguously (a fused QKV projection cut at its ports, an MLA `q_a | kv_a`
projection), or -- with an epilogue -- the gated activation `act[rows, I]` of a merged `[2I, K]`
gate | up weight (the MLP's `SiluAndMul` / `GeluAndMul(tanh)` / `SwigluOAIAndMul` / `SituAndMul` /
`SiluAndMulWithClamp` absorbed into the projection). Since v7 (OT A1) the weight may also be
**B-preshuffled** after load (aiter `shuffle_weight` tiles), described by its tile geometry as
sizes and strides, with its block scale under any attribute name. Since v8 (OT B2) the output ports
may read the weight rows through a **row map** (`out_rows`): a packed projection split by offsets
(`[q | k | v | o_gate]`) or by per-head runs (`[q_h | gate_h] ... | k | v`), the ports in any order,
each port one or several row segments. Copy it, fill it with `params.py`, run the stage unittest.

## Does it fit this stage?

| It fits | It does not |
|---|---|
| one `[rows, K]` bf16 input, `K` a multiple of 16 | two inputs (separate gate / up inputs, a fused residual): another stage |
| one `[rows, N]` bf16 output, `N` a multiple of 16 | |
| up to 4 bf16 output ports in op_spec order, splitting `N` contiguously: `[rows, n]` ports (`n` a multiple of 16, tiled by 16 columns) and `[rows, heads, dim]` ports (tiled by heads; `dim` and the port's offset need not be multiples of 16) | a `[rows, n]` port whose `n` is not a multiple of 16 (its tiles would straddle the next port: give it as `[rows, heads, dim]` or cut another stage); more than 4 ports; ports that are not contiguous row ranges of one weight in port order **without** a row map (`out_rows`, below) |
| (v8, OT B2) a **row map** of the output ports, `op_params.out_rows`: per port (op_spec order) 1 to 4 segments `{cols, off, run, stride}`, column `j` of a segment reading weight row `off + (j // run) stride + j % run` -- a packed `[q \| k \| v \| o_gate]` projection cut into `qkv` + `og` or `q, k, v, og` by offsets, a per-head `[q_h \| gate_h]` block de-interleaved into a packed `q \| k \| v` port and a `gate` port (runs of `hd`, stride `2 hd`), ports in another order than the rows; block scale row and bias follow the mapped weight row; with a K split (perf; the last arrival adds the mapped row's bias: gated on a per-head map with a bias, and a GPU control that takes the bias of the column instead fails) | a map that is not one permutation of the weight rows (a row read twice, a row past the weight; a row no port reads always shows as one of those two, since the ports' columns add up to the rows), segments that do not cover their port, a segment not in whole runs / `stride < run` / `off < 0`, more than 4 segments in a port; a row map with an epilogue (the gate / up rows are `gate_up_layout`'s) or with tp > 1; a port that is a strided view into another port's buffer (the skeleton allocates one buffer per port) |
| an epilogue on a merged gate \| up weight `[2I, K]` and one `[rows, I]` output: `silu_mul`, `gelu_tanh_mul`, `swigluoai` (alpha, clamp limit, `(u + 1)`), `situ_mul` (V14: SiTU, `beta tanh(g / beta) sigmoid(g)` times `linear_beta tanh(u / linear_beta)` or `u`), gate / up rows `concat` (gate rows then up rows) or `interleaved` (g0, u0, g1, ...), with or without the bf16 rounding of gate / up and of the activated gate | the erf GELU, `relu2`, an activation without a gate \| up pair; an epilogue with several output ports; **separate `gate_proj` / `up_proj` weights** (an unmerged MLP, `dense_mlp_split`: see below) |
| a bf16 weight `W[rows, K]`, rows contiguous in `k`, possibly padded (`w_strides.row >= K`) | a transposed `[K, N]` weight, fp16 / int8 / int4 / mxfp4 weights |
| (v7) a **B-preshuffled** bf16 or fp8 weight held as a dense `[rows, K]` tensor, given as `w_preshuffle = {n, k, n_tile, k_tile, n_in, k_in}`: `W[n, k]` at `(n // n) n_tile + (n % n) n_in + (k // k) k_tile + (k % k) k_in` -- aiter `shuffle_weight(layout=(IN, IK))` on e-byte elements is `{IN, 16/e, IN K, IN 16/e, 16/e, 1}` (16 x 16 tiles for fp8 (16, 16), 16 x 8 for bf16, 32 x 16 for fp8 (32, 16)) | a bare `w_preshuffle: true` (no geometry), a K run that is strided (`k_in != 1`) or shorter than one 8-byte word, tiles that do not divide the weight, a padded storage row, strides that are not one dense permutation (overlap / gaps), the MoE gate\|up-interleaved or int4 / fp4 shuffles |
| (v7) the block scale under its own attribute name (`op_params.w_scale_attr`, e.g. a post-load repack's module tensor) | a scale tensor in `op_spec.weights` whose name is neither `weight_scale_inv` / `weight_scale` nor `w_scale_attr` |
| (v7) the clamped SwiGLU `silu_mul_clamp`: `silu(min(g, L)) * clamp(u, -L, L)` (vLLM `SiluAndMulWithClamp`, alpha 1, beta 0, its element-type C kernel) | a limit off the bf16 grid; SiluAndMulWithClamp with alpha != 1 or beta != 0 (ROCm runs forward_native) |
| an fp8 weight in the arch's own format (`e4m3fnuz` on gfx942) with an fp32 block scale `[ceil(rows/bn), ceil(K/bk)]` in row- or column-major order | per-tensor / per-channel fp8 scales (no block scale), an fp8 format the arch does not convert natively |
| the backend's dynamic per-group activation quant to fp8 (`group = block k`), the scale formed in fp32 or rounded up to a power of two (ue8m0), with the backend's group max (`act_max`: 224 for vLLM's C / Triton quant on FNUZ, 240 for aiter's HIP quant, 448 on OCP e4m3), or no activation quant (W8A16) | a static activation scale, a group that is not the block's `k` |
| an optional bf16 bias (over all weight rows, gate and up included), added in fp32 or to the rounded output | a bias that is not bf16, a fused residual in the epilogue |
| tp = 1, a column-parallel shard (`N / tp` columns), or a row-parallel shard (`K / tp`) in the slot of an all-reduce stage (`partial_only`), or as a tp > 1 stage task that all-reduces its bf16 partials itself (`AR`, `AR_ROUND` rne / trunc; gated on tp 2 and tp 4 shapes) | split-K inside the stage (a cross-block reduction on one rank) |

`params.py derive(op_spec, op_params, gfx=...)` says which of these hold and returns either the
parameters or the reasons; it never guesses a numerics switch.

**Separate gate / up weights (`dense_mlp_split`).** Refused, not supported: `derive` takes one
`*.weight` (and says why when it sees two). Reading two weights as one concat would need a second
weight / scale argument pair, its own strides and scale layout, a second `slot_args` entry and a
foreign shape to verify it; refusing is the smaller, reversible choice (task book 11.3), costs no
numerics, and the stage still has a fit: cut it as two `linear` stages and an activation stage, or
let the Contract merge the weights. Recorded in `provenance.json` `known_limits`.

## Parameters

Shapes, port names, port kinds and the weight / scale / bias paths come from the stage's
`op_spec.json` (and its `skeleton`). The weights are recognised by the last name of their path:
`*.weight`, `*.weight_scale_inv` or `*.weight_scale`, `*.bias`. The rest is a statement about the
**backend**, which `params.py` requires explicitly (`op_params`). Read it off the kernel's
`op_spec.json` `native_sources` names and the layer's loaded tensors. Which keys are required:
`REQUIRED` always (`weight_fmt`, `w_strides`, `w_preshuffle`, `epilogue`), the fp8 keys with an fp8
weight, `bias_fmt` with a bias, and `CONDITIONAL_REQUIRED["epilogue"][value]` with an epilogue
(`gate_up_layout`, `epi_in_fmt`, `epi_act_fmt`; `epi_alpha`, `epi_limit` for swigluoai; `epi_beta`,
`epi_linear_beta` for situ_mul), `act_max` with an activation quant (V14);
`required_for(op_params, op_spec)` lists them.

| Parameter | Where it comes from |
|---|---|
| `WIDTH`, `K`, `N` | the stage's `[rows, K]` input and output ports (`N` = the output columns: the sum over the ports, or `I` with an epilogue) |
| `X_PORT`, `OUT_PORT` | the port names; `fill` renames the device function's `port_*` arguments and io literals to them |
| `OUTPUTS` | several output ports (or one `[rows, heads, dim]` port): `[{port, n0, n1, head, handoff}]` in op_spec order, `head` 0 for a `[rows, n]` port; `fill` gives each its own argument and `io.publish` literal. `[]` = the one `[rows, N]` port `OUT_PORT` |
| `X_HANDOFF`, `OUT_HANDOFF` | the skeleton's port kinds (a hand-off port is waited on and read / written with sc1 and published; a layer input / output uses plain loads / stores) |
| `WEIGHT_PATH`, `SCALE_PATH`, `BIAS_PATH`, `BIAS` | `op_spec.weights` |
| `W_FMT` | `op_params.weight_fmt`, the format **as loaded**: on gfx942 vLLM normalises an `e4m3fn` checkpoint to `e4m3fnuz` (and doubles the scale) at load time |
| `W_ROW_STRIDE` | `op_params.w_strides = {row, col}`, the loaded tensor's strides (ROCm vLLM pads fp8 rows by 256 elements, so `row` is not `K` there). With a preshuffled weight it is the storage tensor's row stride and must be `K` |
| `W_TILE` (v7, only when preshuffled) | `op_params.w_preshuffle`: `false` (row-major; no `W_TILE` in params or in the rendered block -- the stage sets `W_TILE = {}` after the block, so the blocks of older shapes are unchanged) or the tile geometry `{n, k, n_tile, k_tile, n_in, k_in}` in elements (`W_TILE` keeps all but `k_in`, which must be 1). A backend fact: the table derives it from the shuffle call's layout and the element size (`knowledge/backends/vllm/fp8_bpreshuffle_linear.json`) |
| `OUT_ROWS` (v8, only with a row map) | `op_params.out_rows`: absent (the ports are the weight rows in port order; no `OUT_ROWS` in params or the rendered block -- the stage sets `OUT_ROWS = []` after the block, so older shapes are unchanged) or one list of segments `{cols, off, run, stride}` per output port. A backend fact (where the loaded weight keeps each part) combined with the Contract's cut: `knowledge/backends/vllm/qkv_gate_linear.json` derives it from the projection's row layout (`q\|k\|v\|o_gate` or `q_gate\|k\|v`), the per-rank head counts and `out_cut`. With a map, even one port takes the `OUTPUTS` form |
| `SCALE_PATH` with `w_scale_attr` (v7) | `op_params.w_scale_attr`: the attribute name of a block scale that is not `weight_scale_inv` / `weight_scale` (`""` / absent: only those); the scale's path in `op_spec.weights` ends in it |
| `BLOCK_N`, `BLOCK_K` | `op_params.block = {n, k}`, the checkpoint's `weight_block_size` |
| `S_ROW_STRIDE`, `S_COL_STRIDE` | `op_params.scale_strides = {row, col}`, the loaded scale's strides (some backends keep it column-major) |
| `ACT_FMT`, `ACT_GROUP` | `op_params.act_fmt` / `act_group`: the backend's dynamic activation quant (`""` = the GEMM reads bf16 activations) |
| `ACT_SCALE`, `ACT_EPS` | `op_params.act_scale` (`"fp32"`: an fp32 scale `max(amax, eps) / fp8_max`; `"ue8m0"`: that rounded up to a power of two), `op_params.act_eps` |
| `ACT_SCALE_OP`, `ACT_Q_OP` | `op_params.act_scale_op` / `act_q_op`: whether the scale (`amax / max`) and the quotient (`x / scale`) are an fp32 division (`"div"`) or a multiply by the fp32 reciprocal (`"mul_recip"`). vLLM has three quant kernels: aiter HIP mul_recip / mul_recip (V14, real-op probe: bit-exact; the table said div / div before, from aiter's torch reference), its C op div / mul_recip, Triton mul_recip / div (`knowledge/backends/vllm/fp8_block_linear.json`) |
| `BIAS_FMT` | `op_params.bias_fmt`: `""` if the bias is added in the GEMM's fp32 epilogue, `"bf16"` if it is added to the bf16-rounded GEMM output |
| `EPILOGUE` | `op_params.epilogue`: `""`, `"silu_mul"`, `"gelu_tanh_mul"`, `"swigluoai"`, `"situ_mul"`, `"silu_mul_clamp"` (v7). The tables map the deployment's `epilogue_act` (the MLP's act-and-mul class) to it; whether a clamp exists is the backend's fact (`silu_mul` vs `silu_mul_clamp`), never defaulted |
| `EPI_LIMIT` for `silu_mul_clamp` (v7) | `op_params.epi_limit` (required): the gate is clamped above at it, the up value to `[-L, L]` (SiluAndMulWithClamp's `swiglu_limit`); positive and a bf16 value |
| `ACT_MAX` | `op_params.act_max` (V14; required with an activation quant): the fp8 value a group's amax maps to, and the quotient's clamp. vLLM's C op and Triton per-token-group quant use `get_fp8_min_max()` = 224 on FNUZ (`quant_utils.py:99-107`, `csrc/quantization/utils.cuh:31-39`); aiter's HIP per_1x128 quant uses `finfo` = 240 (`quant_kernels.cu:226-231`); OCP e4m3 448 everywhere. 0.0 without the quant. `derive` refuses a value above the format's max |
| `EPI_BETA`, `EPI_LBETA` | `op_params.epi_beta` / `epi_linear_beta` of situ_mul (V14): SituAndMul's `beta` and `linear_beta` (the model's `activation_situ_beta` / `activation_situ_linear_beta`); `epi_linear_beta` None -> `EPI_LBETA` 0.0 = the up value is not clipped. 0.0 / 0.0 without situ |
| `GATE_UP` | `op_params.gate_up_layout`: which weight rows the activation reads as gate and up -- `"concat"` (SiluAndMul / GeluAndMul read `x[..., :I]` / `x[..., I:]`; MergedColumnParallelLinear stores the gate rows first) or `"interleaved"` (SwigluOAIAndMul reads `x[..., ::2]` / `x[..., 1::2]`) |
| `EPI_IN_FMT` | `op_params.epi_in_fmt`: `"bf16"` when the backend stores the gate \| up GEMM output in bf16 before the act op reads it (vLLM: always, the projection is its own op), `""` when the activation reads the fp32 sums (a fused backend) |
| `EPI_ACT_FMT` | `op_params.epi_act_fmt`: `"bf16"` when the activated gate is rounded to bf16 before the multiply (vLLM's C++ `silu_and_mul` / `gelu_tanh_and_mul`, i.e. the CustomOp enabled), `""` when it is not (Inductor's fused native -- vLLM's default under Inductor -- and `swigluoai_and_mul`) |
| `EPI_ALPHA`, `EPI_LIMIT` | `op_params.epi_alpha` / `epi_limit` of swigluoai (vLLM's `SwigluOAIAndMul` defaults 1.702 / 7.0), the same definition as the `moe_experts` template's `act_alpha` / `act_limit` with `act_residual` |
| `THREADS` | the skeleton's threads per block (64 to 1024, the 16 columns of a tile split evenly over the waves) |

## The switches, and how much they matter

Measured on the bench's input distributions (`<dev>/template_dev_v2/linear/check_op_model.py`,
error of the wrong switch against the right reference, in units of the stage tolerance):

- **`act_fmt`.** vLLM's fp8 block-scaled linear quantises the activation per 1×128 group before the
  GEMM (`per_token_group_quant_fp8`); a kernel that multiplies the bf16 activation by the fp8
  weight is more accurate than the backend and about **15x** the tolerance away from it.
- **`act_scale`.** ue8m0 against fp32 scale formation is about **26x**. The fp32 formation itself
  matters too: bf16 activations are discrete, so `x * 240 / amax` often lands exactly on an fp8
  rounding tie, and forming the scale in float64 (`amax / 240`) instead of fp32
  (`amax * fp32(1/240)`) costs 1.5 to 2.8x the tolerance. The reference of this bench forms it
  exactly as the backend does, through `ref_stage_lib.act_quant_fp8(scale_op=, q_op=)`.
- **`act_scale_op`.** For the same reason the one-ulp difference between `amax / 240` and
  `amax * fp32(1/240)` is visible: about **2.8x**. `act_q_op` (`x / s` against `x * (1/s)`) is
  below it (0.3 to 0.4), but required for the same reason as `bias_fmt`.
- **`bias_fmt`.** Below the tolerance (0.2 and 0.7 of it), so the gate cannot tell a wrong bias
  switch from a right one. It is still required: the difference adds up over the layer's sequence.
- **`weight_fmt`.** Decoding an `e4m3fn` weight as `e4m3fnuz` (or back) halves or doubles every
  weight; `derive` refuses an fp8 format that is not the arch's.
- **`epilogue`.** silu against gelu_tanh: about **10x**. **`gate_up_layout`**: concat against
  interleaved reads the wrong rows: **100x and more**.
- **`epi_in_fmt`.** The bf16 rounding of gate / up before the activation (vLLM's act op reads the
  stored bf16 projection) is one rounding of an input whose fp32 and fp64 values differ, so the
  tolerance must allow the two sides to land on neighbouring bf16 values (2u, times the
  activation's sensitivity `KAPPA`), which hides a missing rounding (0.14 of the tolerance on the
  silu shape). The swigluoai shape makes it visible: weights, bias and activations on an integer
  grid the fp32 sums hold exactly (both sides round identical sums, so the term drops out of the
  tolerance) and up values near -1, where `(u + 1)` amplifies a rounding of `u`: **38x**.
- **`epi_act_fmt`.** The bf16 rounding of the activated gate (vLLM's C++ silu / gelu kernels round
  it, Inductor's fused native does not -- 27% of the outputs differ by one ulp, measured on the real
  ops) is a rounding of a factor of the final product: it reaches the output unamplified, the same
  size as the output's own rounding, which the tolerance has to allow. No input distribution makes
  it exceed the tolerance (0.08 to 0.44 of it on the bench); it is required for the same reason as
  `bias_fmt`, and recorded as gate-invisible.
- **`epi_alpha` / `epi_limit`.** alpha 1.702 against 1.0: **13x**; the clamp at 7 against none (gate
  biases up to 9 on the bench): **86x**.
- **`act_max` (V14).** 224 against 240 changes every group's scale by 15/14 and moves values to
  other fp8 neighbours: **32.6x** on the c_op shape, **7.0x** on the situ shape (through the
  activation), and 240 -> 224 on the aiter shape **24.9x**. vLLM's C / Triton group quant (non-aiter
  block-fp8 linears on gfx942) and aiter's HIP quant really differ here.
- **`w_preshuffle` (v7).** Reading the stored tensor row-major instead of through its geometry:
  **119-616x** on the four preshuffled shapes; swapping (16, 16) and (32, 16) tiles **112-562x**;
  reading bf16 tiles with 16-element runs **134x** ($SCR/A1/check_op_model.py). The geometry is
  checked against shuffle.py's index arithmetic (tests) and against `ref_stage_lib.unshuffle_bpreshuffle`
  (the bench's reference unshuffles, its native and the kernel read through the strides).
- **`out_rows` (v8, OT B2).** The bench's reference takes the GEMM output apart the way the models do
  (`qkv.split([q, kv, kv, q])`; `split([2q, kv, kv])`, `view(rows, heads, -1)`, `chunk(2, -1)`), the native
  and the kernel through the offsets. A wrong map on the CPU ($SCR/B2/check_op_model.py): the pre-B2 contiguous
  cut on the per-head shapes **514-965x**; q and gate runs swapped **490-653x**; the q_gate block read as
  `[q | gate]` instead of per head **451-514x**; `[q|k|v|o_gate]` rows read as `[o_gate | q | k | v]` or as per-head
  `[q_h | gate_h]` **1456x**; k and v swapped **561x**; the bias taken by output column instead of by mapped row
  **369x** (4 head ports) and **465x** (split-K 2, per-head map). On the GPU (stage_gate run leg, $SCR/B2/neg/)
  wrong maps fail (contiguous and q / gate swapped on the fp8 per-head shape, map dropped on the 4 head ports, k / v
  swapped on the `[q|k|v|o_gate]` shape, contiguous on the split-K per-head shape) and so do two source mutants that
  change only the bias row (the split-K finish's and the plain path's). On the `[q|k|v|o_gate]` shape the pre-B2
  contiguous cut *equals* the right map (0.38 tol, the same numbers): for that row layout cut as `qkv` + `og` in row order
  the pre-B2 template was already right; the map makes the row order a stated fact instead of an assumption.
- **`silu_mul_clamp` / `epi_limit` (v7).** The clamp against none (gate / up rows scaled so the
  values pass the limit): **392-434x**; limit 10 -> 7 **6.8x**, 7 -> 10 **11.6x**; a clamp at 1
  where there is none **14x**; `(u + 1)` (swigluoai) instead of `u` **5348x**; concat against
  interleaved **267x**; up clamped from above only (instead of `[-L, L]`) **133-156x**; the gate
  clamped on both sides (instead of above only) 0.04-0.05 at the shapes' limits 10 / 7 (bounded by
  `|silu(-L)| * L`, known limits), **4.7-5.0x** at limit 2. Its `epi_act_fmt` (silu stored bf16 before the product: the C kernel's
  `silu_kernel` returns the element type) is gate-invisible like for silu_mul (0.07); the evidence for
  it is the real-layer measurement in the table's `gated_epilogue` fact. `epi_in_fmt` 0.13, the aiter
  quant's `act_q_op` 0.15: not separable on this shape either (known limits, tol unchanged).
- **`situ_mul` (V14).** situ against silu: **389x**; beta 4 against 1: **12.6x**; linear_beta 25
  against none (up rows 8x larger on the bench, so |u| reaches the clip): **148x**; concat against
  interleaved: **3500x**. SiTU's rounding points are the same on both dispatch paths (the C++
  `situ_and_mul` and Inductor's native round once), so `epi_act_fmt` is `""` for it and does not need
  `act_custom_op`; a wrong `epi_act_fmt` 'bf16' is gate-invisible (0.10), like for the other
  activations, and `epi_in_fmt` is too on this non-exact shape (0.13). The activation's measured
  sensitivity on the bench is 1.81 (<= `KAPPA` 2.5).

## Shape of the code

```
stage_<id>(ctx, io, *, tid, bid, n_blocks, <x>, weight, <out> | <out0>, <out1>, ..., weight_scale=None, bias=None, width)
```

- A hand-off input is waited on in full first (`io.wait_all`): every output column needs all of `K`.
- **One task is one output tile over all rows**: 16 columns of a `[rows, n]` port, one head of a
  `[rows, heads, dim]` port -- the tile unit the skeleton hands off for that port. Tasks are numbered
  port by port and owned by `bid == t mod n_blocks` through a grid-stride loop (one loop per port,
  correct for any `n_blocks >= 1`), so no task straddles two ports and every hand-off tile is
  published exactly once, with its port-local index, by the literal of its own port
  (`_publish`, a block `fill` renders). A head is computed 16 columns at a time; a head whose `dim`
  is not a multiple of 16 masks the last chunk (clamped weight rows, no store). Each wave of the
  block takes `16 / (THREADS / 64)` columns of a chunk.
- **K loop.** The 64 lanes of a wave stride over `K`, lane `L` taking 8 consecutive elements at
  `512 c + 8 L` (a guarded tail for `K` that is not a multiple of 512). A weight row is read once with
  8-byte loads (8 fp8 or 4 + 4 bf16); each 8-element activation chunk is loaded once per row and
  reused for all of the wave's rows. With an activation quant, the `group / 8` adjacent lanes
  holding one group find its amax with a `ds_bpermute` XOR butterfly, form the scale, and round
  `clamp(x / sa)` through the arch's fp8 convert. The per-lane partial dot of a block is
  multiplied by `sa * ws` before it is accumulated, as the backend's per-block epilogue does.
- **Epilogue.** One more butterfly sums the 64 lanes; lane 0 adds the bias (in fp32 or after a bf16
  rounding), rounds to bf16 and stores. With an `EPILOGUE` a wave's output column owns its gate and
  up weight rows (`c` and `I + c`, or `2c` and `2c + 1`), both accumulated in the same K loop; lane 0
  rounds them to bf16 (`EPI_IN_FMT`), applies the activation in fp32 (`exp2`-based sigmoid; gelu_tanh
  as `g / (1 + exp(-2 z))`; situ as `beta tanh(g / beta) / (1 + exp(-g))` and, with `EPI_LBETA`,
  `u' = LBETA tanh(u / LBETA)`, tanh as `1 - 2 / (1 + exp(2 z))`), rounds the activated gate
  (`EPI_ACT_FMT`), multiplies and rounds once. `silu_mul_clamp` (v7) clamps the bf16 gate above at
  `EPI_LIMIT` before the silu and the up value to `[-L, L]` before the product.
- **B-preshuffled weight (`W_TILE`, v7).** Only the addressing changes: a weight row's base is
  `(n // W_TILE.n) n_tile + (n % W_TILE.n) n_in` instead of `n W_ROW_STRIDE`, and each 8-byte word of a
  lane's 8 (or 16) K elements is addressed as `(k // W_TILE.k) k_tile + k % W_TILE.k` (a word never
  straddles a K run: `derive` checks it). Loads, the quant, the accumulation and the epilogue are those
  of the row-major path; with `W_TILE` absent the code is the pre-v7 code.
- **Row map (`OUT_ROWS`, v8).** Only the weight row of an output column changes: `_mapped_row` takes the
  column's port-local index through the port's segments (a select over them; one unsigned divide / remainder
  by the constant run for a per-head segment) and every weight / scale / bias access of that column uses the
  mapped row. Tasks, tiles, publishes and stores are those of the ports form; with `OUT_ROWS` absent the code
  is the pre-v8 code.
- No LDS, no CTA barrier, no cross-block traffic.
- **All-reduce stage (`partial_only=True`, set by the skeleton's slot).** `x` is this rank's `K`
  shard; the rank's bf16 output is stored to `<out>` with `io.store` (system-coherent in that slot)
  and not published -- the skeleton's `allreduce_sum` adds the ranks' bf16 partials in fp32 in rank
  order and rounds once. The bias is added by rank 0 only, as vLLM's `RowParallelLinear` does
  (`bias_ = None if tp_rank > 0`). Every rank rounding its partial to bf16 is the backend's
  behaviour and costs more than one stage tolerance against the unsharded product (measured 0.012
  against a single-rank tol of 0.0078 on a bf16 2880 x 768 layer), so a TP stage's tolerance must
  carry one bf16 rounding per partial plus the all-reduce's. An epilogue is not meaningful there.

## Resources

`params.py` bounds `VGPR <= 72 + 4 * WIDTH * cols_per_wave * (2 with an epilogue)`, no LDS, no
scratch, and refuses a stage whose bound is over the skeleton's budget. On the bench (256 threads,
4 columns per wave) the ISA measured 77 to 112 without an epilogue: the activation quant and the
bias epilogue cost more than the accumulators alone, so the bound is an upper envelope, not a model.
The gate checks the real ISA.

## Performance parameters (version 6; perf_dev_v2 P2)

How the kernel runs, not what it computes: they come from the skeleton slot's `perf` (`skeleton_spec.py
draft --perf-plan`) or op_spec `perf`, **never from op_params** (they are not backend facts). Without them the
kernel is the pre-perf one exactly (rendered `VEC16 = False`, `SPLIT_K = 0`, `KSEG = 0`; the publish block is
byte-identical).

| perf key | rendered | what changes | numerics |
|---|---|---|---|
| `vec: 8 \| 16` | `VEC16` | each lane takes 16 consecutive K elements per step instead of 8 (two 8-byte fp8 loads / four bf16 words), so a task makes half the K steps | fp32 order only: a lane's partial sum covers 16 elements before the cross-lane butterfly. The backend's rounding points (activation quant groups, block scales, bf16 output) are unchanged; a quant group still sits in `ACT_GROUP / 16` adjacent lanes |
| `split_k: 1 \| 2 \| 4 \| 8` | `SPLIT_K` (0 = none), `KSEG` | a tile's K range is cut into `SPLIT_K` segments of `KSEG` elements (whole quant groups and scale blocks), one task each (`tasks = tiles * SPLIT_K`); every task stores its fp32 partials in the stage's scratch `ws` (`slot_args`), arrives on the tile's counter; the **last** arrival adds the segment partials **in segment order 0, 1, ...**, adds the bias, applies the epilogue, stores and publishes (thread 0's verdict gates `io.publish`) and resets the counter | fp32 order only: segment sums added in a fixed order, so the result does not depend on which block arrives last (no atomic float add). Bit-identical across block counts (checked at 1 / 7 / 64 blocks and 20 repeats); not with `AR` (refused), not with a head-tiled port (refused) |

Tolerance: unchanged (PG §5: only roundings where the two sides differ count; both perf parameters reorder fp32
additions of exact fp8 x fp8 / bf16 x bf16 products, which the template already does differently from the backend's
GEMM — the tol already covers an fp32 summation order, and the bench shapes pass at the same err / tol as their
pre-perf counterparts: 0.336 qkv-like, 0.380 down-like, 0.029 gate_up-like).

Measured (rocprofv3, 256 threads, width 1, GPU 5; `<dev>/perf_dev_v2/proto/sweep/`): development-model fp8 shapes
K 4096: vec 16 **10.1 µs vs 13.0** (qkv N 3712), **10.8 vs 13.1** (down N 4096), **13.0 vs 15.4** (gate|up 2 x 4096 +
silu); bf16 K 2048 N 4096: no gain (6.0 µs either way); a long-K few-tile shape (K 7168, N 2048, width 2, 128 tiles):
split 4 **21.6 vs 27.1 µs**; a short-K small shape (K 2048, N 512): split slower (5.05 vs 4.69). Split on the
development-model shapes (232–256 tiles ≈ the CU count) is slower (each block then runs two tasks back to back).
Not merged (measured, no gain): more waves per block (512 / 1024 threads: slower), fewer (64 / 128: slower), K-step
unrolling with the loads hoisted (helps vec 8 by ~14 % but vec 16 alone is better, and the two together spill into
AGPRs). The kernel is latency-bound per K step (one dependent memory round trip per loop trip): vec 16 halves the trips.

`params.perf_menu(params)` lists the candidates (default, vec 16, split 2 / 4 / 8 while `tiles * split <= 304`, each
also with vec 16) with `estimate.pred_kernel_us` from a least-squares model of 32 measurements (`PRED_COEF`; median
error 11.8 %, max 42 % on a 32-tile N 512 shape: it ranks candidates, it is not a timing guarantee).
`estimate.vgpr` adds 16 per (column x row) with vec 16 (measured 108 at 4 columns, 256 with an epilogue) and 4 with a split.

## Known limits and where the speed is

- **CUDA-core FMAs, not MFMA.** At decode widths (1 to 4 rows) a GEMV is bound by the weight read,
  so FMAs are enough to stream it; MFMA tiles (FlyDSL's `fp8_gemm_*`, aiter's preshuffled a8w8)
  start paying off at larger widths and need a preshuffled weight, i.e. another template.
- **Few tasks for small N, and for head ports.** One task per 16 output columns gives `N / 16` tasks;
  a `[rows, heads, dim]` port gives one task per head, so a fused QKV cut at `[w, 16, 192]` /
  `[w, 1, 192]` / `[w, 1, 128]` runs on 18 blocks where the same GEMV as one `[w, 3392]` port runs on
  212. The head unit is what the consumers (rope, attention) wait on, so the cut decides; a packed
  `[w, N]` output read by a packed-qkv rope stage keeps the 16-column parallelism. Since version 6 a
  K split (`perf.split_k`, deterministic last-arrival sum) covers the few-tiles / long-K case; see
  Performance parameters.
- **The scale load is per lane per step**, though all lanes of a 128-element group share one value;
  an LDS / scalar broadcast is an Optimize step. Wider (16-byte) loads: `perf.vec` 16 (version 6).
- **`partial_only` itself is not gated.** The template gate runs the standalone stage task (the
  launcher sums the partials); the slot path, where the skeleton sums them, has the two-rank
  self-test (`<dev>/template_dev/tp_allreduce/selftest_linear_ar.py`: bit-exact all-reduce of the
  partials, within tolerance of a reference rounded at vLLM's points, and negative controls for a
  missing all-reduce and a bias on every rank) and the fuse gate.
- **A tp > 1 stage task (`AR`, version 3; gated since version 5).** The stage task of a row-parallel
  stage checks the all-reduced output, so with `tp > 1` `derive` requires the contract's all-reduce
  rounding (`op_spec.allreduce.round`, i.e. stages.json `allreduce.round` / the `tp_all_reduce`
  table's `ar_round`) and the launcher writes this rank's bf16 partial, then sums the group's
  partials with `mk_runtime`'s IPC all-reduce (fp32 sum in rank order, rounded `AR_ROUND`; W8: in the order
  `AR_ORDER` -- `rank_asc` | `self_first` | `owner_first` -- when `op_spec.allreduce.order` states one other than
  `exact`, resolved per build width for a size bucket; rendered only then, so every earlier block is unchanged; a
  value it cannot build is refused by `derive`; a bucket resolves on the build width's numel, which assumes the
  width is the size the framework all-reduces unpadded, i.e. a CUDA-graph capture size; template_gate has no
  bench shape with `AR_ORDER` yet, the device code is covered by `runtime/tests/test_device_gpu.py`). Only one
  plain `[rows, N]` output, no epilogue, no bias (vLLM adds a row-parallel bias on rank 0 only). In
  the fused kernel the skeleton's slot does the sum (`partial_only`). Since U1 this path is in the
  template gate (multi-rank mode, `tp` per shape): a tp 2 bf16 shape (`trunc`, exact grid, held to
  bit equality) and a tp 4 fp8 block-scaled shape (`rne`) pass every leg -- run, hollow, blocks
  1 / 7 / 304, the ISA budget and the io leg, under one lease of the whole TP group -- and on both a
  launcher that returns its own partial, sums without one rank or counts a rank twice fails (see
  Verification). It was first checked by the real stage gate of a tp = 4 stage (v2 L5).
- **`AR_ROUND` (rne vs trunc) is visible only on the exact-grid shape.** Both roundings are within one
  bf16 ulp of the sum; against a relative tolerance that holds that ulp (it must: the fp32 and float64
  sums can round to neighbouring values) a flipped rounding stays below tol (0.27 tol on the fp8 tp 4
  shape). On the integer-grid tp 2 shape every partial and the fp32 sum are exact on both sides, the
  output is held to bit equality, and the flip fails (>= 993 of 4096 elements differ). The tolerance
  is not widened or narrowed for this (as V8 did with its bf16 switches).
- **The gfx942 GEMM is compiled, not read.** With aiter on, gfx942 (fnuz) runs aiter's CK
  blockscale GEMM; its accumulation is assumed to be the Triton GEMM's (per-block `dot * sa * ws` in
  fp32, one rounding), which the backend table records as consistent with one model's measured error
  but not read. The aiter HIP activation quant was modelled from its torch reference (div / div)
  until V14; the real kernel, run in the container, is mul_recip / mul_recip with max 240
  (bit-exact), and `fp8_block_linear.json` now says so (2.8x tol apart on the bench).
  A check-refs capture from the real backend is the evidence still missing.
- **`epi_act_fmt` and `bias_fmt` are gate-invisible** (see above): a wrong value passes the gate.
- **The erf GELU, separate gate / up weights** are refused. SiTU (`situ_mul`) is implemented since
  version 4; its deploy facts (`situ_beta`, `situ_linear_beta`) must be recorded, the tables never
  guess them.
- **`act_max` for an fp8 OCP (gfx950) deployment** is 448 on every path (read, not run on gfx950).
- **v7 preshuffled weights are read by the FMA GEMV in place.** The B-preshuffle exists for aiter's MFMA
  GEMMs; this template only addresses the tiles (one 8-byte word per load, as before), so the speed is
  the row-major GEMV's, and the in-block accumulation order of aiter's bpreshuffle GEMM (ck / asm /
  triton, tuned per shape) is not modelled (fp32 accumulation and one rounding, as everywhere). The
  geometry must be dense in an unpadded `[rows, K]` tensor with a contiguous K run of whole words.
- **v7 `silu_mul_clamp`'s `epi_act_fmt` and `epi_in_fmt` are gate-invisible** on the bench (0.07 / 0.13
  tol), like the older epilogues' (see above); the clamp itself and its limit are visible. The limit
  must be a bf16 value; SiluAndMulWithClamp with alpha != 1 / beta != 0 is not modelled.
- **v7 `silu_mul_clamp` on a NaN gate / up value** (only reachable from non-finite inputs or weights):
  the C kernel clamps with `fminf` / `fmaxf` (vllm `csrc/activation_kernels.cu:37-40, 72-76`), which
  return the non-NaN operand, so a NaN gate becomes `L` and a NaN up `L` or `-L`; the device code
  (`arith.minimumf` / `maximumf`), the native and the reference (`torch.clamp`) propagate the NaN.
  Finite values are unaffected; the older `swigluoai` clamp has the same property.
- **v7 the gate's clamp being one-sided (above only) is not separable at the shapes' limits.** A gate
  clamped on both sides changes an output by at most `|silu(-L)| * L` (4.5e-3 at L 10, 4.5e-2 at
  L 7; measured 0.04 / 0.05 tol on the bench, with 197 / 315 gate values below `-L`). At limit 2
  (reference and native both at 2) the bench sees it (4.7x / 5.0x tol). The up clamp being two-sided
  is visible at the shapes' limits (one-sided: 133x / 156x tol).
- **v7 the block scale under another name** (`w_scale_attr`) is matched by its attribute name only; its
  dtype, shape and strides are checked by `mk_stage` at run time against the rendered parameters.
- **v8 the row map is not verified on a real checkpoint.** The `[q | k | v | o_gate]` layout (MuseSpark1x's
  packed projection) and the per-head `[q_h | gate_h]` layout are read in the model code only (no checkpoint,
  no capture); the table's facts are `source_read`. The bench's bf16 MuseSpark-like shape stands in for a
  projection whose quant is unknown: Quark W8A8 FP8 per-tensor / per-channel (a transposed `[K, N]` weight with
  per-channel scales) and OCP-MXFP4 are outside this template; Quark per-block fp8 would take the fp8 block path,
  but no table maps it to `out_rows` yet (the fp8 per-head bench shape has no table rule).
- **v8 `out_rows` is optional.** Absent, several ports are the weight rows in port order (the pre-v8 cut
  definition); a Contract that lists the ports of a packed projection in another order than its rows and a
  table without `out_rows` would compute the wrong rows. Making it required would change every resolved
  op_params of the other linear tables; the tables that know a packed row layout (qkv_gate_linear) state it.
- **v8 "a row no port reads" is not a separate refusal.** The ports' columns add up to the weight's rows, so a
  gap always shows as a row read twice or a row past the end (both refused and tested); `_out_rows` states it as
  an `assert` (an invariant), not as a reason that could fire.
- **v8 `out_rows` absent assumes the row order** (follow-up, not done in B2): once the other linear tables can be
  edited, `out_rows` should be required whenever there is more than one output port, so that the "ports are the
  weight rows in op_spec order" fact is stated rather than defaulted.
- **ref_stage_lib.act_quant_fp8 has no max argument**: the bench's float64 reference repeats its fp32
  steps with `act_max` (`op_model._act_quant64`); a shared `fp8_max=` argument is requested
  (`$SCR/REQUESTS.md`, V14).

## Verification

`scripts/template_gate.py check --template linear --root R` builds one synthetic stage task per
entry of `op_model.SHAPES` -- fp8 block-scaled with row-major and column-major scales, padded and
unpadded weight rows, fp32 and ue8m0 activation scales, the three quant kernels' div / mul_recip
combinations, W8A16, a bf16 weight with a bias, both bias conventions, `K` with and without a 512
tail, widths 1 to 4, hand-off and layer ports; three output ports of heads (a port boundary and head
dims off the 16-column grid, a layer-output port among hand-off ones) and two `[rows, n]` ports;
silu (concat, fp8, Inductor rounding), gelu_tanh (interleaved, bf16, C++ op rounding) and swigluoai
(interleaved, bias, exact grid) epilogues; (V14) vLLM's C quant with its 224 group max (plain and with
a situ_mul epilogue, beta 4 / linear_beta 25, up rows 8x larger so the up clip matters); (v7, OT A1)
B-preshuffled weights: the (16, 16) fp8 shuffle with its fp32 scale on the layer under its own name,
aiter's HIP quant and `silu_mul_clamp` at 10 (the shape a DeepSeek-V4-like shared expert gives; from the
test model), the (16, 16) fp8 shuffle keeping `weight_scale_inv` column-major with the C quant and no
epilogue (width 2; also with vec 16 + split 2), a bf16 (16 x 8 tile) shuffle with `silu_mul_clamp` at 7
(width 3, layer output) and a (32, 16) fp8 shuffle with the C kernel's unclamped silu_mul; gate / up rows
scaled so the clamp is hit; (v8, OT B2) row-mapped ports: a MuseSpark-like `[q | k | v | o_gate]` bf16 projection
(10 / 2 heads of 128, K 5120) cut as the packed `qkv` + `og` ports, a per-head `[q_h | gate_h] | k | v` bf16
projection at 4 / 2 heads of 128 with a bias, vec 16 and a K split (the last arrival adds the mapped row's bias; the
map moves 1408 of the 1536 columns off their own row), a per-head `[q_h | gate_h]` fp8 block-scaled projection
(4 / 1 heads of 256, C quant 224) de-interleaved into a 3-segment `qkv` port and a `gate` head port, and the same
layout cut into four head ports q, gate, k, v of dim 80 (masked chunks, bias, padded rows); three input distributions (plain, outlier channels x64,
magnitudes x1e-3; integers on the exact shape); a float64 reference of the backend's arithmetic; a
vectorised fp32 torch implementation of the same algorithm as the baseline leg -- and runs the real
`stage_gate` on each: oracle, shape, static, run, hollow, blocks 1 / 7 / 304, the ISA budget and the
io leg. The tolerance is `gemm_bound(K, ...)` with the dequant term, plus one bf16 rounding when the
bias is added to the rounded output; with an epilogue, the GEMM terms times the activation's
sensitivity `KAPPA`, 2u x `KAPPA` for the gate / up rounding (not on the exact shape), 2u for the
activated-gate rounding, the fp32 activation and the output rounding. `provenance.json` records
what was taken from upstream and what was not.

**Row-parallel shapes, tp > 1 (U1).** A shape with `tp` runs as `tp` rank processes on one TP group
(`template_gate.py` docstring: groups from `--tp-groups` / `MK_TP_GROUPS` / `GPU_POOL`). `k` is then
the rank's K shard; each rank's weight and input shard is drawn from `(shape, rank)` seeds. The
baseline is vLLM's `RowParallelLinear` + `tensor_model_parallel_all_reduce` on the bench: the rank's
GEMV output rounded to bf16, an fp32 `torch.distributed` sum, the all-reduce's cast (`rne`, or
`trunc` as aiter's custom all-reduce does on gfx942). The float64 reference needs no communication:
every rank rebuilds every shard, sums the shard references in float64 and rounds the sum by
`allreduce.round` exactly (`template_cases.allreduce_ref` / `round_to`, no double rounding). Shapes:
`bf16_ar_tp2_trunc_exactgrid_k1536_n2048_w2` (integer grid: the bf16 partials, their fp32 sum and its
truncation are exact and equal on both sides, the reference rounds its partials to bf16 too, so the
output is held to bit equality; padded rows, width 2, hand-off in and out) and
`fp8blk_ar_tp4_rne_colscale_k1024_n2560` (aiter's HIP quant mul_recip / mul_recip max 240, a
column-major scale buffer, width 1, layer output; tolerance: the K-shard dot and dequant, one bf16
rounding of the independent partials, the 4-term fp32 sum and one whole ulp of the rounded sum ->
0.0234). Counter-proofs on the GPU (`$SCR/U1/counterproof_gpu.py`): a launcher returning its own
partial, summing all ranks but the last, or counting rank 0 twice FAILs on both shapes (a torch
all_gather + full sum PASSes, the control); `AR_ROUND` flipped in the real IPC all-reduce FAILs on
the tp 2 shape and PASSes (0.27 tol on the CPU) on the tp 4 one (see Known limits).
