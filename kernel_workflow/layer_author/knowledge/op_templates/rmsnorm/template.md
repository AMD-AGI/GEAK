# op template `rmsnorm`

RMSNorm over bf16 (or fp32) rows, optionally fused with the residual add or with a **gated
residual** (`alpha * stream + beta * norm(branch)`, alone or followed by the next norm of the new
stream: a whole residual boundary), per head (q / k norm) or with a fused dynamic fp8 group-quant
output, as a device function that fits one slot of a fused layer kernel. The norm may have no
weight, a gain-centred weight (`w + gain_center`) and its weight before the statistic
(`norm(x * w)`). Copy it, fill it with `params.py`, run the stage unittest.

## Does it fit this stage?

| It fits | It does not |
|---|---|
| `[rows, hidden]` bf16 in, `[rows, hidden]` bf16 out, one weight of `hidden` elements; `x` and / or the normed output may be **fp32** (a norm reading or feeding an fp32 residual stream) | fp16 activations; a fused add over fp32 rows; an fp8 output from fp32 rows |
| **gated residual** (`residual_mode "gated"`): `x` (the branch) + the stream (`*resid*` / `*stream*`, bf16 or fp32) in, the new stream `alpha * stream + beta * GATE_Y_FMT(norm(x))` out in the stream's type, `alpha` / `beta` fp32 tensors of `hidden` or 1 element on the layer (weights whose attribute name is `alpha` / `beta`; `alpha` may instead be a constant) -- with an optional normed output that is the **next norm** of the stored new stream (its own eps, weight, gain centre and weight side) | a gated residual per head or with an fp8 output; a plain `stream + norm(branch)` connection (cut it as a norm and an add); gate coefficients computed from the gate parameter at run time |
| **per head**: `[rows, heads, head_dim]` bf16 in and out, every `(row, head)` normalised over its `head_dim`, one weight of `head_dim` (a q / k norm applied to the per-head view) | a per-head norm with a fused residual add or an fp8 output; a `head_dim` that is not a multiple of 16; the per-head norm declared on a flattened `[rows, heads * head_dim]` port (declare the ports as vLLM calls the module: `[w, heads, head_dim]`) |
| a fused add: `x` + `residual` in, `normed` + `new_residual` out (residual ports are the ones named `*resid*`) | a fused add that does not return the new residual, or one that writes it in place over an input |
| **fp8 output**: `normed` in the arch's fp8 (`fp8_e4m3fnuz` on gfx942) plus a `*scale*` output `[rows, hidden / out_group]` fp32 -- one dynamic scale per row and group, row-major (the fused RMSNorm + per-token-group fp8 quant of vLLM's `fuse_norm_quant` pass), with or without the fused add | int8 / per-token / static per-tensor quant outputs, column-major (transposed) scales, an fp8 output that also returns the bf16 normed value |
| a weight in bf16 or fp32, multiplied as `w`, Gemma-style `1 + w` or gain-centred `w + gain_center` (fp32), after the statistic or before it (`input_scale`: `rms_norm(x * w)`); or **no weight** (`weight_fmt ""`, stated together with a `residual_mode`) | LayerNorm (mean subtraction, bias), a SiLU / sigmoid-gated norm (`norm(x) * act(gate)`), a variance over a prefix of the row |
| any `hidden` that is a multiple of 16 (the hand-off tile), any width; outputs in the order normed, new residual, scale (a gated stage may return only the new stream) | a norm whose input is still being reduced across ranks (that is the all-reduce stage's output, consumed after it) |
| each port a hand-off port or a layer input / output, as the skeleton says | |

`params.py derive(op_spec, op_params, gfx=...)` says which of these hold and returns either the
parameters or the reasons; it never guesses a numerics switch.

## Parameters

Shapes, port names, port kinds, the port form (rows / per head / fp8 output) and the weight's path
come from the stage's `op_spec.json` (and its `skeleton`). The rest is a statement about the
**backend**, which `params.py` requires explicitly (`op_params`); `required_for(op_params, op_spec)`
lists the keys for one stage: always `REQUIRED`, plus every `QUANT_KEYS` key when the normed port is
fp8 (or `op_params` names an `out_fmt`: `CONDITIONAL_REQUIRED`); a table that states a
`residual_mode` must also state `NORM_KEYS` (`gain_center`, `input_scale`), with `"gated"` the
`GATE_KEYS` (`gate_alpha`, `gate_shape`, `gate_y_fmt`), and a gated stage with a normed output the
`NEXT_KEYS` (`next_eps`, `next_weight_fmt`, `next_gain_center`, `next_input_scale`). A table without
`residual_mode` (ir_rms_norm, fused_rms_norm_quant) describes a norm with none of these notions, and
every pre-existing shape derives exactly as before (the new parameters at their off values;
`regress_params.py compare`).

| Parameter | Where it comes from |
|---|---|
| `WIDTH`, `HIDDEN` | the stage's ports (`HIDDEN = heads * head_dim` per head) |
| `PER_HEAD`, `HEADS`, `HEAD_DIM` | the ports are `[rows, heads, head_dim]` |
| `RESIDUAL` | whether the stage has a residual input (and so a new-residual output): the fused add's residual, or the gated residual's stream |
| `X_F32`, `RES_F32`, `OUT_F32` | the port dtypes (`fp32` vs bf16): the stage reads / writes what the contract says, the new stream in the stream's own type |
| `GATED` | `op_params.residual_mode == "gated"` (`"add"` = the fused add, or a plain norm without residual ports) |
| `GAIN_CENTER` | `op_params.gain_center`: the fp32 constant the backend adds to the stored weight (`w + gain_center`; 0 = none). Exclusive with `unit_offset` (`unit_offset` = gain 1.0) |
| `INPUT_SCALE` | `op_params.input_scale`: the weight multiplies `x` before the statistic, `y = (x * w') * rsqrt(mean((x * w')^2) + eps)`, and not after |
| `ALPHA_BUF`, `ALPHA_CONST` | `op_params.gate_alpha`: `"buffer"` = the layer's fp32 alpha tensor (`ALPHA_PATH`), else the constant (1.0 for a connection without a stream gate) |
| `GATE_CHANNEL` | `op_params.gate_shape`: `"channel"` = alpha / beta of `hidden` elements, `"scalar"` = one element |
| `GATE_Y_FMT` | `op_params.gate_y_fmt`: `""` if the blend takes the fp32 normalised value (one fused kernel), `"bf16"` if the norm's output is stored in the branch dtype first (the two-op fallback) |
| `NEXT_NORM`, `NEXT_EPS`, `NEXT_WEIGHT_FMT`, `NEXT_GAIN_CENTER`, `NEXT_INPUT_SCALE` | a gated stage with a normed output: that output is the next norm of the **stored** new stream (an fp32 stream is read unrounded, as the one-kernel boundary does; a bf16 stream is read rounded, as the two-kernel path does), with these switches |
| `NEXT_WEIGHT_PATH`, `ALPHA_PATH`, `BETA_PATH` | `op_spec.weights`: the gate tensors are the entries whose attribute name is `alpha` / `beta`, the norm weights the others, in the order norm, next norm |
| `X_PORT`, `RES_PORT`, `OUT_PORT`, `RESOUT_PORT`, `SCALE_PORT` | the port names; `fill` renames the device function's `port_*` / `quant_scales` arguments to them, because the fused kernel passes ports by name |
| `X_HANDOFF`, ... `SCALE_HANDOFF` | the skeleton's port kinds: a hand-off port is waited on and read / written with sc1 (`io.load` / `io.store`) and its output tiles are published; a layer input / output uses plain loads / stores |
| `WEIGHT_PATH` | `op_spec.weights[0]`, the attribute path of the norm weight on the framework layer |
| `EPS` | `op_params.eps`, the module's `variance_epsilon` |
| `SUM_FMT` | `op_params.sum_fmt`: `"bf16"` if the backend rounds `x + residual` to the element type before the variance (a fused-add kernel that adds in bf16), `""` if it keeps the fp32 sum (torch-native, both fused norm + quant ops) |
| `NORM_FMT` | `op_params.norm_fmt`: `"bf16"` if it rounds `h * inv` before the weight multiply (torch-native `x.to(weight.dtype) * weight`, vLLM's C norm + quant), `""` if it multiplies by the fp32 weight and rounds once |
| `WEIGHT_FMT` | `op_params.weight_fmt`, the weight tensor's own element type (`mk_stage.py` refuses a tensor of another type rather than convert it); `""` = a weight-less norm (only with a `residual_mode`, and then no `unit_offset` / `gain_center` / `input_scale` / `norm_fmt`) |
| `UNIT_OFFSET` | `op_params.unit_offset`, Gemma-style `(1 + w)` computed in fp32 |
| `OUT_FMT` | `op_params.out_fmt`: the normed port's fp8 dtype, which must be the arch's (`cvt_pk_fp8_f32` rounds through FNUZ on gfx942, OCP e4m3 on gfx950) |
| `OUT_GROUP` | `op_params.out_group`: columns per scale (the consuming fp8 linear's activation group), a multiple of 16 dividing `hidden` |
| `OUT_SCALE` | `op_params.out_scale`: `"fp32"` (`max(amax, out_eps) / out_max`) or `"ue8m0"` (that rounded up to a power of two) |
| `OUT_MAX` | `op_params.out_max`: what the scale maps the amax to and the quotient is clamped to -- 240 / 448 (torch `finfo`, aiter) or **224** on FNUZ (vLLM's C kernels) |
| `OUT_EPS` | `op_params.out_eps`: the amax floor (aiter 1e-10; vLLM C floors the *scale* at `1 / (max * 512)`, which is exactly an amax floor of `1 / 512` in fp32) |
| `OUT_IN_FMT` | `op_params.out_in_fmt`: `"bf16"` if the value quantised is the normed value rounded to the element type (vLLM C), `""` if it is the fp32 value (aiter) |
| `THREADS` | the skeleton's threads per block |

The scale is always formed by an fp32 division (`max(amax, eps) / max`) and the quotient as
`y * fp32(1 / scale)`, clamped to `+-OUT_MAX`, then rounded to nearest even into fp8: both fused
backends do exactly that (see `provenance.json`). It is the code of the `linear` template's activation
quant (`_act_scale` / `_quantise`, its `div` scale and `mul_recip` quotient) and the steps of
`ref_stage_lib.act_quant_fp8(scale_op="div", q_op="mul_recip")`; it is not a switch here because no
modelled backend does otherwise and a one-ulp change of the scale or quotient is below the fp8 output's
tolerance (it could not be counter-proven).

## The switches, and how much they matter

Where a backend rounds is invisible in the op signature. Families seen so far:

- **torch-native** (vLLM's `RMSNorm.forward_native`, the IR native op): the sum stays fp32 for the
  variance and the normalisation, only the `new_residual` copy is rounded; `h * inv` is rounded to
  the weight dtype before the multiply. `sum_fmt = ""`, `norm_fmt = "bf16"`.
- **a CUDA / HIP fused-add kernel** (vLLM `fused_add_rms_norm`, FlyDSL's `rmsnorm_kernel`): the
  sum is rounded to bf16 first and everything after uses that; the output is `x * inv * w` in
  fp32 rounded once. `sum_fmt = "bf16"`, `norm_fmt = ""`.
- **Gemma-style**: fp32 sum, `(1 + w)` in fp32, one rounding. `sum_fmt = ""`, `norm_fmt = ""`,
  `unit_offset = true`.
- **per head** (`q_norm` / `k_norm`): the same IR op on the per-head view; vLLM's C provider
  reshapes to `[tokens * heads, head_dim]`, so the numerics are the row form's per `(token, head)`.
- **aiter fused norm + fp8 group quant** (`fused_rms_fp8_group_quant`, inserted by vLLM's ROCm aiter
  fusion pass): `sum_fmt = ""`, `norm_fmt = ""`, `out_in_fmt = ""`, `out_max = 240`,
  `out_eps = 1e-10`, fp32 scales, group 128.
- **vLLM C fused norm + fp8 group quant** (`rms_norm_per_block_quant`): `sum_fmt = ""`,
  `norm_fmt = "bf16"`, `out_in_fmt = "bf16"`, `out_max = 224` (FNUZ), `out_eps = 1 / 512`,
  fp32 scales, group 64 / 128.
- **gain-centred Triton norm** (vLLM's `MuseSpark1xRMSNorm` family, `fused_rmsnorm_fwd`): fp32 math,
  `w + gain_center` in fp32 (`gain_center` = the module's when it has a weight and
  `zero_centered_gamma`, else 0), the statistic `rsqrt(sum * (1 / D) + eps)`, the weight after the
  statistic or -- `MuseSpark1xRMSNormWithInputScale` -- before it, one rounding at the store (to the
  call's `out_dtype`: an fp32 stream or bf16), weight-less norms (`has_weight=False`). `sum_fmt = ""`,
  `norm_fmt = ""`, `residual_mode "add"`. Its Kahan summation only orders the cross-tile sum of rows
  longer than 8192 elements (a summation order, not a rounding point: not a switch).
- **gated residual** (`norm_then_gated_residual`): with the coefficients materialised (fp32 alpha /
  beta buffers, `alpha = sqrt(max(eps, sigmoid(-g) (1 + beta)))`, `beta = sigmoid(g / t)`, or alpha
  1.0 without a stream gate) the same kernel stores `alpha * stream + beta * y` with the fp32 `y`
  (`gate_y_fmt ""`); the two-op fallback stores the norm in the branch dtype first
  (`gate_y_fmt "bf16"`). `norm_residual_then_norm` adds the next pre-norm: one kernel when the stream
  is fp32 and `hidden <= 8192` (the pre-norm reads the fp32 blend), else the gated op then the
  pre-norm of the stored stream -- the same thing for an fp32 stream, which is why the template's next
  norm always reads the stream as stored.

Which deployments run which is `knowledge/backends/vllm/ir_rms_norm.json` (the IR op and the per-head
call), `fused_rms_norm_quant.json` (the fused norm + quant op: only under compilation with
`pass_config.fuse_norm_quant`, eps 1e-5 / 1e-6, an fp8 block-scaled consumer; `ir_rms_norm` routes a
fused norm there) and `muse_fused_rmsnorm.json` (the gain-centred norm / gated residual modules,
keyed on the module classes and their constructor arguments; deploy `call` = the stage's cut:
`norm`, `gated` or `boundary`).

The v3 switches are all visible at the stage tolerance on the bench (L1,
`<dev>/template_dev_v2/rmsnorm/check_op_model.py`): `residual_mode` gated -> add 1.6e3x / 2.4e6x,
`gate_shape` channel -> scalar 179x / 5e5x, `gate_alpha` buffer -> 1.0 5e5x, `gate_y_fmt` "" -> bf16
349x (on an fp32 stream), `input_scale` 3.7e3x, `gain_center` 140x to 2e5x, dropping the weight
7e4x, an fp32 stream stored as bf16 409x, `next_gain_center` 185x, `next_input_scale` 13.6x / 1.3x,
`next_eps` (small-magnitude context) 28x, `eps` on weight-less and per-head norms 140x to 2e5x.
Not distinguishable, and documented rather than checked: `gate_y_fmt` on a **bf16** stream (0.18 /
0.39 tol: one bf16 rounding of the `beta * y` term next to the stream's own bf16 store) and whether
the next norm reads a bf16 stream rounded or not (0.15 tol); the fp32 shape pins both.

On the bench's input distributions, choosing the wrong `sum_fmt` / `norm_fmt` for a **bf16** output
stays **under** the stage tolerance (about 0.6 and 0.2 of it), so a stage built with the wrong switch
still passes its unittest; the switches are still required facts. `unit_offset` and the per-head
statistic are not subtle (over 100x and 80x the tolerance). With an **fp8** output the scale port has
a tight tolerance (the fp32 path of the amax, about 1e-5) and sees the rounding switches: flipping
`out_in_fmt`, `norm_fmt` (aiter shape), `out_max`, `out_eps` (a zero group), `out_scale` or
`out_group` costs 10x to 60000x the tolerance (`<dev>/template_dev_v2/rmsnorm/check_op_model.py`).
The fp8 values themselves are judged at one fp8 ulp (the kernel's fp32 and the reference's fp64
quotient can round to neighbouring fp8 values), so they catch gross errors only; the scale is what pins
the numerics. Running the real ops in the container (`<dev>/template_dev_v2/V5/verify_backends.py`)
matched the bench model bit for bit for vLLM C's `rms_norm_per_block_quant` and the per-head
`rms_norm`, and for aiter's op on the fp8 bytes (its scales differ by about 1e-7 relative, a reduction
order difference), while every flipped switch differed in tens to thousands of bytes.

## Shape of the code

```
stage_<id>(ctx, io, *, tid, bid, n_blocks, <x>, weight=None, <normed>=None, <residual>=None,
           <new_residual>=None, <scale>=None, next_weight=None, gate_alpha=None, gate_beta=None, width)
```

- Rows form: every hand-off input is waited on in full (`io.wait_all`) before anything is read:
  each block needs whole rows for the statistic. Per head: each task waits for its own head
  (`io.wait(x, head)`).
- **Statistic, redundantly per wave.** Each wave of each block reduces every row (or, per head, the
  task's head of every row) on its own: lane `L` loads 4 bf16 with one 8-byte load at column
  `4 * (L + 64 k)` (a guarded tail), squares and sums them in fp32, and the 64 partials meet in a
  `ds_bpermute` XOR butterfly. No LDS, no CTA barrier, no cross-block traffic.
- **One task is one tile unit**: a 16-column tile of all rows (rows form), one head of all rows
  (per head), or one quant group of `out_group` columns of all rows and its scale column (fp8).
  Task `t` belongs to `bid == t mod n_blocks` through a grid-stride loop, which is what makes the
  stage correct for any `n_blocks >= 1`. fp8: every wave reduces the group's `max |y|` per row with
  the same loads and a max butterfly, thread 0 stores the scale, every thread keeps `1 / scale`.
  Thread `T` owns column `T % 16` of rows `T // 16`, `T // 16 + THREADS / 16`, ... of each 16-column
  sub-tile; it recomputes `h` and `y` from its own loads with the operations the reductions used, so
  the value it quantises is the one the amax saw and the value it stores as `new_residual` is the
  one it normalised. Each output tile is published once, after all its rows.
- **Gated residual**: the tile phase reads the stream next to `x`, forms `y` (the norm) and stores
  `alpha * stream + beta * y` as the new stream; with a next norm, a second per-wave pass over each row
  (after the first statistic) reduces the squares of the stored new stream, and the tile phase
  normalises the value it just stored with that statistic. fp32 ports are read 4 elements per lane with
  two 8-byte loads in the reductions and stored 4 bytes per element.

## Resources

`params.py` bounds `VGPR <= 32 + 12 * WIDTH`, plus `16 + 4 * WIDTH` with an fp8 output, `16 + 4 * WIDTH`
with a gated residual and `8 * WIDTH` more with the next norm (the bench measured 25 to 67 without
them; 64 for the width-3 gated shape, 48 for the width-2 boundary, 77 for the width-4 fp32-input norm;
the unrolled per-row reductions are scheduled together, so the count is not linear in `WIDTH`), no
LDS, no scratch, and refuses a stage whose bound is over the skeleton's budget. The gate checks the
real ISA.

## Known limits and where the speed is

- The whole input is read once per wave per block for the statistic, then again per tile (and once
  more per group for the fp8 amax). With up to 304 blocks of 4 waves that is over a thousand row
  reads where 1 would do (mostly L2 hits). The standalone stage is faster than a vectorised torch fp32
  norm, but that is a weak denominator; this is the first thing Optimize should remove -- one wave per
  row with an LDS / cross-block broadcast of `inv`, or a two-phase stage that publishes the statistic
  as its own port.
- The store phase uses 16 threads per row and 2-byte (1-byte fp8) accesses; per head and fp8 tasks
  loop over their 16-column sub-tiles. Wider tiles and vector stores need a different skeleton tile
  unit, not a parameter.
- `ue8m0` scales: both sides round the same fp32 scale up to a power of two, but a scale within the
  fp32 bound of a power of two could land a binade apart between the kernel and the reference (not
  covered by the tolerance; no ROCm deployment produces ue8m0 scales here, the bench shape that covers
  the branch rounds the quantised value to bf16 first, which makes the amax identical on both sides).
- vLLM's fused norm + quant op returns its new residual in place over the residual input; the
  template writes it to a separate output port (the stage contract), as the plain fused add does.
- Gated residual: the blend `alpha * stream + beta * y` is two fp32 products and an add (the Triton
  kernel may contract one product into an FMA: a 1-ulp fp32 difference, inside the stream's
  tolerance; not a switch). A next norm adds one more full-row pass per wave. No gated residual per
  head or with an fp8 output; the plain `MuseSpark1xResidualConnection` (`stream + branch`) is not a
  gated stage (a norm stage plus an add), and gate coefficients must be the materialised buffers.
- `gate_y_fmt` on a bf16 stream and the rounded / unrounded stream read of a bf16-stream next norm
  are below the stage tolerance (see above): on such a stage a wrong value passes the gate.
- The ports of the gated residual are found by name (`*resid*` / `*stream*`), the gate tensors by
  their attribute name (`alpha`, `beta`); a weight-less norm must be stated with a `residual_mode`
  (old tables, which do not, keep requiring exactly one weight).

## Verification

`scripts/template_gate.py check --template rmsnorm --root R` builds one synthetic stage task per
entry of `op_model.SHAPES` -- input distributions (plain, outlier columns with rows of different
scale, magnitudes where `eps` matters, and for fp8 outputs a zero quant group whose scale is the amax
floor), the float64 reference (`ref_stage_lib.rmsnorm` / `add_rmsnorm` with the backend's roundings,
per head over `[rows * heads, head_dim]`, then the backend's fp32 quant steps) and a vectorised
torch implementation of the same backend arithmetic as the baseline leg (an fp8 output is returned
as its fp8 values in fp32: the harness's negative control multiplies outputs, which torch cannot do
on fp8) -- and runs the real `stage_gate` on each: oracle, shape, static, run, hollow, blocks 1 / 7 /
304, the ISA budget and the io leg. Every output has its own tolerance (`normed` from
`rmsnorm_bound` and the roundings whose inputs differ -- one fp8 ulp for an fp8 output --,
`new_residual` one bf16 rounding, the scale the fp32 path of the amax; for the v3 shapes the
reference is `op_model._ref64_v3` -- float64 with the backend's rounding points: the fp32 gain, the
weight side, `gate_y_fmt`, the stored stream -- and a gated `new_residual` is the fp32 norm, the three
fp32 blend steps and the stream's own store, so an fp32 stream is held to about 1e-5). `provenance.json` records
what was taken from upstream and what was not.
