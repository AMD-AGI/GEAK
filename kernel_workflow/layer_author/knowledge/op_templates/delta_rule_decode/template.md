# op template `delta_rule_decode`

One decode token of a gated delta rule (GatedDeltaNet with a per-head decay, KDA with a per-channel
decay) on a per-sequence recurrent state, followed by the layer's gated RMSNorm, as a fused-stage
device function. The stage reads post-conv `q` / `k` / `v`, the raw decay gate, the raw write
strength and the output gate, updates the state **in place**, and hands off the normed output that
`out_proj` reads. Backend rules: `knowledge/backends/vllm/gdn_decode.json` (op `delta_rule_decode`).

## Does it fit this stage?

| fits | does not fit (derive says why) |
|---|---|
| single-token decode rows (width 1..n), one state slot per row (`state_indices[r]`, int32) | speculative multi-token verify (`derive(..., q_per_req=Q > 1)` refuses it: a state recurrence over a request's tokens, no per-draft-token state write), prefill (chunk kernels) |
| q / k `[rows, Hk, dk]`, v `[rows, Hv, dv]`, separate ports, Hv a multiple of Hk (block GQA map) | a packed `qkv` row; a cyclic head map |
| decay per head (gate `[rows, Hv]`) or per k channel (`[rows, Hv, dk]` or flat) | another gate granularity |
| gate `softplus` (`-exp(A_log) softplus(a + dt_bias)`, linear above a threshold) or `lower_bound_sigmoid` (`LB sigmoid(exp(A_log)(a + dt_bias))`) | other gate forms |
| beta = sigmoid(b) or b | aiter's `allow_neg_eigval` (2 sigmoid(b)) |
| q / k l2-normalised in fp32 (eps inside the rsqrt) or not; any q scale | |
| state fp32 or bf16, any layout described by 4 element strides (slot, head, row = v, col = k), gaps between slots allowed | blocked / swizzled / split states; overlapping strides |
| padding rows by a state-index threshold (`index <= pad_index_max`: FLA 0, aiter -1) | |
| gated RMSNorm over dv with silu or sigmoid output gate, bf16 / fp32 weight, the recurrent output rounded to bf16 first (or not) | a norm over another group size, norm_before_gate False |
| dk a multiple of 64 up to 256; dv split over VSPLIT blocks x waves with <= 64 rows per wave | larger dk; dv not splitting over the waves |
| decode rows with distinct state slots (as every backend assumes: it runs rows in parallel) | two valid rows sharing one slot |
| output `[rows, Hv, dv]` (head tiles) or flat `[rows, Hv*dv]` (16-column tiles) | output tiles straddling two heads |
| conv1d as its own stage (`conv: separate`) | `conv: in_kernel` (refused, see Known limits) |

### Speculative verify (MTP `target_verify`): not this template, how a kernel does it

The template stays decode-only (one token per row, one slot per row). A whole-layer kernel that also serves MTP
verify batches (the GLM-5.3-Flash kda_moe direct kernel, `docs/direct_layer.md` section 12.5) runs, per request
`r` with `a = num_accepted_tokens[r]` and `idx = spec_state_indices_tensor[r]` (`[R, k + 1]`, row stride from the
tensor, read on the device): h0 from slot `idx[a - 1]`, then its `T = qsl[r + 1] - qsl[r]` (= k + 1) tokens in order
with this template's per-token math, storing the state after token t into slot `idx[t]` (k + 1 stores, not only the
last); a request whose read slot is `<= 0` writes nothing (FLA's `state_idx <= 0` skip). Parallelism comes from
requests x heads x v tiles (the tokens of a request are sequential). The conv in front of it reads its window at
offset `a - 1` of a `(3 + k)`-row state and writes `[old[a .. a+1], x_0 .. x_{T-1}]` back in place.

## Parameters

Shapes and port names come from `op_spec` (q / k / v must be 3-D; a / b / z / out may be 3-D or
flat). Everything else is `op_params`, a statement about the backend, required with no default:

| key | what | from (gdn_decode.json) |
|---|---|---|
| `gate_granularity` | `head` / `channel` | layer class (GDN / KDA) |
| `gate_fn` | `softplus` / `lower_bound_sigmoid` | KDA with `gate_lower_bound` set -> lower-bounded |
| `softplus_threshold` (if softplus) | linear above it | 20 in every kernel read |
| `gate_lower_bound` (if lower_bound_sigmoid) | LB < 0 | `layer.gate_lower_bound` |
| `beta_fn` | `sigmoid` / `none` | sigmoid in every decode kernel |
| `qk_norm`, `l2norm_eps` (if l2) | in-kernel l2 norm | `use_qk_l2norm_in_kernel=True`, 1e-6 |
| `scale` | q multiplier | `head_k_dim ** -0.5` |
| `state_fmt` | fp32 / bf16 | `layer.kv_cache[1].dtype` |
| `state_strides` | `{slot, head, row, col}` | `layer.kv_cache[1].stride()` |
| `pad_index_max` | padding threshold | FLA 0, aiter -1 |
| `o_fmt` | rounding of o before the norm | core_attn_out dtype (bf16) |
| `norm_eps`, `norm_act`, `norm_weight_fmt` | the gated norm | `layer.norm` / `layer.o_norm` |
| `dt_bias_fmt` | dt_bias element format | `layer.dt_bias.dtype` |
| `head_map` | `block` | FLA `i_hv // (HV // H)` |
| `conv` | `separate` | the conv is its own kernel in every decode path |

Conditional keys (`CONDITIONAL_REQUIRED`): `gate_fn` softplus -> `softplus_threshold`,
lower_bound_sigmoid -> `gate_lower_bound`; `qk_norm` l2 -> `l2norm_eps`. `required_for(op_params)`
lists them. `THREADS` comes from the skeleton (256 default). Derived (v2, U5), not backend facts:
`VSPLIT` (blocks per value head: the largest power of two up to 16 leaving every wave >= 4 state
rows -- 8 at dv 128 / 256 threads, 4 at dv 64), `ROW_BLOCK` (rows a wave updates at once, 8 / 4 / 2 / 1
with <= 16 columns per lane) and `STATE_VEC` (state elements per load / store: 16 bytes when the
columns are contiguous and every stride keeps them 16-byte aligned, else 1).

The layer side is read by `mk_stage.py`: `A_log` (fp32), `dt_bias`, the norm weight on the delta-rule
module (`linear_attn` / `self_attn` / `attn`, norm `norm` / `o_norm`); the state on the state object
(`ssm_state` / `recurrent_state` / `state`) and the slots on its metadata
(`non_spec_state_indices_tensor` / `state_indices` / `ssm_state_indices`, int32). Point those lists
at the backend's names; nothing is converted on the host (dtypes are asserted).

## The switches that decide whether this stage passes

Every switch has an L1 counter-proof (`<dev>/template_dev_v2/delta_rule_decode/check_op_model.py`:
the native with the switch flipped against the unchanged float64 reference must leave the tolerance):

| switch | what flipping it does |
|---|---|
| `gate_fn` (both directions), `gate_lower_bound` | decay wrong: state 1e5x tol, output 35-65x |
| `softplus_threshold` (20 -> -30) | linear softplus everywhere: decay > 1 |
| `gate_granularity` channel -> head | one decay per head instead of dk: 139x |
| `beta_fn`, `qk_norm`, `l2norm_eps` (-> 100) | write strength / normalisation wrong: 3.5x-180x |
| `scale` | o scales, which the RMSNorm divides out except through its eps: visible only where mean(o^2) ~ eps, so two shapes keep a small state / v (20-53x there) |
| `state_fmt` fp32 -> bf16 | state 279-686x its tolerance |
| `pad_index_max` | slot 0 a real row (aiter rule) vs index 0 padding (FLA rule): 58x / 404x and stray state writes |
| `norm_eps` | visible on the small-state shapes (28-38x) |
| `norm_act` | silu vs sigmoid: 85-168x |
| `head_map` | block vs cyclic GQA: 72-209x |
| `o_fmt` | <= 1 bf16 ulp of o before the norm: below the output tolerance by construction (0.15x tol); honoured, not separable |

Tolerances (PG section 5: only roundings whose inputs differ count): output = l2 sum of squares
(sqrt(dk) u32) + decay chain (8 u32: exp(g) error weighted by e^g) + row dots (sqrt(dk) u32) + update
(3 u32) + o rounding (u_bf16) + rmsnorm_bound(dv, bf16) + gate (3 u32), x2 -> 0.0156. State = the same
recurrence terms + the state format's rounding, x2 -> 4.1e-6 (fp32 state) / 7.8e-3 (bf16 state).

## Shape of the code (v2, U5)

- `stage_delta_rule_decode(ctx, io, *, tid, bid, n_blocks, <ports>, state, state_indices, a_log,
  dt_bias, norm_weight, ws, width)`. Task `t` = (value head `h = t // VSPLIT`, v split `j = t % VSPLIT`),
  `TASKS = Hv x VSPLIT`, grid-stride over `n_blocks`, over all rows. Split `j` owns state rows
  `[j dv / VSPLIT, (j+1) dv / VSPLIT)` of head `h` of every row: one owner per state element.
- `ws` is a stage argument (`ws_bytes(width)`: o `[width, Hv, dv]` fp32, partial sums of squares
  `[width, Hv, VSPLIT x waves]`, one arrival counter per head), zeroed once by `mk_stage` and left zero
  by every call; `slot_args` returns it. The first call per width must be eager (it zeroes it).
- Per task: wait for the q / k tiles of k head `h // GROUP` and the v / a / b / z tiles of head `h`
  (head tiles, 16-column tiles or one whole-row tile, as the port is shaped), load `exp(A_log[h])`
  and `dt_bias`; with VSPLIT > 1 prefetch the norm weight and `z` of the elements this thread would
  write if it finishes the head.
- Lane layout: a wave updates `ROW_BLOCK` state rows at once; a row belongs to `LPR = 64 / ROW_BLOCK`
  adjacent lanes, each holding `CPL = dk / LPR` contiguous columns (STATE_VEC-wide loads / stores).
  q / k are loaded the same way (8-byte hand-off loads), so every cross-lane sum (the l2 sums, `k . q`,
  the row dots `S'k`, `S'q`) is a `log2(LPR)`-step XOR butterfly inside the row's lane group.
- Rows in groups of `ROW_AHEAD`: phase 1 issues every load of the group (slot, state rows, q / k / gate
  / b / v) behind a scheduling barrier; per-channel decays are computed once per column (lane L:
  columns L, L+64, ...) and shared through the wave's own LDS; phase 2 runs the group's l2 butterflies
  together, then the group's row-dot (+ `k . q`) butterflies together, then per row `u = beta (v_i - S'k)`,
  `o_i = S'q + u (k.q)`, the new row stored (masked off for padding, rounded to STATE_FMT), `o_i`
  rounded to O_FMT; the wave's `sum o^2` by a butterfly across its row groups.
- Gated norm, VSPLIT > 1: every wave stores its o values and its partial into ws (`sc1` coherent
  stores); the block drains, barrier, thread 0 adds 1 to the head's counter (agent scope) and the
  block whose add returned VSPLIT - 1 is the head's finisher: it resets the counter, reads all
  partials and o of every row (one round trip), sums the partials in split-major order (independent
  of arrival order), `rstd = rsqrt(sum / dv + eps)`, writes `o * rstd * w * act(z)` as bf16 and
  publishes the head's output tiles; the other splits call publish disabled. Nobody waits for another
  block. VSPLIT == 1 (dv too small to split): v1's per-row LDS merge across the waves.
- After the rows: a CTA barrier (the LDS slots are reused by the next task), then publish.

## Resources

Measured on the gate's resources leg (gfx942, 256 threads; `gate/delta_rule_decode_u5`):

| shape | VSPLIT | tasks | ROW_BLOCK / CPL | STATE_VEC | gate | width | VGPR measured | estimate | LDS | ws bytes | scratch |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gdn_hk4_hv8_bf16state | 8 | 64 | 4 / 8 | 8 | head | 1 | 64 | 64 | 16 | 5152 | 0 |
| gdn_hk2_hv4_w2_fp32state_pad | 8 | 32 | 4 / 8 | 4 | head | 2 | 96 | 96 | 32 | 5136 | 0 |
| kda_h8_w2_channel_lb | 8 | 64 | 4 / 8 | 4 | channel | 2 | 96 | 96 | 8224 | 10272 | 0 |
| kda_h4_dk64_softplus_kvstate_pad | 4 | 16 | 4 / 4 | 1 | channel | 2 | 93 | 96 | 8224 | 2576 | 0 |

(v1: 104 / 115 / 114 / 86 VGPRs, 8 / 4 / 8 / 4 tasks.) Estimate: `32 + min(width, ROW_AHEAD) x (32 + 4
max(0, CPL - 8))` -- CPL above 8 (dk 256) and more than 2 rows in flight are not measured; the stage's
own resource leg re-measures the ISA. LDS: the norm's per-wave partial sums (`4 x waves x width`,
16-byte aligned) plus, with a per-channel gate, each wave's `ROW_AHEAD x dk` shared decays. scratch 0.
The state is never held whole: a lane holds CPL elements of one row per decode row in flight.

## Known limits and where the speed is

- `conv: in_kernel` is refused: the short-conv state is a second recurrent tensor whose q / k
  channels are shared by GROUP value-head tasks, so it needs one owner per channel (a different task
  split) -- cut it into its own stage (the vLLM decode runs it as its own kernel anyway).
- q / k / v must be three `[rows, heads, dim]` hand-offs (the conv stage produces them).
- Speculative decode, prefill, `allow_neg_eigval`, cyclic head maps: not implemented.
- Rows must have distinct state slots: a group's rows are loaded before any of them is stored (the
  backends run rows in parallel too, so two rows on one slot are a race there as well).
- Where the time goes (U5, `<dev>/template_dev_v2/U5/REPORT_U5.md`): v1 was a per-task serial chain
  (one block per value head, NBLK = 4 row blocks per wave, each a dependent state load plus 6-step
  butterflies over 17 values, rows of a width serial) -- 12-20 us warm for 256-512 KB of state. v2:
  6-8.4 us warm; an empty launch is 2.2 us warm, so the kernel body is ~4-6 us: two dependent global
  round trips (slot, then state), the row-dot butterflies, and the cross-block merge's drain + atomic +
  ws read (~1.3 us). Cold (512 MB evicted, one launch) everything sits on an ~18-19 us launch floor.
- Every split re-loads and re-normalises q / k of its head (qk_redundancy = GROUP x VSPLIT): a few
  hundred bytes per task. The finisher's tail is the price of the split; VSPLIT 1 removes it but
  serialises the head (the v1 shape of the cost).
- The per-channel decays use one CTA barrier per row group (the wave's LDS slot is written, then read
  across lanes).
- The state is accessed with plain loads / stores (stage argument, not hand-off data); only this
  stage touches it within a launch.

## Verification

- `tests/test_params.py` (CPU): every REQUIRED / conditional key missing is rejected, every rejection
  rule has a test, render / fill round trip, fill output parses and is renamed, every output tile is
  published exactly once and every wait is in range (a Python model of the device's tile lists).
- L1 `<dev>/template_dev_v2/delta_rule_decode/check_op_model.py`: native vs ref64 on output and
  the whole state buffer (stray writes counted), err beyond storage rounding <= tol / 4, counter-proofs.
- L3 `template_gate.py check --template delta_rule_decode`: smoke (native PASS, wrong FAIL,
  skip_kv_write FAIL), run, hollow FAIL, kv_skip FAIL (the state write undone after the call),
  blocks 1 / 7 / 304 (fewer blocks than tasks: a head's splits run one after another, so the
  last-arrival merge is exercised in every order), resources, io; 4 foreign shapes.
- `tests/test_params.py` also models the v2 task loop: every state row of every head has exactly one
  owner, and for any arrival order every output tile is published exactly once and every counter
  returns to 0.
- U5 GPU negatives (`<dev>/template_dev_v2/U5/negatives.py`): numeric switches flipped in the block
  (NORM_ACT, BETA_FN, QK_NORM, GATE_FN, STATE_FMT, PAD_INDEX_MAX, NORM_EPS, SCALE) and structure mutants
  (finisher merges only its own partial, a state row left unwritten, the first arrival finishing once,
  the counter not re-armed) all FAIL against ref64 at the unchanged tolerances, at full parallelism
  and at 1 / 7 blocks (SCALE only on the small-state shapes, as in L1). A mutant that lets every
  arrival finish (each finisher re-arms the counter) passes every value check -- the last finish
  rewrites the complete output; its defect is a premature, repeated publish, which only the protocol
  model in `tests/test_params.py` (each tile published exactly once for any arrival order) covers.
