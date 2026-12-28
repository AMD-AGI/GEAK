# op template `rope_kv`

Rotary embedding of the current token's q and k -- optionally with the write of its K and V into a
paged KV cache -- as a device function that fits one slot of a fused layer kernel. Copy it, fill the
parameter block, run the stage unittest.

Two variants live in this one template (v2):

- **rope + cache write** (`kv_write: "paged"`): the original form. The stage rotates q / k and writes
  the current token's K / V into the paged cache (a backend that fuses the cache write into the rope,
  or a stage cut that puts the write here).
- **rope only** (`kv_write: "none"`): the stage rotates and hands off; the cache write is another
  stage's. This is vLLM's split: the model forward rotates (`self.rotary_emb(positions, q, k)`) and the
  attention call writes the cache (`Attention.forward` -> `unified_kv_cache_update` ->
  `do_kv_cache_update`). The stage then takes no cache, slot mapping or scales at all.

and two input forms: separate `q` / `k` (/ `v`) ports, or **one packed `qkv [rows, N]` port** -- the
qkv projection's output row before the backend's `qkv.split([q_size, kv_size, kv_size])` -- from which
the stage hands off `q_rot`, `k_rot` and `v`. A model constant multiplying v between the split and the
attention call (`v = v * v_scale`) is folded in as `v_mul`.

v3 adds, on either variant and either input form:

- **a fused per-head q / k RMSNorm ahead of the rotation** (`pre_norm: "rms_per_head"`): Qwen3's
  `q_norm` / `k_norm` modules (`RMSNorm(head_dim)` on the per-head views of the split q / k), or a
  weightless qk-norm, or a fused qk-norm + rope (+ cache) kernel. Where the norm's output is rounded
  (before the weight, before the rotation) is a switch, read off the backend.
- **NoPE** (`rotary_dim: 0`): no rotation, no cos / sin table, no positions -- only the (optional)
  norm, v and the KV write.
- **Per-layer theta needs nothing**: the template never computes an angle, it reads the layer's own
  `rotary_emb.cos_sin_cache` at each row's position. A model whose layers have different rope bases
  (MuseSpark's `layer_rope_theta`, local / global layers) has a different table per layer, and the
  stage of each layer reads that layer's buffer; nothing in `op_params` names a base.

v4 adds, on the cache write:

- **an fp8 write that multiplies by the reciprocal of the scale** (`kv_scale: "mul_recip"`): the cache
  element is `fp8(sat(x * fp32(1 / scale)))`, the reciprocal one correctly rounded fp32 division per call,
  finite values clamped to the format's range before the convert (`kv_sat: "satfinite"`, required with
  `mul_recip`). This is a fused qk-norm + rope + KV-insert kernel's write (MuseSpark's ROCm attention,
  read in source only: `knowledge/backends/vllm/muse_fused_qk_norm_rope_kv.json`); vLLM's Triton cache
  write stays `div`. Existing stages derive byte-identical parameters (only `KV_SCALE` gains a value).

v5 adds **`cos_sin_src`** (optional, off value `""`): the layer holds the cos / sin table in fp32 while
the backend reads a bf16 cast of it. SGLang keeps `rotary_emb.cos_sin_cache` fp32 on HIP and hands
sgl_kernel `cos_sin_cache_as(bf16)`, a memoised `.to(bf16)` copy (`rotary_embedding/base.py:118-125,
225-236, 515-523`); the copy is a private attribute created on the first forward, so `mk_stage` reads
the fp32 buffer and the kernel rounds each element to bf16 on load (round to nearest even, the same
bits as the copy). `COS_SIN_FMT` stays the format the kernel computes with (`bf16`).

## Does it fit this stage?

| It fits | It does not |
|---|---|
| one token per decode row: q `[rows, heads, dim]`, k `[rows, kv_heads, dim]` (v `[rows, kv_heads, v_dim]`) in, **or** one packed `qkv [rows, N]` in with `N = Hq*D + Hk*D + Hk*Dv` split `[q \| k \| v]`, each head contiguous; int64 `positions [rows]`; `q_rot` (and `k_rot`, and `v`) out, in that order | more than one token per row (a chain verify step is T = R x Q rows of one token each: `derive(..., q_per_req=Q)` accepts it when Q divides the width, nothing else changes), a positions tensor of another dtype; a packed row with padding or a chunk-interleaved K\|V part (MiMo-V2's `kv_chunk_rows != 0`), q/k/v in another order, outputs in another order or outputs the template does not produce |
| neox (halves) or GPT-J (adjacent pairs) rotation of the leading `rotary_dim` dims, the rest passed through | multi-section / interleaved mrope, a rotation offset (`rope_dim_offset`), the inverse rotation, a per-chunk table |
| any cos / sin table the framework built (plain, linear, NTK, YaRN, llama3 scaling all only change the table), stored bf16 or fp32; (v5) stored fp32 and read as its bf16 cast (`cos_sin_src: "fp32"`) | a rope that computes its angles in the kernel; a bf16 table read as fp32 or any other cast |
| with `kv_write: "paged"`: a paged cache in one allocation, addressed by four element strides (`page`, `head`, `pos`, `v_offset`) with contiguous head dims; bf16 or the arch's fp8 with a per-tensor fp32 scale (`x / scale`, or (v4) `sat(x * fp32(1 / scale))`) | an x-packed key cache (`[pages, heads, dim/x, block, x]`), a V cache in another allocation, per-token / per-block scales, int8 / fp4 / e5m2 caches, a reciprocal-multiply write whose convert does not saturate (`kv_sat` other than `satfinite`) |
| with `kv_write: "none"`: no cache access at all (the cache write is the attention stage's) | a stage that must write *some* of the cache |
| GQA, MQA, MHA; any head dims (the dims are striped over all threads); `v_dim != qk_dim` | MLA (a latent cache is another op); `k_dim != q_dim` |
| a constant multiply of v by the model (`v_mul`, `bf16(fp32(v) * fp32(c))`) ahead of its hand-off / cache write | a multiply of k (the backend table puts `k_scaled_by_model` out of scope), a per-head or per-token v scale |
| padding rows (slot < 0) with the cache write: rotated, never written | |
| (v3) a per-head RMSNorm of q and k over `head_dim` before the rotation: weighted (bf16 / fp32 weights `<..>.q_norm.weight` / `<..>.k_norm.weight` in `op_spec.weights`) or weightless, any eps, the normalised value rounded or not before the weight (`pre_norm_fmt`), the norm output rounded or not before the rotation (`pre_norm_round`) | a norm over the whole row or over part of the head (`var_hidden_size`), a weight applied before the statistic, a norm on v, a Gemma-style `1 + w` weight, a q-only norm while k is rotated, the aiter / fused-pass norm kernels (their rounding points are not read) |
| (v3) NoPE: `rotary_dim 0` (no table, positions optional) | partial NoPE inside one layer (some heads rotated, others not) |
| (v3) a per-layer rope base: the layer's own table | |

`params.py derive(op_spec, op_params, gfx=...)` says which of these hold and returns either the
parameters or the reasons; it never guesses a numerics switch.

## Parameters

Shapes and port names come from the stage's `op_spec.json`. The packed column ranges come from the
**output** shapes in order: `Q_OFF = 0`, `K_OFF = Hq*D`, `V_OFF = Hq*D + Hk*D` (q_rot gives `Hq, D`,
k_rot `Hk`, v `Dv`), and `derive` refuses a packed input whose width is not exactly their sum or not a
multiple of 16 columns. The rest is a statement about the **backend**, which `params.py` requires
explicitly (`op_params`). When the backend has a table in `knowledge/backends/`,
`scripts/backend_table.py resolve --op rope_kv` computes all of them from the deployment
(vLLM: `TRITON_ATTN_DIFFKV.json`, `ROCM_ATTN.json`, `ROCM_AITER_UNIFIED_ATTN.json`; (v4) the fused
qk-norm + rope + KV insert of MuseSpark's ROCm attention: `muse_fused_qk_norm_rope_kv.json`, source facts
only); otherwise read them off the kernels `op_spec.json`
`native_sources` names.

Required keys (`params.REQUIRED`): `rotary_dim`, `rope_style`, `cos_sin_fmt`, `rope_math`, `kv_write`,
`v_mul`, `pre_norm` -- except that a NoPE stage (`rotary_dim: 0`) needs none of `params.ROPE_KEYS`
(`rope_style`, `cos_sin_fmt`, `rope_math`). Conditionally required (`params.CONDITIONAL_REQUIRED`,
`params.required_for(op_params, op_spec)`): with `kv_write: "paged"` also `k_round`, `kv_fmt`,
`kv_scale`, `block_size`, `kv_strides`; with `pre_norm: "rms_per_head"` also `pre_norm_eps`,
`pre_norm_weight`, `pre_norm_fmt`, `pre_norm_round`; (v4) with `kv_write: "paged"` and
`kv_scale: "mul_recip"` also `kv_sat` (`params.NESTED_IN`: the kv_scale switch is read only under the
write); with a packed input also `qkv_layout`. Keys a
switch turns off are not read even if a table resolves them (`None` included), and their parameters
stay off (`""` / `0`) -- one exception: under `kv_write: "paged"` a non-empty `kv_sat` with `kv_scale`
`div` / `""` is refused (a saturating write the template would run unclamped). Every off value equals the v2 behaviour, so a v2 stage derives the same
parameters (plus the new keys at their off values).

| Parameter | Where it comes from |
|---|---|
| `WIDTH`, `N_Q_HEADS`, `N_KV_HEADS`, `HEAD_DIM`, `V_DIM`, `K_OUT`, `V_OUT` | the stage's port shapes (`V_DIM` 0: the stage has no v) |
| `PACKED`, `QKV_N`, `Q_OFF`, `K_OFF`, `V_OFF` | a packed `qkv` input and the output shapes (all 0 / False for separate inputs) |
| `Q_PORT` ... `VOUT_PORT` | the stage's port names; `fill` renames the device function's `port_*` placeholders and io literals to them |
| `ROT_DIM`, `NEOX` | the rotary module (`rotary_dim`, `is_neox_style`) |
| `COS_SIN_FMT` | the dtype of the table the kernel actually reads. vLLM casts it to the query dtype on first use, so it is the model dtype even when it was built in fp32 |
| `COS_SIN_SRC` | (v5, optional `cos_sin_src`) the dtype the **layer** stores the table in when it differs from `COS_SIN_FMT`: `fp32` (only with `COS_SIN_FMT bf16`) = the layer's fp32 table, rounded to bf16 per element on load (SGLang on HIP); `""` (absent, `None`, or equal to `cos_sin_fmt`) = stored as read (vLLM). `mk_stage` checks the layer's table against `COS_SIN_SRC or COS_SIN_FMT` |
| `ROPE_MATH` | `fp32` when the backend multiplies and adds in fp32 and rounds once (vLLM's C kernel; the native rope compiled by Inductor); `bf16_ops` when every op is a bf16 tensor op (the native rope in eager; sgl_kernel's `rotary_embedding_kernel<bf16, ...>`, whose `x * cos - y * sin` on `c10::BFloat16` rounds each product and the sum, `sglang/kernels/aot/csrc/elementwise/pos_enc.cu:20-41`) |
| `KV_WRITE` | `paged`: the stage writes the cache; `none`: the cache write is elsewhere (vLLM: inside the attention call) |
| `V_MUL` | the model's constant v multiply when this stage's cut includes it (vLLM MiMo-V2: `config.attention_value_scale`), else 1.0 |
| `K_ROUND` | (`paged`) `bf16` when rope and cache write are two kernels, so the write gets the stored bf16 `k_rot`; `""` for a fused rope + cache kernel that quantises the fp32 rotation |
| `KV_FMT`, `KV_SCALE` | (`paged`) the cache dtype; `div` when an fp8 cache stores `x / scale` (vLLM's Triton cache write), (v4) `mul_recip` when it stores `sat(x * fp32(1 / scale))` (a fused qk-norm + rope + insert kernel: `muse_fused_qk_norm_rope_kv.json`; `op_params.kv_sat` must then be `satfinite`), `""` for bf16. The rendered parameter note still reads as v3 wrote it (the render of every existing stage must not change) |
| `BLOCK_SIZE`, `KV_PAGE_STRIDE`, `KV_HEAD_STRIDE`, `KV_POS_STRIDE`, `KV_V_OFFSET` | (`paged`) the cache the framework allocated: `op_params.kv_strides` read off the tensor, the same four strides `decode_attention` reads it with |
| `PRE_NORM` | (v3) `rms_per_head` when the stage's cut includes a q / k norm (vLLM: `q_norm` / `k_norm` modules in the attention, their weights in the Freeze weight index), else `""` |
| `PRE_NORM_EPS` | the norm module's `variance_epsilon` (Qwen3: `config.rms_norm_eps`) |
| `PRE_NORM_W` | the norm weights' dtype (`bf16` / `fp32`), `""` for a weightless norm; must agree with `op_spec.weights` |
| `PRE_NORM_FMT` | `bf16` when the backend rounds `x * inv` to bf16 before the weight multiply (vLLM's native IR `rms_norm` with a bf16 weight: `x.to(weight.dtype) * weight`), `""` when it multiplies in fp32 (vLLM's C kernel `scalar_t(x * s * w)`, an fp32 weight, a weightless norm) |
| `PRE_NORM_ROUND` | `bf16` when the norm is its own module and the rope reads its stored output (vLLM: always), `""` for a fused norm + rope kernel that rotates the fp32 norm output |
| `Q_NORM_PATH`, `K_NORM_PATH` | the weights' attribute paths from `op_spec.weights` (module names `q_norm` / `query_norm` / `q_layernorm`, `k_norm` / `key_norm` / `k_layernorm`); `""` weightless |
| `THREADS` | the skeleton's threads per block |

The stage arguments that are not ports are found by `mk_stage.py`: the cos / sin table
(`rotary_emb.cos_sin_cache`; not read by a NoPE stage), with a weighted pre-norm the q / k norm weights
at the `op_spec.weights` paths (`HEAD_DIM` contiguous elements of `PRE_NORM_W`), and, with
`kv_write: "paged"`, the slot mapping (`kv.slots`, else `kv.md.slot_mapping`, int64) and the fp32
scales (`attn._k_scale`, `attn._v_scale`). Their attribute paths are the framework's; change them
there.

### Deploy facts for the pre-norm (what a Contract maps into the backend table)

`backend_table.py resolve --op rope_kv` (tables `TRITON_ATTN_DIFFKV`, `ROCM_ATTN`) derives the five
`pre_norm*` keys from these inputs; none of the numerics is defaulted:

| table input | where it comes from |
|---|---|
| `qk_norm` | True when the Freeze weight index has `<layer>.self_attn.q_norm.weight` and `k_norm.weight` (or the model source has a weightless q / k norm module) **and** the Contract cut puts the norm in this stage (the weights are then in the stage's `op_spec.weights`). Default False -- and `derive` refuses an op_spec that lists q / k norm weights under `pre_norm ""`, so an unmapped weighted norm is a rejection, not a dropped norm |
| `qk_norm_eps` | the module's `variance_epsilon`: `config.rms_norm_eps` for Qwen3 (`RMSNorm(self.head_dim, eps=rms_norm_eps)`) |
| `qk_norm_weight` | the weight tensors' dtype in the Freeze weight index (`bf16` / `fp32`), `""` when the module has no weight |
| `qk_norm_priority` | `framework_state.ir_op_priority['rms_norm']` of the process that produced the golden (the same fact as `ir_rms_norm`'s `priority`) |
| `qk_norm_rope_fusion` (`fuse_qk_norm_rope_kvcache`) | `pass_config.enable_qk_norm_rope_fusion` (and `fuse_qk_norm_rope_kvcache` with AITER): a fused norm + rope kernel, out of scope |

`eps`, the weight dtype or the priority missing puts the deployment out of scope; the aiter provider
and the Inductor-compiled native provider are out of scope like in `ir_rms_norm` (unread / unverified).

## The switches that decide whether this stage passes

The op looks trivial, and the rotation itself is: a kernel that gets any of the following wrong
still produces a plausible `q_rot`, and fails only in the cache or one layer later.

1. **The cache, not just the outputs.** With the write, the current token's K / V is the stage's real
   product, and nothing in `q_rot` shows whether it was written, written to the right slot, or
   written in the right head. The bench resets the cache to random contents before every call and
   compares the **whole** cache after it, so a stage that writes nothing, writes `slot + 1` or touches
   anything else fails by an error of order 1 against a tolerance of order 0.1. Without the write the
   same comparison is bit-exact against the pristine cache: a stray write fails (the L1 / GPU negative
   "kv_write none -> paged" differs in thousands of bytes).
2. **Who writes the cache** (`KV_WRITE`). vLLM's rope stage does not write; the attention call does.
   A rope stage that also wrote would write twice (harmless only if both writes round identically),
   and one that is told to write when the attention stage expects to would leave the cache stale.
3. **The packed split** (`PACKED`, `qkv_layout`). q, k, v are three column ranges whose offsets follow
   from the heads and dims of the outputs; MiMo-V2's v dim (128) differs from its qk dim (192), so an
   offset computed with one dim reads the wrong columns. The L1 counter-proofs (split `q|v|k`,
   `k|q|v`) are off by 100-400 x tol.
4. **The v multiply** (`V_MUL`). `v * c` on a bf16 tensor is `bf16(fp32(v) * fp32(c))` -- checked on
   every finite bf16 value on CPU and gfx942 (`torch_scalar_mul` in the backend table). Dropping it is
   a 30 % error; keeping v in fp32 into the cache write would differ in the last bf16 bit.
5. **Where k is rounded** (`K_ROUND`, with the write). With rope and cache write as two kernels the
   cache gets `fp8(bf16(k_rot) / k_scale)`; a fused kernel gets `fp8(k_rot / k_scale)`.
6. **Divide or reciprocal multiply** (`KV_SCALE`, `mul_recip` v4). vLLM's Triton write computes
   `x / scale` in fp32; a fused qk-norm + rope + insert kernel (MuseSpark's ROCm path; FlyDSL's own fused
   kernel too) computes `rcp = 1.0f / scale` once and stores `fp8(x * rcp)`, one more fp32 rounding. The
   two differ only where `x / scale` sits on an fp8 rounding midpoint, where they pick neighbouring
   codes: one fp8 ulp, which the cache tolerance must allow anyway (the fp8 rounding of k has different
   inputs on the two sides), so **the gate cannot tell div from mul_recip** -- the backend table must.
   L1 shows the switch is observable: with scales `7 * 2^-n` (fp32 reciprocal off by ~2^-24.5) bf16
   values land exactly on fp8 midpoints, and the flipped native differs in 7 cache bytes at 0.39 x tol.
   This holds only while no written element saturates: on the saturating bench shape the flip to `div`
   is rejected (NaN cache), because the `div` path does not clamp -- separable through the clamp, not
   through the reciprocal. A non-empty `kv_sat` with `kv_scale` other than `mul_recip` is refused.
   **Saturation** (`kv_sat`, v4) is separable: the HIP convert clamps finite values to +-240 (gfx942
   e4m3fnuz) / +-448 (OCP); a convert without the clamp makes the overflowing elements NaN (the L1
   counter-proof on the saturating shape is rejected with a NaN error). The `div` path's own overflow
   behaviour stays unread (known limit), so a `div` stage that overflows is not covered.
7. **Which rope runs** (`ROPE_MATH`). vLLM's rotary embedding is a custom op that is **off** under
   Inductor by default: the deployed rope is then the native torch code, compiled, in fp32 with one
   rounding -- but in eager the same code rounds every product to bf16, after casting the cos / sin
   rows to the input's dtype (a rounding when the table is fp32; the v2 foreign shape with an fp32
   table and `bf16_ops` caught the kernel skipping that cast).
8. **The cos / sin table is the layer's.** Read the framework's table at the position, never
   recompute it from a base. (That is also why a per-layer theta needs no parameter.) (v5) When the
   layer's table is fp32 and the backend reads its bf16 cast (`cos_sin_src: "fp32"`), the kernel
   rounds on load. Reading the fp32 values unrounded is within tol (it is one bf16 rounding of cos /
   sin, which the tolerance allows because the float64 reference reads the layer's fp32 table), so the
   gate cannot catch it -- the backend table must say `cos_sin_src`; the bench shapes are bit-checked
   against the native, which reads the cast.
9. **The pre-norm is the stage's** (`PRE_NORM`, v3). Dropping it, dropping or swapping the q / k
   weights, or a wrong `eps` on small-RMS heads is a 20-100 x tol error (L1 counter-proofs); the bench
   gives every (row, head) its own scale so that a norm over the wrong extent fails as well.
10. **Where the norm rounds** (`PRE_NORM_FMT`, `PRE_NORM_ROUND`, v3). Each is one bf16 rounding of
    the normalised value, which the orthogonal rotation does not amplify: the flipped switch moves
    hundreds of output bytes against the right native but stays inside the PG-5 tolerance (which must
    allow that one rounding), so the gate cannot tell the two apart -- the backend table must. Read
    it off the norm's provider: vLLM's native `rms_norm` rounds before a bf16 weight, its C kernel
    does not, and a separate norm module always hands the rope a bf16 tensor.
11. **NoPE** (`ROT_DIM 0`, v3). The table and the positions are not read at all; a NoPE stage that
    rotated anyway is a 60-300 x tol error (L1).

## Shape of the code

```
stage_<id>(ctx, io, *, tid, bid, n_blocks, <q>=None, <k>=None, <v>=None, <qkv>=None, <q_rot>=None,
           <k_rot>=None, <v_out>=None, <positions>=None, kv_cache=None, slot_mapping=None,
           cos_sin_cache=None, k_scale=None, v_scale=None, q_norm_weight=None, k_norm_weight=None,
           width)
```

- (v4) With `KV_SCALE == "mul_recip"` the stage loads the two scales once, takes `rcp = 1.0 / scale`
  (one fp32 division each), and every cache element is `cvt(sat(x * rcp))`, `sat` = clamp to
  `+-KV_FP8_MAX` when finite (`v_min` / `v_max` + a select).
- (v3) With `PRE_NORM`, each row of a q / k head first gets `inv = rsqrt(sum(x^2) / HEAD_DIM + eps)`:
  **every wave reduces the whole head by itself** (lane `l` sums dims `l, l + 64, ...`, then an XOR
  butterfly over `ds_bpermute`), so there is still no LDS and no barrier; then each element the
  rotation or the pass-through reads is `round_ROUND(round_FMT(x * inv) * w)`. Nothing else moves.

- The `<...>` arguments are the stage's ports by name (`params.fill` renames the `port_*`
  placeholders); `positions` is a layer input; the table and, with the write, the cache, the slot
  mapping and the scales are stage arguments.
- Task `h < N_Q_HEADS` is **query head `h` over all rows**, the tile unit of a `[rows, heads, dim]`
  port.
  - `kv_write: "paged"`: the task also rotates kv head `g = h // GROUP` of k and writes `g`'s K and V
    into the cache, **then** publishes `q_rot[h]` (attention on head `h` waits on `q_rot[h]`, so it finds
    the current token in the cache). The `GROUP` tasks of one kv head write the same bytes; only the
    first of them stores and publishes `k_rot[g]` / `v[g]`.
  - `kv_write: "none"`: a query-head task only rotates q; task `N_Q_HEADS + g` rotates kv head `g` of k
    and moves (multiplies) its v, and publishes `k_rot[g]` / `v[g]`. Nothing is repeated.
- A task waits only for what it reads: `io.wait(q, h)` / `io.wait(k, g)` / `io.wait(v, g)` on separate
  inputs; on a packed input the 16-column tiles its head's columns touch (`[col0 >> 4, (col0 + dim - 1)
  >> 4]`, a head need not start on a tile boundary), never `wait_all`. Every hand-off output tile is
  published exactly once (the gate's io leg counts them).
- The cache stores go through `io.store`, like hand-off data, so the `io.publish` that releases `q_rot`
  releases them too under either hand-off discipline.
- All threads of the block work: thread `t` owns rotation pair `t`, `t + THREADS`, ..., then the pass
  dims and the v dims the same way. No cross-lane operations, no LDS. Rows are a Python loop, unrolled
  at build time; a negative slot skips only the cache stores.
- `params.fill` removes the io calls of ports the stage does not have (the `# --- port <placeholder>`
  blocks, and the k_rot publish block without `K_OUT`): the stage gate checks every io call against the
  stage's ports.

## Resources

22-43 VGPRs and no scratch on gfx942 over the v2 bench shapes (the gate checks the real ISA; rope-only
packed stages 22-33, the cache write 32-43); no LDS. `params.py` estimates 48 and refuses a stage
over the skeleton's budget. With the v3 pre-norm the gate measured 28-67 VGPRs (NoPE weightless 28,
packed GQA bf16 weights 38, fused fp8 write 46, separate inputs with fp32 weights, four rows and the
cache write 67), still no scratch and no LDS; the estimate for a pre-norm stage is 80. (v4) The
`mul_recip` write adds two divisions per call and a min / max / select per cache element: 49 VGPRs on
the packed 16 / 2 x 64 shape (the second v4 shape's figure is in the B3 report), no scratch, no LDS;
the estimates are unchanged. The v5 `cos_sin_src fp32` shapes' VGPR count was not recorded.

## Known limits and where the speed is

- **The reader has to see the write** (`kv_write: "paged"`). The cache write is ordered before
  `q_rot[h]`'s publish, and in the fenced discipline the reader's `io.wait` invalidates its L2, so plain
  loads of the cache are fresh. In the **direct** discipline a waiter only polls; `decode_attention`
  reads the cache with plain loads, and on a multi-XCD part those can hit a stale line. With
  `kv_write: "none"` the question moves to the attention stage that writes.
- With the write, each kv head's k rotation and cache write is repeated by its `GROUP` query-head
  tasks (16 x for an MQA layer with 16 query heads).
- Every element is a separate 2-byte (bf16) or 1-byte (fp8) load / store; vectorising them is the
  first Optimize step.
- A packed input is waited per 16-column tile in a loop (12 waits per 192-dim head); each wait is a
  mailbox poll in the skeleton.
- The packed layout is `[q | k | v]` only (`qkv_layout: "q|k|v"`); MiMo-V2's chunk-interleaved K|V
  layout (`kv_chunk_rows != 0`) is refused, as is any padding.
- `v_mul` is applied wherever the stage hands v on; whether the multiply belongs to this stage or to
  the attention stage is the Contract's cut, which the backend table cannot see (`v_multiplier` must be
  fed only when the cut includes it).
- The fp8 convert is the hardware's round-to-nearest-even. With `kv_scale: "div"`, what the backend
  does with a value outside the fp8 range (saturate or NaN) has not been read, and the bench keeps
  `x / scale` inside the range (the template does not clamp). (v4) With `"mul_recip"` the backend's
  convert saturates (read in the HIP header) and so does the template: finite values are clamped to
  the format's max before the convert, NaN / Inf pass through; one bench shape overflows on purpose.
- (v4) `div` vs `mul_recip` is not separable at the cache tolerance when no element saturates (one
  fp8 ulp at a rounding midpoint; L1 shows the bytes differ); the backend table decides it. With a
  saturating element they differ by the clamp only (`div` writes NaN). `kv_sat` is accepted only with
  `mul_recip` (a saturating `div` backend is refused, not silently run unclamped). `mul_recip` rests on source
  facts: the model that uses it (MuseSpark) has no local checkpoint, so it was **not verified on a
  real checkpoint**. The scale op and the clamp alone were probed against the container's real fused
  op on gfx942 with synthetic data (bit-identical cache bytes, `provenance.json` `v4_real_op`); the
  backend table keeps the facts at `source_read`.
- (v4) MuseSpark's packed row is `[q | k | v | o_gate]`; a rope_kv port holding the o_gate tail too is
  refused (column count). The Contract cut must hand this stage the `q | k | v` columns (or a later
  `qkv_layout` with a trailing pass-through part).
- tp > 1 is untested: the synthetic tasks are tp = 1, and nothing in this op crosses ranks.
- (v3) The pre-norm statistic is reduced redundantly by every wave of the block (each wave loads the
  whole head once more): cheap for head dims up to a few hundred, and the first thing to share through
  LDS when optimising. The reduction order differs from torch's, so the kernel matches the native to
  the PG-5 tolerance, not bit for bit, on the norm shapes.
- (v3) Not modelled: (the reciprocal-multiply fp8 write is v4's `mul_recip`), a
  packed row with an extra trailing part (MuseSpark's `[q | k | v | o_gate]`: the row must be exactly
  `q | k | v`), the aiter `rms_norm` provider and the compile-pass fused norm + rope kernels (backend
  table out of scope), an Inductor-compiled native norm (out of scope until checked on a capture).

## Verification

`scripts/template_gate.py check --template rope_kv --root R` builds one synthetic stage task per
entry of `op_model.SHAPES` (16: four with the cache write and separate inputs, three packed rope-only,
one packed with the write, the four v3 pre-norm shapes -- a weighted bf16 norm with native
rounding on a packed GQA row, a NoPE weightless norm without positions, a fused weightless norm into a
GPT-J rotation with an fp8 cache write, and fp32 weights ahead of a bf16-ops rope with separate inputs
and a bf16 cache write -- the two v4 `kv_scale: "mul_recip"` shapes: a MuseSpark-like packed
16 / 2 x 64 fused weightless norm + full GPT-J rope + fp8 write with scales `7 * 2^-n`, and a NoPE MQA
8:1 x 128 stage with separate inputs, a head-major layout and scales small enough that k / v overflow
the fp8 range so the clamp runs -- and the two v5 `cos_sin_src fp32` shapes: the development model's
full-attention rope as SGLang runs it per TP4 rank (16 / 1 heads, qk 192 / v 128, 3392-column packed
row, 64-dim neox rotation in `bf16_ops`, fp32 `[140288, 64]` table of base 1e7 read up to its last row,
`v_mul 1.0`, `kv_write none`) and a foreign packed GQA 8 / 2 shape with fp32 rope math): a stand-in layer with the rope's cos / sin table (none for NoPE), the q / k
norm weights and the KV scales where vLLM keeps them, a small random paged cache whose pages are
handed out back to front, a float64 reference (`ref_stage_lib.rmsnorm` per head, `ref_stage_lib.rope`,
`v * v_mul` and the expected cache) and a torch implementation of the
backend's algorithm as the baseline leg. Every stage spec carries `kv_write`, so `template_cases` resets
the cache before every call and appends the whole cache to the outputs; with the write it is judged at
its own tolerance like an output, without it bit for bit (and the stage spec says `kv: false`, so the
"write undone" negative, which means nothing for a stage that must not write, is not run). The real
`stage_gate` then runs oracle, shape, static, run, hollow, blocks 1 / 7 / 304, the ISA budget and the
io leg. `provenance.json` records what was taken from upstream and what was not. After the v3 merge all 16
shapes passed one gate on gfx942 (foreign 13): `<dev>/merge_v3_main/gate/rope_kv/template_gate.json`.
