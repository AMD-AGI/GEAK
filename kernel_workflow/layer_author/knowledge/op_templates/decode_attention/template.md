# op template `decode_attention`

Single-token decode attention over a paged KV cache, as a device function that fits one slot of a
fused layer kernel -- optionally with the current token's KV-cache write folded in, and optionally
with the model's sigmoid output gate (behind a per-head RMS norm or not) applied to its output. Copy
it, fill the parameter block, run the stage unittest.

## Does it fit this stage?

| It fits | It does not |
|---|---|
| one query token per decode row (`[rows, heads, dim]` in, `[rows, heads, v_dim]` **or** the flattened `[rows, heads * v_dim]` out) | more than one query token per row with `kv_write = "fold"`; tree / ragged verify (a chain verify step with `kv_write = "none"` fits: see Speculative verify) |
| paged KV in one allocation, addressed through a block table, any layout given by element strides: four (`page`, `head`, `pos`, `v_offset`) with contiguous head dims -- e.g. `[pages, kv_heads, block, qk + v]` or `[pages, 2, block, kv_heads, dim]` -- or eight, adding `x`, `x_stride`, `v_pos`, `v_dim` for an x-packed K and a dim-major V (vLLM's paged-attention layout, `ROCM_ATTN`), including K and V in two halves of the allocation (`v_offset` = the page count times the page) | a shuffled or interleaved-V page, any `kv_strides` key set other than those three (rejected) |
| **V in its own allocation** (version 7): `kv_strides` `page`, `head`, `pos`, `v_offset` 0 plus `v_page`, `v_head`, `v_pos` -- K and V each through its own base pointer (`kv_cache`, `v_cache`), e.g. SGLang's `MHATokenToKVPool` `k_buffer[i]` `[rows, kv_heads, qk]` / `v_buffer[i]` `[rows, kv_heads, v]`; `pos` / `v_pos` may be 0 at `block_size` 1 | a non-zero `v_offset` with the V strides, the V strides together with the x-packed keys |
| **SGLang's token-addressed table** (version 7, `bt_rows = "req_pool"`): `block_table` = `req_to_token` (int32, one cache row per token, `block_size` 1, `bt_stride` its row stride), decode row `r` reads table row `req_pool_indices[r]` (int64), entry offsets in 64 bits (`[4097, 140004]` int32 is past 2^31 bytes); SGLang's CUDA-graph padding rows (`req_pool_indices` 0, `seq_len` 1, slot 0) write the dummy row 0 and attend it, as SGLang does | `bt_rows "req_pool"` with `block_size` > 1 (a paged `req_to_token`), SGLang's sliding-window rail (`full_to_swa_index_mapping`, window-relative splits) and its sink-at-merge (`sink_at "combine"`, refused), a per-row split count (`num_kv_splits` that differs between rows: ragged width > 1 without static splits -- the backend table puts that out of scope) |
| KV in the arch's fp8 or in bf16 | int8, fp4, fp8_e5m2, or a per-token / per-block KV scale |
| GQA, MHA, any `n_q_heads` divisible by `n_kv_heads` | MLA (one latent KV, a different op entirely) |
| qk and v head dims that are multiples of 64, at most 12 dims per lane in total | other head dims -- `params.py` rejects them rather than approximate |
| a sliding window, attention sinks, split-K, fp8 query / numerator rounding, all as parameters | softcap, ALiBi, non-causal or chunked windows, multimodal prefix ranges |
| a backend tile (`TILE`) that is a power of two of at least 16 (every Triton `TILE_SIZE`) | other tile lengths (v5: the lanes hold whole 16-position MFMA blocks of a tile) |
| sinks as one fp32 **or bf16** logit per query head (`sink_fmt`), at the path the stage lists in `op_spec.weights` (any name whose last component holds `sink`, e.g. `self_attn.<x>_sink_bias`) or, none listed, under the attribute names `sinks` / `attn_sinks` | two listed sink weights (ambiguous), a listed sink with `sinks` off, any other sink format (fp16, fp8) |
| `kv_write = "none"`: the current token already in the cache (another stage wrote it) | |
| `o_gate = "sigmoid"`: the stage also holds the model's output gate after the attention call, `out = bf16(attn) * sigmoid(gate)` (Qwen3-Next `attn_output_gate`, MuseSpark `use_attn_o_gate`), or with `o_norm = "rms"` the fused `rms_norm_gated(attn, gate, None, None, "sigmoid", eps)` (a weightless per-head RMS norm first, MuseSpark `use_attn_o_norm` + `use_attn_o_gate`); the gate is a separate port `gate` / `o_gate` / `og` / `attn_gate` (`[rows, heads, v_dim]` or `[rows, heads * v_dim]`) or the gate half of each head of a `q_gate [rows, heads, qk + v_dim]` port | a gate inside a packed `qkv` row (hand the gate off as its own port -- a multi-output projection can produce it), any other gate activation (swish / silu), an o_norm without the gate or with a weight, the gate on a non-bf16 attention output; any input the template does not read is rejected (it would be a silently dropped computation) |
| **a block-sparse selection** (version 8, `kv_select = "block_list"`): the stage attends only the logical blocks an int32 selection port lists -- an indexer's top-k output, `[rows, NB]` (one list for every kv head) or `[rows, kv_heads, NB]` (one per kv head), block ids of `select_block` positions in canonical order (ascending, `-1` padding last); entries `0 .. min(NB, cdiv(L, select_block)) - 1` are attended, a `-1` entry or one past the row's last block is a neutral update, the current block is partial (`pos < L`), position `p` of entry `e` is `e * select_block + p` through the block table; the backend's split-K segments are `cdiv(NB, segments)` entries; optionally (`partial_fmt = "bf16"`) each segment's partial normalised and stored in bf16 and the parts merged by log-sum-exp -- vLLM's block-sparse GQA Triton decode (`_gqa_sparse_decode_kernel` + `_merge_topk_attn_out_kernel`) | a selection block that is not the backend tile, not a power of two >= 64 or not whole cache pages; a selection with a window, sinks, SGLang's `req_pool` table or the `lse` merge; position (token) granularity selections (`mla_decode`'s `index_list` is that form); a `partial_fmt` without one task per segment (a skeleton slot without the split's scratch) or on a contiguous stage |
| `kv_write = "fold"`: the stage gets the current token's `k` / `v` (`[rows, kv_heads, dim]`) and the int64 `slot_mapping`, writes them into the cache (fp8: `x / scale` with `kv_scale = "div"`) and attends them; padding rows (slot -1, seq_len 0) write nothing and output zeros | a cache write that also needs a model constant applied to v / k inside the stage (move it to the stage producing v -- `rope_kv`'s `v_mul`), a V scale on the output (`v_scale != 1`) |

`params.py derive(op_spec, op_params, gfx=...)` says which of these hold and returns either the
parameters or the reasons; it never guesses a numerics switch.

## Speculative verify (q_per_req, phase C)

A chain target_verify step (R requests x Q query tokens, T = R x Q rows, request-major) runs on this template when
the stage is rendered with `kv_write = "none"` (the step's K / V are in the cache before the attention: the
backend's cache store, or a `rope_kv` stage -- in a layer kernel the rope task publishes `q_rot` only after its
cache writes of every row). `derive(..., width=T, q_per_req=Q)` accepts it (Q must divide T; Q is not a
parameter, the decode and verify launches share one filled copy) and refuses `kv_write = "fold"`: there row (r, j)
would read positions P_r .. P_r + j - 1 that other rows' owner tasks write in the same launch, unordered.

`mk_stage.run` / `slot_args` read Q off the KV handle (`kv.q_per_req`; absent = decode, launched exactly as
before) and expand the step into T independent decode rows with torch gathers and an add on the device (extra
launches per call; the census allows one launch per replay): row i (token j = i % Q of request
r = i // Q) gets length `P_r + j + 1` (SGLang's verify `seq_lens` are the prefix -- a handle with
`verify_seq_lens`; vLLM's are `P_r + Q`) and request r's block-table row (`req_pool_indices[r]` with
`BT_ROWS = "req_pool"`). The expansion is a gather + add on the device into buffers allocated once per
(device, T, Q) on the first (eager) call. The device code is unchanged.

The backend's verify kernels (vLLM `context_attention_fwd` / 3D tiling, SGLang extend / verify kernels) may split
and tile differently from the decode rule the table resolves (`segments`, `tile`, `P_FMT` grid): not modelled,
**not GPU-validated**; if a verify case misses tolerance, suspect that first.

## Parameters

Shapes and port names come from the stage's `op_spec.json`. The rest is a statement about the
**backend**, which `params.py` requires explicitly (`op_params`; `REQUIRED`, plus
`CONDITIONAL_REQUIRED` = `kv_scale` when `kv_write = "fold"`, `o_gate_fmt` / `o_norm` when `o_gate =
"sigmoid"`, `o_norm_eps` when `o_norm = "rms"`, `sink_fmt` when `sinks`; `required_for(op_params)`
lists them),
because every one of them is invisible in the op signature and worth percents of the output if
wrong. When the backend has a table in `knowledge/backends/`, `scripts/backend_table.py resolve --op
decode_attention` computes all of them from the deployment (`TRITON_ATTN_DIFFKV`, `ROCM_ATTN`,
`ROCM_AITER_UNIFIED_ATTN`); otherwise read them off the kernels `op_spec.json` `native_sources` names.

| Parameter | Where it comes from |
|---|---|
| `WIDTH`, `N_Q_HEADS`, `QK_DIM`, `V_DIM` | the stage's query input and output shapes (a flattened output gives `V_DIM = columns / heads`, which must be a multiple of 16) |
| `Q_PORT`, `K_PORT`, `V_PORT`, `OUT_PORT` | the stage's own port names (`q` / `q_rot` / `query`, `k_rot` / `k` / `key`, `v` / `value`, the first output); `fill` renames the device function's `port_*` arguments and io literals to them |
| `OUT_FLAT` | the output is `[rows, heads * v_dim]` (2-D) |
| `N_KV_HEADS` | the layer's KV head count on this rank |
| `KV_FMT`, `BLOCK_SIZE`, `BT_STRIDE` | the cache the framework allocated (`kv_cache_spec`, the block table's second dim; SGLang: `page_size`, `req_to_token.stride(0)`) |
| `BT_ROWS` | version 7: `""` -- block-table row `r` for decode row `r` (vLLM); `"req_pool"` -- the table is SGLang's `req_to_token` and row `r` reads table row `req_pool_indices[r]` (int64, loaded once per row next to `seq_lens`; the entry's byte offset `(req_pool_indices[r] * BT_STRIDE + position) * 4` formed in 64 bits). `mk_stage` then reads `k_cache` / `req_to_token` / `req_pool_indices` / `seq_lens_i32` / `slots` off the KV handle itself (`cases_sglang.DecodeKV`; its `md` is not read) and checks the row strides against the rendered ones |
| `KV_SPLIT`, `KV_V_PAGE_STRIDE`, `KV_V_HEAD_STRIDE` (+ `KV_V_POS_STRIDE`) | version 7: `kv_strides` with `v_page` / `v_head` / `v_pos` -- V in its own allocation (`v_cache`, the handle's `v_cache`), addressed `page * v_page + head * v_head + pos * v_pos + j`; the fold write stores V there too; `KV_V_OFFSET` 0 |
| `KV_PAGE_STRIDE`, `KV_HEAD_STRIDE`, `KV_POS_STRIDE`, `KV_V_OFFSET` (+ `KV_X`, `KV_X_STRIDE`, `KV_V_POS_STRIDE`, `KV_V_DIM_STRIDE`) | `op_params.kv_strides`: the element strides of the buffer the backend **actually** allocated. Read them off the tensor the stage receives, not off the backend's name -- some backends choose their layout at run time. The four extension keys are 0 for the plain layout |
| `SCALE` | the backend's softmax scale, with `q_descale` (fp8 query) and `k_descale` (fp8 cache, when the backend folds it into the logits) folded in |
| `TILE` | the backend kernel's KV tile length (vLLM Triton: `TILE_SIZE`; ROCm paged-attention fallback: `min(block, 128)`; aiter: from its tuned table) |
| `SEGMENTS` | its split-K segment count (vLLM Triton: `NUM_SEGMENTS_PER_SEQ`; SGLang triton decode: `max_kv_splits`, 16 on HIP -- at width 1 its `num_kv_splits` splits of `cdiv(cdiv(L, S), 32) * 32` positions are exactly these segments at `TILE` 32, `tests/test_split.py`); 1 for a kernel that does not split |
| `SPLIT_MERGE` | version 7: how the backend merges its splits -- `""` unnormalised `(m, l, acc)` (vLLM `reduce_segments`), `"lse"` each split normalised with `lse = m + log(l)`, merged by a running-max log-sum-exp (SGLang `_fwd_kernel_stage2`). **The kernel merges in the `(m, l, acc)` form for both**: with the same partition the two are `sum_i exp(m_i) acc_i / sum_i exp(m_i) l_i`, every probability on the same running maxima and the same `P_FMT` grid; they differ only in fp32 rounding (SGLang's per-split division, `log` and `exp` of the lse), which the tolerance's fp32 accumulate term already covers -- the tolerance is unchanged. The bench's native runs SGLang's own merge, and `tests/test_split.py` holds the kernel emulation at fp32 parity (< 1e-5) with it |
| `WINDOW` | the sliding window, 0 for full context (vLLM passes a window `w` as `(w - 1, 0)`, i.e. `WINDOW = w`) |
| `Q_FMT`, `P_FMT` | whether the backend rounds the query and the softmax numerator, and to what; `""` only for a kernel whose PV dot really takes fp32 P. A kernel that casts P to V's dtype rounds it even when that is bf16 (vLLM Triton casts V to the query's dtype, so a bf16 query gives `P_FMT = "bf16"`) |
| `SINKS` | whether the layer has per-head sink logits |
| `SINK_FMT` | with sinks: the sink tensor's element format, `"fp32"` or `"bf16"` -- the model's parameter as loaded (vLLM's `make_attention_sink` builds it in the default dtype, so a bf16 model has bf16 sinks), which the backend hands its kernel unchanged and the kernel widens per head (`tl.load(...).to(tl.float32)`). The template's kernel does the same 2-byte load + widen; nothing is converted on the host (the gate rejects host arithmetic), and `mk_stage` refuses a tensor of another dtype. Tables: deploy input `sink_dtype` (no default: a weight fact), which `deploy_map` reads off the stage's sink weight in the Freeze weight index |
| `SINK_PATH` | with sinks: the sink tensor's attribute path on the layer, the one `op_spec.weights` entry whose last component holds `sink` (two are refused; a listed sink with `sinks` off is refused). `""` when the stage lists none: `mk_stage` then looks up `sinks` / `attn_sinks` on the attention module and the layer (the pre-v4 behaviour) |
| `KV_WRITE` | `"fold"` when the backend writes the current token inside the attention call (vLLM: `forward_includes_kv_cache_update = False` -> `Attention.forward` writes it right before the attention, so a stage cut at the attention call holds it); `"none"` when another stage (a fused rope + cache) wrote it |
| `KV_SCALE` | fold only: `"div"` when the cache write stores `x / k_scale` (fp8 cache), `""` otherwise -- the same switch as `rope_kv` |
| `O_GATE` | `"sigmoid"` when the stage holds the model's output gate after the attention call, `""` when it ends at the attention output. This is the Contract's cut (the gate multiply is model code, not backend code): the tables read it from the deploy input `o_gate_in_stage` (`""` default, `"sigmoid"`, `"rms_sigmoid"`), never from the model's name |
| `O_GATE_FMT` | `"bf16"` when the model code runs eagerly -- torch rounds `sigmoid(gate)` to the gate's bf16 before the product (two roundings); `""` when Inductor compiles it (one fused fp32 expression) or a fused kernel applies it (`rms_norm_gated`). Tables: deploy input `gate_compiled` (the golden compile state AND the model class not `@ignore_torch_compile`) and `inductor_emulate_casts`; unknown -> out of scope |
| `O_NORM`, `O_NORM_EPS` | `"rms"`: the weightless per-head RMS norm in front of the gate (`rms_norm_gated`), with the model config's `rms_norm_eps` |
| `G_PORT`, `G_ROW`, `G_HEAD`, `G_OFF`, `G_FLAT` | the gate input port and where gate element `(r, h, j)` sits in it (`r * G_ROW + h * G_HEAD + G_OFF + j`): a separate port `(H * Dv, Dv, 0)`, a `q_gate` port `(H * (qk + Dv), qk + Dv, qk)`; `G_FLAT` for a `[rows, heads * v_dim]` gate, waited in 16-column tiles |
| `KV_SELECT` | version 8: `"contiguous"` (also when the op_param is absent) -- positions `0 .. L - 1`; `"block_list"` -- the blocks the selection port lists (a backend fact: the backend's attention reads an indexer's block list; tables: the attention backend of a sparse layer) |
| `SEL_PORT`, `SEL_N`, `SEL_PER_HEAD` | with `block_list`: the selection input (named `topk_indices` / `block_ids` / `topk_blocks` / `sel_blocks` / `kv_blocks`, int32, from `op_spec`), its NB, and whether it holds one list per kv head (`[rows, kv_heads, NB]`) or one per row (`[rows, NB]`) |
| `SEL_BLOCK` | `op_params.select_block`: positions per selected block (the indexer's block; the backend's tile, so `== TILE`; a power of two >= 64 and a multiple of `BLOCK_SIZE`) |
| `PARTIAL_FMT` | `op_params.partial_fmt` (optional, `""`): `"bf16"` when the backend stores each split's normalised partial output in bf16 and merges the parts by log-sum-exp (vLLM's block-sparse Triton decode: `o_partial` in `q.dtype`, `_merge_topk_attn_out_kernel`); needs `SPLIT == SEGMENTS` (each segment is one task, whose record is that partial) |
| `THREADS` | the skeleton's threads per block |
| `SPLIT`, `QGROUP` | **how the stage runs, not a backend fact** (version 6; `op_spec["perf"]` `{"split", "heads_per_task"}` when given, else `params.default_split`): `SPLIT` tasks share one kv head's `SEGMENTS` (each holds `SEGMENTS / SPLIT` whole segments); `QGROUP` query heads per task (0 = the largest divisor of the group up to 16). Default: `SPLIT = SEGMENTS` for a full-context stage (`WINDOW` 0, `SEGMENTS` > 1) that has fewer than 64 tasks without a split, capped at 256 tasks; a windowed stage keeps 1 (its tiles sit in the last segment or two, a split only adds a merge: the v5 kernel). A skeleton slot without the split's stage scratch gets 1 (an explicit `perf.split` is refused there). A split stage still below 64 tasks narrows its query-head groups (`params.default_qgroup`: the largest divisor of the group, at least 2, that reaches 64 tasks; the development model's full attention: 16 heads in groups of 4 -> 64 tasks, 24.9 / 42.2 / 182.0 -> 18.4 / 33.0 / 143.6 us at ctx 1024 / 20480 / 131072 on the bench) -- a split segment is a short latency chain, so more, narrower tasks finish sooner; each group re-reads its kv head's K / V (L2 absorbs it). |

## The switches that decide whether this stage passes

An exact-softmax decode attention is **more** accurate than the deployed backend and still misses a
tolerance calibrated against it. Three roundings are the reason, none visible in the op signature:

1. **fp8 query** (`Q_FMT`). The backend hands the kernel an already-quantised query with
   `q_descale` folded into the scale. vLLM logs it as "uncalibrated q_scale and/or prob_scale with
   fp8 attention".
2. **fp8 numerator, fp32 denominator** (`P_FMT`, `TILE`). `acc += dot(P.to(V.dtype), V)` rounds the
   softmax numerator to the V format while the running sum keeps the unrounded probabilities, so
   the two disagree by up to one ulp of that format (~6% for e4m3). `P = exp(S - m)` uses the
   running max over one `TILE` of positions, and that max decides where each probability lands on
   the grid -- so the tile length has to be the backend's.
3. **Split-K with per-segment maxima** (`SEGMENTS`). A flash-decoding kernel cuts the sequence into
   `ceil(seq_len / (SEGMENTS * TILE))`-tile segments, gives each its own running max, denominator
   and accumulator, and combines them at the end. Each segment therefore normalises on a different
   grid point. Below one segment the split makes no difference; above it, it changes most of the
   output by about one ulp.

**Splitting a kv head's segments over tasks (version 6) changes none of these.** A task holds whole backend
segments on absolute positions (`params.split_tiles`: tiles `[sp * SPT * tps, (sp + 1) * SPT * tps)` clipped to
the window), walks them with the same per-segment running maxima (so every numerator is on the backend's grid),
and the owner combines the tasks' `(m, l, acc)` exactly as vLLM's `reduce_segments` combines segments (`om = max m`,
every part times `exp(m - om)`, summed in split order, one division). Only the fp32 summation order differs from
the backend -- which the tolerance's accumulate term already covers, so the tolerance is unchanged. A segment
boundary one tile off would put numerators on other running maxima: inside the stage tolerance (its fp8 term) but
visible at the layer's L1 on long contexts; `tests/test_split.py` holds the emulation's parity with the backend
algorithm (< 1e-5) and fails on that shift, on a merge without the rescale and on a dropped split.

These matter most where no averaging hides them: a short context, a freshly filled cache. A
tolerance measured only on long captured steps does not cover them, and a stage that ignores them
passes its own unittest and then fails the layer's L1 fresh-sequence check.

Two conventions are just as easy to get wrong and cost as much:

- **The window masks, it does not truncate.** Tiles and segments are laid out over absolute
  positions `0 .. seq_len - 1`; the window only makes earlier positions `-inf`. Tiling the kept
  window from its own index 0 puts every probability on another grid and roughly doubles the error.
- **A sink belongs to exactly one segment.** It seeds segment 0's running max, and every segment's
  denominator starts at 1.0 -- which is the sink's term in segment 0 and is zeroed by the first
  `alpha = exp(-inf - m)` everywhere else.
- **A segment with no tile in the window drops out.** Without a sink, a segment the window starts past
  has `m = -inf` and contributes nothing. v4 combined the segments one by one starting from `-inf`,
  so an empty segment 0 gave `exp(-inf - -inf)` = NaN for every output (windowed, no sinks, split-K, a
  context past window + one segment); v5 accumulates every tile in the frame of the running max over
  all tiles seen and never forms that difference. Bench shape `swa_nosink_split_t128_w2` (ctx 3000:
  v4 NaN, `U2/v4_nosink_repro.json`).
- **A masked position is not addressed.** A tile's tail past `seq_len - 1` (and, with a window, its
  head before the first kept position) is masked out of the softmax, but its block-table entry may
  not exist: a compact table ends at the row's last block, and a backend's padding entries are not
  pages. The kernel clamps the *addressed* position into `[first, seq_len - 1]` (v4; found by the
  L5 real-stage test, where v3 read one entry past the table and faulted). The bench poisons every
  entry past a row's own blocks (`op_model.BT_POISON`), so an unclamped kernel faults there too.
- **The sink is read where and as the model keeps it.** A model's sink parameter can sit under any
  attribute name and is usually bf16; reading 4 bytes per head of a bf16 tensor, or running without
  the sink because the default names found nothing, is 2.2x - 38x tol on the bf16 sink shape (L1
  counter-proofs `sink_fmt_flip`, `sinks_dropped`). Before v4 the stage only looked up fp32 `sinks` /
  `attn_sinks` and raised on a real layer whose sink is `self_attn.<x>_sink_bias` in bf16.

With `KV_WRITE = "fold"` two more:

- **The last position is the current token, rounded the way the cache stores it** (`KV_FMT(x [/
  scale])`, then read back), taken from the registers. Attending the unrounded bf16 k / v differs
  from write-then-read by an fp8 ulp of that key; reading the slot back from the cache is a race
  with the owner task's write (another CTA). The bench's pristine cache holds random values at the
  current slot, so either mistake fails (`op_model.native(name, "stale_last")` is the L1
  counter-proof: 2x - 170x tol).
- **`KV_SCALE` is part of the stored value**: the write divides by `k_scale` / `v_scale` in fp32
  before the conversion; the logits get `k_scale` back through `SCALE`. Flipping it is 11x - 57x tol
  on the bench's `k_scale = 0.3` shape.

With `KV_SELECT = "block_list"` (version 8) the selection decides everything, so its conventions are what a stage
gets wrong first (the bench's counter-proofs, `op_model.SEL_VARIANTS`, each 34x - 500x tol on the L1, except where a
context cannot show them):

- **Only the first `min(NB, cdiv(L, B))` entries are attended**, and an entry that is `-1` or names a block past the
  row's last is a neutral update (Path A's `real_topk` and `valid_blk`). A kernel that walks all NB entries with `-1`
  read as block 0 attends block 0 several times (`pad_as_block0`: 115x - 205x tol where a row has fewer than NB
  blocks).
- **The last selected block is partial**: positions `>= L` are masked (`tail_unmasked`: 124x - 500x tol on contexts
  that are not a block multiple; the bench's MiniMax shape has ctx 33000 for this).
- **A per-kv-head selection is per kv head** (`list_of_head0`: 168x tol); entry `e` is block `e`, not `e + 1`
  (`block_off_by_one`: 60x - 190x tol); the stage attends the list, not the context (`sel_ignored`: 34x - 62x tol).
- **The segments are the backend's split of the list** (`cdiv(NB, segments)` entries each, every segment its own
  running max; Path A: one block per program at NB 16, batch 1-4), and with `PARTIAL_FMT` each segment's normalised
  partial is rounded to bf16 before the log-sum-exp merge. Both are INSIDE the tolerance when flipped (0.2 - 0.46 tol:
  one bf16 rounding per segment partial, averaged by the merge; the numerator grid moving with the running max), so
  they are set from the backend's code, not from a passing test (like `O_GATE_FMT`). The tolerance adds one bf16 term
  for the partials (`op_model.tol`); its accumulate term counts the attended `NB * B` positions, not the context.
- The backend's softmax is base 2 (`exp2(qk * scale * log2(e) - m)`, `lse` in log2); the template's natural-base
  `exp` is the same function up to fp32 rounding, which the numerator's rounding term already covers. On the bench
  the stage matches vLLM's own kernel on 2032 - 2048 of 2048 outputs bit for bit, the rest within 5 bf16 ulps
  (`<dev>/indexer_dev_v2/logs/I3b_vllm_bench_*.json`).

With `O_GATE = "sigmoid"` three more, read off the model code and checked on the real ops
(`<dev>/template_dev_v2/V11/gate_real_op_check.py`):

- **The attention output is bf16 before the gate.** `Attention.forward` allocates its output in the
  query's dtype, so the gate multiplies a bf16-rounded attention output; the kernel rounds it the
  same way before the norm / gate, then rounds the product once more at the store.
- **Eager rounds the sigmoid, Inductor does not** (`O_GATE_FMT`). Eager `attn * torch.sigmoid(gate)`
  is `bf16(attn * bf16(sigmoid(gate)))` (bit-identical on every element); under `torch.compile` and
  inside `rms_norm_gated` it is one fp32 expression rounded once. The two differ on ~25% of the
  outputs by one bf16 ulp. A model class marked `@ignore_torch_compile` runs eagerly even when the
  engine compiles, which is why the table input is the model's compile scope, not the engine mode.
- **The norm's epsilon is the config's** and decides heads whose attention output is small (a long
  context averages the values down); the bench's rms shape uses eps 0.05 so that dropping it is
  2.7x - 55x tol.

One bf16 rounding of a factor in (0, 1) moves the output by at most half an ulp, below the output's
own bf16 term, so `O_GATE_FMT` (and the bf16 rounding of the attention output) cannot be told apart
from their flips at the stage tolerance (L1: 0.02 - 0.2 tol). They are set from the facts above, not
from a passing test; the gate, the norm and its epsilon are (L1 counter-proofs 2.7x - 400x tol).

## Shape of the code

```
stage_<id>(ctx, io, *, tid, bid, n_blocks, <q port>, <out port>, kv_cache, block_table, seq_lens,
           sinks=None, <k port>=None, <v port>=None, slot_mapping=None, k_scale=None, v_scale=None,
           <gate port>=None, split=None, v_cache=None, bt_rows=None, <selection port>=None, width)
           # split: the stage scratch (SPLIT > 1); v_cache: KV_SPLIT; bt_rows: req_pool_indices (BT_ROWS)
           # selection port: KV_SELECT "block_list" (int32 logical block ids)
```

- The ports are hand-offs, read and written through `io.load` / `io.store` (sc1); the cache, the
  block table, the lengths, the sinks, the slot mapping and the KV scales are stage arguments and use
  plain loads. The fold write goes through `io.store`. The sink load is 4 bytes at `h * 4`
  (`SINK_FMT = "fp32"`) or 2 bytes at `h * 2` bitcast to bf16 and extended (`"bf16"`); `mk_stage`
  passes the layer's tensor at `SINK_PATH` (else the default attribute) as it is, after checking its
  dtype, contiguity and `N_Q_HEADS` elements.
- One task is **one kv head's query heads over all rows** (version 5; `HG = GROUP` heads, a group over
  16 is cut into tasks of its largest divisor <= 16): the kv head's K / V are read once for all of
  them. The tile units of the ports are unchanged -- one query head of a `[rows, heads, dim]` port, 16
  columns of a flattened one -- and the task waits for its heads' query (and gate) tiles and publishes
  each of its heads' output tiles exactly once, after all rows. Task `t` belongs to `bid == t mod
  n_blocks` through a grid-stride loop, which is what makes the stage correct for any `n_blocks >= 1`.
  Rows are a loop. `QGROUP` (version 6) sets the heads per task explicitly.
- **Version 6, `SPLIT > 1`**: task = `(kv head, chunk, sp)`, `sp` fastest, `TASKS = N_KV_HEADS * CHUNKS * SPLIT`.
  Task `sp` walks only its own tiles (v5's round loop, its frame starting at the sink only for `sp = 0`), clamps
  every addressed position into them (so only the task holding `seq_len - 1` ever addresses the current token's
  slot, and with fold only that task writes it), and at the end of a row either stores its record -- per query
  head the unnormalised accumulator, its frame maximum and its denominator, fp32 (`REC = V_DIM + 4`) -- into the
  stage scratch `split` (`mk_runtime.scratch.store`, then one epoch-tagged flag per task after all rows), or, as
  the owner (`sp = SPLIT - 1`, the highest task index of its set, so it only waits for lower ones), waits for the
  other `SPLIT - 1` flags (`scratch.wait`), merges the records in split order with its own and finishes the head
  (gate, store). Only the owner publishes. The scratch is the skeleton's (`scratch:<sid>.split`,
  docs/skeleton.md §3.1a) or, standalone, `mk_stage`'s (with an epoch control block); nothing is cleared
  between calls or graph replays.
- **Version 8, `KV_SELECT = "block_list"`**: selected entry `j` of the row's list is tile `j` (`TILE == SEL_BLOCK
  >= 64`, so a wave's round is exactly one entry and `POSW == TILE`); a task's tiles are its segments' entries
  (`SEL_CHUNK = cdiv(SEL_N, SEGMENTS)` each), bounded by `min(SEL_N, cdiv(L, SEL_BLOCK))`. The wave reads its
  entry with `io.load` (a hand-off port) one round ahead together with the page entries (`_sel_entry`: -1 when the
  entry is not attended); position `o` of the tile is the row's position `e * SEL_BLOCK + o`, clamped to `L - 1`
  for the address (an entry not attended addresses block 0), valid when the entry is and the position is `< L`.
  The page-leader / `ds_bpermute` scheme is unchanged (a selected block is whole pages). A round whose entries
  attend nothing yet keeps the frame (`alpha` 1, shift 0). The task waits for its kv head's selection tile (a
  per-head port) or the whole port; `fill` un-comments that wait (the template carries it commented out). With fold,
  the first split's task writes the current token and whichever task holds the local block attends it from the
  registers. `PARTIAL_FMT`: every task is one segment; it normalises its part, rounds it to bf16 and stores it with
  its `lse = m + log(l)` as its record, and the owner -- whose lanes poll the other splits' flags in parallel --
  weights the parts by `exp(lse_i - max) / sum`. With `KV_SELECT = "contiguous"` every one of these is a build-time
  Python branch that is off: the kernel is the version-7 one (one more, unused launcher pointer).
- Fold: every task waits for its kv head's `k` / `v` tile; wave 0 of the kv head's task (the first of
  them when the group spans several) writes the current token to `slot_mapping[r]` when the slot is
  non-negative and forms its score against every query head of the task; every lane keeps the stored
  bits of its own V dims. No task waits for the write. `fill` drops the `k` / `v` waits (a marked block)
  when `KV_WRITE` is `"none"`.
- Gate: the task waits for its heads' gate tiles (`V_DIM / 16` per head of a flattened gate) -- a
  marked block `fill` drops when `O_GATE` is off -- and the wave finishing a head applies the gate to
  its lanes' outputs before the store; the norm's sum of squares is one `ds_bpermute` wave reduction.
- All `THREADS / 64` waves compute. A round deals `RT = NW * TPW` tiles out (wave `w`: the
  `max(TILE, 64)` positions of tiles `w * TPW ..`, `TPW = max(TILE, 64) / TILE`), as 16-position
  blocks. **Lane layout**: the scores of a block are one MFMA chain `S^T = K . Q^T` -- lane `l` loads
  a quarter of the K row of position `l % 16` (16-byte loads; the fp8 16x16x32 MFMA when `Q_FMT =
  KV_FMT` is fp8, else the bf16 16x16x16 on exactly widened elements) and holds head `l % 16`'s query
  operand for the row -- and leaves lane `l` with head `l % 16`'s scores at positions `4 (l / 16) ..
  + 3` of every block, kept in registers for the second pass (K is read once per tile). A page's
  block-table entry is read once per wave chunk (the first position on the page, then `ds_bpermute`),
  one round ahead (the first round's right after `seq_lens`, before the row's query / fold work).
  A tile's max per head is an in-lane max and two `ds_bpermute` steps; the round's tile maxima meet in
  LDS (one barrier per round), and each tile takes **its segment's running max through it** (carried
  across rounds, the sink in segment 0) -- the sequential kernel's `m`, so `P_FMT(p)` is the backend's.
  `P V` is the MFMA chain `O^T = V^T . P^T` per tile: the probabilities are already in the operand
  lanes, lane `l` loads the `V_DIM / 16` contiguous v dims `(l % 16) * V_DIM / 16 ..` of its four
  positions (fp8 MFMA when `P_FMT = KV_FMT` is fp8 and a tile spans two blocks; else bf16, with
  `P_FMT = ""` the fp32 probability split exactly into three bf16 parts). Every wave accumulates in the
  frame of the running max over all tiles seen (`exp(m_tile - M)` per tile), the denominator in
  unrounded fp32; the waves' sums meet in LDS at the end of a row (fixed wave order) and wave `w`
  finishes heads `w, w + NW, ..` (lane `L`: v dims `L * V_DIM / 64 ..`).
- What differs from the backend is only fp32 summation order: of the dot products (MFMA), of the
  denominators and accumulators, and the rescaling between segment frames. The MFMA products are exact
  (fp8 x fp8 and bf16 x bf16 in fp32; every operand is a value of its operand format), and the gate
  shapes' errors are unchanged from v4 to the fifth digit (`U2/quick_*.json`).

## Resources

`params.py` estimates the VGPRs as a base plus what a round keeps in flight -- the K-row quarters of
the wave's blocks, the V words of the lane's positions, the query operands, the `P V` accumulators and
the scores -- calibrated against the ISA of every bench shape at 256 **and** 512 threads
(`tests/test_params.py MEASURED`): 172 - 339 VGPRs at 256 threads (base 150); above 256 threads, where
a wave is capped at 256 VGPRs, the kernel takes 32 positions per wave per round and loads V after the
scores, and uses 114 - 237 (base 120; every bench shape estimates <= 256 there). `estimate.vgpr_by_threads`
gives both, for a layer draft that derives at the default block size and places the stage at another.
LDS is the kernel's own layout (the task's fp32 queries, the tile maxima, the end-of-row sums in
min(waves, 4) slots: 1 - 33 KB; `SPLIT > 1` adds the frame maxima). No register spills at either size. With
`SPLIT > 1` the estimate declares the stage scratch (`estimate["scratch"]`: `split`, u32, `WIDTH * N_Q_HEADS *
(SPLIT - 1) * (V_DIM + 4) + 2 * TASKS` elements; 124 KB for the development model's full attention at width 1)
and its `tasks`. It refuses a stage whose estimate is over the skeleton's budget; the gate checks the real ISA
(the development model's full attention at 512 threads: 169 VGPRs, 33088 B LDS).

Version 8: a 128-position selected block makes `POSW = TILE = 128`, eight 16-position blocks per wave: the estimate
at qk / v 128 is 486 VGPRs at 256 threads (fits the 512 of a single wave per SIMD) and 456 above 256 threads, where
the wave is capped at 256 -- the capped round spills there (the MiniMax bench shape: 48.6 us at 512 threads vs 20.6
at 256). Give a block_list stage with a 128-position block a slot of at most 256 threads.

## Known limits and where the speed is

- **Version 8, block_list (bench, MI300X, CUDA graph, warm):** the MiniMax-M3 sparse attention at TP4 (16 heads on
  1 kv head, 16 selected 128-blocks, fold) runs in 20.6 us at 256 threads / 64 tasks for every context (the work is
  the 2048 selected positions; `logs/I3b_vllm_bench_t256.json`), vs 9.8 us for vLLM's
  `_gqa_sparse_decode_kernel` + `_merge_topk_attn_out_kernel` on the same inputs (its KV write is in the fused
  pre-attention kernel and not counted there; the stage includes the fold): 0.47x. A slot of 64 threads with one
  query head per task (256 tasks) gives 16.3 us (0.6x). One selected block is one wave's round, so at 256 threads a
  task's other three waves idle; the time is the task's dependent-load chain (`seq_lens` -> selection entry ->
  block table -> K / V) plus the split's record, flag and the owner's merge. Not a target of this round.
- One task per kv head: a stage with few kv heads per rank runs on few CUs (the development model's
  swa attention: 2 tasks). The work per task is small (one MFMA chain per 16 positions), so the time
  is mostly latency: the row's dependent loads (`seq_lens` -> block table -> K / V), one barrier per
  round, the end-of-row combine.
- Version 6 on the development model's full attention (1 kv head, 16 query heads, 16 segments -> 16 tasks, fold,
  fp8, 512 threads; real stage vs vLLM's TRITON_ATTN_DIFFKV incl. its cache write): 0.67x at ctx 1024, 1.13x at
  20480, 1.48x at 131072 (v4: 0.005x). At ctx 1024 a segment is 2 tiles, so a task uses 2 of its 8 waves and the
  time is the latency chain plus the owner's wait and merge; `QGROUP` (more, narrower tasks) is the knob there.
- The VGPR use is high (172 - 339 at 256 threads: every K / V load of a round is issued before the
  MFMAs), so a 256-thread slot runs one wave per SIMD. Above 256 threads the kernel switches to its
  capped round (half the positions per wave, V loaded after the scores): it fits 256 VGPRs without
  scratch on every bench shape, at a few microseconds more per call.
- With `WINDOW` set, tiles below the window are pruned by absolute position, so the cost follows
  the window and not the context.
- Sinks: the deploy_map rule for `sink_dtype` finds the stage's sink weight by a name holding `sink`
  among the first three entries of the stage's weights (the rule grammar has no loop); a layer with
  sinks whose stage lists no sink weight leaves `sink_dtype` unrecorded (the Contract lists the
  weight or states it). The ROCM_ATTN / ROCM_AITER_UNIFIED_ATTN sink loads were read, not run.
- SGLang (version 7), read off `sgl_triton_decode` and not run against SGLang's kernel here: its query cast is
  Triton's `q.to(fp8)` and its cache write `bf16 x.div_(scale)` then a non-saturating `.to(fp8)`, the template's
  the hardware convert of the fp32 value (`x / scale` in fp32). They agree wherever the value is inside the fp8
  range and the scale is 1.0 (the development model's; the table puts other scales out of scope). The template
  assumes the same split count on every row (`SEGMENTS`): SGLang's per-row `num_kv_splits` equals it at width 1
  (and with static splits); a ragged batch at width > 1 is out of the table's scope. Its `seq_lens` are read from
  the handle's int32 copy (`seq_lens_i32`); serving through an adapter has to provide one (SGLang's own is int64).
- Fold: a `seq_len == 0` row outputs zeros (the backends leave such a row unwritten); the fp8 cache
  write uses the hardware convert (round to nearest even); the backends' convert was read, not run,
  so out-of-range saturation is unverified.

## Verification

`scripts/template_gate.py check --template decode_attention --root R` builds one synthetic stage
task per entry of `op_model.SHAPES` -- random context in a paged cache whose block table is
deliberately neither the identity nor in order, a float64 reference from `ref_stage_lib`, and a
vectorised torch implementation of the same backend algorithm as the baseline leg -- and runs the
real `stage_gate` on each: oracle, shape, static, run, hollow, blocks 1 / 7 / 304, the ISA budget
and the io leg. Fold shapes also carry `kv_write`: the cache is reset to its pristine random
contents before every call and compared **exactly** after it (the reference stores the same
`KV_FMT(x [/ scale])`), the `kv_skip` leg (write undone) must FAIL, and the smoke's native with its
write skipped must FAIL. Gated shapes build the gate input in its port form (separate 3-D, separate flattened,
`q_gate`) and apply it in the reference and the native after the attention output's bf16 rounding.
The bf16-sink shape (`sinkbf16_swa_fold_fp8_w2`) keeps its sinks as a bf16 parameter at
`self_attn.swa_sink_bias` (listed in its op_spec weights; the default attribute names hold nothing,
which is the v3 defect reproduced), and the reference and native widen it exactly.
`<dev>/.../decode_attention/check_op_model.py` is the CPU L1 with the counter-proofs. `provenance.json` records what was taken from upstream and what was not.
Version 6 added two long-context shapes -- the development model's full attention (`mimo_full_fold_fp8_long`,
ctx 1024 / 20480 / 131072, 512 threads) and a foreign one (`gqa4_bf16_sinks_long_w2`: 8 kv heads, bf16 cache and
numerator, sinks, ctx 32768, width 2, 128 tasks) -- and `tests/test_split.py` (the split plan against vLLM's
segment layout, the CPU emulation of the split + merge, the counter-proofs). `mha_bf16_w4` is pinned to
`perf.split 1` to keep the v5 full-context path under test.
Version 7 added SGLang's token-addressed KV (`TOK_K|V`: separate K / V token-row buffers, `req_to_token` read at
`req_pool_indices`, handed to the stage as `op_model.SGLKV`, the attributes of `cases_sglang.DecodeKV`): the
development model's full attention as SGLang's triton backend runs it (`sgl_mimo_full_fold_fp8_tok`: the
`sgl_triton_decode` table's op_params key for key, ctx 1024 / 20480 / 131072, 512 threads, the bench table
`[4097, 140004]` with the rows taken from the top so every entry offset is past 2^31 bytes, fp8, fold into both
buffers, `split_merge "lse"`) and a foreign one (`sgl_tok_gqa4_bf16_pad_w3`: 2 kv heads with K head 128 / V head 64
inside a token row, bf16, width 3 with an SGLang padding row that writes the dummy row 0). Their cache check reads
back the K buffer then the V buffer (one tensor); their native merges the splits like SGLang's stage 2. Every
earlier shape derives to the same parameters (the new keys at their off values: `BT_ROWS ""`, `KV_SPLIT False`,
`KV_V_PAGE_STRIDE` / `KV_V_HEAD_STRIDE` 0, `SPLIT_MERGE ""`) and, since every new switch is a build-time Python
branch, the same kernel; the standalone launcher takes two more (unused) pointer arguments.
Version 8 added the block-sparse selection (`kv_select "block_list"`, `select_block`, `partial_fmt`) and two shapes:
the MiniMax-M3 sparse layer's attention at TP4 as vLLM's block-sparse Triton decode runs it
(`minimax_m3_sparse_fold_bf16_long`: one list per row `[w, 16]`, 16 blocks of 128 incl. the forced local one, bf16
cache `[blocks, 1, 128, 2 * 128]`, 16 segments of one block over 16 tasks, bf16 partials, fold, ctx 1024 / 20480 /
33000 / 131072) and a foreign one (`blocklist_gqa8_fp8_perhead_pad_w2`: a list per kv head `[w, 2, 8]`, 64-position
selected blocks over 32-position pages, fp8 cache, 4 segments of two blocks, bf16 partials, fold, width 2 with a
padding row, ctx 1 / 300 / 5000). `make_inputs` draws a canonical selection per seed (local block + distinct random
earlier ones, ascending, -1 padding); ref64 / native attend it as the backend does (`_ref64_block_list`,
`_native_block_list`: base 2, per-block running max, bf16 numerator and partial, lse merge). Every earlier shape
derives to the same parameters (new keys at their off values: `KV_SELECT "contiguous"`, `SEL_* ""/0/False`,
`PARTIAL_FMT ""`) and produces bit-identical outputs and caches on the bench before / after
(`<dev>/indexer_dev_v2/regress/`); `tests/test_block_list.py` holds the derivation, the fill, the bench's
selection and the native-vs-reference counter-proofs.
