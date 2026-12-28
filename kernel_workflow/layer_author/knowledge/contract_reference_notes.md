# Contract reference notes (vLLM on ROCm)

Facts a `ref_stages.py` needs that cost a Contract agent the most time to rediscover. Each one was
checked against a frozen capture of one model (gfx942); a number after it is the reference's
`max_rel_err` against the captured boundary there. Backends with a table in `knowledge/backends/`
are described there instead, as rules with source citations and a verification status.
`contract_stage.py inspect` prints the layer's `source_file` and the `backends` vLLM logged while
Freeze captured it; start from those, and read a backend's source only for what is not here.

## Before stage smoke: check the frozen controls against the composed layer
Read `TASK` first. If it forbids control edits, that includes the architect role's usual
“strengthen it” remedy. A control caught at Freeze's tolerance need not be caught at
`3 * layer_tol`. After any required fitting and all-step `check-refs`, run `calibrate` before
build/smoke. Use `calibration.json` (`weak_controls`, `caught_at_margin`), not `min_failing_err`
or a hand comparison: fresh sequence steps can have a different threshold.

(t0fix profile option1 only) Before spending a GPU slot or writing, preview both paths on the unchanged task:
`python3 -B scripts/r3_margin_precheck.py --task "$TASK_DIR" --contract "$CONTRACT_DIR"`.
This reads the all-step `ref_check.json`, verifies its reference hashes and oracle fingerprint,
and checks the task against `_pre_contract`. It uses recorded noise, not a `--noise` override.
Exit 2 means unavailable (e.g. changed controls, incomplete records, stale references); resolve
the indicated issue or use normal calibration. Exit 0 means no projected escape, **not** a pass.

(t0fix profile option1 only) Exit 1 means at least one path predicts a miss. Compare `peaks` separately for ordinary and
fresh cases; an error equal to its bound does not catch a control. `weak_frozen_record` means
neither path catches it. `fresh_bound_difference` means the paths disagree: offline uses the
proposed derivation, whereas the temporary rerun changes `meta.tol` with the current derivation
still in place. Report the difference, not a claim that the control is intrinsically weak.
Do not switch paths to avoid a miss. The forecast never replaces calibration or a requested
rerun. A completed rerun is authoritative for that run; an incomplete leg needs investigation,
not a stronger perturbation. Avoid repeating an unchanged failure without new evidence.

When deriving a chain with repeated quantization, follow `ref_stage_lib.requant_flip_bound`:
carry the upstream RMS, not a stage's final `max_over` or its safety factor, into each
crossing. The crossing term replaces that RMS. Apply `max_over` and safety at the compared
output. A saturated crossing probability can be genuine; never tune it to a control.

If an isolated MLP check is close but `LAYER` is not, trace `measured_worst` (step and rank)
back through the first discrepant hand-off. For example, compare the MLP on the captured
post-attention norm output and on the reference's own norm output **for diagnosis only**.
Check where TP partials are summed and rounded relative to the residual add, then compare
block scales and quantized codes at both MLP activation quantizers. A one-ulp change can
cross a quantization boundary. Correct only source-confirmed reference mistakes; `LAYER`
must still chain its own outputs. Repeat the full checks after a correction.

If control edits are forbidden and the control still escapes, report `ok=false` with its name, bug, largest recorded
case and error (offline `largest_cases`), `layer_tol` and `margin_tol`. Keep controls, checks,
cases, bounds and tolerances intact. For a future authorized Freeze, flag the same perturbation
for validation against the composed layer margin; a larger factor is not proof, especially
through quantization. Never reuse the old case errors for a new control.

(t0fix profile option1 only) The frozen task is read-only during the Contract (frozenro). `calibrate --rerun-controls` runs
verify_freeze in a shadow task `<eval>/_work/frozenro.<task>.*/` (its `_cand_overlay/` and `_baseline_random*` are written
there; only `meta.json` comes back). It still tests the task's `candidate_bind` file and still hits the harness
file-size cap (`MK_RANK_MAX_FILE_MB`, 8 GiB per file), so do not use it when the offline margin decides. A
`FROZEN_GUARD: FAIL` line (exit 3, `<contract>/frozen_guard.json`, a finish problem) means a tool changed a frozen
file: report it; never restore, touch or delete task files to hide it.

(t0fix profile option1 only) `smoke` stopping with `held smoke exited N with a partial (kept)` means: rerun `smoke`.

## Linears (`fp8_block_linear`, `unquantized_linear`)
- Tables: `knowledge/backends/vllm/fp8_block_linear.json` (block fp8) and `unquantized_linear.json` (bf16,
  a kernel picked per call from the shape). `scripts/backend_table.py resolve --backend <name> --op linear`.
- `ref_stage_lib.fp8_block_linear(x, weight, weight_scale_inv)`: the bf16 input is quantized to fp8
  per 128-element group (`act_quant_fp8`) before the GEMM; leaving it out doubled the error on the
  checked model's MLP.
- On gfx942 the loaded format is `float8_e4m3fnuz` (max 240), not the checkpoint's e4m3fn.

## Paged decode attention (`TRITON_ATTN_DIFFKV`)
- The backend's numerics -- cache layout and strides, whether the query and the softmax numerator
  are rounded (and to what), tile length, split-K segments, window convention, sinks, scale folding
  -- are rules over the deployment in `knowledge/backends/vllm/TRITON_ATTN_DIFFKV.json`, each with
  the source lines it was read from. `python3 scripts/backend_table.py resolve --backend
  TRITON_ATTN_DIFFKV --op decode_attention --deploy <facts.json>` evaluates them; its `tile`,
  `segments`, `q_fmt`, `p_fmt`, `window`, `sinks`, `scale` are `decode_attention`'s `p_tile`,
  `p_segments`, `q_fmt`, `p_fmt`, `window`, `sinks`, `scale`. A parameter under `unverified` rests
  on source reading alone: confirm it against the capture by flipping it -- a switch that is right
  moves the error by percents when flipped, a switch that does not matter moves it by an ulp.
- None of these switches is visible in the op signature, and the defaults are wrong for this
  backend: P is rounded to the query's dtype even with a bf16 query (`p_fmt="bf16"`, not unrounded),
  and decode at small batch runs split-K.
- Freeze's `extra.kv_window[0]`: `pages` [n_blocks, Hk, block_size, k_dim + v_dim] uint8 holding fp8
  (K then V in the last axis), `first_block`, `seq_len`. `ref_stage_lib.gather_paged_kv` reads it.
  A sliding-window layer's capture keeps only the window's blocks (`first_block > 0`); pass
  `first_pos = first_block * block_size` so the reference tiles by absolute position.
- The page row of the current token already holds the native write (captured after the step); it
  matches the reference's own fp8 K/V to 1 fp8 ulp. Use the reference's own row to test the write.
- `k_scale` / `v_scale` are in `extra`.
- One layer kind measuring ~10x the others is a grid mismatch before it is a precision problem: the
  backend tiles by absolute position (a window starting mid-tile keeps that tile's grid) and every
  split-K segment rounds P against its own running max. A windowed reference that tiles the
  truncated window from index 0 lands every probability on another grid. Give `first_pos`, `p_tile`
  and `p_segments` before suspecting anything else, and do not widen a bound for it. (The table marks
  the windowed tiling `source_read`: it explains the gap seen on one model but has not been
  re-measured there; report the windowed layer's `measured` against the full-attention one's.)

## mxfp4 MoE experts (`moe_backend=aiter_triton_mxfp4_bf16`: `AiterW4A16ExpertsMonolithic`)
- Weights are in `layer_weights` under `deep`:
  `mlp.experts.routed_experts|w13_weight.storage.data` [E, H/2, 2I] uint8,
  `...|quant_method.moe_quant_config._w1.scale.b_mx_scale.storage.data` [E, H/32, 2I] uint8 (e8m0),
  `...|w2_weight.storage.data` [E, I/2, H], `..._w2.scale.b_mx_scale.storage.data` [E, I/32, H].
  This is the transposed view vLLM's `_swizzle_mxfp4` makes (`StridedLayout(-2)`; scales unswizzled
  on gfx942 and on gfx950 at TP > 2). `ref_stage_lib.dequant_mxfp4(data, scale, e)` -> `[N, K]`.
- w13 rows are interleaved `g0, u0, g1, u1, ...` for the a16w4 kernel:
  `ref_stage_lib.deinterleave_gate_up` -> `[gate | up]`, then `silu_and_mul`.
- Table: `knowledge/backends/vllm/aiter_w4a16_moe.json` (ops `router_topk` and `moe_experts`: the
  monolithic call routes and runs both GEMMs). **Cut it as the draft does: `router` (router_topk) +
  `experts_ar` (moe_experts).** That vLLM dispatches the backend through `apply_monolithic` (and
  `forward_modular` refuses external top-k) says how vLLM calls it, not what the two templates cover:
  both are read off the one call, and `finish` refuses a merge whose templates derive. The experts stage
  takes the router's `topk_ids` / `topk_weights` as hand-offs; its native is the same monolithic call
  (`CHECKS["mlp"]` composes both stages against `layer.mlp`). It has the rounding points; in short:
- Activations stay bf16 (w4a16: no activation quant); the activated intermediate is stored in bf16
  between the two GEMMs (`moe(..., act_round="bf16")`), and so is each token's per-expert row after
  its routing weight is applied (`out_round="bf16"`), before the fp32 top-k sum. Every rank holds all
  E experts with I/TP columns; the `mlp` boundary is after the TP all-reduce.
- Pass `moe` callables (`lambda e: ...dequant_mxfp4(w, s, e)`) so only routed experts are dequantized;
  256 experts in float64 are ~1 GiB per rank.
- Router: the model's gate GEMV gives the logits; aiter's top-k then scores (sigmoid in fp32 for
  `DeepSeekV3`, softmax of the top k for `Renormalize`), lets the correction bias pick but not weigh,
  renormalizes, and breaks exact ties toward the higher expert id (`topk_route(..., tie="higher_id")`).
  Its ids come back sorted by expert id.
- Near ties: a token whose k-th and (k+1)-th biased scores differ by less than a bf16 ulp of the router
  input can route differently in the reference. `LAYER` (`layer_compare`) does not compare such tokens
  on the MoE output (`compare.router.tie_rel`) and reports them as `tie_tokens`; the unittest compares
  them against the native output for either routing. Route on the reference's own logits; do not copy
  the native top-k. Under `compare.form` `carried` a near-tie token is compared like any other unless
  `LAYER` shows the reference routed it otherwise: yield `(rank, "router_topk", ids[tokens, topk], None)`
  (`contract_stage.ROUTER_TOPK`, the reference's chosen experts; one rank is enough) and only tokens whose
  set differs from the captured router input's top-k are skipped (`tie_steps` in `ref_check.json` lists the
  near-tie steps and how many were not compared). A one-token decode step would otherwise go unchecked.

## TP all-reduce
- `QUICK_REDUCE` is first in vLLM's dispatch, but with bf16 at TP4 its smallest quantized message is
  16 MiB (INT4), so decode (one token, 8 KiB) goes through a full-precision path. The reduce itself
  is exact enough (fp32 sum, one rounding to the output), but **each rank's partial is stored in the
  output dtype first** (the row-parallel GEMM writes bf16), so a stage bound that calls the
  all-reduce "the exact sum" is too tight and a correct TP stage fails it (seen: a bound of 0.0078
  where the native needed 0.0156). Either reference the exact sum `allreduce(parts)` and bound it with
  `compose(<gemm per rank>, allreduce_bound(tp))`, or round the partials in the reference,
  `allreduce(parts, partial_fmt="bf16")`, and use `allreduce_bound(tp, partial_fmt=None)`.
- How the reduced sum is stored depends on the all-reduce backend: `$BACKEND_TABLE resolve --backend
  tp_all_reduce --op all_reduce` gives `ar_round`. aiter's custom all-reduce (taken when
  `VLLM_ROCM_USE_AITER=1`) **truncates** the fp32 sum to bf16 on gfx942, vLLM's custom all-reduce and
  RCCL round to nearest. Write it on the TP stage as `"allreduce": {"round": "<ar_round>"}`
  (the fused kernel's in-kernel reduce stores the same way) and bound it with
  `allreduce_bound(..., out_round=<ar_round>)`: truncation costs a whole ulp and is biased toward zero.
- The golden is captured eager (`--enforce-eager`), so the all-reduce and the following add + RMSNorm
  are separate ops in it; reference them separately. A compiled aiter deployment (TP > 1, `-O2`) fuses
  them into one kernel with other rounding (norm on the fp32 sum, one truncating store). This known
  gap between the golden and the deployment is accepted: match the golden.

## Stream-mixing residual, sparse latent attention, hash routing (T6c; source-read)
Read off the vLLM sources and the T6b DSv4 captures (gfx942). Items marked **(one model)** were
reproduced on one model's captures with ref_stage_lib (CPU, all 4 ranks); the rest are leads to
confirm on the capture, not checked rules.
The drafted cut is `hc_attn` -> `attn` -> `hc_ffn` -> `router` -> shared expert -> `experts_ar`
(recipes `hc_stream_attn`, `attn_sparse_latent`, `hc_stream_ffn`, `moe_routed`).
- **Fused stream mix** (`mhc_fused_post_pre`, called twice per step: `S.boundary(r, i, name, call=0 / 1)`).
  args `(x, streams, post_mix, comb, hc_fn, hc_scale, hc_base, rms_eps, pre_eps, sinkhorn_eps, post_mult,
  iters)`, kwargs `norm_weight, norm_eps`; out `(streams', post_mix', comb', normed row)`. Post:
  `streams' = einsum("ij,ih->jh", comb, streams) + post_mix * x`, stored bf16
  (`model_executor/kernels/mhc/torch.py` `mhc_post_torch`, `L.hc_post`). Pre on the new streams: mixes =
  `streams_flat @ hc_fn^T * rsqrt(mean(streams^2) + rms_eps)` in fp32; pre = sigmoid(.) + pre_eps; post =
  sigmoid(.) * post_mult; comb = softmax rows + eps, then Sinkhorn column / row normalisation for `iters`
  (`mhc_pre_torch`, `L.hc_pre`, `L.sinkhorn`); the pre-mixed row (bf16) is RMSNorm'd with the norm weight
  inside the same kernel, so the `attn_norm` / `ffn_norm` boundaries run 0 times. **(one model)** aiter's
  fused kernel stores bf16 by TRUNCATION, computes the mixes and their RMS from the unrounded fp32 new
  streams, collapses the stored (truncated) streams, truncates the collapse, takes the norm variance from
  the unrounded collapse and truncates the normed row (backend table `aiter_mhc`, fact
  `residual_and_norm`): `new = L.hc_post(x, res, post, comb, round_mode="trunc")`;
  `L.hc_pre(new, fn, scale, base, ..., norm_weight=w, norm_eps=eps, round_mode="trunc",
  mix_stream=L.hc_post(x, res, post, comb, out_fmt=None), norm_var="exact")`. Byte-exact on the
  captures except single elements on a truncation boundary; round-to-nearest misses by up to 1.3e-2.
- **Several caches per call** (`S.extra(r, i)["kv_caches"]`, a list; a single-cache capture keeps the
  legacy flat record). Read both with `layer_capture.kv_entries(S.extra(r, i))` (`import layer_capture
  as LC`; the stub ref_stages.py passes `caches = {e["path"]: e for e in ...}` to the kv stage). Entry
  fields: `key`, `path`, `block_size` (TOKENS per block), `tokens_per_entry`, `entries_per_block` (page
  rows per block: an entry-unit compressed cache has block_size 256 but 2 or 64 rows per page),
  `window`, `slot_mapping` (entry units), `kv_window[0]` = {`pages` [n_blocks, entries_per_block, row
  bytes], `block_ids`, `first_block`, `seq_len` (tokens)}. Entry index of page row j of block b =
  `(first_block + b) * entries_per_block + j`; a compressed cache holds `seq_len // tokens_per_entry`
  entries. Pages are captured after the step's write. Never index pages by `block_size`.
- **Packed latent records** (`fp8_ds_mla`, 584 B per token: 448 fp8 nope values, 64 bf16 rope values,
  7 UE8M0 scale bytes + 1 pad): a captured page holds all tokens' data first, then their scales
  (`L.ds_mla_decode(layout="block")`); K and V are the same 512-wide latent row. The indexer key cache is
  132 B rows (128 fp8 + fp32 scale, `L.fp8_rows_decode`). Compressed caches are entry-unit: one entry per
  `compress_ratio` tokens, written only when a group completes; the compressor's state cache holds the
  open group's fp32 rows. None of these has a `kv_write` form: the attention stage carries
  `kv_write_skip` naming every cache (stage gate gap; the layer unittest's sequences check the writes).
- **Preshuffled fp8 weights**: `attn.fused_wqa_wkv`, `attn.wo_b` and the shared expert's `gate_up_proj`
  are B-preshuffled after load (aiter `shuffle_weight`, layout (16, 16)); their block scale is a tensor
  of the owning module (`attn._wqa_wkv_scale`, `attn._wo_b_scale`, `ffn.shared_experts._gateup_scale`),
  not `<proj>.weight_scale_inv`. `L.unshuffle_bpreshuffle` before `L.fp8_block_linear`.
- **Hash routing** (`ffn.gate.tid2eid` present, router stage with an `input_ids` port): ids =
  `tid2eid[input_ids]` exactly; weights = sqrtsoftplus scores of the gate logits (fp32) gathered at those
  ids, renormalised, times `routed_scaling_factor` (`fused_moe/router/fused_topk_bias_router.py`,
  `L.topk_route(fixed_ids=)`). Score layers: sqrtsoftplus + correction bias picks, unbiased scores weigh.
- **Clamped SwiGLU** (`swiglu_limit`, shared and routed experts): `silu(min(g, L)) * clamp(u, -L, L)`.
  The shared expert's `_C` kernel stores silu(min(g, L)) in bf16 BEFORE the product (its activation
  returns the element type), the product in bf16 again: `L._gated_act(..., inner_round="bf16")` /
  `L.moe(act_inner_round="bf16")` (table `fp8_bpreshuffle_linear`, fact `call_sites`). The routed experts'
  compiled activation rounds once (`L.moe(act_round="bf16")` without `act_inner_round`).
- **Dynamic fp8 activation quant** (aiter per-1x128 group quant before every fp8 block GEMM, and the
  fused q-norm + group quant feeding `wq_b`): scale = amax * fp32(1 / 240) and the quotient x * (1 /
  scale), i.e. `L.act_quant_fp8` / `L.fp8_block_linear(scale_op="mul_recip", q_op="mul_recip")`, not
  `"div"` (table `fp8_bpreshuffle_linear`, fact `act_quant`). **(one model)** With "div" the attn / ffn
  references drift by 2-5% (fp8 rounding ties flip); mul_recip plus the shared SwiGLU inner rounding bring
  every ffn step of the captures under 0.02.
- **Indexer selection** (csa kinds): sum over heads of `relu(q_h . k) * w_h` over the compressed entries,
  top `index_topk`; the selection is written into a parent-supplied buffer whose rows are an unordered
  index set (Freeze canonicalises it: `meta.index_sets` / `op_spec.index_sets`). Judge it as a SET
  (canonical order); the order of the gathered entries matters only through the kernel walk below.
  Deployment fact (gfx942, table `dsv4_compressor_indexer`): the index-key cache is WRITTEN as OCP e4m3fn
  and READ as e4m3fnuz (`kv_flat.view(current_platform.fp8_dtype())`): a uniform x0.5 for ordinary
  bytes (ranking unchanged), but byte 0x80 (-0.0 in e4m3fn) is NaN in e4m3fnuz, so such keys have NaN dot
  products. The Triton logits kernel's relu is `tl.maximum(s, 0.0)` = IEEE maxNum: max(NaN, 0) = 0, so
  those keys get a finite logit 0 (not NaN): decode the keys as the reader does
  (`L.fp8_rows_decode(fmt="fp8_e4m3fnuz")`) and score with `L.indexer_scores(..., relu_nan="maxnum")`.
  **(one model, r4 captures)** With that, csa / csa_hash attn at ctx 20480 / 131072 drop from 0.06-0.12 to
  the ctx-1024 level (validate_refs2, T6c2). Remaining near ties: each step's capture keeps the native
  rows (`L.native_index_rows(S.extra(r, i), <buffer>)`, [n, width], canonical, None in steps without a
  set write, e.g. the short-context fill); pass them as `L.topk_ties(scores, k, tie_rel=, native_ids=)`,
  which adopts the kernel's choice only inside the tie band (exact ties at `tie_rel=0`) and for NaN
  entries under `nan="native"` (for a kernel whose scores really are NaN), and returns the adoption
  count: report it; never use the native rows as the selection. A kernel choice clearly below the band
  is not excused.
- **Sparse (gathered-list) decode attention** (`rocm_sparse_attn_decode`, gfx942
  `_sparse_attn_decode_partial_kernel` + `_sparse_attn_decode_reduce_kernel`): split-K over the gathered
  key list -- the SWA window rows (position order) then the selected / compressed entries (index-buffer
  order) -- each segment cut into `NUM_SPLITS` contiguous slices walked in tiles of `BLOCK_K = 32`, every
  split with its own running max from -inf, `P = exp(s - m)` rounded to bf16 for the PV dot
  (`p.to(k.dtype)`), the denominator unrounded, the sink only in the combine; NaN key elements read as 0.
  `L.split_decode_attention(q, [(swa, swa), (sel, sel)], sinks=, p_fmt="bf16", tile=32, splits=)`.
  `NUM_SPLITS` comes from `_decode_num_splits(num_queries, heads_blocks, avg_main_len, avg_extra_len)`
  with the lengths = the ragged index BUFFER numel per query (csa: `index_topk`, hca: the c128a graph
  buffer width, SWA-only: the window): 16 with an extra segment, 4 for SWA-only on 304 CUs, 16 heads.
  **(one model, r4)** swa_hash / csa / csa_hash attn: 0.021-0.032 (exact softmax) -> 0.0048-0.0105; the
  wrong split count (16 on swa_hash) gives 0.014-0.022 again. hca keeps 0.015-0.037 (open: not the split,
  the tile, the entry set or the order -- see T6c2 notes).
- **Re-roundings inside a stage** (an fp8 activation quant fed by an intermediate the stage computed, bf16
  P before the PV dot): derive the term with `L.requant_flip_bound(upstream, fmt)` -- `upstream` = only
  what the reference does not repeat (fp32 accumulation `L.dot(K)`, rsqrt / exp / hardware reciprocal
  ulps, an earlier flip term), never a rounding both sides perform; it replaces the upstream term
  (upper bound sqrt(min(1, delta/u)) * 2u: crossing probability at the finest grid spacing u|x|, step at the
  coarsest 2u|x|), then add the downstream terms. The check is a max over elements: apply
  `L.max_over(bound, n_compared)` before `as_tol()`. The first quant of a stage reads the captured input
  and repeats the backend's fp32 steps: no term. For a chain with several such points the derived value
  is an RMS over runs dominated by rare cascades (T6c2: DSv4 attn derives 0.04-0.07 RMS / 0.17-0.28 max
  against 0.005-0.010 measured): it is an upper bound, not a target. The tolerance is the derived value
  (never a fitted one, never above the derivation); note in the derivation that the check is loose there.
