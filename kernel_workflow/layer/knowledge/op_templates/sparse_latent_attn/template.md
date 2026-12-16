# op template `sparse_latent_attn`

One decode step of **low-rank (latent) sparse attention** -- the DeepSeek-V4-style attention module that has no
fused qkv / o_proj -- as ONE device function for one slot of a fused layer kernel: the fused q-lora | kv
projection, q / kv RMSNorm, RoPE, the sliding-window latent cache write (packed fp8 records), optionally a KV
**compressor** (fp32 state rows, softmax pooling every `compress_ratio` tokens into a compressed cache) and an
**indexer** (its own q projection, compressor and fp8 key cache; scores every compressed entry and keeps the
top-k), the split-K decode attention over the window rows and the compressed / selected entries with a per-head
sink (K = V = the latent row), the inverse RoPE, the grouped low-rank output projection `o_a` / `o_b`; the tensor-
parallel all-reduce is the launcher's (as in `linear`). Version 1 (2026-11-30), including the same-day performance rework
(MFMA attention and indexer scores, a cheaper phase barrier, a grid-wide top-k; see Code structure and Performance).

Files: `stage_sparse_latent_attn.py` (device function + standalone launcher), `mk_stage.py` (host launcher,
`slot_args`), `params.py` (op_spec + op_params -> parameter block, estimate), `op_model.py` (synthetic bench),
`tests/test_params.py`, `provenance.json`.

## Why a new template (not a `decode_attention` variant)

`docs/op_templates.md` section 3: a new template only when the computation structure or the port / state form
differs. Both differ here: the stage's ports are the layer's hidden row in and out (`positions`, `ln1_out` ->
`attn_out`), q / k / v are internal; there is ONE latent KV row per token shared by K and V in packed
`fp8_ds_mla` records (448 fp8 + 64 bf16 + UE8M0 scales), two more state machines (compressor state rows that
are pooled at group ends, an indexer with its own key cache and a top-k) and a grouped low-rank output
projection; the stage writes up to five caches. `decode_attention` is paged MHA / GQA attention over given
q / k / v ports; nothing of that interface carries over except the split-K decode idiom.

## Does it fit this stage?

| Fits | Does not fit (params.derive says why) |
|---|---|
| `select = "window"`: window rows only (no compressor weights) | another selection rule |
| `select = "all"`: + a compressor (ratio `compress_ratio` >= 2, `overlap` true / false), every compressed entry `0 .. (p+1)//ratio - 1` attended (ratio-128 HCA style) | pooling spans over 256 state rows |
| `select = "indexer"`: + compressor + indexer; the top `index_topk` entries by `sum_h w_h maxnum(kscale q_h . k, 0)` are attended when there are more than `index_topk`, else every entry (short-context shortcut) | an indexer relu that propagates NaN (`relu_nan` "propagate"), per-block key scales, index keys read as OCP (`key_read_fmt` must be e4m3fnuz: the scores' fp8 MFMA reads the raw bytes), `index_heads` not a multiple of 16 (MFMA head blocks), `key_entries_per_page` not a multiple of 16 |
| decode width 1, `positions` int64 `[w]`, x / out bf16 `[w, hidden]`, hidden % 512 == 0 | width > 1 (MTP / batched decode rows) |
| `head_dim` 512 = 448 nope + 64 rope (GPT-J interleaved), `QUANT_BLOCK` 64, `n_heads` per rank a multiple of 16, `q_lora_rank` % 512 == 0, o_a / o_b K multiples of 512 | other head / rope dims |
| fp8 e4m3fnuz block-scaled (128 x 128) GEMM weights; `qkv` / `o_b` B-preshuffled (16 x 16) or row-major; padded row strides (`w_row_strides`) | other weight formats, MXFP4 |
| window record in e4m3fnuz (gfx942 writer, max 224) **or OCP e4m3** (448); compressed record / index key OCP e4m3 448 (index key read back as e4m3fnuz, a maxNum relu) | bf16 / fp16 records |
| caches addressed through int32 block tables (row 0) with runtime page strides | a different page layout |
| tp >= 1 (`op_spec.tp`; all-reduce rounded `rne` / `trunc`) | |
| gfx942 | gfx950 (fp8 converts produce OCP there: refused, untested) |

## Parameters (op_params, `REQUIRED`, no defaults)

The attention geometry is invisible on the stage's ports, so it is a **deployment fact** like the formats: the
backend table `knowledge/backends/vllm/rocm_sparse_mla_dsv4.json` op `sparse_latent_attn` computes every key
from the deployment (`deploy_map.json`: model config, TP, gfx, CU count, the weight index's strides) and the
recipe `attn_sparse_latent.json` names the variant (`deploy.select`).

| op_params | meaning | DSv4-Flash TP4 (gfx942) |
|---|---|---|
| select | window / all / indexer | indexer (layer compress_ratio 4) |
| n_heads, head_dim, rope_dim | local heads (num_attention_heads / tp), head / rope dims | 16, 512, 64 |
| q_lora_rank, o_groups, o_lora_rank | q latent; local o groups (o_groups / tp); rows per group | 1024, 2, 1024 |
| rms_eps, window | RMSNorm eps; sliding window | 1e-6, 128 |
| record {nope, rope, quant_block, row_bytes} | packed record | 448, 64, 64, 584 |
| swa_fmt, swa_fp8_max, record_amax_floor, swa_entries_per_page | window record writer | e4m3fnuz, 224, 1e-4, 64 |
| w_fmt, w_block, qkv_layout, o_b_layout, w_row_strides | GEMM weights | e4m3fnuz, 128x128, bpreshuffle_16x16 x2, {qkv 4096, q_b 1280, o_a 4352, o_b 2048, index_q_b 1280} |
| act_quant, q_quant | activation / q-latent quant (group 128, e4m3fnuz, mul_recip; eps) | eps 1e-10 / 1e-10 (aiter) |
| o_a_weight_fmt | o_a reads bf16(dequant(W)) | bf16 |
| p_fmt, tile, heads_per_block, max_splits, split_wave_cost, cu_count | split-K decode (the backend's split heuristic inputs; validated, see SPLITS below) | bf16, 32, 16, 16, 0.04, 304 |
| nan_keys_zero | NaN key elements read as 0 | true |
| weights / caches | role -> attribute path (every weight path in op_spec.weights) | `attn.*` (vLLM module layout) |
| (all / indexer) compress_ratio, overlap, cmp_fmt, cmp_fp8_max, cmp_entries_per_page, state_entries_per_page, proj_fmt | compressor | 4, true, e4m3, 448, 64, 4, fp32 |
| (all) max_model_len | the "every entry" buffer width for the split heuristic | |
| (indexer) index_heads, index_dim, index_topk, key_fmt, key_fp8_max, key_read_fmt, key_scale, key_entries_per_page, iq_fmt, iq_fp8_max, iq_amax_floor, index_softmax_scale, index_head_scale, relu_nan, weights_fold_fmt | indexer | 64, 128, 512, e4m3, 448, e4m3fnuz, fp32, 64, e4m3fnuz, 224, 1e-4, 128^-0.5, 64^-0.5, maxnum, fp32 |

From op_spec: `WIDTH`, `HIDDEN`, the port names (int64 `[w]` = positions, bf16 `[w, H]` = x, the one output),
`TP` / `AR` / `AR_ROUND` (`op_spec.tp`, `op_spec.allreduce.round`). Derived: `SCALE = head_dim^-0.5`, `SPLITS`
= `min(64, ceil((window + index_topk | every entry | 0) / tile))` -- a tuning rule (the performance rework), not the backend's
`_decode_num_splits`: every split holds at most one tile at the longest key list. The split structure (and the tile
boundaries) only move the bf16 P rounding; the counter-check `splits_1` stays at 0-0.14 of tol on every bench shape,
so the stage does not have to reproduce the backend's split count (`decode_num_splits` stays in params.py, tested).

## Numeric switches (and their counter-checks)

| switch | values | what it changes |
|---|---|---|
| `p_fmt` | bf16 / fp32 | P rounded to bf16 for P.V (the native partial kernel) |
| `swa_fmt` | e4m3fnuz / e4m3 | the window record's fp8 flavour (writer = reader) |
| `nan_keys_zero` | true / false | NaN key elements (e4m3fnuz 0x80 / bf16 NaN) read as 0 |
| `allreduce.round` | rne / trunc | the all-reduce's bf16 rounding |
| `act_quant.eps`, `q_quant.eps` | floats | amax floors of the dynamic fp8 quants |

The counter-checks (flip a switch, native vs ref64 must exceed tol) are run on the synthetic bench
(`op_model.py`); the results are recorded in `provenance.json` `verified_on`.

## Code structure

`stage_sparse_latent_attn(ctx, io, *, tid, bid, n_blocks, port_x, port_positions, port_out, w_*, c_*, ws, flags)`;
every phase is a grid-stride loop (any `n_blocks >= 1`, at most `MAX_BLOCKS`). Phases are separated by
`_flag_barrier` in the stage scratch: every wave drains its stores, ONE thread per block writes the XCD's L2 back
(agent release) and posts the block's epoch flag (`ctx.seq`), block 0 gathers the flags (a thread per block) and
posts the phase's go flag, one thread per block polls it and invalidates (agent acquire) before a CTA barrier.
Nothing is cleared between launches; only `ctx.seq` / `ctx.deadline` / `ctx.region` are used, so the barrier
works under Fuse's layer `Ctx` exactly as under `StandaloneCtx` (no grid-sync hardware, no extra launch).

1. P0 projections, one row space (bf16 compressor / index-weight rows first, then the fp8 qkv rows; odd rounds walk
   the waves backwards so the per-wave bytes even out): `qkv` fp8 GEMV (act quant per 128 = 16 lanes x 8, aiter
   block order), the compressor projections (bf16 weights, fp32 out), the indexer head weights (bf16 out).
2. P1: blocks 0..2 run the tasks (kv RMSNorm / RoPE / window record at `p`; compressor state rows; at a group end
   the pooled compressed record and index key); the other blocks run `wq_b` (+ the indexer's `wq_b`) over the fp8
   q latent each wave re-quantises itself (2 rows per wave step, `QB_ROWS`); the grid top-k histograms are zeroed.
3. (indexer, more than `index_topk` entries) P2 scores on the **fp8 MFMA** (`v_mfma_f32_16x16x32_fp8_fp8`, the key
   bytes are read as e4m3fnuz = `key_read_fmt`, the q as UE8M0-scaled fnuz bytes in LDS; 16 entries x 16 heads per
   step, heads summed across a 16-lane row; a NaN byte scores 0) -> order-preserving u32 keys; each block adds the
   histogram of the keys' top 11 bits to the grid's.
4. top-k: `n_ent <= LDS_KEYS` (11264): one block stages the keys in LDS and runs the radix select (11 / 11 / 10
   bits, run-length aggregated LDS atomics, the cut bin by a block scan) and the index-order compaction; larger:
   every block takes a contiguous entry chunk (staged in LDS) for the 2nd / 3rd digit (grid histograms, a barrier
   each), per-block counts above / at the threshold, a barrier, and every block writes its entries at its offset.
   Both keep every key above the threshold and the lowest-index keys equal to it, ascending.
5. attention, task = (split, head group of 16), the split's slice of the key list (window rows then the
   compressed / selected entries) in TILE-key tiles: the first tile's records are loaded before the q heads are
   normed / roped into LDS; records decoded into LDS (bf16-exact); `S^T = K . Q^T` and `O^T += V^T . P` on the
   **bf16 MFMA** (`16x16x16`; fp32 P as an exact 3-part bf16 split); running max / sum per head. Partials (m, l,
   acc) to the scratch, an arrival counter per head group; with a block per task every split block then merges a
   slice of the group (splits + sink, inverse RoPE, bf16), else the last arrival merges all.
6. o_a (the attention output staged in LDS as bf16; the first `OA_PREF` rows' weights loaded before the attention
   barrier), o_b (act quant of z; the first `OB_PREF` rows' weights loaded before the o_a barrier) -> the bf16
   partial. `mk_stage.run` then all-reduces the partials (`AR`, mk_runtime's IPC all-reduce).

Tuning constants (in the device file, not in the parameter block; no model dependence): `TOPK_UNROLL` 16,
`RADIX` (21, 11) (10, 11) (0, 10), `GEMV_ROWS` 1, `QB_ROWS` 2, `OA_PREF` 2, `OB_PREF` 4, `COMBINE_CHUNK` 8,
`IQ_BATCH` 8, `AR_BLOCKS`-free (the all-reduce stays the launcher's: folding it into the launch measured no gain --
the time is the ranks' skew). Every one is a pure scheduling choice (row order, prefetch depth, unroll), never a
numerics change, and each is correct for any `n_blocks`.

The stage writes the window record, the state rows and (group end) the compressed record and index key, before
reading them (each call writes its own slots first, as `kv_write_skip` describes).

## Resources (gfx942, DSv4 TP4 fill, 304 blocks)

VGPR ~300-340 (AGPR-backed; the attention task and the scores), SGPR spill 150-230 (to VGPR lanes), LDS 54080 B,
scratch (private) 0 B. Stage scratch: `ws` ~1.1 MB + 4 B per compressed entry, `flags` 10 x 8 KB.

## Performance (real stage task, TP4 MI300X, `unittest.py --benchmark`)

First gate PASS (before the rework): 0.370x of native (0.472 / 0.584 / 0.726 ms at ctx 1024 / 20480 / 131072). After
the rework: **1.350x** geomean (0.132 / 0.173 / 0.189 ms vs native 0.206 / 0.220 / 0.234 ms, the real stage gate; see
`provenance.json` `verified_on` and the development log `/mkattn/perf/log.md`).

## Known limitations

- Width 1 only; the fixed per-thread layouts above (head_dim 512, rope 64, index_dim 128).
- Up to 9 flag barriers at long contexts (indexer path), 4 at short ones; the barrier needs co-resident blocks.
- The parallel combine needs a block per attention task (`n_blocks >= SPLITS * NHG`); with fewer blocks the last
  arrival merges the whole head group (the code path the 1- / 7-block gate legs take).
- The indexer's selection stays in the stage scratch: the parent-supplied `topk_indices_buffer` is not written.
- `slot_args` returns the weights; the caches, block tables and scratch must come from the skeleton.
- gfx942 only.
