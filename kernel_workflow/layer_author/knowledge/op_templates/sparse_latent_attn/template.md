# op template `sparse_latent_attn`

One decode step of **low-rank (latent) sparse attention** -- the DeepSeek-V4-style attention module that has no
fused qkv / o_proj -- as ONE device function for one slot of a fused layer kernel: the fused q-lora | kv
projection, q / kv RMSNorm, RoPE, the sliding-window latent cache write (packed fp8 records), optionally a KV
**compressor** (fp32 state rows, softmax pooling every `compress_ratio` tokens into a compressed cache) and an
**indexer** (its own q projection, compressor and fp8 key cache; scores every compressed entry and keeps the
top-k), the split-K decode attention over the window rows and the compressed / selected entries with a per-head
sink (K = V = the latent row), the inverse RoPE, the grouped low-rank output projection `o_a` / `o_b`; the tensor-
parallel all-reduce is the launcher's (as in `linear`). Version 1 (2026-11-30), including the same-day performance rework
(MFMA attention and indexer scores, a cheaper phase barrier, a grid-wide top-k; see Code structure and Performance),
the multi-batch change (2026-12-03): decode width R > 1, R requests with their own positions / contexts and
block-table rows (see Width > 1), and chain speculative verify (2026-12-03, phase C): Q > 1 token rows per request
(see Verify).

Files: `stage_sparse_latent_attn.py` (device function + standalone launcher), `mk_stage.py` (host launcher,
`slot_args`), `params.py` (op_spec + op_params -> parameter block, estimate), `op_model.py` (synthetic bench),
`tests/test_params.py`, `tests/test_mt_template_compile.py` (FlyDSL compile-only builds at widths 1 / 4, mk_stage.run host
path), `tests/test_mt_template_op_model.py` (the width-R bench on CPU), `tests/test_mt_ctemplates_verify_compile.py` /
`tests/test_mt_ctemplates_verify_op_model.py` (verify: compile-only W 7 / 28, the verify bench on CPU), `provenance.json`.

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
| decode width 1 .. 64 (`MAX_WIDTH`): R decode requests, one row each, every request at its own position (`positions[r]`) with its own block-table row in every cache; `positions` int64 `[w]`, x / out bf16 `[w, hidden]`, hidden % 512 == 0 | tree / ragged verify (topk > 1, a per-request Q), draft / prefill / extend steps, width > 64 |
| `head_dim` 512 = 448 nope + 64 rope (GPT-J interleaved), `QUANT_BLOCK` 64, `n_heads` per rank a multiple of 16, `q_lora_rank` % 512 == 0, o_a / o_b K multiples of 512 | other head / rope dims |
| fp8 e4m3fnuz block-scaled (128 x 128) GEMM weights; `qkv` / `o_b` B-preshuffled (16 x 16) or row-major; padded row strides (`w_row_strides`) | other weight formats, MXFP4 |
| window record in e4m3fnuz (gfx942 writer, max 224) **or OCP e4m3** (448); compressed record / index key OCP e4m3 448 (index key read back as e4m3fnuz, a maxNum relu) | bf16 / fp16 records |
| caches addressed through int32 block tables (row r for decode row r; at width > 1 tables `[>= R, n]` with a row stride per table, built into the kernel) with runtime page strides | a different page layout, SGLang's `req_pool_indices` row indirection |
| tp >= 1 (`op_spec.tp`; all-reduce rounded `rne` / `trunc`) | |
| gfx942 | gfx950 (fp8 converts produce OCP there: refused, untested) |
| | **SGLang 5d9c gfx942 caches** (op_params `kv_layout` one of `SGLANG_LAYOUTS`; any `kv_layout` other than `packed_fp8_ds_mla` is refused before the key check): bf16 unified K = V rows, one tensor for the window ring (`req_pool_indices` x ring) and the compressed rows, RAW compressor state rows (ape added at pooling), a bf16-stored compressor projection, Hadamard + e4m3fnuz index keys with an fp32 max(1e-4, amax) / 224 scale in a 16 x 16 preshuffled page, a Hadamard + OCP index q with the scale folded into the head weights, the q latent stored bf16 then quantised by each head GEMM, separate bf16 (q / k) and fp32 (compressor / indexer / inverse) rope tables, a bf16 wo_a without scale, the sink as the rank's slice (reasons (1)-(10) of `params.SGLANG_REASONS`, sources under `sglang_5d9c956f8e/python/sglang`: M = `srt/models/deepseek_v4.py`, B = `srt/layers/attention/deepseek_v4_backend_hip_radix.py`, POOL = `srt/mem_cache/deepseek_v4_memory_pool.py`, CMP = `srt/layers/attention/dsv4/compressor.py`, C4K / C128K / FNR = `kernels/jit/csrc/deepseek_v4/{c4_v2,c128_v2,fused_norm_rope_v2}.cuh`, QIDX = `kernels/aot/csrc/elementwise/dsv4_norm_rope.cu`; kernel changes, not parameters; the split rule / BLOCK_K 16 alone is a numerics choice inside tol). The SGLang stage is drafted template-less (recipe `attn_sparse_latent_sgl`, reference `attn_stage_sgl` of the layer-contract example `examples/sglang/ref_family_sglang_5d9c956f8e.py`) |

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

From op_spec: `WIDTH` (the first width; one filled copy serves every width, the device function and launcher take
`width`), `HIDDEN`, the port names (int64 `[w]` = positions, bf16 `[w, H]` = x, the one output),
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

## Width > 1 (multi-batch decode, R requests)

`derive` accepts widths 1 .. `MAX_WIDTH` (64) with the same parameters apart from `WIDTH` (a multi-token step: see
Verify below). The device
function `stage_sparse_latent_attn(..., width=WIDTH, bt_row_strides=None)` builds per width:

- width 1: exactly the code of before (no row loop, row-0 addresses): the width-1 LLVM IR and ISA of all four
  bench shapes are byte-identical to the pre-change template (compile-only builds, gfx942).
- width R > 1: an `scf.for` over the rows runs the whole phase sequence for row 0, then row 1, ... with row r's
  x / out / position and row r of every block table (`bt_row_strides`: `BT_ARGS` -> row stride in int32
  elements, a Python int or an IR value; `mk_stage` passes each table's `stride(0)`, the standalone launcher builds
  them in, one build per (width, blocks, strides)). The rows share `ws` (a block starts row r + 1 only after row
  r's last barrier, which every block has passed); each row has its own flags / arrival-counter region
  (`flags_bytes(width)` = width x 80 KB), so a barrier epoch or counter is never reused inside a launch. A
  width-R launch must not share its flags with a launch of another width (`mk_stage` keys the scratch by width;
  a fused skeleton must do the same). Inside the row loop the thread / block indices are re-derived through an
  opaque zero (the position's high word) so LLVM does not hoist the lane address arithmetic out of the loop
  (without it: 512 VGPRs + 1.5 KB scratch spill on the DSv4 shape; with it 333 VGPRs, no spill).
- **Performance**: the rows are serial: R x (the width-1 phase sequence, up to 9 barriers each) and **the weights
  are re-read once per row** (no GEMV batching over rows). Expect ~R x the width-1 time; batching the projections
  / o_a / o_b over the rows is the obvious next step once the serial version is validated on the GPU.
- Every row must be a real request: a padded row (CUDA-graph padding) writes its window record / state rows through
  its table row like any other.
- The synthetic bench runs widths [1, 4]: a width-R case puts request r at `row_contexts(ctx, R)` = `ctx - 13 r`
  (rows on both sides of the indexer threshold at ctx 2052) with its own pages behind row r of every `[R, n]`
  table (`op_model.KVRows`); ref64 / native are the width-1 ones per row. On CPU the native matches ref64 on every
  row (<= 0.16 tol) and the same rows computed on row 0's caches miss by 5.9-9.4 tol
  (`tests/test_mt_template_op_model.py`). **Not yet run on a GPU** (see provenance `known_limits`).

## Verify (chain speculative verify, Q tokens per request)

A `target_verify` step of R requests x Q tokens is `width` T = R x Q token rows, request-major (`derive(...,
width=T, q_per_req=Q)` or an op_spec `phase` / `regime` `target_verify` with `q_per_req`; refused when Q does not
divide T, for draft / prefill / extend phases, and in an op_spec case list for a decode case with Q != 1). Q is a
**launch argument**, not a filled parameter: the device function and the launcher take `q_per_req` (default 1),
`mk_stage.run` reads it off the step's KV handle (`kv.q_per_req`, e.g. `cases_sglang_mt.VerifyKV`; absent = a decode
step), so the decode and verify launches share one filled copy (`stage_templates.match` checks the parameters are
equal for every decode width and verify case).

- Token row i is token i % Q of request i // Q: it reads **row i // Q of every block table** (`[>= R, n]`, one row
  per request) and its own `positions[i]` (P_r + i % Q), x / out row i and its own flags region (a region per token
  row: `flags_bytes(T)`).
- The rows run in order (the phase-A row loop), so token j's cache writes (window record at its position,
  compressor state rows, a compressed entry / index key closing at its position) are complete and visible before
  token j + 1 of the same request starts: every verify row computes exactly one decode step at its position after
  the steps before it. That is the causal attention of the verify block, the per-token compressor / indexer state
  included. Nothing reads a slot another row of the launch is still writing.
- Q = 1 emits the decode code unchanged (width 1 / 4 ISA identical to the phase-B template on all four bench shapes,
  checked once against the previous commit; `q_per_req=1` passed explicitly = not passed, tested).
- Compile-only (gfx942, `COMPILE_ONLY=1`): W 7 (R 1 x Q 7) and W 28 (R 4 x Q 7) build on all four shapes without a
  private segment (`tests/test_mt_ctemplates_verify_compile.py`).
- Bench: `make_kv` / `make_inputs` / `flops` take `q_per_req` (`op_model.KVVerify`, contexts = the requests' lengths
  after the step); `ref64` runs a request's Q tokens as Q decode steps (each token reads the recomputed writes of the
  tokens before it in a working copy of the caches), the native does the same with the backend algorithm. On CPU
  they agree on every row (<= 0.1 tol; Q 3 / 6 / 7, across a compressor group end and an indexer key closed inside
  the block) and the rows computed "in parallel" on the pristine caches miss (`tests/test_mt_ctemplates_verify_op_model.py`).
- The backend's own verify path (vLLM `rocm_aiter_mla_sparse` with max_query_len Q; SGLang DSv4 `is_target_verify`
  branches: fused verify store, wo_a paths) is not modelled by this template's numerics beyond "Q decode steps":
  **not GPU-validated**; the Contract reference decides what the verify step computes.
- Performance: R x Q serial rows (Q x the decode cost per request).

## Resources (gfx942, DSv4 TP4 fill, 304 blocks)

VGPR ~300-340 (AGPR-backed; the attention task and the scores), SGPR spill 150-230 (to VGPR lanes), LDS 54080 B,
scratch (private) 0 B. Stage scratch: `ws` ~1.1 MB + 4 B per compressed entry, `flags` 10 x 8 KB (x width).

## Performance (real stage task, TP4 MI300X, `unittest.py --benchmark`)

First gate PASS (before the rework): 0.370x of native (0.472 / 0.584 / 0.726 ms at ctx 1024 / 20480 / 131072). After
the rework: **1.350x** geomean (0.132 / 0.173 / 0.189 ms vs native 0.206 / 0.220 / 0.234 ms, the real stage gate; see
`provenance.json` `verified_on` and the development log `/mkattn/perf/log.md`).

## Known limitations

- Decode and chain verify (Q token rows per request, run serially; tree / ragged verify refused); widths > 1 run the
  rows serially and re-read the weights per row (not GPU-validated yet); the fixed per-thread layouts above
  (head_dim 512, rope 64, index_dim 128).
- Up to 9 flag barriers at long contexts (indexer path), 4 at short ones; the barrier needs co-resident blocks.
- The parallel combine needs a block per attention task (`n_blocks >= SPLITS * NHG`); with fewer blocks the last
  arrival merges the whole head group (the code path the 1- / 7-block gate legs take).
- The indexer's selection stays in the stage scratch: the parent-supplied `topk_indices_buffer` is not written.
- `slot_args` returns the weights; the caches, block tables and scratch must come from the skeleton (at width > 1
  also `width`, `bt_row_strides` and a per-width `flags_bytes(width)` flags scratch; for a verify step also
  `q_per_req`).
- gfx942 only.
