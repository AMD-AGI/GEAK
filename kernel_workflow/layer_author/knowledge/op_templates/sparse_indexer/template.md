# op template `sparse_indexer`

The decode **indexer** of a sparse-attention layer as a fused-stage device function: score every cached candidate
(a position, or a block of positions) of each decode row against the row's index query, and select the top-k as
an **index set** (int32 logical positions / block ids, canonical order: selected ascending, `-1` padding last), with
the current token's index-key cache write optionally folded in. Version 1 (2026-11-17). Files:
`stage_sparse_indexer.py` (device function + standalone launcher), `mk_stage.py` (host launcher, `slot_args`),
`params.py` (op_spec + op_params -> parameter block, skeleton ports, estimate incl. the stage scratch),
`op_model.py` (the bench `template_gate.py` verifies it on), `tests/test_params.py`, `provenance.json`.

The attention over the selected entries is not here: it is `mla_decode` with `kv_select = "index_list"` (DSA / GLM)
or `decode_attention` with `kv_select = "block_list"` (MiniMax); this stage's index output is their hand-off input.

## Does it fit this stage?

| Fits | Does not fit (params.derive says why) |
|---|---|
| input `q [rows, heads, dim]` (bf16 or the arch's fp8: e4m3fnuz on gfx942, e4m3 on gfx950), = the cache format | q and k in different formats, an fp8 that is not the arch's, `dim * esize` not a multiple of 64 bytes |
| `score = "relu_weighted_sum"`: `s_p = sum_h w[r,h] relu(kscale_p q_h . k_p)`, fp32 `w [rows, heads]` input (any q scale / softmax scale folded in by the backend), one selection per row | weights in another format, a scale the backend applies after the head sum that is not a power of two folded into `w` |
| `score = "block_max"`: `s_{h,b} = max_{p in b, p < L} q_h . k_p` per head, one selection per head (`[rows, heads, k]` output; `[rows, k]` with one head per rank) | block_max with a per-token k scale, token granularity |
| `granularity` token, or blocks of 4 / 8 / a power of two x 16 positions (relu: the block max of the token scores) | other block sizes |
| forced candidates: the first `force_first`, the last `force_local` (always selected) | `force_first + force_local > topk` |
| `topk` 1 .. 4096, = the index output's last dim; an optional fp32 scores output of the same shape | rounded (bf16) logits (`score_fmt`), more than one int32 / fp32 output |
| a paged index-key cache (`block_table`, `seq_lens` incl. the current token): `k_layout "shuffle16"` (per page of `cache_block` tokens `[cb/16][D/16][16 tok][16 B]` fp8 then `cb` fp32 scales) or `"flat"` (`[cb][D]` fp8 then the scales), `k_strides {page}` bytes; or `"rows"` (bf16 `[pages][cb][D]`, `k_strides {page, pos}` elements, no scale) | an fp8 rows cache without scales, per-block (not per-token) scales, `cache_block` not a multiple of 16, a compressed (DSv4 `compress_ratio > 1`) cache |
| `kv_write "none"` (the cache already holds the current token) or `"fold"`: the stage quantises `k_new [rows, dim]` (fp32 / bf16; `k_quant "ue8m0"`: fp8 + power-of-two scale, `FP8_MAX`; `"cast"`: bf16 RNE) and writes it at `slot_mapping[r]` (none for `-1`), dim 64 or 128 | a fold of another quantiser, dim other than 64 / 128 with a fold, a tp > 1 stage, any layer weight (the q / w / k projections are other stages) |
| 64 .. 512 threads per block (a multiple of 64 dividing 2048) | more than 512 threads |

## Speculative verify (q_per_req, phase C)

A chain target_verify step (R requests x Q query rows, T = R x Q, request-major) runs on this template with
`kv_write = "none"` (the step's index keys are in the cache before the indexer). `derive(..., width=T,
q_per_req=Q)` accepts it (Q divides T; Q is not a parameter) and refuses `kv_write = "fold"` (row (r, j) would score
the keys of positions P_r .. P_r + j - 1 that other rows' score tasks write in the same launch, unordered).
`mk_stage.run` / `slot_args` read Q off the KV handle (`kv.q_per_req`; absent = decode, unchanged) and expand the
step into T rows: length `P_r + j + 1` (SGLang prefix `seq_lens` with `verify_seq_lens` on the handle, vLLM
`P_r + Q`) and request r's block-table row (a `[T, BT_STRIDE]` buffer), by device gathers into buffers allocated
once per (device, T, Q). The device code is unchanged. The backend's own verify path (SGLang `verify_topk_idx`,
vLLM next_n > 1) is not modelled beyond "each row a decode selection at its position": **not GPU-validated**.

## Parameters

Shapes and names come from `op_spec`: `N_HEADS`, `HEAD_DIM` (q), `TOPK` (the index output's last dim), `H_SEL`
(1, or `N_HEADS` for block_max), `IDX_3D`, the port names (`Q_PORT`, `W_PORT`, `KN_PORT`, `IDX_PORT`, `SC_PORT`, by
name `q / index_q / ...`, `weights / index_weights / ...`, `k_new / index_k / ...`, else by shape / dtype), port
kinds (hand-off or layer input / output, from the skeleton), `CACHE_KEY` (op_spec `cache`: the indexer cache on a
several-cache KV handle), `THREADS`.

`REQUIRED` op_params (backend facts, no defaults): `granularity`, `block_size`, `score`, `topk`, `force_first`,
`force_local`, `q_fmt`, `k_fmt`, `k_scale`, `k_layout`, `cache_block`, `bt_stride`, `k_strides`, `max_len`,
`kv_write`; `CONDITIONAL_REQUIRED = {"kv_write": {"fold": ["k_quant", "fp8_max"]}}`; `OPTIONAL = ("score_fmt",)`
(`OFF_VALUES {"SCORE_FMT": [""]}`: fp32 logits, what every backend read does).

| op_params | GLM-5.1 on vLLM ROCm (gfx942, VLLM_ROCM_USE_AITER=1) | MiniMax-M3 on vLLM AMD Path A |
|---|---|---|
| granularity / block_size | token / 1 (logits per token, notes/i1_vllm_glm.md C) | block / 128 (`sparse_block_size`, i1_vllm_minimax.md 0, C) |
| score | relu_weighted_sum: `relu(k_scale * fp8dot) * w'`, head sum (gluon `pa_mqa_logits.py:997-1088`, torch ref `ops/rocm_aiter_mla_sparse.py:441-485`) | block_max: max over the block's valid positions of the fp32 dot (`amd/ops/index_topk.py` L410-513) |
| topk | 2048 (`attention.py:65`) | 16 (`sparse_topk_blocks`) |
| force_first / force_local | 0 / 0 (`ops/rocm_aiter_mla_sparse.py:1393-1421`) | 0 / 1 (`sparse_init_block 0`, `sparse_local_block 1`, `amd/model.py` L796-797) |
| q_fmt = k_fmt | fp8_e4m3fnuz (`kernels.py:25-27`) | bf16 (Path A/B index cache, `common/indexer.py` L118-131) |
| k_scale | fp32_per_token (`kernels.py:584-587`) | "" (no scale, `index_topk.py` L407-408) |
| k_layout / cache_block / k_strides | shuffle16 / 16 / page 2112 B (`kernels.py:98-119`, `gluon/pa_mqa_logits.py:916-932`, `deepseek_v2.py:653-656`) | rows / 128 / `{page 16384, pos 128}` (`sparse_pa.py` L300-317) |
| bt_stride | `block_table.stride(0)` | `block_table.stride(0)` |
| max_len | `max_model_len` (the logits buffer width, `ops/rocm_aiter_mla_sparse.py:829-831`) | `max_model_len` |
| kv_write | the indexer K is written by `fused_norm_rope` before the indexer (`kernels.py:409-515`): "none" when that stays a separate stage, "fold" when the stage takes the write | none (written by the fused qk-norm/rope insert, `amd/model.py` L1180-1202) |
| k_quant / fp8_max | ue8m0 / 224 (`kernels.py:64-75`, `:25-27`) | — |
| heads per rank | 32, replicated on every TP rank (`attention.py:71-86`) | 1 at TP4 (index heads sharded like the kv heads, `linear.py` L1404-1431) |

The head weights `w'` the GLM backend feeds are `((w_bf16 * q_scale) * 128^-0.5) * 32^-0.5` in fp32 (`kernels.py:956-966`);
that is the stage's `weights` input. The selected indices are **logical** (positions / block ids within the row),
not physical slots (`ops/rocm_aiter_mla_sparse.py:1423`, `index_topk.py` L771-780).

## The judgment (task book I2.4) and its tolerance

The index output is an index set: `ref_stage_lib.index_set_violations` (`numerics["index_set"]`), err = the count
of offending places, pass at 0. The float64 reference (`op_model.ref64`) is, per selection, `[3, N]`: the float64
score of every candidate from the **same stored bytes** (fp8 values decoded exactly times the stored fp32 scale;
the folded token from the bits the fold writes), the band `b`, the forced flag. A selection passes when it is in
canonical order, distinct, in range, has `min(k, candidates)` entries, contains every forced candidate, and
`min_{j in S, unforced}(s_j + b_j) >= max_{i notin S, unforced}(s_i - b_i)`: two candidates may trade places only
when their scores are within their bands (a near tie) or equal (an exact tie, either order).

Band derivation: `b_p = c * u32 * A_p`, `A_p = sum_h |w_h| kscale_p sum_d |q_hd k_pd|` (relu_weighted_sum; relu is
1-Lipschitz) or `sum_d |q_hd k_pd|` (block_max); a block candidate takes the max over its positions (`|max(x+e) -
max(x)| <= max|e|`). `c = 8 sqrt(D) + H + 2` (relu) / `8 sqrt(D) + 2`: the fp32 dot of D exact products (fp8 x fp8 and
bf16 x bf16 fit an fp32 mantissa) in any summation order -- the sqrt(D) random-sum form of `ref_stage_lib.dot` at 8
standard deviations on the L1 magnitude (itself >= the L2 one) --, the fp32 head sum at its worst case (H), the
scale and weight multiplies (2). GLM: c = 124.5, dsv4-like 156.5, MiniMax 92.5. Every native on the bench lands at
0 violations; the framework's own GLM logits (aiter) are within 0.0014 of a band of the float64 score.

The optional scores output is judged by `index_set_scores_err` (`numerics["index_set_scores"] = {"of": <index
output>}`): max over the selected unforced places of `|s - s64| / (|s64| + RMS)`, at `tol = 2 x [dot(D) x
sqrt(2 ln(2k)) + 2 u32 + dot(H)]` (the tail factor: the error is a maximum over k places); GLM 6.4e-6, MiniMax-like
3.6e-6. A forced place reports `+inf` (the selection knows it is forced, not its score; skipped by the judgment;
MiniMax's backend writes a sentinel there too). The folded cache write is exact (`max_abs 0`): the reference
rebuilds the stored bytes with the same exact operations.

## Negative controls (all must FAIL; how they were run)

| control | where | result |
|---|---|---|
| a non-tied element swapped (the highest-scored selected place for the best unselected one outside both bands) | L1 `$SCR/sparse_indexer/check_op_model.py` (`swap`) on every shape / context where some row has more candidates than k | CAUGHT everywhere applicable |
| a forced block dropped (the native without forcing) | L1 (`drop_forced`) on the forced shapes | CAUGHT |
| the scores output scaled x (1 + 10 tol) | L1 (`scaled`); the gate smoke's own wrong candidate scales every float output x (1 + 4 tol) and shifts the indices by one | CAUGHT; smoke `wrong: FAIL` on every shape |
| a numeric switch flipped: k scale ignored, relu dropped, the other packed layout (`no_scale`, `no_relu`, `layout`) | L1 | CAUGHT where applicable (n/a only when every candidate is selected: no switch can change the set) |
| hollow device function | gate `hollow` leg | FAIL on every shape |
| the fold's cache write undone | gate `kv_skip` leg + smoke `skip_kv` (fold shapes) | FAIL |
| a stage scoring the current token from the stale cache slot | the bench writes NaN bytes into a folding row's slot (`op_model._poison_slots`) | a stale read would score NaN there (checked in L1 `no_fold`, reported only: it moves one candidate) |

## Shape of the code

One grid-stride task loop; a task waits only on lower task indices (correct for any `n_blocks >= 1`); stage scratch
and completion flags as in docs/skeleton.md 3.1a (no grid barrier):

1. **score** tasks `(row, chunk)`: `CT` (256 for token / small blocks) positions; 16-position groups as MFMAs `S^T =
   K . Q^T` (fp8 16x16x32 or bf16 16x16x16; lane quarter `q` loads 16-byte pieces `q, q+4, ..` of its position's key
   row, the query operands in the same dim order), relu-weighted head sums over a 16-lane DPP row, block maxima over
   lane quarters and groups; each candidate's order-preserving u32 **key** (forced: 0xFFFFFFFF, past N: 0) goes to
   the scratch `idx_keys`, then the task's flag. Fold: wave 0 quantises `k_new` into LDS (amax via DPP, fp32 divide,
   power-of-two ceiling from the bits, `cvt_pk_fp8_f32`), the chunk holding `L - 1` stores it at the slot, the
   group holding `L - 1` takes its key operand / scale from LDS.
2. **filter** tasks `(row, g)` (one selection per row, `max_len` over `FSPAN = 8192` candidates, `2 k <= FSPAN`):
   for a row longer than FSPAN, the top-k of candidates `g FSPAN ..` (staged in LDS), in index order, into the
   scratch lists `idx_lkeys / idx_lidx`.
3. **select** tasks (per row, or per head over every row): wait for the row's score (or filter) flags, polled in
   parallel by the CTA; a row of at most k candidates is copied with `-1` padding; otherwise a radix select (11 / 11
   / 10-bit histograms in LDS, the bin of the r-th largest key by a block scan) finds the k-th key `T` and how many
   keys equal to it are taken (the lowest indices); one compaction pass in index order (block scans) writes every key
   `> T` and the first `need` keys `== T` at place `#gt_before + min(#eq_before, need)` -- ascending by construction.
   The task publishes its output tile once.

## Resources

| | |
|---|---|
| VGPRs (gfx942 ISA, 256 threads) | measured (FlyDSL ISA dump, `$SCR/sparse_indexer/isa_final/`): GLM 208, dsv4-like 201, blockmax_h4 150, MiniMax 125, relu_bf16 109; no scratch spill; estimate `192 + 16-head blocks x (2 MFMA steps + 8)` (224 / 256 / 208 / 208 / 208) |
| LDS | 8 KB histogram + scans + the folded key + 32 KB for the keys of a selection staged in LDS: 41008 B (41152 with a fold), = the ISA's group segment |
| stage scratch | `idx_keys` u32 `WIDTH * H_SEL * MAXC`, `idx_flags` u64 per score / filter task, (filter) `idx_lkeys` / `idx_lidx` `WIDTH * NFG * TOPK`; GLM w1 at max_len 131200: 0.81 MB |
| tasks | GLM w1: 513 score + 17 filter + 1 select; MiniMax w1: 257 + 1 |

## Speed (MI300X gfx942, same bench inputs)

Framework native: GLM = aiter `deepgemm_fp8_paged_mqa_logits` + vLLM `torch.ops._C.top_k_per_row_decode`
(`vllm::topKPerRowDecode`, the gfx942 + AITER decode path); MiniMax = vLLM `minimax_m3_index_decode` (Path A Triton:
`_decode_index_score_kernel` + `_decode_topk_fused_kernel`). Script `$SCR/sparse_indexer/native_bench.py`; both
frameworks' selections were also judged against this template's reference: 0 violations at every context.

Kernel time (rocprofv3 kernel trace, median of 30 calls each after a 512 MiB L2 / MALL flush, `$SCR/logs/i2_kernel_prof.txt`;
the template is one kernel, the native the sum of its two):

| shape | ctx 1024 | ctx 20480 | ctx 131072 |
|---|---|---|---|
| GLM template / native (us) | 14.6 / 10.4 (5.1 + 5.3) | 48.8 / 31.2 (5.7 + 25.5) | 89.6 / 95.4 (12.6 + 82.8) |
| MiniMax template / native (us) | 12.0 / 10.6 (5.3 + 5.3) | 21.4 / 11.0 (5.7 + 5.3) | 30.7 / 24.4 (19.1 + 5.3) |

CUDA-graph replay of one call (launch included, `$SCR/logs/i2_native_bench_v4.txt`): GLM 23.8 / 55.3 / 95.5 us vs
16.1 / 42.0 / 104.6; MiniMax 22.4 / 31.2 / 41.1 vs 18.1 / 19.6 / 37.5. `perf/kernel_time.py` on the gate's GLM / MiniMax
tasks (`$SCR/perf/<shape>/kernel_time.json`): `mk_sparse_indexer` 9.9 / 43.9 / 82.1 us and 9.0 / 19.0 / 20.3 us.

At 131072 GLM is on par (0.94x the native's kernel time); elsewhere the template is 1.1-2x slower: one CTA runs a
selection (radix passes + compaction, each a few global round trips and CTA barriers), ~10-15 us of serial latency
that the framework's dedicated top-k kernels (`topKPerRowDecode` with 512 threads, the fused Triton top-k) do not
pay at small sizes. The template_gate speedups (vs the bench's torch native, not a deployed kernel) are in
`provenance.json`.

## Known limits

- A selection runs in one CTA (two levels above FSPAN candidates): its passes are latency bound; short and medium
  contexts pay ~10-15 us of serial latency and are 1.1-2x slower than the framework's indexer (see Speed). Optimise
  there (a wider select CTA, fewer passes) before relying on the template for short contexts.
- `k_layout` covers the packed fp8 + per-token-scale pages (shuffled 16 or flat) and bf16 rows; DSv4's compressed
  indexer cache (`compress_ratio 4`), MXFP8 / ue8m0-packed scales (CUDA SM100) and an fp8 rows cache without a scale
  (MiniMax Path C, gfx950) are not in this version.
- The candidate scores of a selection are kept as fp32 only through their order-preserving keys; a forced place's
  score is reported as +inf.
- tp 1 stages only (each rank computes its own selection: GLM replicates the index heads, MiniMax shards them).
- `CACHE_KEY` (several caches on one KV handle) follows `cases_vllm.MultiKV` (`bufs` / `tables` / `slots`); it is not
  exercised by the bench (one cache per task).

## Verification

- L1 CPU (`$SCR/sparse_indexer/check_op_model.py`, all shapes, all contexts incl. 131072, 2 seeds): native 0
  violations, scores <= 0.15 tol, fold cache bit-exact; counter-proofs above. `L1: PASS`.
- `tests/test_params.py` (47), `scripts/tests/test_template_cases_index_sets.py` (5).
- `template_gate.py shapes`: ok, 4 foreign shapes. `check` (GPUs 0-1): **TEMPLATE_GATE: PASS**,
  `$SCR/gate/run4/template_gate.json`: every shape shape / static / oracle / resources ok, run PASS, hollow FAIL,
  kv_skip FAIL (the two fold shapes), blocks 1 / 7 / 304 PASS, io PASS; smoke native in band, wrong FAIL, skip_kv FAIL.
- GPU negative controls through the stage harness (`$SCR/sparse_indexer/negative_controls.py --root $SCR/gate/run4`,
  `$SCR/gate/run4/negative_controls.json`): the plain template PASS, swap / scaled / drop_forced FAIL on every shape
  they apply to (their wrappers also break graph capture; the eager cases already fail on the perturbation).
- A scratch-reuse bug found by the gate (run3: keys of segments past a row's end are stale from an earlier call) is
  covered by masking keys past the selection size; reproduced and checked by reversed context orders
  (`$SCR/sparse_indexer/try_kernel.py --ctx 2500,700`).
