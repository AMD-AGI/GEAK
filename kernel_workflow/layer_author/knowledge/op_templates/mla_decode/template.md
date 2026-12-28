# op template `mla_decode`

Absorbed multi-head latent attention decode (DeepSeek-V2/V3-style MLA, one query token per row) as a
fused-stage device function, with the current token's latent cache write folded in. Files:
`stage_mla_decode.py` (device function + standalone launcher), `mk_stage.py` (host launcher),
`params.py` (op_spec + op_params -> parameter block, skeleton ports, estimate), `op_model.py` (the
bench `template_gate.py` verifies it on), `tests/test_params.py`, `tests/test_kv_select.py`, `provenance.json`.

Version 3 adds the variant `kv_select = "index_list"` (sparse MLA, e.g. a DSA indexer's top-k): the stage
attends the positions an int32 index-list input names instead of `0 .. L - 1`; absent `kv_select` is the
contiguous walk of version 2, bit-identical.

## Does it fit this stage?

| Fits | Does not fit (params.derive says why) |
|---|---|
| inputs `q_nope [rows, heads, nope]`, `q_pe [rows, heads, rope]`, `kv_c [rows, latent]`, `k_pe [rows, rope]` (or `[rows, 1, rope]`), all bf16 hand-offs | a packed `q [rows, heads, nope + rope]` input (split it in the stage before), prefill, a multi-token verify block (`max_query_len > 1`; `derive(..., q_per_req=Q > 1)` refuses it: the fold-only cache write by the absorb task of head 0 is unordered with the other heads' attention tasks, so in-block positions would race, and the split count is the decode rule) |
| output `[rows, heads * v]` (`ABSORB_OUT = "in_kernel"`: the stage applies `W_UV`) or `[rows, heads, latent]` (`"separate"`: a following linear stage applies it) | an fp32 latent hand-off (the separate cut is only exact when the backend rounds `o_lat` to bf16) |
| a paged latent cache, one latent head per position, rope part a fixed offset after the latent part (`kv_strides {page, pos, rope_offset}`), bf16 or the arch's fp8 with a scalar `k_scale` | separate latent / rope planes, a shuffled page (gfx1250 `kv_shuffled`), per-block e8m0 / nvfp4 / `fp8_ds_mla` caches |
| the stage writes the current token into the cache itself (`kv_write = "fold"`, as every vLLM MLA backend does inside the layer) | `kv_write = "none"` (a cache another stage wrote) |
| bf16 `W_UK` `[heads, nope, latent]` / `W_UV` `[heads, latent, v]` of any strides (vLLM keeps them as permuted views of the dequantised kv_b_proj) | fp8 / mxfp4 batched-GEMM weights (`VLLM_ROCM_USE_AITER_FP8BMM / FP4BMM`) |
| a bf16 query into the attention (TRITON_MLA, also with an fp8 cache) | an fp8 query (`q_fmt` fp8: ROCM_AITER_MLA with an fp8 cache), DCP |
| sparse MLA (`kv_select = "index_list"`): one more input, int32 `[rows, N_SEL]` logical positions (the indexer stage's hand-off, canonical order, `-1` padding last, `N_SEL` a multiple of 16); the row attends its first `min(L, N_SEL)` entries (vLLM ROCM_AITER_MLA_SPARSE's per-token count) | an index list with physical slots instead of logical positions, a list per head, an fp8 query / `fp8_ds_mla` cache (DeepSeek-V3.2 fp8 sparse), more than one int32 input none of which is named `topk_indices` / `topk_idx` / `indices` / `index_list` / `idx` |
| latent, rope (and v with in_kernel) multiples of 64; latent a multiple of 64 x waves, at most 256 x waves (1024 at 256 threads) | anything else (every wave owns an equal latent span) |
| a tile of whole 16-position MFMA blocks (16, 32; 64 with an fp8 cache) whose round fits the 64 KB of LDS | a tile that is not a multiple of 16, or a round whose staged rows exceed the LDS (bf16 cache at tile 64) |
| 256 threads per block (any path); above 256 threads only the converted single-part path (fp8 / scaled cache read back to bf16, bf16 query and numerator) | a bf16-as-stored or three-part path above 256 threads (measured to spill there) |

The backend tables `knowledge/backends/vllm/TRITON_MLA.json` and `ROCM_AITER_MLA.json` (its decode is also
`AITER_TRITON_MLA`'s) resolve the op_params from deployment facts. TRITON_MLA resolves completely;
ROCM_AITER_MLA needs three measured inputs (`asm_tile`, `asm_p_fmt`, `asm_splits_max` / `asm_split_work`)
because its decode is a prebuilt asm kernel, and puts the fp8 cache out of scope.

## Parameters

Shapes and names come from `op_spec` (never from op_params): `N_HEADS`, `NOPE`, `ROPE`, `LATENT`, `V_DIM`,
`ABSORB_OUT` (the output's shape), the five port names (renamed into the source by `fill`), `WUK_PATH` /
`WUV_PATH` / `KSCALE_PATH` (from `op_spec.weights`, leaf `W_UK_T` / `W_UV` / `_k_scale`; the scale
falls back to `<W_UK_T's module>._k_scale`, where vLLM keeps it), `THREADS` (the skeleton's).

Version 3: `IDX_PORT` and `N_SEL` (the int32 index-list input and its `[rows, N_SEL]` shape) also come from
`op_spec`, only with `kv_select = "index_list"`; a contiguous stage with an int32 input is rejected.

`REQUIRED` op_params (backend facts, no defaults): `kv_write`, `kv_fmt`, `kv_scale`, `kv_read_fmt`,
`block_size`, `bt_stride`, `kv_strides`, `scale`, `tile`, `splits_max`, `split_work`, `q_lat_fmt`, `q_fmt`,
`p_fmt`, `o_lat_fmt`, `w_fmt`, `w_uk_strides`; plus `w_uv_strides` when the output is in_kernel
(`required_for(op_params, op_spec)`). `CONDITIONAL_REQUIRED = {"kv_write": {"fold": []}}` (fold's keys
are all in REQUIRED). An op_params `absorb_out`, when given, must agree with the output shape.
`OPTIONAL = ("kv_select",)`: absent = `"contiguous"` (`OFF_VALUES`, what every backend table written before
it states by omission); `"index_list"` needs no further op_params, so it is not in `CONDITIONAL_REQUIRED`.

| op_params | meaning | TRITON_MLA (source) |
|---|---|---|
| `kv_fmt` | cache element format | arch fp8 for an fp8 cache, else bf16 |
| `kv_scale` | `"div"`: stored = fmt(x / k_scale), read = stored * k_scale | `div` for fp8 |
| `kv_read_fmt` | rounding of a read-back element (after the scale) | `bf16` (`(k.to(f32) * ks).to(q.dtype)`) |
| `kv_strides` | `{page, pos, rope_offset}` in cache elements | `kv_cache.stride()[0:2]`, `kv_lora_rank * stride[2]` |
| `block_size`, `bt_stride` | positions per page, block-table row stride | `kv_cache.size(1)`, `block_table.stride(0)` |
| `scale` | softmax scale | `layer.impl.scale` |
| `tile` | positions per tile (running max over the tile) | 16 on ROCm |
| `splits_max`, `split_work` | split count: fixed `splits_max` (`split_work` 0), else `min(next_pow2(max(1, max_len // split_work)), splits_max)` | `2 * CUs`, 512 eager; 1, 0 under batch invariance or a full decode CUDA graph |
| `q_lat_fmt` | rounding of the absorbed query | bf16 (bmm output) |
| `q_fmt` | fp8 query into the attention | `""` (only value accepted) |
| `p_fmt` | rounding of the softmax numerator (denominator stays fp32) | bf16 |
| `o_lat_fmt` | rounding of the latent output before `W_UV` | bf16 (o is the query dtype) |
| `w_fmt` | `W_UK` / `W_UV` format | bf16 |
| `w_uk_strides`, `w_uv_strides` | `{head, nope, lat}`, `{head, lat, v}` element strides | `W_UK_T.stride()`, `W_UV.stride()` |
| `kv_select` (optional) | `"contiguous"` (absent): positions `0 .. L - 1`; `"index_list"`: the index-list entries | ROCM_AITER_MLA_SPARSE (GLM-5.1, DSA models on ROCm): `index_list`, with `split_work` 128 and `splits_max` = CUs (`_sparse_decode_max_split`: `min(next_pow2(max(1, min(max_seq_len, topk) // 128)), CUs)`); no table yet (`$SCR/notes/requests_I3a.md` R1) |

The index-list walk (version 3): the row's first `n = min(L, N_SEL)` entries in entry order (vLLM
`paged_kv_indptr = cumsum(min(seq_len, topk))`); entry `j` attends position `idx[r, j]` through
`block_table[r, idx // block_size]` (`triton_convert_req_index_to_global_index`); an entry outside `[0, L)`
(`-1` padding) attends nothing -- vLLM maps it to physical row 0 instead, which a canonical indexer output never
asks for inside the first `min(L, topk)` entries; the entry naming `L - 1` takes the current token from the
registers (the fold); splits, tiles and the split count are the contiguous rules with `n` entries in place of
`L` positions.

## The switches that decide whether this stage passes

Proven by L1 counter-proofs (`<dev>/template_dev_v2/mla_decode/check_op_model.py --gains 1,8`: the
switch flipped in the reference, native's error over tol; numbers are max err/tol over the bench):

- **the fold** (attend the current token from registers, rounded exactly as the cache stores and reads
  it): skipping it reads stale cache bytes, err/tol 28-309.
- **`kv_scale`** on an fp8 cache with a non-unit `k_scale`: err/tol ~50-70.
- **`scale`**: 2% off is err/tol 1.6-3.3 at bf16-numerator tolerances.
- **`w_uk_strides` / `w_uv_strides`**: the other layout's strides on the same storage, err/tol 44-195.
- **`kv_fmt` / `kv_strides` / `block_size`**: wrong values read wrong bytes (and the kv readback check
  fails on a wrong write).
- **`q_lat_fmt`**: only visible at sharp logits (query x8: err/tol 1.5-4.6); at the bench's natural
  scale it is 0.36-0.40 of tol.

- **`kv_select` / the index list** (version 3, `$SCR/I3/check_op_model.py`, indexer_dev_v2): entries shifted
  by one 99-152 x tol, the first `n` positions instead of the gathered ones 116-1006 x tol, `-1` entries read
  as position 0 (vLLM's row 0) 238 x tol on `fp8_idx64_sep_w2` (invisible on the GLM shape: no `-1` inside its
  walk), no fold at the selected current token 7.3 x tol (GLM) / 836 x tol.

Below the tolerance by construction (kept because the backend does them; they cost nothing):

- **`p_fmt` bf16, `o_lat_fmt` bf16, `kv_read_fmt` bf16** and, under a bf16 numerator, **`tile`** and the
  **split rule**: each moves the output by at most one bf16 rounding, and the tolerance holds a bf16
  rounding term for exactly that rounding (its input differs in fp32 vs fp64 between the stage and
  the reference), so no input can push the flip over tol. Under an fp8 numerator (bench shape
  `dsv3_tp4_fp8_pfp8_w3`) the tolerance holds an fp8 term and tile / splits / p_fmt are still below
  it (0.22-0.34). A wrong value of these keys therefore passes the gate: the backend tables must get
  them right from source.

Every split restarts its running max at `-inf` and its sum at 0 (Triton stage 1); within an attention
task the splits of its chunk are merged in-loop onto the larger max, and the finish task merges the
chunks the same way (mathematically the backend's stage-2 `exp(lse - max)` merge; fp32 association
differs only). Kernel-level counter-proofs (version 2, `<dev>/template_dev_v2/U3/negatives.py`: the
stage built with one switch of its parameter block flipped, against the unflipped reference):
`kv_scale` off 1503 x tol, `scale` x1.02 2.5 / 4.2 / 3.1 x tol, `q_lat_fmt` "" at query x8 1.17 / 1.07 x tol
(CAUGHT); `kv_read_fmt` "", `p_fmt` "", splits x2, tile 32: 0.11-0.44 x tol (below tol, as above). Version 3: the
split rule taken on `L` instead of `min(L, N_SEL)` is 0.10-0.20 x tol (below tol: a split-layout switch under a
bf16 numerator), so the gate cannot catch it; the code takes it on `min(L, N_SEL)` as aiter's sparse schedule.

## Shape of the code

Version 2 (U3, 2026-11-14). Three kinds of task in one grid-stride loop (`TASKS = N_HEADS + WIDTH * NG * NC
+ N_HEADS`), sharing a zero-initialised workspace `ws` that `mk_stage.py` allocates once per (device,
width) and every call leaves zero again (flags and counters are agent-scope atomics; data goes through
`sc1` stores / loads, drained before the flag that announces it). A task only waits for tasks of lower
index (a bounded spin, trap after 2 s), so any `n_blocks >= 1` is correct (gate legs blocks 1 / 7 / 304).

- **absorb**, task `h`: `io.wait` q_nope head `h`; `q_lat[r, h] = Q_LAT_FMT(q_nope . W_UK[h])` for every row
  into `ws` (fp32), then flag `h`. A thread owns 8 contiguous latent dims and every `NSUB`-th nope row;
  its `W_UK` rows go out 16 at a time as 16-byte loads (`AB_VEC`: latent stride 1; element loads
  otherwise), the subsets' partial sums are added through LDS in a fixed order. Task 0 also
  `io.wait_all`s kv_c / k_pe and stores the current tokens at their slots (`io.store`; nothing for slot < 0).
- **attention**, task (row `r`, head group `g`, chunk `c`): `HG` heads (largest divisor of `N_HEADS` up to
  16 = the MFMA's columns) read the latent cache **once** for all of them; `NC = min(SPLITS_MAX, 128)`
  chunks of whole splits per (group, row), `SPC = ceil(n / NC)` splits each (`n` from the rows' lengths, as
  the backend's host rule). It `io.wait`s its heads of q_pe and all of kv_c / k_pe, issues the first
  rounds' block-table and cache loads, then waits for the group's absorb flags (one coherent load per
  lane per poll). The `NW` waves split the dims (wave `w`: latent `w * LW .. + LW`, `LW = LATENT / NW`, plus
  its rope steps). The chunk's splits are one flat sequence of rounds of `RP = max(32, TILE)` positions,
  block-table entries two rounds ahead, cache words one round ahead. Per round and 16-position block:
  score lane `l` (position `l % 16`, quarter `l / 16`) loads its span with 16-byte loads, converts it once
  to the bf16 operands (`_cvt_words`: fp8 x k_scale rounded to bf16 by integer RNE, two values per
  `v_perm`; a bf16 cache as stored) and stages it in the wave's LDS rows (16-byte row padding); the
  scores are bf16 MFMAs `S^T = K . Q^T` (two accumulation chains); the waves' partial scores are summed
  through LDS (double-buffered, one barrier per round); per tile the running max (two lane exchanges),
  `P = exp(s - m)`, `P_FMT(P)` as the operand of `O^T = V^T . P^T` read from the staged rows (lane `l`:
  dims `(l % 16) * NMB ..` of positions `4 (l / 16) ..`), fp32 denominators per lane, the accumulator
  rescale skipped when no column's max moved (alpha exactly 1). A finished split joins the chunk state
  onto the larger max; the chunk's `(m, den, acc)` per head goes to `ws`; the task counts in for `g`.
- **current token**: the cache bits the write stores (`_cache_bits` of the kv_c / k_pe ports), formed per
  (wave, quarter) before the wait and kept in LDS, replace the loaded words in the one round that holds
  position `L - 1` (a uniform branch); no task waits for the absorb task's store.
- **exactness**: every MFMA operand is exactly a bf16 value (bf16 query, bf16 / fp8 read-back, bf16 / fp8
  numerator) or is split exactly into three bf16 parts (`Q_PARTS` / `C_PARTS` / `P_PARTS`: an fp32 query,
  the fp32 read-back of a scaled fp8 element (raw fp8 staged then), an fp32 numerator); products are
  exact, only the fp32 summation order differs from the backend's sequential tile walk.
- **finish**, task `h`: loads its `W_UV` slice (width 1: before the wait; 16-byte rows along whichever of
  latent / v has stride 1), waits for `WIDTH * NC` arrivals of its group, merges each row's active
  chunks (each wave a strided subset onto the larger max, 4 chunks' loads in flight per iteration, then
  the waves in order through LDS), normalises, stores `o_lat` (`separate`, wave 0) or applies `W_UV`
  (`in_kernel`: waves share the 16-column groups, one transposed reduction per group and row), publishes
  head `h`'s tiles once, clears flag `h`, and the group's last finish task clears its counters.

Version 3 (`KV_SELECT = "index_list"`, Python-level branches only: the contiguous IR is unchanged, its GPU
outputs bit-identical before / after on every bench shape): every attention task `io.wait_all`s the index list
(a block `fill` drops for a contiguous stage); the walk's entries replace positions -- per round each score
lane loads its entry's list value (an `io.load`, coherent) and then its block-table entry, both two rounds
ahead and carried with the round's pages, the cache words one round ahead at the entry's page / in-page
offset; an entry's validity reaches the P-V lanes by `ds_bpermute` (score lane `4 qd + i` holds entry
`16 b + 4 qd + i`); the current token's bits replace the words of the lanes whose entry is `L - 1` (a uniform
branch when any lane has it, by ballot). Empty states (a tile / split / chunk that attended only `-1` entries)
are kept NaN-free: the tile's alpha stays 1, two empty split states combine to an empty one, an empty chunk
weighs 0 in the finish merge.

## Resources

No scratch. LDS (`params.lds_bytes` = `geometry()`, exactly what the stage allocates): the largest of the
attention task's (partial-score buffers `NW * RP/16 * 1 KB`, two when they fit, + staged rows `NW * RP *
(LW * 2 + 16)` (raw element bytes for a three-part read-back) + the current-token words), the absorb's
(q_nope rows + `NSUB` partial rows per row) and the finish's (`NW * WIDTH * (LATENT + 4) * 4`). VGPRs
(`.amdhsa_next_free_vgpr`, VGPRs + AGPRs) by path at 256 threads: a bf16 cache read as stored 262
(estimate 288), a converted cache 361-376 (estimate 400); above 256 threads the converted single-part
path 254 (estimate 256), the other paths are refused (they spill there). Width and context do not enter
(rows, rounds, chunks and `W_UV` groups are loops). The workspace is `params.geometry()["ws_bytes"]`
(4.3 MB at 16 heads, 128 chunks, width 1). Version 3: an index list adds ~10 VGPRs (`VGPR_IDX` 16 in the estimate); `glm51_tp4_sparse_bf16` (v 256)
measures 506 (`.amdhsa_next_free_vgpr`, accum offset 256: the one-row finish prefetches 256 words of `W_UV` per
lane, which spills past 256 arch VGPRs into AGPRs, no scratch; the same dims contiguous 496), so `derive`
estimates the whole file (512) when that prefetch exceeds 128 words; `fp8_idx64_sep_w2` 300 (estimate 416);
LDS 52352 / 51776 as estimated (`gate/i3_gate_new1`). Measured by the gate's resources leg (ISA, 256 threads,
`gate/mla_decode_u3final1`): `dsv3_tp8_fp8_inkernel` 363 VGPR / 51776 B LDS (estimate 400 / 51776),
`kimi_tp8_bf16_separate_w2` 262 / 52352 (288 / 52352), `dsv3_tp4_fp8_pfp8_w3` 376 / 35392 (400 / 35392),
`fp8raw_splits256_w1` 361 / 51776 (400 / 51776); scratch 0 on all. One block per CU (LDS).

## Known limits and where the speed is

Measured (U3, gfx942, CUDA-graph timing; warm = replays, cold = a 1 GiB buffer read before each call;
`<dev>/template_dev_v2/U3/REPORT_U3.md`): version 1 was linear in the context (~0.18 us per position,
23 ms at 128k for 16 heads: one wave chain per head, one position at a time). Version 2:

- the parallelism is `WIDTH * NG * active chunks` attention tasks, and the chunks are the backend's
  splits, which are never cut (the P_FMT grid needs each split's sequential running max). With the eager
  split rule (512 positions per split) the stage is 64-67 us warm at 1k-32k and 114 us at 128k (16 heads,
  fp8): faster than TRITON_MLA (98-201 us for its whole stage), slower than ROCM_AITER_MLA at 1k (39 us)
  and comparable from 8k (74-99 us). Under a one-split rule (a full decode CUDA graph) one task walks the
  whole row: 0.56 ms at 8k, 8.7 ms at 128k (TRITON_MLA under the same rule: 1.1 / 18 ms). Cutting a split
  across blocks would need its running max before its P values (a scores-first pass): not in this
  version;
- a 512-position split costs ~2.5 us per 32-position round on one CU: VALU-bound (the fp8 x k_scale ->
  bf16 conversion, the exps), one wave per SIMD; the three-part paths cost ~3x the MFMAs;
- the fixed cost (no context) is ~25 us warm / 40 us cold: absorb -> flag -> attention -> counter -> finish
  are dependent phases (coherent round trips each).
- version 3, sparse (GLM-5.1 TP4, 16 heads, `N_SEL` 2048, gfx942, CUDA-graph replay, `$SCR/I3/bench_aiter.py`):
  48.6-48.7 us at ctx 1024 / 20480 / 131072 for the whole stage (absorb, fold write, attention over
  min(L, 2048) entries, W_UV); aiter's `mla_decode_fwd` with the sparse indptr / indices (page size 1,
  persistent metadata as vLLM builds it) 35.1-35.7 us for the attention alone and 46.5-47.3 us for the
  vLLM-equivalent sequence (W_UK bmm, concat, mla_decode_fwd, W_UV bmm; without the index conversion and the
  cache write): parity with the deployed path, slower than its attention kernel alone by the absorb / finish
  phases (the fixed cost above). Flat in the context: the walk is `min(L, 2048)` entries;
- see `provenance.json` `known_limits` for the scope limits.

## Verification

Version 3 (I3a, 2026-11-17, gfx942, GPU 2): `template_gate.py check --template mla_decode` on all six shapes --
the four version-2 shapes plus `glm51_tp4_sparse_bf16` (the development model: GLM-5.1 sparse MLA at TP4, the
indexer's top-2048 at ctx 1024 / 20480 / 131072) and `fp8_idx64_sep_w2` (foreign: fp8 cache with a scale, 64
entries, `-1` entries inside the walk and a split of only `-1` entries, two rows, o_lat output): see
"Version 3 verification" below for the verdict and JSON. Old shapes: `derive` params unchanged (only
`KV_SELECT` "contiguous", `N_SEL` 0, `IDX_PORT` "" added), GPU outputs and written caches bit-identical before /
after on every context and seeds 0 / 1 (`$SCR/regress/bitid/`). L1: every case <= 0.14 of tol.

### Version 3 verification

`$SCR` = `<dev>/indexer_dev_v2`. `TEMPLATE_GATE: PASS` (`$SCR/gate/i3_final/template_gate.json`, 2026-11-17,
gfx942 GPU 2, 2760 s): foreign_shapes 5; every shape run PASS, hollow FAIL, kv_skip FAIL, blocks 1 / 7 / 304
PASS, resources ok, io PASS. VGPRs (resources leg): the four version-2 shapes 363 / 262 / 376 / 361 (as in
version 2), `glm51_tp4_sparse_bf16` 506, `fp8_idx64_sep_w2` 300; LDS 52352 / 51776. Speedup against the bench's
torch native (**not** a real backend; the timed call includes the bench's cache reset and read-back, 151 MB at
131072): `glm51_tp4_sparse_bf16` 11.4 / 13.6 / 5.3 at ctx 1024 / 20480 / 131072, `fp8_idx64_sep_w2` 9.0 / 12.0
/ 16.0, the version-2 shapes 3.84 / 5.72 / 11.67 / 55.66 (geomeans). Against the deployed kernel
(`$SCR/I3/bench_aiter.py`, `$SCR/I3/bench_aiter_final.json`, CUDA-graph replay, warm): the stage 46.2 / 48.5 /
48.9 us; aiter `mla_decode_fwd` sparse alone 34.3 / 35.6 / 35.2 us; the vLLM-equivalent sequence (W_UK bmm +
concat + mla_decode_fwd + W_UV bmm) 45.6 / 47.1 / 46.4 us. aiter's output is 0.29 / 0.33 / 0.40 of this
template's tolerance against its float64 reference (the stage's 0.08-0.09): the modelled numerics (tile 16,
bf16 numerator, ceil(n / splits) splits) hold for the binary within the derived tolerance.

Version 2 (U3): `template_gate.py check --template mla_decode` on the four all-foreign shapes -- the three
below plus `fp8raw_splits256_w1` (16 heads, an fp8 cache read without a scale, a fixed 256 splits: more
than the 128 chunks, so a chunk walks two splits of 1-8 positions that end mid-tile, block size 32):
`TEMPLATE_GATE: PASS` (`<dev>/template_dev_v2/gate/mla_decode_u3final1/template_gate.json`), every shape
run PASS, hollow FAIL, kv_skip FAIL, blocks 1 / 7 / 304 PASS, resources ok, io PASS. Speedup against the
bench's torch native (**not** a real backend): `dsv3_tp8_fp8_inkernel` 4.48 / 2.58 / 4.84 (geomean 3.83, v1
1.62), `kimi_tp8_bf16_separate_w2` 7.54 / 7.20 / 3.71 (5.86, v1 2.16), `dsv3_tp4_fp8_pfp8_w3` 13.9 / 15.2 /
7.93 (11.9, v1 2.42), `fp8raw_splits256_w1` 7.8 / 124 / 184 (56.3; the native walks 256 splits in Python).
L1 (CPU): every case <= 0.12 of tol, the written cache bit-exact.

Version 1: `template_gate.py check --template mla_decode` on three all-foreign shapes (no MLA model is local):
`dsv3_tp8_fp8_inkernel` (16 heads, fp8 cache with k_scale 0.37, the eager split rule up to 4 splits,
in-kernel W_UV through vLLM's kv_b_proj views), `kimi_tp8_bf16_separate_w2` (8 heads, bf16 padded cache
layout, 64-position pages, one split, o_lat output, two rows, ctx 1 = only the current token),
`dsv3_tp4_fp8_pfp8_w3` (32 heads, synthetic fp8 numerator, tile 32, 4 fixed splits, three rows with a
CUDA-graph padding row). The stage spec carries `kv_write`, so the gate also runs the `kv_skip` leg (the
write undone must FAIL) besides hollow, blocks, resources and io.

Result (2026-11-14, gfx942, `<dev>/template_dev_v2/gate/mla_decode_full2/template_gate.json`):
`TEMPLATE_GATE: PASS`, foreign_shapes 3; every shape run PASS, hollow FAIL, kv_skip FAIL, blocks 1 / 7 / 304
PASS, resources ok, io PASS. Speedup against the bench's torch native (CUDA-graph timed; **not** a real
backend): `dsv3_tp8_fp8_inkernel` 2.98 / 1.42 / 1.01 at ctx 3 / 700 / 1600 (geomean 1.62),
`kimi_tp8_bf16_separate_w2` 3.15 / 2.78 / 1.15 at ctx 1 / 65 / 1000 (2.16), `dsv3_tp4_fp8_pfp8_w3`
2.61 / 2.75 / 1.98 at ctx 2 / 33 / 900 (2.42). L1 (CPU, native vs ref64): every case <= 0.12 of tol, the
written cache bit-exact.
