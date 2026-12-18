# 05 — Case studies: where the gain came from

Common result: **fusion alone never paid more than ~5%** (0.32x-1.05x); every gain came from levers
built after the skeleton, and the largest were often not fusion-only. Read for the pattern, not numbers.

| case | GPU / DSL | launches base -> fused | fusion alone | best | largest single lever |
|---|---|---|---|---|---|
| A. MegaMoE EP8, 8192 tok/rank | gfx950, FlyDSL | 4 -> 2 | 1.045x | ~1.22x (4.70 -> ~3.84 ms) | column-grouped claim order (B1) |
| B. MegaMoE EP8, 64 tok/rank | gfx950, FlyDSL | 4 -> 1 | 1.05x | 1.174x (~344 -> ~291 µs) | XCD-local sync items (~21 µs) |
| E. Muse attention block, TP4 verify | gfx950, HIP | 8 -> 1 | 0.685x | 1.174x | token-balanced attention (no fusion) |
| F. Muse MoE, TP4/EP4 | gfx950, Triton + HIP | 7 -> 5-6 | 1.038x | 1.08x deployable (1.175x full replication) | EP balance +6.4% (not deployable) |
| G. Muse attention-output, TP8 | gfx942, HIP | 8 -> 1 | 1.016x | 1.497x | router algebra through the norms (+18 pt) |
| H. Qwen3 MoE EP8, tuned aiter/mori base | gfx942, Triton + HIP | 8 -> 2 | 0.315x | 1.054x | once-per-destination publish |
| I. Qwen3 MoE EP8, scratch base | gfx942, Triton | 10 -> 1 | 0.837x | 1.21-1.28x | tile-contiguous weights + per-T buckets (+9.4%) |

MegaMoE: 384 experts (48/rank), top-k 6, hidden 7168, inter 3072, MXFP8 act / MXFP4 weights; base =
quantize, stage1 (dispatch + GEMM1), stage2 (GEMM2 + P2P), combine.

## A. MegaMoE 8192 (compute + comm), two-launch persistent

Ledger: 4.70 -> 4.62 (stage1+2 persistent) -> 4.50 (combine as third queue, 1.045x) -> ~4.05 (claim
order GM=32, C=1) -> 3.93 (F1-F3 codegen, -4.6%) -> fill -0.7%, deferred completion -0.8%, combine
memory order -0.5% -> **~3.84 ms**. Fusion ~0.20 ms, in-fusion levers ~0.66 ms. Single costs that
erase the fusion gain: lockstep halves +0.53 ms, per-block L2 writeback +0.41, ungated preemption
+0.30, quant work-stealing +0.30. Skew needed the gated interleave (0.58x -> 1.21x).

### A.1 How each step was decided
| measurement | reading -> decision |
|---|---|
| Σ standalone 4.70, scattered 4.735 ms | launches free; prize = joins + combine fold, expect ~1.05x |
| coordination term: coarse-barrier +1.29, unified drain +2.27, reference -0.30 ms, same stage compute | loss is machinery -> sharded heads, outer-loop continuation, no nested loop (B3, D, F5) |
| fine readiness on uniform 7.5-8.1 vs 6.0 ms coarse; preemption +0.51 skew / -0.30 uniform | window ~0 on balanced routes -> gate preemption on skew (B8) |
| fused GEMM2 span ≈ standalone, overlap ~3% | lost W2 reuse (S1) -> claim-order sweep GM=32 (B1), then chunk C=1 (B2) |
| 75 spills, scratch reloads, readfirstlane loops, SiluQuant 245 µs/WG | codegen (S4) -> F1-F3 |
| G1 CTAs idle on payload; per-unit publish under an existing barrier; acquire per combine item | B7 fill, C6 deferral, C4 cache-19 loads |
| per-WG busy ≈ e2e, P2P ~0.11 ms, `vmcnt(2)` per BK256 back edge | near bound; open: two-deep W2 prefetch (A2) |

Lesson: the big steps were decided by subtraction (e2e - Σ standalone; fused span - standalone), not
by trying levers. Costly wrong turn: several rounds of fine readiness on a ~0 window.

## B. MegaMoE 64 (weight streaming), single persistent kernel

Floor: 48 experts x 34.0 MB = 1.63-1.68 GB -> 233-244 µs. ~344 -> ~291 µs. Groups: fusion ~17.5 µs;
sync scope/handshakes ~21.3 (C2, C5, C8: no handshake -2.5, early counter clear -7, plan word -1.5,
L1-only invalidate -6/-1, gate -2.5, ready lines -0.8); overlap/prologue ~6.4 (A1-A4, A6); remove
work / front end / tail ~7.2 (B10 -1.0/-1.4, row mask -1.5, owner fast path -1, B6 -0.8/-1.5). The
sync items exist only with the XCD-local layout; without it the single kernel was 75-100 µs slower.
Correctness: fix the baseline LDS `work`/`has_work` race. Open: front end -> GEMM1 ~20 µs (P2P floor
11-12 µs); per-XCD GEMM1 36-40 µs, slow XCD varies.

### B.1 How the steps were decided
| measurement | reading -> decision |
|---|---|
| ~100 µs above the weight floor, math ~10 µs | weight-streaming regime: one kernel, every byte once, attack fixed costs (`09` §3.4) |
| per-tile / per-ticket releases 75-100 µs over | fence scope (C1) -> XCD-contiguous slices, fence-free handoff (B4, C2) |
| fixed sync costs same at 64 as at 8192 | large share at small size (E7) -> remove one by one (C5, C8) |
| front end 20-21 vs 11-12 µs P2P floor | latency -> dedup, early counts, setup hoisting (B10, A6) |
| GEMMs ~1.12x of HBM ideal; extra reads +1..+10 µs | at floor (S6) -> reorder required bytes only (A1-A4); stop prefetch (L1, L4) |
| combine tail ~4 µs, lone last m-tiles | tail (S5) -> B6 |

## C. Generic GEAK run at 64 (no recipe)
1.09-1.13x in ~18-20 rounds; found fusion and some levers but not the XCD-local layout that unlocks
fence-free sync. Choose the structure with sync/locality levers in mind; they cannot be bolted on.

## D. What did not transfer across regimes
Single-kernel 64 recipe asserts at 128/256 (stage2 block_m must equal stage1 sort_block_m) and its
per-CTA/poll-per-tile tricks scale with T; two-launch 8192 lost at 64/128 (0.90x/0.877x) and its
tuning lagged below 2048. Boundary ~200 tok/rank (168 -> single kernel, 256 -> two-launch 1.035x).

## E. Muse attention block (TP4, gfx950, one HIP launch)
Rounds in `09` §6. Grid barriers 4-6 µs each (~18 µs on S56); parity only at R5; R6-R12 +10% from
in-fusion levers; full layer bound by K/V reads (~89 µs floor at F56), so gain shrinks with context.
Serving (with F): verify step 6-16% faster at batch 3-8, e2e +2.2..+7.9% throughput, +9.6%/+15.2% P90
interactivity at c10/c16 (`07`).

## F. Muse MoE (TP4/EP4, gfx950)
Experts ~91% of HBM floor, ~150 of ~205 µs at M56: fusion touches only front/tail/gaps (~80 µs);
launch-count fusion bought nothing. Wins: one-launch front with 1/4 pooler slab (1.041), ticket-claimed
G1+G2 (1.136), `ptr_range` buffer stores + 128 B flag lines (1.164). Losses: w13 prefetch, program_id
G1+G2 deadlock, one-launch tail, separate split unpool (+9 µs), FlyDSL experts, scatter in GEMM1.
Non-fusion win: aiter `gemm_a16w16` for o_proj/unpool at 17..32 rows. Deployable: M16 1.14x, M32/M56
1.08x, M64 1.07x.

## G. Muse attention-output (TP8 BF16, gfx942, one HIP launch)
1.016 (launch model predicted ~18.5 µs, got ~1) -> 1.095 agent-scope tickets -> 1.165 Wo prefetch out
of join, row x col split -> 1.207 16 B loads/write-through, owner row scalars -> 1.275 unconditional
loads -> 1.463 router algebra -> 1.497 AG peer rotation. Losses: helper CTAs -15%, pull AG -30%,
runtime-off arm +1.4 µs. 256 tokens on declared fallback. A TP4/gfx950 port: 1.06-1.17x kernel, no
measurable e2e at M56 inside the serving graph.

## H / I. Qwen3-235B MoE EP8 fp8 (gfx942), two baselines
H (tuned): Triton two-launch 0.315x (fp8 skinny core 13-19% of HBM) -> HIP MFMA core 0.78x (491
VGPR+AGPR) -> LDS-staged A + 256 B row push 0.957x -> ticket pool 0.980x -> LPT 1.008x -> T<=32
fallback -> once-per-destination publish 1.047x -> 1.054x @T=64, 1.138x @128 (p99 1.66 vs 0.87 ms:
the claim is a median). I (scratch): grid barrier 0.837x -> per-expert agent flags 1.015x (stale
first-call read) -> fix 1.075x -> expert-major claim 1.100x -> tile-contiguous weights + per-T buckets
1.204x -> register/config 1.245x -> W1 prefetch under the dispatch spin 1.249-1.258x. **Lesson: the
same work shows 1.25x vs a scratch chain and 1.05x vs tuned kernels; baseline = production path.**

## J. Workflow lessons
- 3 of 5 runs shipped an empty patch with verified >1.16x candidates because two final selections
  shared one tree; one selection at a time or one tree each.
- 12 directions were too few for the 4-rung ladder; plan ~15+ when the skeleton starts below 1.0x.
- Rounds adding <1% are below the ~2-3% resolution; after 2-3 such rounds change structure or bound.
