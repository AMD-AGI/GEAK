# 02 — Kernel-level levers inside a fused kernel

Paired interleaved graph A/B, rank-max. Unmarked numbers: MegaMoE V2 EP8, gfx950 (MI355X, 8 XCD,
256 CU), FlyDSL; "@64" = 64 tok/rank single persistent kernel (graph µs), "@8192" = 8192 tok/rank
two-launch persistent (ms or %). Source marks: `{attn}` Muse attention block, TP4, gfx950, HIP (`05`
§E); `{moe}` Muse MoE, TP4/EP4, gfx950, Triton + HIP (`05` §F); `{attn-out}` Muse attention-output,
TP8, gfx942, HIP (`05` §G); `{qwen}` Qwen3-235B MoE EP8 fp8, gfx942 (`05` §H-§I). Numbers calibrate
the *shape* of an effect; re-measure. A lever seen on several operators transfers more likely.

Role tags: **[fusion-only]** not expressible across a kernel boundary (the 1+1>2 source);
**[restore]** recovers what fusion lost (needed for parity); **[shared]** also speeds the unfused
kernel (credit via fusion-off control). Portability tags `[AMD]` `[gfx950]` `[FlyDSL]`
`[multi-rank]`: `SKILL.md` §0.2.

## 0. Index: what only one kernel can do

`drain_all(A); barrier; drain_all(B)` in one launch buys at most the launch gaps and usually loses
(`SKILL.md` §1 item 8). Prerequisite for everything below: every stage back at standalone speed (B1
claim order 4.50 -> ~4.05 ms @8192, E1 tuned configs per bucket, E2 all waves on one tile, §F codegen;
`09` S1).

| mechanism | levers (precondition) |
|---|---|
| 1. start the next stage's independent work early | A1 weights/metadata before the gather (operands independent of producer); A3 claim next unit at K-step 24/28 (exact-size descriptors); A6 setup during the readiness wait; G9 arrive before a weight stream, wait after |
| 2. move work to where there is slack | A10 algebraic split (exact rewrite, error budget); A11 split reduction inside an existing comm round; G8 merge units on idle CTAs (not HBM bound, else L34); B7 peek + CAS-claim a ready unit while waiting; B6 tail shaping |
| 3. cheaper handover than a kernel boundary | C9 readiness counters not grid barriers (E5 residency); C2 same-XCD fence-free (B4); C3 write-through instead of release; C5 drop handshakes; C6 publish once per workgroup; G11 last arriver merges |
| 4. pipeline stages across CTAs, not across the grid | B9 per-CTA drain then consumer work (multi-wave or unbalanced producer); A9 third queue; B3 sharded heads; B4 same-XCD producer/consumer; B5 skew-gated reorder; B10 once per destination |
| 5. share on-chip resources | E3 LDS = max of role lifetimes |

Not covered yet: register/LDS handover between two GEMMs inside one CTA (flash-attention pattern),
role-specialized waves with different resource shapes (only generic A8).

## A. Overlap and prefetch

The dependency is on the consumer's **first read** of producer output; everything before it
(descriptors, scheduler state, weight/scale loads, index preprocessing) can run during the producer.

- **A1 Weights before activations** [fusion-only/shared]. Issue B (weights) and route metadata before
  the A gather; wait for readiness *inside* the tile, then load A with a row mask. @64: B before A
  -1.3 µs; in-tile wait after B issue -0.7; A-scale first -0.4.
- **A2 Lookahead 2 in the K loop** [shared] [AMD]. @64 1->2 -0.7 µs; 3/4 +1..+4 µs. @8192 the G2 loop
  waits `vmcnt(2)` per BK256 back edge: two-deep W2 prefetch is the open lever. `{attn}` deeper K/V
  pipeline with warm page ids 1.118 -> 1.156x. `{qwen}` ring depth neutral, continuous cross-item ring
  -3-6 µs: depth pays only while registers last.
- **A3 Cross-tile prefetch** [fusion-only] [AMD]. Claim next unit at K-step 24 of 28, last two K-steps
  issue its first B: -1.2 µs @64. K-step 20 slower; claim-ahead at unit start +1..4 µs. Needs
  exact-size buffer descriptors (HW drops out-of-range prefetch). `{qwen}` separate next-unit L2
  warm-up lost (0.945-0.993x): pays only as issue of first loads.
- **A4 Half-tile ring for dependent GEMM's B** [shared]: ring of 3 -0.4 µs @64; deeper whole-tile
  buffering +2-3 µs and spills.
- **A5 Issue order vs waits** [shared] [AMD]. In-order `vmcnt(n)` also drains prefetches issued after
  the target load. Issue B and A-scales before the barrier and next A DMA: ~+3% @8192. `{attn}` Wo
  prefetch must not sit ahead of attention loads; `{attn-out}` RS push pipeline went negative once
  loads overlapped.
- **A6 Hoist consumer setup before the plan/readiness wait** [fusion-only]: peer tables, pointers,
  descriptors -1.7 µs @64. `{attn}` all weight loads at entry + epilogue operands prefetched ~4 µs/layer.
- **A7 Overlap only through bytes that must be read anyway.** Any *extra* early HBM read (warm-up,
  preload during dispatch, MALL prefetch) cost +1..+10 µs. `{moe}` w13 prefetch cost 0.31 µs/MB, saved
  0.12; `{qwen}` first-item touch +10 µs, MALL prefetch 2-6 µs/100 MB; `{attn}` gate weights on idle
  CTAs S56 +16%. What paid: `{qwen}` W1 prefetch under the dispatch-flag spin, +0.3-1.4%.
- **A8 Split loader** (generic). Activation loader waits on readiness, weight loader runs ahead up to
  `num_stages`; both meet at the per-stage full barrier. Costs registers/LDS per stage, usually right
  (raising occupancy instead can buy out the prefetch).
- **A9 Reduction/combine as third queue** [fusion-only]. Separate combine launch 4.62 ms -> third
  queue in the same grid 4.50 ms @8192 (enter only when own G1/G2 queues are empty; per-token lane-0
  wait). Per-row fine GEMM2/combine interleave lost and deadlocked twice.
- **A10 Compute early what needs only early data** [fusion-only]. `{attn-out}` router after o_proj +
  two norms as `logits = r2 * (Ps + r1 * Po)`: `Ps` during the cross-rank waits, `Po` per AG tile,
  epilogue finalizes: 1.30 -> 1.46x.
- **A11 Comm-carried reductions** [fusion-only] [multi-rank]. `{attn}` o_proj split-K x2, second half
  summed inside the reduce-scatter; with single-round sliding merge 1.081 -> 1.118x.

Diagnose first: all pipes low, `SQ_WAIT_ANY` high, gaps ~0 => latency/dependency stalled: more
independent work *per wave* helps, more waves do not. If deeper outstanding work does not help (U=4
4.4535 vs U=1 4.4476 ms) the residual is not latency-bound: stop. A region at its byte floor (`09` §3)
gains nothing from A-levers. Start from `09` §4.

## B. Scheduling, claim order and locality

- **B1 Claim order is a tuning surface** [restore]. Column-grouped order for the dependent GEMM (GM
  m-blocks down one n-column share a weight slice in L2):
  ```
  group = pos // (GM*n_blocks); r = pos - group*GM*n_blocks
  gm_eff = clamp(total_m - group*GM, 1, GM)
  n_block = r // gm_eff; m_block = group*GM + (r - n_block*gm_eff); unit = m_block*n_blocks + n_block
  ```
  @8192 C=1: GM 1 4.681, 8 4.419, 16 4.089, 32 4.047, 64 4.023 ms (48-128 flat). G2 span 2.05 -> 1.36
  ms with overlap ~3%: the gain is efficiency, not overlap, and beat all removed waiting. Keep the
  weight load in L2 (`sc1` bypass +5.5%). The mapping must be a bijection.
- **B2 Chunk x order, swept together** [restore]. Column order: C=1 4.089, 2 4.202, 4 4.424, 16 4.880
  ms (tail quantization, ~11.6k units on 256 CTAs). Drains under ~64 units/shard: keep m-major.
- **B3 Sharded claim heads** [fusion-only]. One head serialized ~11k atomics on one line, costing more
  than GEMM2 math. One 64 B line per shard (`shard = ticket & (S-1); unit = shard + local*S`) for the
  producer; consumer claims stay contiguous (strided shard +3.7%).
- **B4 Locality-preserving split across dies** [fusion-only] [AMD]. Each XCD a contiguous m-major
  slice (A stays in its L2), dependent units after producer units on the same XCD counter => handoff
  needs no release fence, only L1 invalidate (C2). Cross-XCD stealing +1.3..+8 µs @64 every time.
- **B5 Skew-gated reorder** [fusion-only] [multi-rank]. One hot expert's rows laid out by source rank
  serialize P2P on one link (0.58x). Gate `max_expert_tiles*4 > num_m_tiles`, permute
  `m' = (m % npes)*(total_m // npes) + m // npes`: 1.21x, balanced unchanged. Gate at the granularity
  of the imbalance (per expert).
- **B6 Tail shaping** [fusion-only]. Last m-tile per XCD as BN/2 units -0.8 µs @64 (BN=256 only; 64
  tile wrong results; last 2 tiles worse). Size reducers to the tail (64 -> 256: -1.5 µs).
- **B7 Non-blocking fill while waiting** [fusion-only]. Holding an unready producer stripe: peek the
  consumer head, CAS-claim exactly that ready position, run it: -0.7% uniform, -0.9% skew @8192
  (atomic-add claim tripled fills for -0.2%). Never block on a consumer wait while holding an
  unexecuted producer claim.
- **B8 Peek, don't speculate** [fusion-only]. Non-destructive peek (atomic add 0), claim only if
  ready, fall back to producer work, block only once the producer queue is drained (destructive
  speculative claim livelocked). Gate to a CTA fraction (`ticket % 6 == 0`) and a skew predicate (5/4
  of balanced share): uniform +0.30 ms, skew -0.51 ms.
- **B9 Phase-staggered CTA pipeline** [fusion-only]. Each CTA drains its producer shard, then ready
  consumer work, then reduction; no global barrier. Gain = tail fill + downstream VMEM/P2P/epilogue
  overlap, not simultaneous MFMA. On balanced routes per-m-tile readiness opens little window: don't
  build a fine-ready frontier for uniform routes.
- **B10 Dedup and early metadata** [fusion-only] [multi-rank]. Payload once per destination rank, not
  per top-k slot: -1.0 µs @64. Route counts sent early (epoch-tagged, parity double-buffered): -1.4 µs.
  `{qwen}` arrival published once per destination: front 33.9 -> 23.4 µs (1.012 -> 1.047x).
- **B11 Balance ragged work across CTAs first** [shared]. `{attn}` equal KV tokens per CTA: attention
  116 -> ~96 µs, 1.22x with no fusion. `{qwen}` monotone-ticket pool with half-width items: G1
  max/mean 123.8/70.7 -> 92.5/73.6 µs; LPT order -6 µs @T=64.
- **B12 Balance across ranks** [multi-rank]. `{moe}` dynamic EP balance +6.4% (37 vs 28 active
  experts), but full replication costs +5.1 GB/rank/layer; deploy partial redundancy (EPLB hot subset).
- **B13 Split replicated work across ranks** [multi-rank]. `{moe}` each rank 1/4 of pooler/unpool
  columns, slabs exchanged — only on an existing cross-rank round (separate launch +9 µs).
- **B14 Spread cross-rank traffic over peers, push not pull** [multi-rank]. `{attn-out}` rotate AG
  destinations per unit/row: 4.48 -> 3.28 µs. Pull-mode AG -30% (2.6x remote bytes + remote polling);
  helper CTAs for a remote-arrival-gated phase -15%.

## C. Synchronization scope and memory order

- **C1 Narrowest correct scope** [AMD] [gfx950]. Rank-local edges agent scope; peer edges system
  scope. gfx950 `fence_agent_release` = `buffer_wbl2 sc1`; system acquire = `buffer_inv sc0 sc1`.
  Per-CTA system release +54 µs @64; per-tile agent release + XCD-interleaved GEMM1 75-100 µs slower.
  `{attn-out}` agent-scope ticket flags 1.016 -> 1.095x; `{qwen}` system-scope grid barrier 0.837x.
- **C2 Fence-free same-XCD handoff** [fusion-only] [AMD]. Producer: stores, `s_waitcnt(0)` + WG
  barrier, thread 0 agent atomic count; completing count raises the ready word to the launch epoch.
  Consumer: poll `>=` (never `==`), invalidate **L1 only** (-6 µs @64). Only with B4.
- **C3 Write-through instead of release** [fusion-only] [gfx950]. Payload/scale stores `sc0|sc1` = 17
  (P2P with `nt` = 19), `s_waitcnt vmcnt(0)`, then the atomic; per-block system release cost +0.411 ms.
  Only where cross-die/peer visibility is needed (on XCD-local GEMM1 output +10 µs @64).
- **C4 One release per launch, not per CTA** [multi-rank] [gfx950]. Exit tickets after `s_waitcnt(0)`
  + barrier, no fence; last ticket holder does one system release before signalling peers; reducers
  invalidate L1 after all peer flags. Cache-19 combine loads need no acquire; rank-local stores cache
  2: -0.5% @8192.
- **C5 Remove handshakes** [fusion-only] [multi-rank]. No launch handshake when every launch ends with
  a cross-rank exchange (-2.5 µs @64); clear counters (several lanes, one release) *before* opening
  the gate (-7); plan as one i64 `(epoch<<32)|num_valid`, one CTA per XCD acquires and forwards (-1.5);
  gate read without acquire, epoch sc0|sc1 (-2.5).
- **C6 Deferred publication** [fusion-only]. With a coarse barrier before the reduction anyway, count
  units in LDS and publish once per WG on loop exit (-0.8% @8192). Never publish inside the hot loop.
- **C7 Publish shape** [gfx950] [FlyDSL]. `fx.barrier()` = `s_waitcnt lgkmcnt(0); s_barrier`, does
  **not** drain `vmcnt`. Every wave waits its own stores, barrier, one thread atomic. Thread-0
  `vmcnt(0)` alone publishes a partial tile (passes replay 1, fails replay 2). If the tail form
  faults, publish at the next iteration head.
- **C8 Counters.** One monotone counter per item on its own 64 B line, never cleared; target
  `generation x expected`; pad omitted items before the epoch gate; an unavoidable clear happens in
  the ticket-0 block before the gate. One ready counter per 64 B line -0.8 µs @64; `{moe}` one 128 B
  line per flag + C10: scatter_done 24.6 -> 19.8 µs.
- **C9 Readiness edges, never grid barriers.** Every run starting with phase barriers started below
  1.0x (`{attn}` 0.685x, 4-6 µs per barrier at 1 CTA/CU; `{qwen}` 0.837x). Use monotone per-region /
  per-request counters or a last-arriver merge (G11).
- **C10 Peer stores without per-store drains** [multi-rank] [AMD]. `{moe}` Triton write-through peer
  stores each got `vmcnt(0)` (one xGMI round trip each); `ptr_range` lowered them to buffer stores.
  `{attn-out}` 16 B loads after acquire + 16 B write-through pushes +3.5 pt.
- **C11 Data as its own flag** [multi-rank]. Sentinel in the payload (BF16 -0.0; senders write +0.0
  for -0.0): no fence, no flag, reset-free, graph-replay safe; fastest IPC protocol on `{attn}` `{moe}`.

## D. Queue structure (one state machine per CTA) [persistent]

Best at 8192 (one block-uniform outer loop):
```
if carried consumer chunk has continuation: run next unit          # 0 atomics, 0 polls
elif CTA in skew cohort and peeked consumer chunk is ready: claim + run
elif producer stripe remains: claim, wait payload, run, publish once
elif consumer chunk remains: claim, wait last in-range dependency, run
else: enter reduction queue permanently (claim block, per-wave item, lane-0 wait)
```
Per unit: new consumer chunk 1 claim + 1 wait; producer stripe 1 claim + 1 system increment;
reduction 1 claim per NW items, 1 lane-0 poll per item, no fence. Broadcast only `kind` and `unit`
via LDS; carry continuation as block-uniform scalars. Loop-top barrier is mandatory.

## E. Configuration and resource shape

- **E1 Per-bucket selector** [restore]. Baseline's tuned per-shape configs wired in; constants per
  bucket, clamped by LDS/residency; only structural on/off as env; every config value in the JIT key.
  `{qwen}` tile-contiguous W1/W2 + per-T buckets +9.4%; register/config re-tune for the fused body +3.5%.
- **E2 All waves on one tile** [restore] [gfx950]. NW=8 slab, BN widened by `waves/4` (8192:
  BM64/BN512/BK256/NW8), not two lockstep 4-wave halves (+0.53 ms). Assert BN <= 512 per unit (wider
  silently drops columns).
- **E3 LDS by lifetime** [fusion-only] [gfx950: 163840 B]. `max(producer_pool, consumer_slab) +
  shared_scale_storage` (8192: max(131072, 131728) + 28672 = 160400). Helper addresses relative to the
  caller's slab base.
- **E4 Name the binding resource before chasing occupancy** [AMD] [gfx950]. At 256 VGPR a 512-thread
  block is 1 WG/CU regardless of LDS (cutting LDS for 2 WG/CU +2.33 ms). Budget = VGPR + AGPR (256/lane
  at waves_per_eu=2); profiler VGPR in units of 2. `{attn}` 2 waves/SIMD needs 415 regs; `{qwen}` 491
  VGPR+AGPR, 2 waves or 2 CTAs/CU always slower. Design for 1 wave/SIMD unless the budget is shown.
- **E5 Residency is correctness.** Persistent grid = co-resident count from emitted metadata,
  host-asserted; every participant index in `[0, resident)`. One added live value can deadlock every
  wait. `{moe}` G1+G2 ordered by program_id deadlocked: claim by ticket.
- **E6 One resource shape for every role.** Price the worst-fit op; gate the fused path to buckets
  where it pays, keep the scattered path elsewhere (`{qwen}` T<=32, `{attn-out}` M>128 call the
  baseline in the same op, declared in the path marker). Tuned production stages needing a DSL
  rewrite belong outside (`{moe}` FlyDSL experts 5-10% slower; `{qwen}` Triton fp8 skinny 13-19% of HBM).
- **E7 Fixed costs do not shrink.** Measure handshakes/fences/launches at small guards; don't compute
  padding.

## F. Codegen inside the fused body (read emitted metadata first)

- **F1 LICM spill** [shared]. Constant ping/pong offset in a peeled K-step hoisted and spilled (32
  reloads/tile). Anchor to the per-tile runtime base (identity inline asm with a runtime operand):
  spills 53->20, private 216->84 B, ~+1%. Re-check after toolchain bumps.
- **F2 Uniform values in SGPR** [shared] [AMD]. Uniform row start in a VGPR cost 4 `readfirstlane`
  loops per K iteration; SGPR: -57 µs/WG, ~+0.85% @8192.
- **F3 Vectorized epilogue** [shared]. 8 columns per lane (one 8 B FP8 store, 2 amax shuffles):
  245 -> 164 µs/WG, ~+1.5%. F1+F2+F3: -4.6%, spills 75->31, more than the separate sum. Keep behind the
  large-bucket compile key so other buckets stay byte-identical.
- **F4 Atomics out of the hot loop.** An atomic in a GEMM loop tail shifted regalloc and faulted
  elsewhere. Tell: a benign constant store faulting identically = latent address/regalloc defect (fix
  address init, pin bases to SGPR, bound buffer resources to real extents).
- **F5 No nested loop around a GEMM body** (~2.6x); carry continuation in the outer loop. Descriptors
  inside the unit frame (outer-frame hoisting spills SGPRs). Shrink live ranges (per-unit `@jit`
  helper); never coarsen the unit to escape a frame fault.
- **F6 Keep 16 B vector copies** [FlyDSL]: fix scalarization by matching the baseline operand form
  (wave-uniform resource, dtype, offset type), never by splitting stores.
- **F7 FlyDSL** [FlyDSL]: runtime control flow only in kernel body / `@flyc.jit` helpers; masks/`select`
  choose values, never who does a side effect (masked all-lane atomic = 64-512x atomics); loop-carried
  vars pre-initialized typed zeros on every path; barrier between thread-0 regions incl. back edge.
- **F8 No `const`/`__restrict__`** on buffers written by other blocks (load hoisted above the spin).
  Verify in ISA; test with poisoned outputs.
- **F9 Fix shared-state races** [FlyDSL]. Baseline broadcast `work` in LDS word 0 then overwrote with
  `has_work` without a barrier (relL2 0.058-0.075 nondeterministic); own slot -> 0.0532 deterministic.
  A baseline not bit-exact on repeated input has a bug.
- **F10 Unconditional operand loads** [AMD]. `{attn-out}` conditional load put `vmcnt(0)` before
  every row block; unconditional (mask the use), fragment-major: A MMA 9.4 -> 6.1 µs (1.207 -> 1.275x).
- **F11 Compile out default-off arms** [shared]. `{attn-out}` runtime-off arm changed regalloc +1.4 µs.
- **F12 Widest MFMA** [gfx950]. `{attn}` one `v_mfma_f32_16x16x128_f8f6f4` instead of four 16x16x32.
- **F13 Contiguous rows for peer writes** [multi-rank]. `{qwen}` combine staged in LDS, 256 B rows
  instead of 16 B per-lane fragments: 0.869 -> 0.955x.

## G. Attention, epilogues and small GEMMs inside a fused block

`{attn}` (QKV GEMM -> QK norm/RoPE/KV write -> paged verify attention -> merge/norm/gate -> o_proj ->
RS/AG -> boundary norm; one persistent HIP kernel, 1 CTA/CU). Diagnosis per item: `09` §6.

- **G1 One wave per KV head over full rows** [shared]. 4 waves on one segment fetched each 256 B row
  once per 64 B slice (2x over-fetch); fix 153 -> 122 µs.
- **G2 Piece size vs partial bytes** [shared]. At ~2 steps/CTA the 64 KB fp32 partial matched the K/V
  read; min 4 32-token steps saved ~5 µs; small windows prefer fewer longer pieces. Per-request splits
  helped sliding, hurt full layers (141 vs 125 µs).
- **G3 Static softmax when scores are bounded** [shared]. RMS-normed q, k: `p = exp2(s * scale)` with
  no running max: 177 -> 161 µs. Host-checked per call shape: keep the fp32 sum < 2^126:
  `max_log2_score < 126 - log2(max_keys) - log2(448)` for FP8 V (use your format's max |V|);
  `max_log2_score` from |q|·|k| <= (RMS bound)^2 · head_dim x `sm_scale · log2(e)` x q/k scales.
  Shapes failing the bound keep the running-max path; any max-free softmax (router, sampling) needs
  this check; reject unbounded inputs (`08` §2).
- **G4 VALU out of the step body** [shared]. At 1 wave/SIMD: fold softmax scale into Q, denominator by
  MFMA, cheap masked path. Branchless body (+~128 VALU/step) +50 µs.
- **G5 Small index tables in LDS as vector values** [AMD]. Stage page ids / block tables / expert
  offsets per piece in LDS, warmed before the item. Never `v_readfirstlane` a VMEM-loaded index (forces
  a `vmcnt` drain): +50 µs at F56.
- **G6 Unconditional clamped reloads in a prefetch ring** [AMD]. `if (step < n) reload` made slots a
  loop-carried phi forcing `vmcnt(0)` every NPF steps; always reload with clamped index: 125.7 -> 114.5 µs.
- **G7 Low-precision partials** [shared]. bf16 partial O with fp32 max/denominator: half the bytes
  (8.8/12.8 -> 7.7/9.7 µs), relL2 unchanged. Budget the error first (FP8 QKV already ~10x baseline relL2).
- **G8 Merge off the critical path** [fusion-only]. Merge units on CTAs with no attention item (-2.5%
  otherwise); merge was 11 vs 3.7 µs baseline; with G7: 1.064 -> 1.081x.
- **G9 Split arrive/wait around a weight stream** [fusion-only]. 128 KB/CTA Wo prefetch shared the
  vmcnt with the merge in every position; arrive before, wait after, last arrivers defer Wo past their
  publish: 164.6 -> 157.1 µs.
- **G10 All loads before math in small stages** [shared]. QKV in 256 equal units (144 cols x K/8), all
  K steps in flight: 29 -> 12 µs. QK epilogue loads first + packed stores 8.4 -> 4.0 µs. Lane-parallel
  weight segment table at entry: ~1.5 µs off the critical-path head.
- **G11 Last-arriving CTA does the merge** [fusion-only]. Generic split reduction: each producer
  writes its partial, releases, atomically adds to a per-output counter; the CTA getting
  `expected - 1` reads all partials and finishes. No barrier, launch or waiting CTA. Needs: monotone
  counter (`generation x expected`, C8) or reset by the last arriver; release by producers, acquire
  by it; merge fits one CTA or uses sub-group last arrivers. Method (not built on `{attn}`; related
  `{attn-out}` ticket form 1.016 -> 1.095x).
- **G12 One merge round when pieces fit** [shared]. Few pieces per output (sliding window, split-K
  2-4): one round, not a tree/capped batch (each round = publish + poll + reload). `{attn}` 17 pieces
  in one round beat 16-cap + second round; with A11 1.081 -> 1.118x. Large fan-in keeps the G11
  hierarchy; choose per layer type.

## N. Norm and epilogue fusion (row-wise work after a GEMM or comm)

- **N1 A norm needs the whole row: choose the owner.** In order: (a) epilogue tile spans the row
  (N tile = hidden; small hidden or tiny M); (b) producers publish per-row partial sums of squares,
  last arriver (G11) or owner computes the scale; (c) rows x column-block split after the comm so each
  CTA owns full rows. `{attn-out}` row x column split + Wo prefetch out of the join + expert-split
  router AG 1.095 -> 1.165x; owner-carried row scalars + 16 B loads/write-through 1.165 -> 1.207x.
- **N2 Chain row-wise ops in one pass.** Residual add, gated residual, next norm, quant, next
  router/projection input from one read of the row in registers. Target: one read per row.
- **N3 Move scales into neighbours** [shared]: softmax scale into Q, norm weights into the next GEMM,
  per-row scales into the epilogue store; algebraic term moves (A10). Re-check error budget per fold.
- **N4 Quant in the producer's epilogue, vectorized.** Not at the consumer head (separate phase in a
  persistent consumer +16.5..+65 µs, L18). Per-1x32 amax by lane shuffles, several columns per lane,
  one wide store (F3: 245 -> 164 µs/WG).
- **N5 Small epilogues: all loads first, packed stores** [shared] (G10, 8.4 -> 4.0 µs): cost is
  dependent load latency, not math.
- **N6 Cheap extra outputs** (method). Write each output (normalized row, residual, FP8 copy + scale,
  KV) once, contiguous, with the cache policy its consumer needs (write-through only for other
  die/rank, C3); test every output in the UT (`08` §5).
