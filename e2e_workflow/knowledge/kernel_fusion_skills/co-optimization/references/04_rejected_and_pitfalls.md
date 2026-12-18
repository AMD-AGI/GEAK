# 04 — Measured losses and pitfalls (do not retry without a new reason)

Unmarked rows: MegaMoE EP8, gfx950, FlyDSL; marks `{attn}` `{moe}` `{attn-out}` `{qwen}` as in `02`.
`[AMD]` `[gfx950]` `[multi-rank]` rows are hypotheses to re-test on other targets, not bans. Rows seen
on several operators (extra early reads, grid barriers, launch-only fusion, rewriting tuned stages)
are the strongest. Ids (`L` losses, `T` traps, `H` hang checks) are cited by `09` §4.

## Ideas that lost

| id | idea | result | why |
|---|---|---|---|
| L1 | any extra early HBM read in the front end (B prefetch before plan, W1 warm-up, G1 preload, MALL prefetch) | +1..+10 µs @64 | competes with payload writes; overlap only through required bytes |
| L2 | work stealing across XCDs (producer or consumer units) [AMD] | +1.3..+8 µs @64 | re-reads A from HBM, needs L2 writeback/acquire |
| L3 | deeper whole-tile B buffering in GEMM2 | +2-3 µs, VGPR spills | register budget |
| L4 | lookahead 3/4 | +1..+4 µs | issue/register cost |
| L5 | claim-ahead at unit start | +1..+4 µs | removes the claim gap but adds no bytes in flight |
| L6 | claim next unit at K-step 20 instead of 24 | slower | too early |
| L7 | GEMM2 BN128/BK128 inside fused kernel | +5 / +3.7 µs | smaller tiles lose reuse |
| L8 | previous launch pre-opens next gate [multi-rank] | +4..+7 µs | hot epoch word |
| L9 | system release per CTA before exit ticket [gfx950] | +54 µs | L2 writeback per CTA |
| L10 | agent release per GEMM1 tile + XCD-interleaved GEMM1 [gfx950] | single kernel 75-100 µs slower | fence per tile |
| L11 | CTAs past the work bound take exit tickets | hundreds of µs | one hot atomic |
| L12 | write-through GEMM1 stores (XCD-local recipe) [gfx950] | +10 µs @64 | not needed when handoff is same-XCD |
| L13 | two lockstep 4-wave Stage2 halves | +0.53 ms @8192 | use one NW8 slab |
| L14 | per-block L2 writeback instead of write-through P2P [gfx950] [multi-rank] | +0.41 ms @8192 | fence cost |
| L15 | skew preemption active on uniform route | +0.30 ms @8192 | machinery with nothing to overlap; gate it |
| L16 | quantization work-stealing atomics | +0.30 ms @8192 | claim atomic on every block's path |
| L17 | work-stealing claim queue for a uniform in-kernel phase | ~89 ns per chunk (+0.30 ms @8192) | static grid-stride split beat it |
| L18 | quant pass folded into persistent kernel as static partition | +16.5 µs (8192 u) .. +65 µs (8192 skew) | software max-of-N join replaced a hardware join |
| L19 | "one launch" as a goal | slower on all four guards, withdrawn | phase < 1% of e2e |
| L20 | nested while around GEMM2 body | ~2.6x | loop-carried live range spills |
| L21 | 4-way strided shard of consumer head | +3.7% @8192 | breaks m-block locality |
| L22 | W2 loads bypassing L2 (`sc1`) [gfx950] | +5.5% | W2 reuse lives in L2 |
| L23 | 128 payload rows (dispatch) [multi-rank] | +40% | dispatch geometry; 256..384 flat |
| L24 | larger G2 chunks with column-grouped order | C16 4.880 vs C1 4.089 ms | tail quantization |
| L25 | cutting LDS to reach 2 WG/CU when VGPR=256 [AMD] | +2.33 ms | wrong binding resource |
| L26 | grid-stride unroll U=4 vs U=1 | 4.4535 vs 4.4476 ms | residual not latency-bound |
| L27 | cross-block early GEMM2 entry (fine readiness) at 1 WG/CU on uniform | slower than coarse floor | little window on balanced routes, added atomics |
| L28 | destructive speculative claim of unready consumer work | livelock | use non-destructive peek |
| L29 | per-row fine GEMM2 / combine interleave [multi-rank] | net loss, deadlocked twice | use the third queue |
| L30 | combine reducers beyond per-XCD residency (two-kernel path) | deadlock | residency |
| L31 | phases separated by grid barriers inside one launch {attn} | 0.685x; 4-6 µs per barrier at 1 CTA/CU | whole-grid join; use readiness edges |
| L32 | removing launches as the goal {attn-out} {moe} | 1.016x (model said ~18.5 µs, got ~1 µs); MoE launch-only fusion ~0 | in a captured graph kernels already run back-to-back |
| L33 | 2 waves/SIMD for attention {attn} | blocked (415 regs > 256); cross-step SWP lost in every variant | register wall |
| L34 | defer a weight-streaming GEMM into idle CTAs during attention {attn} | S56 +16% slower | HBM contention with the K/V stream; region already at its load floor |
| L35 | prefetch expert weights during the front {moe} {qwen} | 0.31 µs/MB cost vs 0.12 µs/MB saved; +2..10 µs | no idle HBM window; overlap only through bytes that must be read anyway |
| L36 | one-launch tail (unpool + all-gather fused) {moe} | 0.4-8.5% slower; tail push in epilogue -0.64% | tail is xGMI-latency bound, not launch bound |
| L37 | fold finalize rows into the expert GEMM {moe} | -2.2% at M56 | Triton row body ~9 µs slower than the HIP finalize |
| L38 | G1+G2 dependent grid ordered by program_id {moe} | deadlock (M32 hang) | program_id order does not guarantee residency; use ticket claim |
| L39 | rewrite tuned production expert GEMMs in another DSL to fit the fused kernel {moe} {qwen} | 5-10% slower; 13-19% of HBM | a compiler tile inside a fused kernel loses to a tuned library kernel; charge it to the fusion |
| L40 | full expert replication for EP balance {moe} | 1.18x but +5.1 GB per rank per layer | not deployable; use partial redundancy |
| L41 | helper CTAs for a phase gated by cross-rank arrival {attn-out} | -15% | the phase waits on remote RS arrival, not on local work |
| L42 | pull-mode all-gather {attn-out} | -30% | 2.6x remote bytes plus remote polling; push instead |
| L43 | default-off arm code compiled into the hot instance {attn-out} | +1.4 µs | changes register allocation; compile arms out |
| L44 | per-row-block RS push pipelining after loads overlap {attn-out} | negative | in-order vmcnt |
| L45 | whole-grid G1 -> G2 barrier with system-scope tickets {qwen} | 0.837x, ~71 µs handshakes | sync scope too wide |
| L46 | continuous cross-item weight ring / barrier-decoupled MFMA {qwen} | 3-6 µs slower / neutral with 43 spills | register budget |
| L47 | Stream-K for the skinny G1 {qwen} | 0.891x (hybrid 0.968x); mixed-mode process faulted | counters shared between instances |
| L48 | cross-unit L2 weight prefetch {qwen} | 0.945-0.993x, worse with depth | in-order vmcnt plus XCD L2 overflow |
| L49 | move the act quant into the G2 A-load {qwen} | 0.962x / ~0.79x | work moved onto the critical path |
| L50 | per-expert staged readiness at T=64 {qwen} | -2..-4.4% (kept at T<=32) | machinery with little window on balanced routes |
| L51 | software pipelining across attention steps (SWP, sched_group_barrier) {attn} | 101.3 -> 102.6..110.5 µs; AGPR 160 -> 176-192 | region at ~89% load floor |
| L52 | prefetch depth NPF 3/4, o_proj PD 3/4, merge batch 32 {attn} | no gain or -1..-2% | not the binding resource |
| L53 | attention prologue prefetch before the QK epilogue {attn} | F56 attention 190 µs | competes with the epilogue loads |
| L54 | branchless attention step body {attn} | +50 µs | +~128 VALU per step at 1 wave/SIMD |
| L55 | L2/MALL warm-up of Wo {attn} | S56 -1.3% | extra read |
| L56 | `-amdgpu-mfma-vgpr-form`, asm register pinning {attn} | 0 µs | accvgpr copies were not the cost |
| L57 | `v_readfirstlane` on a VMEM-loaded page id {attn} | +50 µs at F56 | forces vmcnt, drains all earlier K/V prefetch |

## Structural traps (T1..T15)

1. **Half replacement**: new readiness/peek grafted onto the old coarse-barrier body keeps both
   (8.14 vs 7.4 ms floor). Delete the old body. Tell: barrier code still in the drain, zero peek sites.
2. **Coupled levers measured one at a time** (co-residency + fine readiness + deeper pipeline) each
   fail alone. One build, one activation set, intermediate steps judged on function.
3. **Constants exported as switches**: large-batch constants on small batches (LDS overflow, wave
   asserts). Derive per bucket.
4. **Silent fallback**: `ENV==1 && predicate` path measured in its slow form. Print the path once per
   process; refuse numbers without the marker.
5. **Fusion deletes its own instruments**: a wait timer in a kernel no longer called reads 0.
6. **Summing stage timers after overlap** (62.4 -> 102.9 µs summed while span fell 61.6 -> 37.0 µs).
7. **Whole-grid-join arm read as a candidate**: it is the control; wins on imbalanced routes, loses
   on balanced ones.
8. **Route gate resolved once and cached under graph capture**: one graph per path + host-side
   per-batch statistic.
9. **Static ISA screen closing a scheduling direction**: an ISA-identical change was 0.4-1.6% faster.
10. **Lease-only kernels**: a body calling the comm runtime at trace time cannot be compile-only
    screened; find out on day one, plan instrumented multi-question runs.
11. **Kernel fixed to a batch range the recipe leaves**: batch <= 8 gave +7.9% e2e at c16, ~0 at
    c36/c40; a new recipe moved c40 median batch 9 -> 15, coverage 41% -> 8%. Re-derive coverage at
    every recipe change.
12. **Unknown production path**: at <= 16 rows production fused unpool into the next boundary with
    no FP8 input; both kernels fell back for batch 1-2 (53% of verify time at c10). Log the path per
    batch size in serving.
13. **Faster kernels expose latent distributed bugs.** A base DFLASH TP desync (rank 0 draft tokens
    differed; only accept length synced) became a deadlock in the production all-reduce. Run a
    cross-rank token-consistency check; run base and candidate with the same fix.
14. **Host checks run only at graph capture**: the kernel must bound itself (trap with a record) and
    the caller keep replays within captured limits.
15. **Profiler-induced rank skew** (`torch.profiler` starts ranks apart): spin bounds must exceed
    it; tests barrier before each eager call.

## Hang / fault checklist (in order, H1..H12)
1. Residency from emitted metadata (VGPR+AGPR, LDS x WG/CU) vs grid; one added value can cross it.
2. Every waited/atomic address inside its allocation for the largest size and grid.
3. No clear of a word another CTA may already count into in the same launch.
4. A waiting unit is never claimable before all units it waits on are claimed by resident CTAs;
   claim mapping is a bijection.
5. Monotone words waited with `>=`, never `==`.
6. Coordinator owes workers nothing after its coordination point (acyclic).
7. Every per-launch metadata reader waits on that launch's readiness flag (not only one role).
8. Producer/consumer share one index and payload format derived from one source.
9. Deterministic fault on every rank persisting when the new store becomes a benign constant store
   => codegen/regalloc frame fault: shrink live ranges, pin bases to SGPR, bound buffer resources.
10. Grid fully resident before any CTA waits on another (program_id-ordered dependent grids are
    not); assert from metadata, claim by ticket.
11. Every rank issues the same call sequence per instance (IPC rings keyed by call counters); check
    the serving scheduler's batches are identical across TP ranks.
12. Bounded spins with an error record (site, epoch, observed) and a trap; a record-only build (no
    trap, short bound) for diagnosis.
