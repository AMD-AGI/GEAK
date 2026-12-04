# 09 — In the middle of a fusion: diagnose, pick the next lever, iterate

For a fused skeleton that is correct but not fast (Steps 4-6 of `SKILL.md` §2). Worked example §6
(Muse attention 0.685x -> 1.174x; its three largest jumps came from a measurement, not a new idea);
MegaMoE reasoning in `05` §A.1, §B.1.

## 1. The loop (one round)

```
1. timeline   per-region end stamps, median and max over CTAs, critical path         (§2, tools/)
2. floor      per region: bytes / bandwidth, FLOPs / peak, serial hops x latency      (§3 worksheet)
3. pick       the region ON the critical path with the largest (time - floor)
4. symptom    classify it with the §4 table -> lever in `02`, rows of `04` not to retry
5. bound      expected saving <= min(time - floor, slack to the next critical path)
6. build      one lever as a compile-time arm (default off until it wins), read ISA/metadata (§5)
7. measure    paired A/B against the same tree with the arm off + re-stamp the timeline
8. record     region table, lever, result, any new "do not retry" row (§7 template)
```

Do step 2 before the first lever: Muse rounds 8-11 tuned a step loop already at ~89 of ~101 µs of its
load + convert floor (every variant capped at ~11 µs, most lost). Stop rule: 2-3 rounds in a row below
the ~2-3% per-pair resolution => change the structure, cut bytes, or stop.

## 2. Region timeline inside one fused kernel

`tools/region_stamp.h` (HIP) + `tools/region_timeline.py`; FlyDSL busy/wait form: `03` §2.

### 2.1 Instrumenting a HIP kernel

```cpp
#include "region_stamp.h"          // compiled in only with -DREGION_STAMP=1
enum { S_ENTRY, S_A_END, S_B_END, S_WAIT_END, S_C_END, NSLOTS };
__global__ void fused(..., uint64_t* stamps) {
  RS_MARK_NOSYNC(stamps, NSLOTS, S_ENTRY);
  region_a();  RS_MARK(stamps, NSLOTS, S_A_END);    // __syncthreads, thread 0 writes wall_clock64()
  region_b();  RS_MARK(stamps, NSLOTS, S_B_END);    // publish: stamp after the release/waitcnt
  wait_ready(); RS_MARK(stamps, NSLOTS, S_WAIT_END);
  region_c();  RS_MARK(stamps, NSLOTS, S_C_END);
}
```
Host: allocate `ncta * NSLOTS` u64, launch, copy back, write `stamps_rank<r>_rep<i>.bin` (raw u64)
and `meta.json` `{"nslots", "ncta", "tick_hz", "names"}`; `tick_hz` = `hipDeviceAttributeWallClockRate`
(kHz) x 1000 (100 MHz on MI355X). A persistent kernel stamps the end of the *last* item of a region,
or one slot per (region, item).

Rules:
- `RS_MARK` = `__syncthreads()` then stamp (whole CTA left); `RS_MARK_NOSYNC` = wave 0 arrival (for
  wave-specialized code). Latency numbers only from the build without stamps.
- `wall_clock64()` (`s_memrealtime`, constant rate), never `clock64()` (DPM).
- Stamp publishing regions after the release/`s_waitcnt` that makes data visible.
- Replay **back to back** like the A/B; a host sync per replay puts launch skew into the first
  cross-rank wait (Muse RS/AG 29-36 µs that way, 7-8 µs back to back).
- Never compare stamps across GPUs; compare per-rank spans and durations.
- After a grid join CTA stamps spread 1.25-1.73 µs on MI355X: CTA differences under ~2 µs are noise.
  First-to-last stamp under-read device time ~4% and harness time ~9%: decide with the A/B, explain
  with stamps.

### 2.2 Reading the table and the critical path

`python3 tools/region_timeline.py DIR --wait wait:publish` — `--wait R:P` declares a grid-wide edge
(region R of every CTA waits for region P of all CTAs). The critical path walks back from the latest
region end and at a declared wait jumps to the CTA whose P ended last. Example (256 CTAs, CTA k
streams 1 + k%4 MB):

```
region          end med  end max   imbal  dur med  dur max slow CTA
load             278.66   464.08  186.86   278.22   463.52      127
publish          281.18   466.76  187.10     2.48     4.40      127
wait             469.72   470.59    0.92   189.64   369.48        3
reduce           472.98   473.99    1.01     3.24     4.64      116
critical path: CTA 67 load 463.52 us, publish 2.68 -> CTA 196 wait<-2 3.83 (gated by CTA 67), reduce 3.40
```
- Producer `imbal` (end max - median; 187 µs) reappears as the consumers' median wait (190 µs): the
  cause of a long wait is upstream imbalance, not the wait mechanism.
- The `wait<-P` segment = publication + polling latency: large -> sync scope/fences (`02` §C); small
  with long waits -> producer balance (`02` B11/B6).
- The largest `work` segment on the path is the step-3 candidate; compare with its floor first.
- Ablation builds: loads only (math removed) = load floor (Muse QKV 1.8 vs 4.2 µs: 2.4 µs MFMA tail);
  no loads = if still slow, VALU/latency bound (Muse attention 170 of 187 µs); single lever off =
  attribution.
- Liveness: a bounded spin records every spinner (code, observed, target) or each CTA's last region
  (Muse recorded only the first timeout; a downstream AG wait hid the upstream o_proj stall).

## 3. Floor of each region (worksheet)

### 3.1 Calibration numbers (MI355X measured on ROCm 7.2; re-measure on yours with a streaming-read kernel and a large GEMM)

| quantity | MI355X (gfx950) | MI300X (gfx942) |
|---|---|---|
| CUs / XCDs / LDS per CU | 256 / 8 / 160 KB | 304 / 8 / 64 KB |
| HBM vendor peak | 8.0 TB/s | 5.3 TB/s |
| HBM streaming read measured (>= 512 MB, 16 B nontemporal, 4-8 CTA/CU) | **7.0-7.1 TB/s** | measure |
| HBM achieved in fused kernels | 6.9 (MegaMoE weights), ~6.2 (Muse), 5.2 (37.7 MB stream, issue bound) | — |
| working set < 256 MB MALL, graph-replayed | partly MALL-served; region becomes issue/latency bound | same |
| BF16 / FP8 GEMM achieved, 8192^3 (torch / `_scaled_mm`) | 1.27 / 2.66 PFLOP/s | measure |
| vendor dense peak BF16 / FP8 / MXFP4 | 2.5 / 5.0 / 10 PFLOP/s | 1.3 / 2.6 / — |
| one peer copy, torch, 2 GB | 60 GB/s | measure |
| cross-rank flag round trip | ~1-3 µs | measure |
| `wall_clock64` rate | 100 MHz | read `hipDeviceAttributeWallClockRate` |

HBM floor = 7.0 TB/s; >= ~88% (~6.2 TB/s) = "at the floor". Use the achieved GEMM rate at the emitted
instruction shape, not peak (skinny shapes far lower: Triton fp8 skinny 13-19% of HBM). Measure
cross-rank bandwidth with the kernel's own all-peer pattern, not the single-peer copy.

### 3.2 Steps (per region on the timeline)

1. **Bytes that must move**: HBM reads needed once (weights + scales, activations, KV + scales/page
   tables, metadata; each tensor once, duplicates are a finding); writes (outputs, partials, scratch)
   + partial re-reads; on-die-only bytes (working set < MALL in a graph, or same-XCD within the
   region) don't count; cross-rank bytes per peer per direction.
2. **Math**: FLOPs at the emitted MFMA dtype/shape (2·M·N·K), plus unhidden VALU (exp, convert, norm).
3. **Serial hops**: non-overlappable dependent steps x latency (HBM load ~1-2 µs under load, flag/xGMI
   round trip).
4. **Floor** = max(HBM bytes / 7.0 TB/s, FLOPs / achieved rate, link bytes / link rate) + unoverlapped
   hops x latency.
5. **Efficiency** = floor / measured critical-path segment; **gap** = measured - floor.
6. Decide: efficiency >= ~0.85-0.9 -> only byte cuts pay (S6); close reordering, prefetch depth, extra
   waves, SWP and record why. Large gap off the critical path -> no gain until its slack is gone.
   Pick the critical-path region with the largest gap; saving <= min(gap, slack).

### 3.3 Two checks that found the largest losses
- **Bytes fetched vs needed** (`rocprofv3 --pmc FETCH_SIZE`, KB, or achieved bytes/time vs step 1):
  Muse attention fetched each 256 B K/V row once per 64 B slice (2x), 153 -> 122 µs once fixed.
- **Near the floor only byte cuts pay**: at 89 of 101 µs every step-loop reordering was capped at
  ~11 µs and lost.

### 3.4 Worked floor: MegaMoE weight streaming, 64 tok/rank (gfx950)

```
weights per expert  W1 22 MB + 0.69 MB scales, W2 11 MB + 0.34 MB scales = 34.0 MB
active experts      48 per rank (48*(1-(1-1/48)^384) ~ 48)
HBM bytes / floor   48 x 34.0 MB = 1.63-1.68 GB -> 233-240 µs at 7.0 TB/s
math                ~51 GFLOP -> ~10 µs at MXFP4 rates: not binding
measured / gap      ~291 µs / ~51-58 µs: front end 20-21 µs (P2P floor 11-12), per-XCD GEMM1 spread
                    36-40 µs, combine tail ~4 µs
decision            GEMMs ~1.12x of HBM ideal: no extra reads, no deeper prefetch (L1, L4);
                    remaining levers are front-end latency and XCD imbalance
```

## 4. Symptom -> lever -> do not retry

Levers are `02` ids; do-not-retry are `04` rows (`L` losses, `T` traps, `H` hang checks).

| # | symptom | how you see it | first check | levers (`02`) | do not retry (`04`) |
|---|---|---|---|---|---|
| S1 | a region is slower than its standalone tuned kernel | region `dur` (§2) > standalone kernel time at the same shape; stage meter busy > baseline | bytes fetched vs needed (§3.3); tuned tile/unit config carried over?; claim order vs original grid mapping; spills (§5) | E1-E2 tuned configs, B1-B3 claim order and heads, G1 wave per KV head, G10 loads first, F1-F3 codegen | L39 rewrite tuned stage in another DSL, L7 smaller tiles, L21 strided shard, L20 nested loop |
| S2 | long wait for producer readiness | `wait` region long; critical path jumps to a producer CTA (`wait<-P`) | split it: producer tail (`imbal` of P large) vs publication latency (`wait<-P` segment large) vs consumer idle with nothing issued | tail: B11 balance, B6 tail shaping, LPT order; publication: C2-C3, C6, C8, C9; idle consumer: A1, A6, G9 issue dependency-free loads before the wait, B7 fill while waiting, B9 phase-staggered queues | L27 fine readiness on balanced routes, L28 speculative claim, L15 ungated preemption, L31/L45 grid barriers, L5 claim-ahead |
| S3 | long cross-rank wait | wait on a peer flag dominates; per-rank spans differ | host-sync artifact (§2.1, replay back to back); no-payload control (`03` §1); link bytes vs round trips | B10 publish once per destination, B12 rank balance, B14 rotate peers / push, C10 buffer stores, C11 data as flag, A11 reductions inside the comm | L41 helper CTAs gated by remote arrival, L42 pull-mode, L36 one-launch tail, L8 pre-open gate |
| S4 | spills, scratch, VGPR+AGPR at the limit | `.vgpr_spill_count`, `.private_segment_fixed_size` > 0, `scratch_` in the hot loop (§5) | which live range: hoisted constants, descriptors in the outer frame, nested loop, default-off arms | F1 anchor constants, F5 no nested loop / descriptors in unit frame, F11 compile out arms, F2 uniform values in SGPR, E3 LDS by lifetime | L3 deeper buffering, L46 continuous ring, L25 cutting LDS when VGPR binds, L33 2 waves/SIMD, T9 static screen as proof |
| S5 | idle CTAs at the tail or during a region | `imbal` large on the last region; high CTA ids with no item; stamps end early | is the region HBM bound (§3)? idle CTAs cannot add bandwidth | B6 tail shaping, B11 balance, B2 chunk size, G8 merge units on idle CTAs, A9 reduction as third queue | L34 weight stream on idle CTAs (+16%), L2 stealing across XCDs, L24 larger chunks |
| S6 | region at the HBM ceiling | §3 efficiency >= ~0.85-0.9 (>= ~6.2 TB/s achieved on MI355X) | is every byte needed: duplicates, format, precision of partials, over-fetch | B10 dedup, G7 bf16 partials, data format, G1 over-fetch fix, keep reused weights in L2 (B1, not L22) | L51 software pipelining, L52 deeper prefetch, L4 lookahead 3/4, L33 2 waves, L1 / L35 / L55 extra early reads, L48 cross-unit prefetch |
| S7 | time between regions; whole-grid sync | gap between one region's max end and the next region's start on every CTA | grid barriers left on the default path? | C9 readiness edges, G11 last arriver, A6 hoist setup | L31 barrier-phased skeleton, L19 / L32 "one launch" as goal |
| S8 | long chain of small dependent steps at 1 CTA/CU | many short regions on the critical path, each ~1-2 µs | count hops x latency (§3.2 step 3) | G10 issue all loads before math, G2 fewer longer pieces, G12 single-round merge, A11 split-K inside the comm | more CTAs per item; finer pieces |
| S9 | prefetch or weight stream gives no net gain, or only moves time between regions | A/B neutral; stamps show one region faster and the next slower | does it share the in-order `vmcnt` with latency-critical loads (§5)? | A5 issue order, G9 split arrive/wait around the stream, separate waves or direct-to-LDS | register prefetch from the same waves, L55 warm-up loads, L53 prologue prefetch before the epilogue |
| S10 | `vmcnt(0)` / `readfirstlane` inside the hot loop | ISA of the loop (§5) | conditional reload into loop-carried slots; uniform id loaded by VMEM | F10 unconditional loads, G6 clamped reload, G5 page ids in LDS as vector values | L57 `readfirstlane` on a VMEM-loaded index |
| S11 | step body VALU bound at 1 wave/SIMD | no-load ablation still slow (§2.2) | VALU per step; register count | G4 scale folding, denominator by MFMA, F12 wider MFMA, G3 static softmax (check headroom) | L54 branchless step body, L33 2 waves without a register diet |
| S12 | hang or timeout after a structural change | bounded spin record, last region per CTA | which spinner, observed vs target, for every spinner | `04` H1-H12; ISA diff of the stalled region; scratch aliasing between regions | retrying the change without the root cause; L38 program_id ordering |
| S13 | lever wins in isolation, loses in the build | A/B of the build vs single-lever-off | registers or vmcnt order changed elsewhere (§5 metadata diff) | re-read metadata; single-lever-off attribution | T2 judging coupled levers one at a time, L43 runtime-off arm compiled in |

## 5. Reading ISA and resource metadata

Read after every structural change (commands verified on ROCm 7.2 / gfx950; use `gfx942` on MI300X).

### 5.1 HIP

```bash
# compile-time resource remark: VGPRs / AGPRs / ScratchSize / Occupancy [waves/SIMD] / spills / LDS
hipcc -O3 --offload-arch=gfx950 -Rpass-analysis=kernel-resource-usage -c k.hip -o k.o
# keep assembly (k-hip-amdgcn-amd-amdhsa-gfx950.s) and device ELF (...gfx950.out, readable directly)
hipcc -O3 --offload-arch=gfx950 --genco -save-temps k.hip -o k.co
# --genco output is an offload bundle: unbundle before readobj/objdump
/opt/rocm/llvm/bin/clang-offload-bundler --unbundle --type=o --input=k.co \
    --targets=hipv4-amdgcn-amd-amdhsa--gfx950 --output=k_gfx950.co
# metadata: .vgpr_count .agpr_count .sgpr_count .*_spill_count .group/.private_segment_fixed_size
/opt/rocm/llvm/bin/llvm-readobj --notes k_gfx950.co | grep -E "\.name:|_count|segment_fixed_size"
# code objects inside an executable / .so (prebuilt .co/.hsaco: readobj directly; roc-obj deprecated)
/opt/rocm/llvm/bin/llvm-objdump --offloading lib.so
# disassembly, with source lines if built with -gline-tables-only
/opt/rocm/llvm/bin/llvm-objdump -d -l --mcpu=gfx950 k_gfx950.co > k.dis
```

### 5.2 Triton (AMD backend, Triton 3.x)

```python
c = kernel[grid](...)                 # returns the CompiledKernel
c.asm["amdgcn"]; c.asm["hsaco"]       # also "ttir", "ttgir", "llir"
c.n_regs, c.n_spills                  # VGPRs and spills of this specialization
c.metadata.shared, c.metadata.num_warps, c.metadata.waves_per_eu
```
- Cache (`TRITON_CACHE_DIR`, default `~/.triton/cache/<hash>/`): `<kernel>.amdgcn` (same metadata
  block as HIP), `<kernel>.hsaco` (readobj/objdump as §5.1), `<kernel>.json`, `.ttgir`, `.llir`.
- `AMDGCN_ENABLE_DUMP=1` prints assembly to **stdout** only when actually compiled: empty the cache or
  set `TRITON_ALWAYS_COMPILE=1`.
- Each constexpr/specialization is a separate binary; read the one the timed run launched.

FlyDSL: GEAK `knowledge/gfx950_lowering.md` (COMPILE_ONLY=1 ISA dump; profiler VGPR column is in
units of 2 on gfx950 — read `.vgpr_count` from the code object).

### 5.3 Occupancy from the metadata

```
regs per wave   = roundup(vgpr, 4) + agpr  (unified 512-entry file per SIMD lane on gfx90a/942/950;
                  allocation granule 8)
waves per SIMD  = min(8, floor(512 / roundup(regs per wave, 8)))
WGs per CU (reg)= floor(4 * waves per SIMD / waves per WG)          (4 SIMDs per CU)
WGs per CU (LDS)= floor(LDS per CU / group_segment_fixed_size)       (160 KB gfx950, 64 KB gfx942)
WGs per CU      = min of the two (and the hardware WG limit)
```
Example: 256 VGPR + 0 AGPR, 512 threads (8 waves) -> 2 waves/SIMD -> 1 WG/CU, whatever the LDS.
Cross-check with the `Occupancy [waves/SIMD]` remark. A persistent grid must be <= WGs per CU x CUs
(residency is correctness, `02` E5).

### 5.4 Finding and reading the hot loop
The loop = block between a label and a backward `s_cbranch_*` (objdump shows a large unsigned offset,
e.g. `s_cbranch_execnz 65520`). Grep inside it:
- `s_waitcnt vmcnt(0)`: full drain. `vmcnt(N)` is in issue order, so it drains every earlier load
  (prefetches too). Causes: phi copy of loop-carried load registers (conditional reload),
  `v_readfirstlane` of a loaded value, a conditional load.
- `v_readfirstlane_b32` after a VMEM load: waits on that load and everything before it.
- `scratch_load`/`scratch_store` (or private-segment `buffer_*`): spills.
- `v_accvgpr_read`/`write` storms: AGPR copies around MFMA.
- peer `global_store`/`buffer_store` followed by `vmcnt(0)`: one link round trip per store.
- the MFMA variant emitted (`v_mfma_f32_16x16x128_f8f6f4` vs four `16x16x32`), `s_barrier` per K block.

### 5.5 Checking that a disabled branch did not change the kernel
A runtime-off arm can change registers/scheduling (+1.4 µs `{attn-out}`, L43). Build pristine, arm
compiled out, arm compiled in but off: `sha256sum` of the disassembly (or `.out`) of "compiled out"
must equal pristine; diff metadata (`vgpr_count`, `agpr_count`, spills, `group_segment_fixed_size`)
and hot-loop instruction counts of "compiled in, off". Any difference => compile-time switch.

## 6. Worked example: Muse Spark attention block (TP4, gfx950), 0.685x -> 1.174x

| R | what the measurement showed | diagnosis | lever | geomean after |
|---|---|---|---|---|
| 1 | F56 attention bound by the longest request (equal split per request) | imbalance | token-balanced pieces (8 launches still) | F56 1.22x alone |
| 2 | one launch, grid barriers: attention 187 vs 116 µs; no-load build still 170 µs; S56 front + tail 80 µs > whole 70 µs baseline | region inefficiency + barriers; fusion measured nothing yet | none (skeleton) | 0.685 |
| 3 | RS/AG 48/37 µs only with host sync (7-11 µs back to back); 4 waves walked one segment | measurement artifact; 2x over-fetch | wave = KV head, full rows; static softmax 177 -> 161 µs; QKV in 256 equal units 29 -> 12 µs | 0.859 |
| 3 | region table: 4 barriers ~18 µs at S56, ~6 µs each | barriers now the binding cost | — | |
| 4 | barriers -> counters ~7 µs; Wo prefetch in any position: no net change | Wo shares the in-order vmcnt with the merge | readiness counters; QSMIN=4 (partials as large as K/V at 2 steps) -5 µs | 0.937 |
| 5 | ISA: `vmcnt(0)` every NPF steps in the K/V loop | conditional reload made the slots a phi | unconditional clamped reload 125.7 -> 114.5 µs; page ids in LDS; scale folded into Q; last barrier removed; arrive/wait split around Wo 164.6 -> 157.1 µs | 1.064 |
| 6 | merge 11 µs vs 3.7 µs baseline; high CTA ids idle | merge on the critical path, idle CTAs | merge units on idle CTAs; bf16 partials (half the bytes) | 1.081 |
| 7 | o_proj tail 10+ µs after the last slab | serial o_proj + RS chain | split-K x2 exchanged in the RS; single-round sliding merge | 1.118 |
| 8 | attention per-CU throughput bound | load pipeline depth | deeper K/V pipeline, warm page ids | 1.156 |
| 9 | register report 255 VGPR + 160 AGPR; loads + convert 89 of 101 µs | at the byte floor; 2 waves infeasible | (SWP lost in all variants) -> stop step-loop levers | 1.149 |
| 10 | full timeline: F56 attention 96 of 150 µs; S56 ~144 CTAs idle 18-30 µs | F floor-bound; S has idle CTAs | (gate GEMM deferral hung) | 1.155 |
| 11 | gate weights on idle CTAs: S56 +16% | HBM contention: S region was not compute-idle | dead end recorded | 1.150 |
| 12 | weight issue at 2.1-2.9 µs (serial segment table); loads-only ablation: MFMA tail 2.4 µs | issue latency + MFMA tail on the head of the critical path | loads at entry, lane-parallel table, 16x16x128 MFMA, epilogue prefetch: ~4 µs, 1:1 at the tail | **1.174** |

Lessons: rounds 3 and 5 were won by reading data (artifact, over-fetch, ISA); round 9's floor
calculation stopped step-loop tuning; rounds 4, 10, 11 are the two costly misreads (a prefetch sharing
the vmcnt queue; CTAs idle because the region is memory bound).

## 7. Round log template

```
round N   build <sha>   default path = <arms on>
region | median end | max end | dur on path | bytes / FLOPs / hops | floor (kind) | efficiency | gap | critical path? | note
-------+------------+---------+-------------+----------------------+--------------+------------+-----+----------------+-----
a qkv  |            |         |              |     |                |
...
binding now:   <region>, <symptom S# of §4>
lever:         <02 id>, arm <flag>, expected saving <= <µs> (gap) and <= <µs> (slack)
not retried:   <04 L/T/H ids checked>
result:        paired A/B <ratio> (n, wins, null), re-stamp <region deltas>, ISA/metadata <vgpr, spills, vmcnt>
new dead end:  <row for 04, with the measurement>
```
