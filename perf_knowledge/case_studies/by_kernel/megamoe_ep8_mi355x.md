---
title: MegaMoE EP8 on 8x MI355X — size regimes, measured fused results, operator traps
kind: case_study
operator: fused_moe_grouped_gemm
backend: flydsl
gens: [gfx950]
dtypes: [mxfp8, mxfp4]
regimes: [prefill, decode, both]
status: experimental
updated: 2026-12-01
sources:
  - GEAK kernel_workflow mode=mega runs, 8x MI355X, aiter MegaMoE V2 (FlyDSL), 2026-09..2026-11
  - perf_knowledge/expert_skills/skills/megamoe_ep_mega_fusion
  - perf_knowledge/expert_skills/skills/megamoe_small_mtpr_fusion
---

# MegaMoE EP8 on 8x MI355X

> All numbers are **measured-by-us** (rank-max, CUDA graph, one 8x MI355X box, frozen baseline =
> the 4-launch aiter MegaMoE V2 path). They are planning anchors for this operator and this machine:
> re-measure the baseline at your size before relying on any of them. The general method is in
> `[[optimization/multi_gpu_fusion/README.md]]`.

## Context
EP8 MoE block: dispatch → GEMM1 → GEMM2 → combine across 8 ranks. 384 experts (48 per rank), topk 6,
hidden 7168, inter 3072, MXFP8 activations and MXFP4 weights (1x32 blocks, e8m0 scales), SwiGLU.
`T` = tokens per rank; the operator is built for capacity `mtpr` (`max_tok_per_rank`).

## First-order model
| quantity | value |
|---|---|
| routed rows per rank | `6T` (uniform routing) |
| active local experts | `48·(1−(1−1/48)^(6T))`: T=1 → 5.7, 8 → 30.7, 32 → 47.8, ≥64 → 48 |
| weights, all 48 experts | ≈1.68 GB → ≈244 µs at 6.9 TB/s (measured HBM read ceiling) |
| math per rank | ≈0.16 µs·T at ~5 PFLOP/s MXFP4 |
| compute/weight ridge | T ≈ 1500 |
| dispatch payload per rank | ≈7 KiB·6T; ≈363 MB at T=8192 (xGMI-bound) |

## Baseline and best fused result
Paired CUDA-graph A/B against the frozen 4-launch baseline, 3 rounds per size (a range finder; the full workflow
re-test is stricter). "T / cap" = tokens per rank / operator capacity (`max_tok_per_rank`).

| T / cap | best known | launches | structure |
|---|---|---|---|
| 1 / 64 | 1.31x | 1 | single persistent kernel (v3.5); only ~6 experts per rank are touched |
| 16 / 64, 32 / 64, 32 / 32 | 1.16-1.17x | 1 | single persistent kernel (v3.5) |
| 64 / 64 | 1.17-1.19x (frozen 0.345 ms -> 0.295 ms) | 1 | single persistent kernel (v3.5) |
| 84 / 128, 128 / 128 | 1.16x, 1.15x | 1 | single kernel with decode-bucket GEMM2 configs, multi-round send, work split evenly over the 8 XCDs (v3.2-decode) |
| 168 / 256 | 1.19x | 1 | v3.2-decode |
| 256 / 256 | 1.035x (single kernel 0.97x) | 2 | two-launch pipeline |
| 512-1024 | 1.05-1.06x | 2 | two-launch pipeline (earlier build) |
| 2048, 4096 | 1.10x, 1.21x | 2 | two-launch pipeline (earlier build; the 8192 tuning gives 1.08x, 1.18x) |
| 8192 | 1.22x (frozen 4.68 ms -> 3.85 ms; 1.155x certified run) | 2 | two-launch pipeline, 8192 tuning (`megamoe_ep_mega_fusion`) |
| 16384 | 1.19x | 2 | two-launch pipeline, 8192 tuning |

- The structure boundary is near **200 tokens/rank**: a capacity-256 operator called with 168 tokens is best as one
  kernel, with 256 tokens as the two-launch pipeline. The two-launch pipeline loses at 128 and below (0.88-0.90x).
- The v3.5 kernel asserts at capacities above 64 (its GEMM2 tile and residency assumptions); v3.2-decode covers 128 /
  256 but lacks v3.3-v3.5's later levers and is ~4% slower at 64.
- The single kernel loses at 256 / 256 because a 32-row GEMM2 M-tile splits ~35-row experts into two tiles and reads
  their weights twice; a 64-row tile at 256 and above avoids it.
- Large-token levers are size-tuned: the 8192 tuning is best at 8192 and 16384 and worse than the earlier build at
  2048 and 4096.
- GEAK `mode=mega` without any expert skill reached **1.13x at MTPR 64** and **1.16x at MTPR 8192**.

### Where the 64-token gain came from (roofline efficiency 68.1% -> 76.5%, 1.13x)
| step | cumulative |
|---|---|
| fuse quant, dispatch, GEMM1, GEMM2 and combine into one kernel, with GEMM1/GEMM2 tiles overlapped | 1.06x |
| overlap GEMM2 results with the combine transfer | 1.11x |
| remove extra waits and synchronization | 1.12x |
| prefetch GEMM2 weights into cache | 1.13x |

### What the deployed workload actually calls (InferenceX agentic, DeepSeek-V4-Pro, EP8)
- The deployment builds **one capacity-8192 instance for every call**. Decode calls carry 70-112 rows per rank at
  conc 128, 84-196 at conc 256, 140-308 at conc 384; full 8192-token prefill chunks are 14-35% of MoE time.
  MegaMoE is about 32% of rank wall time.
- A capacity-matched instance alone is already much faster at small T than the deployed capacity-8192 one (about
  0.5x the time at 1 token, 0.8x at 64), so capacity-bucketed instances are a large part of the real gain, and a
  `_mtpr<cap>` guard measured against a same-capacity baseline understates it.
- A hand-built package (decode single kernel per bucket + prefill pipeline) measured +10-11% e2e at conc 128/256 and
  +3% at conc 384, GSM8K unchanged.

## Regimes
- **Latency / partial weights (T ≈ 1–8).** 6–31 of 48 experts touched; fixed costs dominate (launch
  gaps, cross-rank handshakes at ~1–3 µs each, count exchange, combine). Levers: one launch, no work
  for empty experts, fewest round trips (fold counts into the payload signal, parity instead of a reset
  handshake), whole grid resident, no grid barrier; split per-expert N-stripes across CUs because M is
  tiny.
- **Weight streaming (T ≈ 32–1024).** All experts active; the floor is reading 1.68 GB once. At T=64
  the best was ~291 µs graph time: GEMMs ≈1.12x the HBM ideal, front end ≈20 µs, combine tail ≈4 µs.
  Levers: one persistent kernel; each weight byte read once with per-CU contiguous chunks and
  non-temporal loads; GEMM2 on an m-tile as soon as its GEMM1 stripes finish (per-tile counters);
  overlap the front end only through bytes already in flight; combine fused into the tail. The
  single kernel holds up to ~200 tokens/rank; from 256 the two-launch pipeline wins (see the table).
- **Compute + communication (T ≥ ~2048).** Math and payloads both exceed the weight read. Levers:
  persistent two-launch pipeline (quantization separate), stripe-level GEMM1 completion feeding GEMM2,
  GEMM2 preemption under skew, in-kernel combine after local drain, block-FP8 transport. Single-kernel
  tricks that need the whole problem in one resident wave do not transfer.

## What held in every regime
1. ~6.9 TB/s only with per-workgroup contiguous chunks and non-temporal loads; flush caches with reads,
   not `fill_`; MALL prefetch did not help.
2. Every extra early HBM read (warm-up, preloading the next stage during the front end) cost +1–10 µs.
3. Whole-grid residency is required for any kernel that waits on other CTAs; an extra reducer beyond
   per-XCD residency deadlocked.
4. Cross-rank readiness must be epoch/parity monotone and replay-safe; test ≥100 calls with alternating
   inputs and one hot source rank that moves each call (symmetric skew caught 0/32 stale reads, a moving
   hot rank 32/32).
5. Give each wave its own copy of control words; a shared LDS word overwritten without a barrier made
   repeated identical calls differ by relL2 0.04–0.08.
6. Work stealing across XCDs re-reads A from HBM and lost every time at T=64.
7. Do not build one structure for buckets in different regimes: a run that did held its small bucket
   within ~1% of baseline for 13 rounds. One run per regime, then integrate behind a dispatch rule.

## Operator-specific traps
- Kernels calling mori shmem primitives (`wait_until_equals`, `fence_system_acquire`,
  `CrossDeviceBarrier`) bind them at trace time: no standalone compile, lease-only.
- A producer→consumer argument for combine must be threaded through the host op wrapper
  (`flydsl_dispatch_combine_intranode_op.py`), not only the kernel body.
- Double-buffering the peer-written combine input needs a device-side epoch; host parity is frozen at
  graph capture.
- The GEMM2 hidden vector spans `num_n_blocks` blocks: a per-token wait expects
  `topk × num_n_blocks` arrivals.
- Fused BN > 512 silently dropped columns; a same-input sequential sweep hid it through stale buffers.
- The MORI teardown can make torchrun exit nonzero after a complete result; nothing else is admissible.

## Positive control that passed
Copy the whole workspace **with `csrc`** (the build needs `aiter_enum.h`). In `compile_mega_moe_stage2`,
read `GEAK_S2_SPIN` into a factory-local (compile time), and at the nested kernel's entry run
`rocdl.s_sleep(2)` that many times under `const_expr(_spin > 0)`. On 8192 uniform (base ≈4.68 ms):
N=256 +1.7%, 512 +3.9%, **640 +5.5%**, 896 +8.9%; ≤256 is inside the ~1.1% worst-pair noise. Spin 0
and 640 give distinct cache keys; spin 0 is identical across processes.

## Lessons
- Regime first: the same operator needed a single persistent kernel at T=64 and a two-launch pipeline
  at T=8192; neither design wins the other's size.
- The large-size gain came from co-residency, CU ownership and combine as a concurrent queue, not from
  per-item cross-rank readiness (the exposed cross-rank wait was already short).
- Most lost rounds were measurement or flow faults (one binary, missing marker, stale buffers, two runs
  sharing GPUs), not kernel ideas.

## Sources
- GEAK `mode=mega` runs on 8x MI355X, aiter MegaMoE V2 (FlyDSL), 2026-09..2026-11 (measured-by-us).
- Expert skills `megamoe_ep_mega_fusion` and `megamoe_small_mtpr_fusion` (the validated recipes).
