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
| T = mtpr | frozen baseline | best fused | structure |
|---|---|---|---|
| 64 | 0.3458 ms | 0.2946 ms (1.174x) | one persistent kernel (`megamoe_small_mtpr_fusion`) |
| 128 | 0.3612 ms | none faster (two-launch 0.877x) | — |
| 256 | 0.4573 ms | 1.035x | two-launch pipeline |
| 2048 | 1.5721 ms | 1.096x | two-launch pipeline |
| 4096 | 2.5075 ms | 1.207x | two-launch pipeline |
| 8192 | 4.6751 ms | ≈3.85 ms (1.216x graph A/B; 1.155x certified) | two-launch pipeline (`megamoe_ep_mega_fusion`) |
| 16384 | 9.0004 ms | 1.194x | two-launch pipeline, 8192 tuning |

GEAK `mode=mega` without any expert skill reached **1.13x at MTPR 64** and **1.16x at MTPR 8192**.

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
  overlap the front end only through bytes already in flight; combine fused into the tail. 256–1024:
  measure both families.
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
