---
name: fusion-kernel
description: Write the fused kernel for one fusion region of a live LLM serving stack, behind the region's Python seam, in a GEAK kernel lane, by the co-optimization method (co-optimization/fusion_kernel_prompt.md steps 0-7). Establish the parity floor t_floor = min(chain, members tuned alone) first, budget and analyse every edge, design the partition, restore per-stage parity, then add the levers only fusion makes expressible; done means t_fused <= t_floor on every shape, else route that shape back. Guard the result to its measured envelope and keep it graph-capture safe. Used when e2e_workflow.js (KernelFusion on) hands a kernel lane a FUSION REGION task; the analysis that picks regions is the fusion-analysis skill.
---

# Fused kernel for a fusion region

Read by a kernel lane (`kernel_lane.js`) given a FUSION REGION task (Milestone loop, or HeadKernel for a region on
a head's kernel). Goal: one implementation of the region's seam, correct at the seam boundary and faster than what
the server runs today on the served shapes. The fusion-analysis skill already chose fusion over the single-kernel
route; do not repeat that analysis.

## What you are given

- **Lane task text**: `FUSION REGION <id> (<level>)` plus JSON: region, `kernels_in_order`, `phases`, `m_range`,
  `seam` (`target_callable`, `source_file`), `inputs_outputs`, `launches_before`, `launches_after`,
  `suggested_design`, `bitwise_exact_expected`; the graph requirement and operator constraints (they bind you).
- **Task dir** under the fusion UT contract (`e2e_workflow/roles/_fragments/fusion_ut_contract.md`): change only
  `kernel_src/` (the seam callable and its kernels). The cases are every served phase's shapes with weights; the
  unittest compares seam-boundary outputs (bit-exactly where the task says; intermediates unchecked) and times one
  whole-seam call per case. Keep the seam's signature, return values and declared in-place mutations.

## Procedure

Read first, in order: `../co-optimization/fusion_kernel_prompt.md` (steps 0-7 in full, hardware and measurement
facts), `../co-optimization/SKILL.md` §0.1 and §0.2, then the references the steps name (`02` levers, `04` rejected
approaches and traps, `09` mid-fusion diagnosis). Every step leaves a file.

**Done means `t_fused <= t_floor` on every case**, `t_floor[case] = min(chain as served, members each optimized
alone)`. **"It saves a launch" is not a reason to fuse**: one graph launch is ~2 µs; the gain is kernel-level work
inside the fused structure (§0.1 items 2, 6). Do not give up parallelism the served shapes need (split-K, split-KV)
without measuring it.

0. **Baseline and parity floor** -> `kernel_src/_handback/baseline.json`.
   - Unittest on unchanged `kernel_src/` = the chain as served (graph-captured). Record per-case times and the
     dominant member.
   - Without single-member results in the task text, tune each member alone first (~1 h): Tier A another backend,
     Tier B explicit parameters bucketed by shape, all inside `kernel_src/` (call aiter/CK instead of generic
     `torch.mm`, a hipBLASLt solution, a Triton/FlyDSL kernel; or pass tile sizes, split-K,
     `num_warps`/`num_stages`/`waves_per_eu` from an M-range → config table). No serve-time autotuning; server
     flags, env vars and framework tuned-config tables belong to the config/tuning tracks, not here.
   - `t_floor[case] = min(chain, tuned alone)`. Record structural findings ("fewer splits win", "one launch is
     enough") for step 6. Tuned members alone are a deliverable (variant "tuned member").
1. **Budget and floors** -> `design.md` §1. Upper bound ≈ graph nodes removed × ~2 µs + intermediate bytes ÷ 7 TB/s.
   Per stage: bytes, FLOP, serial hops -> a floor (`09` §3); a stage at ≥ 0.85 of its floor only speeds up by
   moving fewer bytes. If the bound cannot pay sync/recompute/lost parallelism, plan per-shape fallback or no fusion.
2. **Every edge** -> `design.md` §2: the `06` edge template, class D0 local / D1 recomputable / D2 small-group
   reduction / D3 global reduction / D4 broadcast-reuse, the three conditions of `01` §2, and the kernel-level
   reason to fuse (prefetch under the producer, on-chip / same-XCD handover, tail filling, claim order for reuse).
   **D3/D4 edges try the rewrites first** (another algorithm, fewer splits on one XCD, last-arriver does the
   consumer's work, norm ownership N1, algebraic split A10, moving the boundary e.g. quant into the producer
   epilogue N4), each recorded; all fail -> "no fusion, route per shape".
3. **Design space** -> `design.md` §3: ≥ 4 partitions (producer's, consumer's, recompute instead of sync, small
   split + same-XCD handover or persistent/last-arriver, per-shape routing), each with CTAs/waves vs 256 CUs /
   8 XCDs, sync type and scope, recompute factor, VGPR/AGPR/LDS at 1 wave/SIMD, time estimate. Pick primary +
   fallback.
4. **Skeleton**: reuse each member's tuned body; change only ownership, placement, queueing, publishing; every
   constant via a shape-bucket selector; the partition a parameter. Sync by readiness counters / last-arriver,
   never grid barriers (`02` C1, C9). Read metadata and ISA at once (`09` §5).
5. **Parity before levers**: time every stage inside the fused kernel (`tools/region_stamp.h` +
   `region_timeline.py` for HIP, or floor probes). A stage slower than tuned alone is a defect; fix before step 6
   (§0.1 item 6; `09` §4 symptoms S1–S13).
6. **Fusion levers and re-tuning, in rounds** (`09` §1): timeline -> floors -> largest critical-path gap -> its
   symptom -> one lever behind a compile-time switch -> paired A/B -> record (incl. what not to retry). Re-tune
   after every structural lever. Do not retry `04` losers without a new reason (extra early reads, cross-XCD
   stealing, grid barriers, "one launch" as a goal, rewriting a tuned stage in another DSL). Stop with evidence when
   every case meets `t_floor`, 2–3 rounds gain < ~2–3%, a floor probe shows the bottom, or every D3/D4 rewrite failed.
7. **Accept and attribute** -> `ut_result.json`, `notes.md`, `support.json` under `kernel_src/_handback/`:
   - correctness on every case (bit-exact per `meta.acceptance.exact_outputs`; same input twice → same bits); graph
     capture and replay work;
   - per case the **five columns** in `ut_result.json` `shapes`: chain, tuned alone, floor, first fused, final fused
     (µs), plus `correctness`, `weighted_speedup`, the routing table, VGPR/LDS/occupancy;
   - a case losing to the floor routes to the floor implementation inside `kernel_src/` and is listed in
     `support.json` `refusals`;
   - `notes.md` states **one of three verdicts**: all cases meet the floor / some do and the rest route back /
     fusion not feasible (with stop evidence; then deliver the floor implementation, never a slower fused one),
     plus the fusion-off / fusion-on attribution.

**Guard and graph safety**: engage the new path only inside the envelope the unittest measured (phase, rows / M
range, dtypes, shapes); else the stock path. Under CUDA/HIP graph capture: current stream, no host sync, no
`.item()`, no Python branch on a GPU value, no allocation in the captured region; guard on host values only.
`init.py` (`prepare(ctx)`) only for start-up work (JIT of every width before the KV cache is sized, registrations).

## L3 MegaKernel (multi-rank)

When the task says `L3 MEGAKERNEL on N ranks` (`mega: true`, `required_gpu_count: N`):

With `kf_mega_mode` on, the lane is `kernel_lane.js` mode=mega instead (the task says `optimized by mode=mega`):
its roles read the region UT (`region_ut` = this task dir) and follow `kernel_workflow/knowledge/mega/mega_region_ut.md`;
the steps below are for the default lane.

1. **Read the Mega skill first**: the file the task names (`kf_mega_skill`; default
   `../co-optimization/MEGA_SKILL_LINK.md`, a placeholder until the user supplies it; follow its link if any).
2. **Co-optimization `[multi-rank]` items**: `02` B10 (send once per destination, route counts early), B14 (spread
   cross-rank traffic over peers, push not pull), C10–C11 (peer stores without per-store drains, data as its own
   flag); `04` trap 13 (faster kernels expose latent distributed bugs: check cross-rank consistency, run both arms
   with the same fix); `08` (host checks evaluated identically on every rank, collective setup/close, bounded spins
   that trap with a record, UT of every output and bad input).
3. **Run on the group**: `gpus_per_job = N`; the UT runs every rank via `scripts/mp_harness.py`
   (`fusion_ut_contract.md`, "L3 MegaKernel") against per-rank `reference_io/`. Steps 0–7 unchanged; the step-0
   floor includes the collectives as served; the five columns are slowest-rank times.
4. **Hand back** `required_gpu_count` in `support.json` and an `init.py` preparing every rank (symmetric-memory /
   IPC registration, JIT of every width) before the KV cache is sized. Other TP / EP sizes or uncovered widths go
   to `refusals`.

## The hand-back

Same directory for every implementer: `kernel_src/`, `support.json`, `init.py` (optional), `ut_result.json`,
`notes.md`. For a lane the workflow assembles it (`e2e_workflow/scripts/fusion_handback.py assemble`): the task's
`kernel_src/` with your final patch, with everything under `kernel_src/_handback/` (`support.json`, `notes.md`,
`init.py`, `ut_result.json`, `baseline.json`, `design.md`) moved to the top. Without your `ut_result.json` the lane's
own validation stands in (no five columns); without your `support.json` one is derived from the region's phases and
rows and marked `derived` — state the real envelope. It is checked (layout, `support.json`, compiles,
`meta.acceptance.min_speedup`) before the e2e A/B.

## Choosing a language

| Use | When |
|---|---|
| Triton | Default for elementwise, reduction and epilogue fusions. |
| FlyDSL | Needs control Triton lacks (exact MFMA atom, LDS layout, cross-lane shuffles, OOB-checked buffer loads), or a FlyDSL reference kernel exists for the op family. See [FlyDSL](references/flydsl/README.md). |
| The library's own fused variant | aiter / CK / hipBLASLt already ships a kernel or epilogue covering the region; judged against the floor like any other. |

The task text's language is a starting point; the unittest decides.

## References

- [co-optimization](../co-optimization/SKILL.md) and its [fusion kernel prompt](../co-optimization/fusion_kernel_prompt.md)
  (references `01`–`09`, `tools/`).
- [FlyDSL](references/flydsl/README.md): [API](references/flydsl/api.md),
  [fusion recipes](references/flydsl/fusion-recipes.md), [tuning](references/flydsl/tuning.md),
  [debugging](references/flydsl/debugging.md).
