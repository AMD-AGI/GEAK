# Monokernel skills

Recipes for optimizing ONE persistent FlyDSL kernel that runs a whole decoder layer per decode step
(stages on CU partitions, mailbox hand-offs, in-kernel TP all-reduce), and per chain target_verify step for a
task that froze one (`verify_rows.md`). They complement the generic
FlyDSL cards in `perf_knowledge/languages/flydsl/` (GEMM / attention levers, patterns) and the AMD
hardware cards in `perf_knowledge/hardware/` (`perf_knowledge` sits next to `monokernel_workflow/`).

Status: **draft**. The cards are model-agnostic: they are derived from the runtime's design, the
hardware facts cited in each file and the general decode-kernel literature (flash-decoding, the serving
frameworks' own decode kernels). None of them is a measured result on your model. Treat each as a
direction to measure, never as a reason to skip the oracle or the gate. Every skill ends with how to
check it; every accepted change still has to pass the optimize gate (`CV dry optimize-candidate ... --gpu-ids
<job_gpu_ids>`, see the harness addendum `roles/optimize.md`). For how the native path computes a stage, read the
framework sources listed in the stage's `native_sources.json` entry of the Contract, not another monokernel.

Start with `stage_timeline.md`: without per-stage times, the other skills are guesses.

## Structure of the layer

| skill | symptom that points to it | typical lever |
|---|---|---|
| [stage_timeline.md](stage_timeline.md) | you do not know where the layer's time goes | in-kernel timestamps per stage, compared with each stage's byte floor |
| [cu_rebalance.md](cu_rebalance.md) | one stage's span sets the layer time while other partitions idle | CU shares proportional to bytes moved; small stages share CUs |
| [task_table_placement.md](task_table_placement.md) | stages that could overlap run on the same CUs; a prefetch starts late | per-stage task tables with staggered base blocks |
| [wave_specialization.md](wave_specialization.md) | stages never overlap inside a CU | two wave groups per CU, each owning a chain of stages |
| [multi_row_decode.md](multi_row_decode.md) | widths > 1 slower than native | rows as MFMA columns, or block groups per row; attention blocks by context length |
| [verify_rows.md](verify_rows.md) | the task declares target_verify (`CASES`): T = R x Q rows, in-block causal reads | rows request-major, per-token positions / slots; the step's KV writes before its reads; per-(phase, T, Q) entries; refuse tree / ragged |
| [draft_rows.md](draft_rows.md) | the task is a drafter (`mt.schema` mk.mt/2, `PHASES` draft_extend / draft_decode, `facts/draft.json`) | entry + draft layer in one launch, tail native; extend rows write all KV + the seed of the selected row; decode consumes the seed; own runner state; admit before capture; acceptance-length judge |
| [xcd_placement.md](xcd_placement.md) | hand-off latency high even with balanced stages | producer and consumer workgroups on the same XCD (shared L2) |

## Hand-offs and synchronization

| skill | symptom that points to it | typical lever |
|---|---|---|
| [tile_handoff.md](tile_handoff.md) | gaps between stages; grid barriers dominate the timeline | per-tile mailboxes instead of stage-wide barriers; fewer barriers per launch |
| [tagged_pair_sync.md](tagged_pair_sync.md) | layer-to-layer gaps; flags cleared every step | 64-bit (value, tag) stores, one epoch per step, batched polling, bounded waits |
| [flydsl_flag_handoff.md](flydsl_flag_handoff.md) | hand-off cost; peer accesses slow | cache-policy stores + drain + flag = epoch, (value, epoch) pairs, batched polls, SGPR peer bases |
| [allreduce_fusion.md](allreduce_fusion.md) | the all-reduce span is large or serial after its GEMM | partials written from the GEMM epilogue; residual + next RMSNorm in the reduce epilogue |
| [early_issue_prefetch.md](early_issue_prefetch.md) | a stage starts with a load ramp | next GEMV's weights and the first K/V tiles issued before their inputs arrive |

## Per-stage kernels

| skill | symptom that points to it | typical lever |
|---|---|---|
| [weight_streaming.md](weight_streaming.md) | GEMV stages far above their HBM floor | wide loads, fp8 dequant in registers, split-K, prefetch by idle CUs |
| [decode_attention_split.md](decode_attention_split.md) | attention dominates at long context | split-KV (flash-decoding) across workgroups with an in-kernel combine |
| [attention_wave_local.md](attention_wave_local.md) | attention span far above its KV bytes | per-wave online softmax on MFMA, K from the cache into MFMA, swizzled V^T |
| [moe_mxfp4_decode.md](moe_mxfp4_decode.md) | router / top-k / experts several µs each | wave-level top-k, FP4 decode in registers, scales in read order |
| [numerics_match_native.md](numerics_match_native.md) | small per-layer error but FP8 code flips / early greedy forks | native reduction order and rounding points |

## Writing it in FlyDSL and shipping it

| skill | symptom that points to it | typical lever |
|---|---|---|
| [flydsl_idioms.md](flydsl_idioms.md) | how to express a lever in FlyDSL | traced helpers, cache-policy buffer ops, sched_barrier, DPP, timeline build |
| [handoff_pitfalls.md](handoff_pitfalls.md) | before integrating or measuring | LDS races, spills, KV re-allocation, graph-capture modes, measurement hygiene |

Order of attack that usually pays (measure to confirm): rebalance → hand-offs → all-reduce → per-stage
kernels (weights, attention) → placement. Structural changes (which steps the kernel covers, how stages
overlap) tend to pay more than per-stage polish. In particular, when the workload has concurrent
decode steps, widths > 1 can set the tail latency: cover every width in `WIDTHS` before polishing
width 1. A task with `target_verify` cases (`CASES`) is judged on those too: each (phase, T, Q) is a gated case.
