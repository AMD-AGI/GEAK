# KernelFusion — how it is integrated (GEAK side)

KernelFusion is **off by default**; switched on (`kernel_fusion=true`) it adds no phase, only hooks into the
stages GEAK already runs. Switched off, no prompt, lane, log line or result field carries any trace of it. The
switch, the `kf_*` knobs and the `kernel_fusion` result record are in
[run-e2e-contract.md § KernelFusion](../../docs/reference/run-e2e-contract.md#kernelfusion).

## Stages

- **Profile**: right after `profiler:baseline` (AgentX: after the baseline kernel-profile / kernel-ut preparation),
  the fusion profile reads the same trace (no capture of its own; `trace_dir` overrides): regions of back-to-back
  kernels, the one Python seam launching each, crossing tensors, launches saved, estimated e2e gain
  (`roles/fusion_analyst.md`, the `fusion-analysis` skill). `profile` / Top-N are untouched. A region with
  `route: "single_kernel"` is never prepared or routed; its kernels stay ordinary candidates.
- **Strategize / every `plan_milestone`**: the System Architect (Feasibility Review,
  `roles/_fragments/fusion_strategy.md`) routes regions as `kernel_candidates` naming a `fusion_id`. Regions reach
  the run only through these `FUSION_*` inputs, and only once there are regions.
- **HeadKernel**: one queue of slots ordered by `estGainPct` (weighted e2e %: a region's `est_gain_pct_expected`; a
  head's `single_kernel_gain_pct_expected` from `hotspots`, else the Amdahl ceiling of its GPU-time share at
  `kf_single_speedup_prior`, default 1.2x). A head's slot also holds every routed region covering one of its
  kernels (typically L2 on a GEMM/attention head); other `fusion` regions get their own slot. The `head_budget`
  best slots run; the rest stay queued for the Milestone loop (same order). Inside a slot candidates run best
  first (the head's own extract / bake-off / author route unchanged; a region as region UT + one fused kernel; a
  head's failed extract or no-win bake-off ends only the head's route) and meet in the head's A/B against one shared
  reference; the best measured lands. Order and estimates: `kernel_fusion.schedule`. No fusion profile → GEAK's own
  HeadKernel and Milestone order.
  - **Parallelism and GPUs**: slots are HeadKernel's units of work, so the parallel head track stays on with KF: with
    more than one card the slots run at once and only their A/Bs are serial, in schedule order. Candidates in one
    slot run in order inside it (they compete for the same kernel, and a stacked region needs the head's winner).
    Every candidate leases its cards from HeadKernel's one pool (`makeSem(GPU_LIST)`): one card, or a group of
    `required_gpu_count` for an L3 MegaKernel region; the leased ids are what its extraction, lane and hand-back
    re-verification get. KernelExtract's region and deferred-head UT preparations lease from one pool the same way,
    and the Milestone loop uses its own `withGpus` lease.
  - **Selection** (`head_multi_min_pct`, default 5): every option estimated ≥ threshold runs; if none reaches it only
    the best runs, the rest are `not_run` in the schedule (left-out regions stay queued).
  - **Stacking** (`kf_stack_on_head`, default on): a region on the head's kernel is built ON TOP of the head's banked
    winner (its lane must keep it) and A/B'd after the head against the overlay holding it (a pass = fusion-only
    gain); it competes in the head's A/B only if the head route did not run, produced nothing, or the region is
    `exclusive_with` the head.
  - **Deferred targets** (AgentX): a single-kernel target deferred for budget whose estimate reaches the threshold
    gets its UT right after the fusion profile (one scoped kernel-ut call) and joins the queue; a multi-GPU one stays
    deferred (`kernel_fusion.deferred_heads`).
  - **Speedup review**: `est_gain_pct_upper` joins the device-time estimate the review threshold uses.
- **Milestone loop**: every other routed region like any kernel candidate: region UT (extract; AgentX: prepared at
  KernelExtract by the kernel-ut skill, one call per recommended region scoped by `FUSION_SCOPE`), fused kernel
  (`kernel_lane.js`), integrate A/B on the overlay accepted so far.
- **Overlay check** (both tracks): `scripts/fusion_overlay_check.py` before banking — inside the eval dir, compiles,
  every kernel it loads exists, every file of the base overlay kept, unchanged since its A/B. Failed or unrun check →
  final rejection.
- **Finalize-gate, Finalize, Validate**: GEAK's own; an unfinished region A/B is finished at the Finalize-gate.
- **Report**: gets `KERNEL_FUSION` and writes `roles/system_architect.md` PHASE=report §2d.

**L3 MegaKernel** (`mega: true`, `required_gpu_count` N, `comm`): recommended like any L3 region (only L4 is
unsupported by default; a recommended level outside `kf_implementable_levels` is dropped by the code). Its UT is
prepared on a leased group of N cards (`GPU_GROUP`, via `makeSem`) under the L3 MegaKernel part of
`fusion_ut_contract.md`; its lane gets `gpu_ids` = the leased group, `gpus_per_job` = N, and reads `kf_mega_skill`
first. With `kf_mega_mode=true` the lane is `kernel_lane.js` mode=mega on the region UT (`region_ut` = the task dir,
plus the `mega_*` keys of `kf_mega_args`; mode=mega reads the UT itself and never changes it). Its clock ends it
(`budget` 99, the deadline and `mega_time_budget_s` fitted to the window), not the kernel round budget. The lane decides what
it delivers: the version its code installed after the final re-measure (`mega_deliverable`, `final_patch`). A lane
may also return `mega_provisional` (a hard-pass candidate whose re-test was skipped for time); the lean mode=mega
returns none, so without a delivery the slot gets nothing. The e2e workflow never picks a candidate itself; a
provisional result is marked in the slot, ledger and report, and lands only after the hand-back check re-verifies it
on the region UT and the e2e A/B.
Needing more GPUs than the run has → `unprepared` with `mega_needs_<N>_gpus`. L4 MonoKernel is ranked but never
prepared or routed (`kf_unsupported_patterns`).

```
GEAK  Setup ─► Profile ─────────────► Strategize ─────────────► ConfigSweep ─► Tuning ─► HeadKernel ───────────────────► Milestone loop ─────────────────► Finalize-gate ─► Finalize ─► Validate
KF             + fusion profile       + fusion regions as                                a region on a head's kernel:    every other region is a kernel candidate:
               (Opportunity Analysis  kernel_candidates                                  one more candidate in its       extract (region UT) ─► kernel_lane.js
               on Profile's trace)    (Feasibility Review)                               slot: region UT ─► fused        (fused kernel) ─► integrate A/B
                                                                                         kernel ─► the head's A/B        + overlay check ─► bank
                                                                                         + overlay check ─► bank
```

## Skills, UT standard, hand-back

`knowledge/kernel_fusion_skills/`:
- **`fusion-analysis`** (selection): regions vs the single-kernel route; recommends only where fusion wins.
- **`co-optimization`** (method): `SKILL.md`, references `01`–`09`, `tools/`, `fusion_kernel_prompt.md` (prompt v2).
  Both the gain estimate and the authoring follow it.
- **`fusion-kernel`** (authoring): read by a lane after the co-optimization prompt and SKILL.md; steps 0–7, done when
  `t_fused <= t_floor` on every case.

One UT standard and one hand-back for every region (`roles/_fragments/fusion_ut_contract.md`): GEAK's task dir plus
`meta.json` `level` / `analysis` / `cases` / `regime.speculative` / `acceptance`, `analysis.json`, `controls/` +
`controls.json`, `selfcheck.json`; hand-back `kernel_src/`, `support.json`, `init.py` (optional), `ut_result.json`,
`notes.md`. After a lane, `scripts/fusion_handback.py assemble --check` builds it under
`EVAL_DIR/kernel_fusion/handback/<short_name>/<candidate_digest[:16]>/` (one fresh directory per candidate:
`candidate_digest` is the sha256 of its `kernel_src/`) and checks it against the UT before the A/B (a rejected
hand-back never reaches the A/B). `ut_result.json` is evidence only when it names that digest: the lane's own result
is bound when the lane validated exactly that patch; an implementer's, a provisional or a mismatched one is
re-verified by re-running the UT on the candidate's leased GPUs, and fails the check when it cannot be.
`fusion_handback.py check --run` re-runs the UT on an outside hand-back.

## Files

```
e2e_workflow/e2e_workflow.js                       KF_ON-gated hooks (Profile, Strategize, HeadKernel, Milestone loop, integrate A/B)
e2e_workflow/roles/fusion_analyst.md               the fusion profile (PHASE=analyze: Opportunity Analysis)
e2e_workflow/roles/_fragments/fusion_strategy.md   Feasibility Review and routing rules (System Architect)
e2e_workflow/roles/system_architect.md             strategize 1e, plan_milestone 6 (only with FUSION_STRATEGY); report §2d (only with KERNEL_FUSION)
e2e_workflow/roles/_fragments/fusion_ut_contract.md  region UT rules (kernel_extractor / kernel-ut skill)
e2e_workflow/knowledge/kernel_fusion_skills/       fusion-analysis (+ scripts/kf_trace_digest.py, tests), co-optimization, fusion-kernel (+ FlyDSL refs)
e2e_workflow/scripts/mp_harness.py                 multi-rank harness for L3 MegaKernel UTs (CPU self-test: tests/test_mp_harness.py)
e2e_workflow/scripts/fusion_handback.py            assembles and checks a region lane's hand-back
e2e_workflow/scripts/fusion_overlay_check.py       on-disk check of an accepted region overlay
interface/kernel_fusion_args.py                    switch and knobs -> workflow args (the only KF code run_e2e.py calls)
```

## Accuracy, time and modes

- A region's A/B is held to task accuracy (`ACCURACY_GATE` = the run's `accuracy_gate`, gsm8k unless `none`), not
  byte parity; it travels in the A/B inputs (corrective re-author, Finalize-gate replay keep it). Once a region is
  banked, every later A/B and Validate carry it.
- Synthetic speculative acceptance (`SGLANG_SIMULATE_ACC_*`, `TILERT_SIMULATE_ACC_*`,
  `TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS`) stays on for throughput legs; parity / gsm8k checks run without it
  (`correctness_unset_env`).
- Under `time_budget_s`, the fusion profile and AgentX region UTs together get a quarter of the search window left
  when the profile starts. The analysis (no GPU): 2 attempts of ≤ 1 h. Each region UT call: one attempt + one retry
  told the first outcome. HeadKernel and the Milestone loop run under GEAK's own bounds (`head_budget`, `budget`,
  `milestone_min_pct`, lane and final reserves).
- A failed fusion profile or unusable knob is recorded (`error`); the run goes on as with the switch off. Fast and
  deep mode (no Milestone loop) record `skipped`. The record is carried in `state`, so a resumed run reuses it.

## Outputs

`<eval_dir>/kernel_fusion/analysis/` (digest, `topk.json`, `REPORT.md`, `MODEL_NOTES.md`); region UT = a task dir
(AgentX: from `<eval_dir>/kernel_extraction/round_kf_<id>/`); lane under `<eval_dir>/kernels/_exp/`; candidate
overlay `<eval_dir>/overlay/cand_kf_<id>` (in a head's slot, the head's with its `CAND_TAG`). A banked region is in
`accepted_kernels` (`kind: "patch"`, `op_kind: "fusion"`, `fusion_id`), or in `accepted_heads` under the head's
`short_name`.

## Running pieces on their own

```
python3 e2e_workflow/knowledge/kernel_fusion_skills/fusion-analysis/scripts/kf_trace_digest.py \
  --trace-dir <traces> --out /tmp/digest                                                 # digest only
python3 e2e_workflow/scripts/fusion_overlay_check.py --overlay <cand dir> --initial <overlay> --root <eval_dir>
# e2e_workflow.js with args kernel_fusion: "true", phases: "setup": Setup, Profile + the fusion profile, Strategize
python3 -m pytest interface/test_run_e2e_kernel_fusion.py e2e_workflow/scripts/tests/test_fusion_overlay_check.py \
  e2e_workflow/knowledge/kernel_fusion_skills/fusion-analysis/tests                      # tests
node e2e_workflow/scripts/test_kernel_fusion.js     # the whole workflow on CPU, switched off and on
```
