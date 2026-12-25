# kernel_workflow — Dynamic Workflow for Kernel / Model Inference Optimization

A deterministic **Workflow** (JS-orchestrated multi-agent pipeline) that optimizes the inference
speed of a GPU kernel directory — a single kernel, several kernels fused together, or an end-to-end
vLLM / SGLang model — on AMD Instinct MI-series accelerators (MI300X / MI300A / MI308X / MI325X on
CDNA3 gfx942, and MI350X / MI355X on CDNA4 gfx950) **and the validated Radeon AI PRO R9700
product on gfx1201**, plus the **Radeon Pro W7900 on gfx1100** (RDNA3; other gfx1100 boards are refused).
The card is detected on-box (`rocminfo`), not assumed. On gfx1201, agents must follow `knowledge/amd_rdna4.md`
(wave32, WMMA) rather than Instinct MFMA/wave64 tables; on the W7900 they follow `knowledge/amd_rdna3.md`
(wave32, gfx11 WMMA, no FP8/MX, roofline `calibrated-w7900` from the published W7900 peaks). The
budget loop, round fan-out, and verification are **JS control flow**, while every judgement call is made
by an agent returning **structured JSON**.

## Key properties
1. **Deterministic orchestration** — the budget loop / parallelism / verification live in
   `kernel_workflow.js`, not in LLM-interpreted prose. The TechLead returns structured decisions.
2. **Independent verification of every claimed speedup** — each engineer's patch is re-benchmarked
   by a separate `verify_engineer` in a clean workspace *as soon as it finishes* (pipelined). The
   script trusts only verified, absolute-latency numbers → the winner is genuinely the fastest.
3. **Specialist engineers (A)** — `algorithm | memory | compute | host_runtime`; each loads only its
   relevant knowledge → focused context, sharper results, naturally orthogonal & mergeable. Plus a
   fifth **`deep_explore`** track: an open-ended deep optimizer the TechLead hands a high target (Nx
   and/or ~90% roofline) with minimal steering — broad authority (kernel + wrapper + binding), its own
   long measure→self-profile→rewrite loop. It costs `deep_cost` budget (default 2) and always runs in a
   dedicated round on its own (its ground-up rewrite isn't expected to merge with specialist patches).
4. **Host/Runtime as a first-class track (B)** — attacks the wall-clock floor (dispatch collapse,
   native layouts, CUDA graph, wrapper overhead). This is where the last 1.5–3x of geomean lives.
5. **Cross-round memory (C)** — an insight blackboard + hypothesis ledger threads what was learned
   into the next round's engineer prompts; dead-ends are not retried.
6. **Integrator (E)** — combines the round's winning ideas (stack compatible patches OR hand-merge
   conflicting ones into a coherent best implementation). Does not consume budget.
7. **Director arbitration (H)** — independently validates the final patch against the TRUE original
   baseline and can flag / request a corrective round.

## Roles → workflow mapping
- **Director** = the script's orchestration + a setup agent + a final validation/arbitration agent.
- **TechLead** = agent for analyze/roadmap, per-round planning (orthogonal directions + stop), the
  cross-round memory, and the final report.
- **Engineers** = parallel specialist agents (optimize), plus `benchmark_engineer`, `profile_engineer`,
  `verify_engineer`, and `integrator`.

## Pipeline
`Setup → Analyze+Roadmap → Benchmark(COMMANDMENT+baseline) → [Baseline Profile (profile=on)] → [Research (opt-in)] →`
`LOOP[ Plan round → (Optimize ‖ Verify, pipelined) → Integrate → Commit winner → [Re-profile (profile=on)] → Update memory ] →`
`Final Report → Director Validation`.

Each round's winner is committed into the canonical workspace, so the next round builds on the
cumulative best. Speedup is always measured in **absolute latency vs the true baseline**:
`geomean( baseline_ms / optimized_ms )`.

## Budget
`budget` = the **total number of optimization directions** the TechLead may dispatch to engineers
across all rounds. Only optimization-direction engineers count; benchmark / profile / verify /
integrate / commit / validate do **not** consume budget. The script hard-caps each round to the
remaining budget; the TechLead may also stop early (`stop=true`) when further directions won't pay.
Example (budget=6): round 1 = 3 directions, round 2 = 3; or 4 then 2; or stop after 4.

## Invocation
This is a Workflow, run via the `Workflow` tool with `scriptPath` and `args`. **No paths are
hard-coded in the script** — it is portable to any install location. Set `scriptPath` to wherever
this folder lives and pass that same folder as `args.workflow_dir`:

> **IMPORTANT:** pass `args` as a real JSON **object** (a mapping), **not** as a JSON-encoded
> string. Do not wrap it in quotes or `json.dumps()` it. If `args` arrives as a string the
> workflow cannot read `args.workflow_dir` / `args.kernel_path` and aborts immediately.

```
Workflow({
  scriptPath: "<WF_DIR>/kernel_workflow.js",   // <WF_DIR> = absolute path to THIS kernel_workflow/ folder
  args: {
    kernel_path: "/abs/path/to/kernel_or_model_dir",  // required unless supplying an explicit family_spec
    workflow_dir: "<WF_DIR>",  // REQUIRED: same folder as scriptPath (holds roles/ knowledge/ scripts/);
                               //           a JS workflow can't read its own path, so the caller passes it
    budget: 6,                 // optional, default 6
    min_improve: 0.02,         // optional, default 0.02 (2%): min verified geomean gain over the
                               //           cumulative best for a round winner to be committed
    deep_cost: 2,              // optional, default 2: budget cost of one deep_explore direction
                               //           (heavyweight; always runs in its own dedicated round)
    max_rounds: 0,             // optional, default 0 = no cap: hard cap on optimization rounds
    fast_mode: "false",        // optional: "true" for time-boxed runs (see "Time-boxed runs")
    engineer_minutes: 6,       // optional, fast_mode only: wall-clock time box per optimize engineer
    gpu_ids: "0",              // optional, comma-separated, default "0"
    gpus_per_job: 1,           // optional: GPUs each GPU command needs; detected from the task's
                               //   test when unset (see "Multi-GPU jobs"); >1 leases N of gpu_ids
    job_gpu_ids: "",           // optional: one fixed GPU group for every command (subset of gpu_ids)
    task: "focus on ...",      // optional natural-language steer
    exp_root: "",              // optional, output root; default = sibling "exp/" next to workflow_dir
    eval_dir: "",              // optional, override the output dir for this single run
    apply_to_original: "false",// optional; if "true", write the validated patch back to kernel_path
    gpu_perf_level: "",        // optional: the amdgpu perf level the operator set (GEAK never sets it).
                               //   On the W7900 only, with profile: "on", "profile_standard" or
                               //   "stable_std" gives the lanes COUNTER_GUIDANCE=gfx1100-safe-set;
                               //   otherwise "unavailable".
    // --- mode dispatch (kernel_workflow.js is the single ENTRY POINT / dispatcher) ---
    // config_aware: "on",     // optional, discover operator configs and reuse verified strategies
    mode: "optimize",          // optional: "optimize" (default, edit an existing kernel) | "author"
                               //   | "bakeoff" (try several backend languages, keep the fastest)
                               //   | "mega" (multi-rank operator lanes; see "Mega mode")
    target_language: "triton", // author mode: triton (always) | flydsl | hip | ck — the language to write
    backends: ["hip","triton","flydsl"], // bakeoff: EXTRA rewrite languages to race (empty = auto-discover).
                               //   ADDITIVE only: the incumbent (input kernel's own) language ALWAYS
                               //   competes as an in-place optimize lane and cannot be dropped here.
    op_spec: {},               // author mode: {op_kind, shapes, dtype, math_contract, regime} for the op
    perf_knowledge_dir: "",  // optional: AMD authoring knowledge base the author_engineer reads
    // --- workload alignment (optional; aligns the PERF harness with the real workload) ---
    workload_spec_path: "",    // optional: path to a workload-v1 json (parse_profile.py --workload-out).
                               //   The benchmark harness then times the EXACT (shape,dtype) cases the
                               //   workload hits, weighted by each case's total-time contribution, and
                               //   the PRIMARY metric becomes the time-weighted ratio-of-sums (the
                               //   unweighted geomean is kept as a secondary diagnostic). Correctness is
                               //   unaffected (it stays on the frozen immutable oracle).
                               //   Also accepted as op_spec.workload_path, or op_spec.workload (inline).
    profile: "off",            // optional, default "off": no baseline profile, no re-profile, no engineer
                               //   self-profiling. "on" restores the profile_engineer phases.
    // --- Deep Research Agent (DRA) — opt-in web-grounded research phase before the optimize loop ---
    dra_enabled: "false",      // optional, default "false" (OFF → behavior byte-identical). "true" runs
                               //   the Research phase after Profile / before the optimize loop.
    dra_max_questions: 8,      // optional, default 8: max research questions fanned out in parallel
    dra_blindspot: "false",    // optional, default "false": run an extra blindspot-critique + 2nd
                               //   parallel research wave (Stage 5/6) — budget-permitting
    dra_max_blindspots: 4      // optional, default 4: cap on blindspots / 2nd-wave follow-ups
  }
})
```

### Workload alignment (NEW)
By default the harness benchmarks small/medium/large cases unweighted. Pass a **workload spec** to
instead benchmark the shapes/dtypes the kernel actually sees in production, weighted by how much
wall-clock each contributes (`weight = call_count × baseline_latency`). Generate one from a profiler
trace with `python3 e2e_workflow/scripts/parse_profile.py --torch-trace <trace> --workload-out
workload.json [--target <kernel_name>]`, then pass `workload_spec_path: ".../workload.json"`. The
optimization target becomes the **time-weighted ratio-of-sums**
`Σ count·baseline / Σ count·optimized` (true wall-clock speedup of the kernel's total workload
contribution); the unweighted geomean is still reported. The perf **baseline is the original/extracted
implementation**, never an LLM naive reimplementation. When invoked from the e2e layer this is wired
automatically (profiler → extractor → `op_spec.workload_path`).

### Author mode (NEW)
`mode="author"` is for when there is **no existing source to optimize** — a hot op (e.g. a library
GEMM/attention) needs a fresh implementation. Here `kernel_path` is an **op task dir** holding the
IMMUTABLE oracle (`meta.json` + `unittest.py` + frozen `baseline_src/`, plus a `reference_io.pt` only if
the dir came from e2e's `kernel_extractor` — that golden is ~1 GB and immutable, so every workspace
shares the single original via a read-only symlink rather than copying it). The `author_engineer`
writes the simplest correct implementation in `target_language` (correctness-judged against the
oracle), commits it as the baseline, and then the **same optimize loop** improves it. Returns
`authored:false` / `validation_status:"author_failed"` if no correct baseline can be produced (the
caller drops that language). `mode="optimize"` (default) is unchanged and fully backward compatible.

### Multi-GPU jobs
Some ops need several GPUs for every run (collectives, EP MoE, anything launched with torchrun or
`mp.spawn`). The workflow sizes this itself: Setup runs `scripts/detect_gpu_requirement.py` on the
task's test and benchmark, the Director confirms the rank count from the code, and every role then
gets the group spec `pool:N:<gpu_ids>` as `GPU_ID`, so each `gpu_lock.sh $GPU_ID <cmd>` holds N GPUs
for the whole command. Single-GPU tasks are unchanged. If the code is multi-GPU but the count cannot
be read, or `gpu_ids` holds fewer than N GPUs, the lane logs a warning with the evidence and stays
single-GPU; pass `gpus_per_job` and enough `gpu_ids` to run it on N GPUs. What an e2e extraction
captured from the server (selection traces, shape captures) is not scanned.

A multi-rank UT task from the e2e UT module declares its GPU count (`required_gpu_count` in
`run/requested_kernel.json` / `run/RETURN.json`, `capabilities.multi_rank.world_size` in `meta.json`),
and Setup takes that count as it is. Give such a task at least that many `gpu_ids`: its UT starts its
own ranks and ends with an environment error (exit 2) on fewer GPUs. For these tasks the lane uses
the task's whole-UT limit (`meta.timeouts.total_s`, 3600 s when unset) as `GEAK_GPU_RUN_TIMEOUT`,
Benchmark, Report and Validate carry each rank's time and the alignment method, and the return adds
`gpus_per_job`, `timing_receipt` and `timing_receipt_gap`.

`gpus_per_job`, `job_gpu_ids` (one fixed group) or `op_spec.resource` override the detection; an
override that `gpu_ids` cannot hold stops the run. Group
leases share the per-GPU lock files with single-GPU jobs, are acquired all-or-nothing, and are killed
after `GEAK_GPU_RUN_TIMEOUT` seconds (default 900). Supported in `optimize` and `author` modes;
`bakeoff` rejects multi-GPU jobs.

### Time-boxed runs (`fast_mode`, opt-in)
For workshops and demos where the whole run has to fit in ~20 minutes. Most of a run's gain usually
comes early in the first round; `fast_mode` cuts the parts that only pay off in long runs:
- after the last round (budget used up or `max_rounds` reached) the re-profile and the cross-round
  memory update are skipped, since nothing reads them;
- each optimize engineer gets a wall-clock time box (`engineer_minutes`, default 6) and stops early
  when its last three attempts together gain < 3%.

A setup that works well for a single kernel:
```
budget: 2, max_rounds: 1, fast_mode: "true", engineer_minutes: 6
```
Two directions run in parallel in one round; the integrator can still merge them. Shipping a ready
correctness/benchmark harness in `kernel_path` saves the benchmark engineer from writing one
(5–7 min). Measured on an fp32 1024³ GEMM (HIP, MI300X): ~20 min end to end at 4.3x, versus
~107 min at 5.2x for a default budget-3 run.

### Mega mode (multi-rank operators)
`mode="mega"` optimizes an operator that runs on several GPUs at once (an EP MoE layer, a TP attention
block) toward one fused kernel per rank, and keeps faster, less fused versions as well. It is a search strategy
on the lane's one round loop (`MEGA_STRATEGY` in `kernel_lane.js`); Setup, Benchmark, Report and Validate are
the lane's own multi-GPU phases. Design and evidence: `docs/mega/LEAN.md`.

- **Lanes.** Each round up to `mega_directions` (default 2) deep_engineer lanes run in parallel, each a whole
  attempt at the operator on its own git tree that persists across rounds; an author works a full window
  (`mega_turn_s`) and continues from its own notes. Round 1 may be wider and shorter (`mega_directions_r1`,
  `mega_turn_s_r1`). The tech_lead plans; one lane always aims at the fusion target.
- **Board.** Every agent appends measured facts to `EVAL_DIR/board.md` and reads it by entry heading.
- **Gates in code.** A new best or a new lowest launch count is measured beside the author's next turn: with the
  benchmark's A/B commands (and `ab_regex` for the UT's timing line) the fixed script `scripts/mega_ab.py` times the
  deliverable (if it reads no timing, verify measures instead) and verify_engineer adds
  launches, graph replay and rules; `megaGate` decides (correctness, the task's rules, precision per output when the UT prints it, graph replay,
  paired A/B beyond the null noise,
  floors, launches). A positive control calibrates the measurement first.
- **Fusion ladder and delivery.** The best verified version per launch count is kept. At the end a fixed script
  (`scripts/mega_ab.py`) re-measures up to three finalists (a head it already timed at verify gets only its pairs
  again, pooled with them); code installs the fastest that holds
  (`final_patch.diff`) and exports the most fused one that beats the baseline (`final_fused_patch.diff`).
- **Experience store.** mega uses the lane's store like `optimize` does. WarmStart reads stored versions of this
  operator (`target_language` defaults to `mega`); each becomes a seed lane `kb_*` verified in the run like any head,
  so a repeated task starts at its best known version and cannot deliver below it. At the end both deliverables are
  written back, labelled by launch count (`mega-<n>-launch`), and update_experience curates a card (`SCOPE=mega`).
  Prose knowledge (learned and method cards) is not passed: across four cases on two GPUs it showed no measured gain.
  `warm_start=off` gives a cold run.
- **Region UT.** A caller with a fixed UT task dir (KernelFusion, the e2e kernel track) passes `region_ut` (it is also
  the `kernel_path` when none is given). One agent reads the UT before Setup and fills the task text, target and
  floors the caller did not pass (`knowledge/mega/mega_region_ut.md`); the UT itself is never changed. The result
  carries `mega_deliverable` (a version held at the final re-measure) and `final_fused_patch` when there is one.
- **Time.** Pass `deadline_epoch`. Without it mega reads the clock at round 1 and stops after
  `mega_time_budget_s` (default 28800, 8 h), with a warning in the log.
- **State.** With `state_dir` the lane registry is written every round; `mega_resume_state=true` continues it.

```
Workflow({ scriptPath: "<WF_DIR>/kernel_workflow.js", args: {
  mode: "mega", kernel_path: "<op task dir>", workflow_dir: "<WF_DIR>",
  gpu_ids: "0,1,2,3,4,5,6,7", gpus_per_job: 8, deadline_epoch: <unix s>, budget: 99,   // time ends it
  target_guards: ["t64"], regression_floor_by_guard: { t32: 0.98 },
  state_dir: "<dir>",                       // optional: lane registry + resume
}})
```

Other args: `mega_turn_s` (10800), `mega_final_reserve_s` (2700), `mega_pairs` (4), `mega_time_budget_s` (28800),
`mega_error_ratio` (1.25: a candidate's per-output error may exceed the baseline's by this factor or 5% of the task's
tolerance), `positive_control` (`{how, expected_pct_lo, expected_pct_hi}`; a device-side delay by default).

### Deep Research Agent / Research phase (NEW, opt-in)
`dra_enabled="true"` inserts a **`Research` phase AFTER Profile and BEFORE the optimize loop** (so the
COMMANDMENT + baseline profile + analysis already exist). It lives in the `kernel_lane.js` worker
alongside the rest of the pipeline, and the dispatcher forwards `dra_*` through unchanged. The
**`researcher`** persona (`roles/researcher.md`) runs a v4-native deep-research pass:
1. **Stage 0 + 1/2** (`research_plan`, one agent): extract facts from the kernel source +
   `profiling_summary.md` + `analysis.json` + the `COMMANDMENT`, then generate & rank research
   QUESTIONS spanning BOTH grounded bottleneck questions AND design-space / "is there a fundamentally
   faster algorithm or execution strategy?" questions.
2. **Stages 3/4** (`research_question`, fanned out in **parallel** — one agent per question): each
   researches its question on the live web via **native `WebSearch`/`WebFetch`** and synthesizes one
   judgment. Every research agent is wrapped in the `agentT()` hang-guard, so a hung research agent
   resolves to `null` and the parallel round-barrier still proceeds (it cannot wedge the run).
3. **Stage 5/6** (`research_blindspot`, optional, `dra_blindspot="true"`): a blindspot critique + a
   second parallel research wave on the follow-ups.
4. **Stage 7** (`research_synthesize`, one agent): a ranked **portfolio of optimization directions**,
   written as `deep_search.md` (full evidence), `deep_search_brief.md` (compact, ~2-4 KB ranked
   directions only — what the planner reads), and `deep_search.json` (structured).

The TechLead's `plan_round` then **Reads `EVAL_DIR/deep_search_brief.md` (if present)** and seeds
`directions[]` from the ranked DRA directions — **diversifying** them across parallel engineers (with
≥1 free explorer slot, never anchoring all engineers on one theme) and treating **high-ceiling
rewrites (raw-HIP/`load_inline`, HIP/CUDA graph capture, algorithmic reformulation) as first-class**,
not secondary. The brief is a prior, never a cage: profile/per-case data and measurement still rule.

**Web tools:** the research agents need `WebSearch`/`WebFetch`. They are on the e2e allowlist
(`interface/run_e2e.py` `ALLOWED_TOOLS`). For a standalone `claude -p` invocation of this workflow
with `dra_enabled`, pass them on the allowlist too (`--allowed-tools Workflow,Bash,Read,Write,WebSearch,WebFetch`).
With `dra_enabled` off (the default) nothing opts into the web tools and behavior is unchanged.

### Bake-off mode (NEW) — one kernel, many backend languages, keep the fastest
`kernel_workflow.js` is now the single **ENTRY POINT / dispatcher**; the single-language pipeline lives
in the sibling **`kernel_lane.js` worker**:

- `mode="optimize" | "author"` → the dispatcher **passes straight through** to one `kernel_lane` worker
  (byte-compatible with the old behavior; the worker is `kernel_lane.js`, unchanged).
- `mode="bakeoff"` → the dispatcher **is the bake-off orchestrator** (pass `backends`, or leave empty to auto-discover):
  1. **Freeze** (`roles/oracle_freezer.md`): freeze ONE immutable oracle — frozen `baseline_src/` +
     immutable `unittest.py` + a `meta.cases[]` shape/seed manifest — no server and **no recorded golden
     tensors** (the task dir stays a few MB, and every lane tar-copies it). The correctness truth source
     and the speedup denominator are BOTH the input kernel's own behavior, and both are the same artifact:
     `baseline_src/`, re-run live on every parity draw.
  2. **Discover**: reuse e2e's `op_benchmarker` role **in place and UNCHANGED** to probe per-language
     existing impls, decide the `author_plan`, AND run the per-backend GEMM/quant tune. The role's Tier-B
     tune is written for a live server; since a standalone run has none, the dispatcher's prompt redirects
     it to run **offline** — the tune shapes come from the frozen oracle's `meta.json` (real M/N/K/`bias`/
     dtype, so no server capture and no bias guessing), and engagement is verified in the **isolated**
     `unittest`/`op_bench` (`AITER_LOG_TUNED_CONFIG`, not `server.log`). Only pure server-flag levers
     (`--attention-backend` swap, serving-only playbook probes) are skipped. **The e2e `op_benchmarker.md`
     file is never edited** — all standalone behavior is carried by the dispatcher prompt.
  3. **Bake-off**: run one **unchanged `kernel_lane` worker per backend language** in parallel over the
     GPU pool (1 GPU/lane; `gpu_ids` with >1 id runs lanes concurrently, a single id serializes them).
     The **incumbent (input) language ALWAYS runs as an in-place `optimize` lane** — it is force-included
     even when `backends` lists only other languages, so a bake-off can always win by simply optimizing
     the original, not just by rewriting. `backends` is additive (extra rewrites), never a replacement.
  4. **Report**: rank **all candidates** on the **SAME frozen baseline** (the anti-cheating invariant)
     and pick the fastest — three candidate classes: the input-language *optimize* lane (always present),
     each *author* lane, and the *tuned env backend* (aiter/CK) from Discover. A candidate only wins if it
     actually beat the frozen baseline (speedup > 1.0x); if none did, `winner=null` and the ORIGINAL kernel
     is kept. Optional `apply_to_original` (a lane winner applies its patch; an env winner records its
     `apply_env` + tuning artifact).
  5. **UpdateExperience** (`roles/update_experience.md`): on a measured win only, the TechLead distills
     **at most one** reusable principle into `knowledge/learned/` (curate/merge, never blind-append; see
     `knowledge/learned/README.md`). In bake-off this runs **once, centrally** — the lanes are launched
     with `update_experience: 'off'`, and the lesson worth keeping is the cross-language routing outcome
     the dispatcher alone can see.

### Config-aware operator family (opt-in)
`config_aware: "true"` (or `"on"`) optimizes several configurations of one operator, such as the
`M` buckets of one GEMM, in one call, and searches them together: callables found on a few
representative configs are measured on the others, and each config keeps the fastest measured one.
Every other value, including absent, leaves the optimize, author and bakeoff paths above unchanged,
including the `kernel_path` requirement. The design is in
[docs/config_aware_shared_strategies.md](docs/config_aware_shared_strategies.md).

Use the prompt `please optimize /abs/tasks/gemm with config_aware on`. The calling agent resolves
the paths and passes the flag as a workflow argument. Keep it out of the lane's free-form `task`.

```js
Workflow({ scriptPath: "<WF_DIR>/kernel_workflow.js", args: {
  workflow_dir: "<WF_DIR>", kernel_path: "/abs/tasks/gemm", config_aware: "on"
}})
```

GEAK prepares the family once and saves `<eval_dir>/family_spec.json`. To control the family
directly, supply a parsed `args.family_spec` object. It takes precedence over `kernel_path`.
Otherwise GEAK checks the task's `family_spec.json` and `meta.json`'s `family_spec` first.
For a task without a supplied family, GEAK uses the following inputs.

- An explicit `workload_spec_path`, `op_spec.workload_path` or inline workload, then task-local
  `workload.json`, `cases.json`, `cases.jsonl`, `invocations.jsonl`, or concrete cases and shapes in
  `op_spec` or `meta.json`. Named values such as `{"signature":{"M":48,"N":512,"K":256}}`
  establish runtime axes. Positional signatures need their axis order.
- If metadata is incomplete, a read-only preparation agent examines the source and tests once.
  Ambiguous or symbolic inventories stop before any GPU work. Missing ABI, precision, layout
  or graph requirements isolate that config from sharing. The benchmark must still verify
  the requested signatures and cases before GEAK can publish a result.
- Parent lane settings such as `budget`, `target_language` and `task` become defaults for inferred
  configs. Use `args.specialize_configs: "all"` to request independent lanes. The family caps
  `initial_lanes`, `max_lanes` and `replay_budget` can also be set directly for inferred families.

Each round the dispatcher writes `family_state.json`, runs `scripts/family_search.py step` and
executes the lanes and agents it returns. After validating the spec, the scheduler performs
the following steps.

1. **Partitions** configs by their resolved operator interface, precision, layout, semantics, graph
   contract, backend, mode and signature rank. The scheduler reads caller descriptors and task metadata.
   A config with unresolved requirements gets an isolated lane and a reason in the plan.
2. **Picks representatives** in each partition: `initial_lanes` (default 1) configs, by highest
   `workload_weight` first when the weights are informative (at least two distinct values, each with
   a `weight_source`), else the medoid for one slot or the farthest pair for two, then the config
   farthest from those already picked. Distance is the mean min-max-scaled `log2(x)` (or `log2(x+1)`
   for an axis holding 0) over the varying signature axes.
3. **Runs lanes** over `gpu_ids` (one GPU id each): an unchanged `kernel_lane.js` generation lane on
   every representative (it gets `family_siblings`, so a patch that wins on any case is kept for
   replay), and a freeze-only lane (`stop_after: "benchmark"`: Setup, Benchmark and a repeated stock
   baseline, nothing else) on every other config. `roles/operator_family_planner.md` adds strategy
   hints inside partitions; an invalid plan falls back to one group per partition.
4. **Exports** each candidate (`roles/family_exporter.md`, `scripts/family_tools.py export`) as a
   Python kernel package or self-contained module, checked for correctness on the frozen sibling farthest
   from its origin. A candidate that fails there is `shape_specialized` and serves only its own config.
5. **Replays** run correctness and timing in disposable copies of each frozen workspace.
   `family_tools.py run-bound` records the entrypoint and source bytes executed. Each timing
   repetition also identifies its benchmark callsite. The scheduler reads these receipts before
   accepting a replay. It starts with the representative and boundary configs and expands a
   candidate that beats stock to other eligible configs. Each config runs one replay at a time.
6. **Selects** per config with a noise band ε = max(`min_improve`, k·CV of the repeated baseline),
   k = `noise_k` (default 2) over `noise_repeats` (default 3) runs: a candidate wins only when its
   speedup is above 1/(1−ε), and among candidates within ε of the fastest the one that serves the
   most configs is preferred. Ranking uses absolute case times and the frozen workload counts.
   A noise band of 100% or greater admits no winner. Uncovered configs get more generation lanes by `priority` while
   `max_lanes` and `replay_budget` allow (gap filling). When different candidates win different cases
   of one config, `roles/strategy_composer.md` may write one guarded file; it is kept only if it beats
   every single strategy by ε.

```
Workflow({ scriptPath: "<WF_DIR>/kernel_workflow.js", args: {
  workflow_dir: "<WF_DIR>",
  config_aware: "true",
  gpu_ids: "0,1,2",
  eval_dir: "/abs/exp/family_gemm_n2048_k1024",   // optional; default <exp_root>/family_<family_id>_<time>_<pid>
  prior_manifest: { ... },                        // optional: a previous dispatch_manifest.json, parsed
  family_spec: {
    family_id: "gemm_n2048_k1024",
    operator: "gemm",
    deployment: { architecture: "Qwen3NextForCausalLM", tensor_parallel_size: 4, signature_axes: ["M", "N", "K"] },
    target: { expected_gfx: "gfx950", expected_target: "unknown" },   // optional expectation; each lane still detects on-box
    defaults: { mode: "optimize", target_language: "triton", budget: 6 },
    initial_lanes: 1,          // generation lanes per partition at the start
    max_lanes: 4,              // default 2 x the initial lanes; caps every full kernel_lane run
    replay_budget: 30,         // default 3 x configs; caps replay jobs (one candidate on one config)
    fallback: { callable: "aiter.ops:gemm_a16w16", contract: {} },   // optional; what an unlisted signature calls
    configs: [
      { id: "m1", kernel_path: "/abs/tasks/gemm_m1",
        op_spec: { op_kind: "gemm", dtype: "bf16", abi: "gemm(a,b)", layout: "row_major", shapes: { M: 1, N: 2048, K: 1024 } },
        signature: [1, 2048, 1024], workload_weight: 0.6, weight_source: "trace",
        contract: { semantics: { precision: "bf16" }, graph: { capture_safe: true } } },
      { id: "m16", kernel_path: "/abs/tasks/gemm_m16",
        op_spec: { op_kind: "gemm", dtype: "bf16", abi: "gemm(a,b)", layout: "row_major", shapes: { M: 16, N: 2048, K: 1024 } },
        signature: [16, 2048, 1024], workload_weight: 0.3, weight_source: "trace", priority: 1,
        contract: { semantics: { precision: "bf16" }, graph: { capture_safe: true } },
        incumbent: { adapter: "python_single_file", file: "/abs/deployed/gemm.py", source_path: "kernel_src/gemm.py",
                     entrypoint: "gemm", source_digest: "<sha256 of the deployed file>" } },
      { id: "prefill", kernel_path: "/abs/tasks/gemm_prefill",
        op_spec: { op_kind: "gemm", dtype: "bf16", shapes: { M: 4096, N: 2048, K: 1024 } },
        signature: [4096, 2048, 1024],
        overrides: { mode: "author", target_language: "flydsl", budget: 4 } },
    ],
  },
}})
```

Rules the dispatcher enforces:
- Lane arguments resolve as `configs[].overrides` → `family_spec.defaults` → the lane default. Only
  `mode`, `target_language`, `budget`, `gpu_mode`, `task`, `use_learned_kb`, `update_experience`,
  `warm_start` and `apply_to_original` are accepted there (`defaults` may also carry `gpu_ids`, used
  when the call has none). Parent `mode`, `target_language`, `budget`, `task` and the KB switches are
  ignored for explicitly supplied families. `target_language` must resolve for every config: it selects the warm-start KB
  page and constrains generation. Every backend uses the same export interface.
- `mode` is `optimize` or `author` per config. Parent `mode: "bakeoff"` is rejected.
- `apply_to_original` is always `"false"`. Each job writes only to `<eval_dir>/configs/<id>/lane` or
  `<eval_dir>/configs/<id>/freeze`; artifacts go to `<eval_dir>/artifacts/`, replay logs to `<eval_dir>/replay/`.
- Supply `configs` or an `inventory` containing `records` or an absolute JSON/JSONL `path`. An
  inventory can also declare a shared `config`, `source` and `scope`. For example, records
  `[{"M":1,"N":8,"K":8},{"M":2,"N":8,"K":8}]` can share one kernel path and contract.
  Missing IDs are derived from the family, operator, target, contract and signature.
- Declare named `deployment.signature_axes` and list any categorical axes in
  `deployment.categorical_axes`. Optional `signature_ranges` are recorded as metadata. Dispatch
  uses the exact observed signature, actual GPU target and resolved contract stored in the manifest.
- The initial generation lanes must fit in `max_lanes`. Freeze jobs and cached or reused measurements
  are outside both caps; cells the replay budget cannot reach are reported as `untested`.
- Set `family_spec.specialize_configs` to a list of config IDs for independent optimization,
  or `"all"` to request one independent search per config. The default `[]` lets GEAK allocate
  search. Each requested supported config reserves a full lane and one origin replay, even when
  the registry already has a winner. Its export is exact-only. Shared candidates can still win.
- With `prior_manifest`, its artifacts are candidates for partitions with the same contract and
  language, and a partition they cover starts without a generation lane. Prior evidence measured on
  identical artifact bytes, build, cases, oracle, harness, timing protocol, hardware, runtime and
  repeat count can be reused. Set `prior_manifest_dir` when the prior snapshot has moved. Each
  revision contains its selected artifact bytes under `published/<sha256>/`. The new manifest's
  `revision` is the prior one plus 1, and `family_results.json` gets an `inventory_diff`.

Per config, `family_selection.json` records one status: `selected` (a GEAK callable beats stock by ε),
`retain_incumbent` (the verified candidate failed the replacement threshold or the incumbent
could not be measured with the supported adapter), `stock`,
`no_correct_candidate`, `untested`, `no_candidate`, `freeze_failed` or `lane_only`. The run writes,
and returns as the same objects:

| File | Content |
|---|---|
| `family_spec.json` | Automatically prepared family and inventory, checked by digest on subsequent steps |
| `family_plan.json` | partitions, representatives and why, groups and strategy hints, budget and tolerance policy |
| `family_selection.json` | every candidate, the replay rows (candidate × config × case), selection per config, compositions, gap filling, untested cells |
| `dispatch_manifest.json` | `revision`, `artifacts` (relative `path`, `abs_path`, `entrypoint`, sha256), exact `entries` with their evidence, `inventory`, `fallback`; written only when it validates |
| `family_results.json` | one record per config (lane, freeze, selection), summary counts, manifest status, inventory diff |
| `family_report.md` | rendered by the writer from the JSON files; the JSON is authoritative |

#### Shared search with multiple source files

For a cold search, give compatible signatures one shared contract and a generation backend.
This example assumes an eager BF16 GEMM with the stated ABI. Use the real task's interface,
layout and graph requirements. The task's oracle must support all three signatures.

```js
family_spec: {
  family_id: "gemm_bf16", operator: "gemm",
  defaults: {mode: "author", target_language: "flydsl"},
  deployment: {signature_axes: ["M", "N", "K"]},
  initial_lanes: 1, max_lanes: 1,
  inventory: {
    config: {
      kernel_path: "/abs/tasks/gemm",
      op_spec: {abi: "gemm(A,B)", dtype: "bf16", layout: "row_major"},
      contract: {graph: {execution: "eager"}}
    },
    records: [{M:16,N:2048,K:1024}, {M:48,N:2048,K:1024}, {M:512,N:2048,K:1024}]
  }
}
```

With no prior candidates this starts one representative and two freeze-only jobs.
`max_lanes: 1` deliberately caps full optimization at one lane. Omit that cap to allow
budgeted recovery. Check `family_plan.json` for `shared_search`, `representatives` and
`configs[].unresolved`. Check `dispatch_manifest.json` for exact entries sharing an
`artifact_id`. Each entry still requires its own qualifying measurements.

Define the public Python function in the bound source module. Keep private files in the
same dedicated top-level tree, typically `kernel_src/`. Prefer relative imports. The
`kernel_package` exporter reconstructs the full tree at the recorded Git base plus patch,
including unchanged helpers and data. The SHA256 of `kernel.zip` covers the entrypoint,
relative paths and file contents. A workspace-root entry must be self-contained and is
exported as a single `.py`. Old single-file manifests and registries remain readable.

Replay binds the function in the sibling's editable module, verifies its execution and
checks the package files. Dispatch requires `family_package.py` alongside `geak_dispatch.py`.
Both loaders isolate packages with identically named helpers and require the runtime
dependencies to be installed. Native build orchestration, precompiled binary packages
and competition across requested backends are outside this path.

#### Reuse across workloads

Config-aware runs share a per-user registry by default at
`$XDG_DATA_HOME/geak/strategy_registry` or `~/.local/share/geak/strategy_registry`.
Set `GEAK_STRATEGY_REGISTRY_DIR` to an absolute path to use a persistent volume across
container replacements. An absolute `args.strategy_registry_dir` overrides the environment
for one run. Pass JSON `null` to disable registry reads and writes for that run.
The plan and workflow result show the resolved `strategy_registry_dir` when enabled.

For inferred families, GEAK derives `family_id` from the operator and `workload_id` from the
resolved task directory and any explicit workload path. Reusing the same paths advances that
workload's revision when publication succeeds. Set `args.workload_id` to keep a workload's
identity across moves or distinguish multiple workloads in one task directory. For supplied
specs, set `family_spec.workload_id` to a stable, distinct ID (default `family_id`).
For example, extend the GEMM call above with the following settings.

```js
args.strategy_registry_dir = "/data/geak/operator-strategies";
args.family_spec.workload_id = "decode_tp4";
args.family_spec.specialize_configs = ["m16"];
```

Use a fresh evaluation directory per run. Compatible kernels from any workload can compete.
Matching verification evidence saves a replay. Changes to cases, weights, oracle, environment,
timing protocol or reference require fresh measurement. An exact-only kernel stays on its
verified signature. The output includes `summary.registry_hits`, `summary.specialized_lanes`
and, on successful registry publication, `active_manifest_path`.

The registry uses SQLite, content-addressed Python packages and independent snapshots per
`(workload_id, family_id)`. The scheduler reads the active revision automatically. A concurrent
change to the same workload blocks stale publication. Start a fresh run to compare against the
new incumbent. Resolve the active snapshot with the command below. Add `--rollback 1` to
validate and activate revision 1.

```sh
python3 kernel_workflow/scripts/family_registry.py /data/geak/operator-strategies \
  --workload-id decode_tp4 --family-id gemm_n2048_k1024
```

When a package fails a later correctness check, `StrategyRegistry.revoke(source_digest, reason)`
excludes those bytes from subsequent registry lookups, activation and rollback across workloads.
Existing standalone snapshots contain private copies. Refresh their deployment after revocation.
Receipt version 3 binds case descriptors and weights. Older snapshots supply candidates for
fresh replay before the registry reuses their measurements.

For an older per-config run, pass its parsed `implementation_catalog.json` as `args.legacy_catalog`
and supply `args.legacy_sources[implementation_id] = {workspace, base_commit}` when provenance is
missing. Use absolute workspace and patch paths, and the full Git commit ID for the patch base.
The exporter reconstructs each matching patch and the scheduler verifies the callable on the
current exact signature. See `family_results.json` for import diagnostics.

`scripts/geak_dispatch.py` loads a manifest at run time: `Dispatcher(path).resolve(family_id, target,
contract, signature)` returns the selected entrypoint after checking the file's sha256, or the
manifest's fallback callable on a compatible miss. The replay result includes separate correctness
and timing execution receipts for the public entrypoint. An incumbent comparison additionally
requires its own receipts and measured per-case times.
Unless `llm_stats: "false"`, the family eval dir also gets one token/time/cost run report under
`reports/` and `report/` that nests every lane's agent timeline, as bake-off does.

### Learned knowledge (every run, not just bake-off)
`kernel_lane.js` curates a card at the end of **every** lane run that earned a measured win — standalone,
dispatcher passthrough (`mode=optimize|author`), or a lane opened by `e2e_workflow`. The sink is always
`<this workflow>/knowledge/learned/`, derived from `workflow_dir`, so an e2e-driven lane writes its
kernel-level lesson **here**, never into `e2e_workflow/knowledge/learned/` (that sink is e2e-gated and
owned by e2e's own `system_architect`; it cites these cards instead of copying them). The cards are read
back as **advisory priors** by `tech_lead` and `author_engineer` — ADD-only, always overruled by on-box
measurement. Disable with `update_experience: 'off'`.

Each card is **self-describing**: it opens with a skill-style discovery header (`name`, `description`,
`keywords`, `kernels`, `platforms`, `kernel_class`, `regime`, `confidence`).
`knowledge/learned/INDEX.md` is a **generated** projection of those headers — rebuild it with
`python3 kernel_workflow/scripts/kb.py --kb-dir kernel_workflow/knowledge/learned index` (`--check` fails when it is stale). Nothing appends to the index by
hand, which is also why concurrent lanes can no longer drop each other's entries.

Retrieval is **semantic and done by the reading role**, not by a matcher: the index is ≤40 cards, each
line already carries the description + kernel symbols + keywords, so the role reads it and judges
relevance by meaning (a `split-k on skinny-M GEMM` card is worth opening for a tall-K GEMM). `grep` is a
shortcut for an exact kernel symbol, never the lookup path. Keyword drift (`split-k`/`split_k`/`splitk`)
is contained three ways: the reader is semantic so a synonym costs ranking not retrieval; the generator
normalizes spelling mechanically; and the index publishes a `## keyword vocabulary` appendix (every term
in use + counts) that curators pick from, with surviving near-duplicates flagged for a human call rather
than auto-merged.

A card's `key:` is **one line of plain English** (`MXFP8 E8M0 dense linear, decode-bound · gfx950`), not a
rigid `class · gfx · regime` triple — the triple collapses genuinely different cards (vLLM MXFP8 vs sglang
bf16) onto one merge target. The machine-readable slots are the discovery-header fields. `e2e_workflow`'s
`learned/` uses the same contract; its cards predate the discovery header, so its index stays hand-kept
until they are backfilled (see that folder's README).

Card content is sanitized: **relative numbers only** (speedup ratios, percent deltas, % of achievable
peak, roofline bound class) — never wall-clock `ms` or absolute `TFLOP/s`/`GB/s`, which vary by box and
stay in `EVAL_DIR`. A card also records the **pitfalls actually hit** (`symptom → root cause → fix`) and,
when several directions compounded, a `stack:` block giving the **total first, then each direction**.

Available backend languages: `triton` (always) · `flydsl` (SOTA GEMM DSL) · `hip` · `ck`, plus the
skeletons under `../perf_knowledge/languages/` — a language absent on the image is dropped with an
advisory, never a hard fail. Cost ≈ N languages × one single-lane run.

**Nesting:** the dispatcher runs each lane via `workflow(kernel_lane.js)` at exactly ONE level
(dispatcher=0 → worker=1). `e2e_workflow` and `kernel_workflow_bmk` therefore call the **worker
(`kernel_lane.js`) directly**, never the dispatcher, so they never exceed one level.

```
Workflow({ scriptPath: "<WF_DIR>/kernel_workflow.js", args: {
  kernel_path: "/abs/path/to/my_hip_kernel", workflow_dir: "<WF_DIR>",
  expected_gfx: "gfx1201", expected_target: "r9700", // optional pin; Freeze detects before Discover
  mode: "bakeoff", backends: ["hip","triton","flydsl"], gpu_ids: "0,1,2", budget: 6,
}})
```

`<WF_DIR>` is the only location-specific value and it is supplied at call time (it is just the
dirname of `scriptPath`). Everything else is derived: `exp_root` defaults to `<parent of WF_DIR>/exp`.

The user-facing prompt stays minimal & generic, e.g.:
- `optimize /xxx/xxx/knn`
- `optimize /xxx/xxx/knn, budget 6, focus on wrapper overhead`
These map to `kernel_path` (+ optional `budget` / `task`). No repo URL needed.

## Output
Everything lands under `<exp_root>/team_<kernel>_<timestamp>/<kernel>/` (default `exp_root` =
the `exp/` folder sibling to `workflow_dir`):
- `COMMANDMENT.md`, `baseline_timing.json`, `analysis.json`, `codebase_context.md`, `roadmap.md`
- `baseline_metrics.json`, `profiling_summary.md`
- (DRA, when `dra_enabled`) `deep_search.md` (full research), `deep_search_brief.md` (compact ranked
  directions — the planner's input), `deep_search.json` (structured portfolio), and
  `research/{facts.json, questions.json, answers/<id>.json, blindspots.json}` (the research trail)
- `round_N/engineer_i/{worker_result.json, report.md, best_patch.diff}` — each engineer's mini-report
- `round_N/integrate/`, `insight_log.md`, `current_best.diff`
- `tech_lead_report.md` — round-by-round narrative + final per-case table (the TechLead summary)
- `final_patch.diff`, `optimized/`, `director_validation.json` — the official verified result

## Generality (single kernel ↔ e2e model)
The script never branches on kernel type or single-vs-e2e. Everything flows through the
**COMMANDMENT** discovered/built at the Benchmark phase (setup / correctness / benchmark / profile
commands + a parse hint). For a vLLM/SGLang model the only difference is what those commands contain
(launch the server, run a throughput/latency benchmark, define output-parity correctness); the
Director/TechLead/Engineer orchestration is identical.

## Files
```
kernel_workflow.js     ENTRY POINT / dispatcher (mode=optimize|author|mega -> kernel_lane; mode=bakeoff -> multi-language bake-off;
                       config_aware=true -> shared search over an operator family)
kernel_lane.js         single-language WORKER (the deterministic optimize/author pipeline; called per lane), and its mode=mega
                       strategy (multi-rank author lanes on the shared round loop; docs/mega/LEAN.md)
roles/_fragments/*_mega.md  what mode=mega changes in each role (sections replace the role's same-named ones)
tests/test_mega.js     mode=mega gates, calibration, lane plan, verify, finalist (`node tests/test_mega.js`)
kernel_workflow_bmk.js batch orchestrator (runs kernel_lane on a list of kernels, one batch per GPU)
roles/               director, tech_lead, engineer, deep_engineer (deep_explore),
                     author_engineer, benchmark_engineer, profile_engineer,
                     verify_engineer, integrator, oracle_freezer (bake-off freeze),
                     update_experience (learned-card curation, every run),
                     researcher (DRA, opt-in),
                     operator_family_preparer, operator_family_planner, family_exporter, family_replayer,
                     strategy_composer (config_aware shared search)
knowledge/           optimization_strategies, hip/triton/wrapper, profiling_guide,
                     amd_instinct (CDNA gfx942/gfx950), amd_rdna4 (RDNA4 gfx1201),
                     self_monitoring, geomean_levers; for mode=mega also mega/measure.md
knowledge/learned/   distilled experience cards (ADVISORY priors; each card self-describing via its
                     discovery header, INDEX.md GENERATED from them; written by the
                     TechLead update_experience step at the end of EVERY run). This sink is
                     kernel-gated (frozen-baseline isolated A/B); e2e-gated lessons stay in
                     e2e_workflow/knowledge/learned/ and cite these cards -- see learned/README.md
scripts/             gpu_lock.sh (single-GPU, pool and multi-GPU group leases), gpu_lease.py (the
                     group lease manager), sweep_orphan_leases.sh, stop_lane_work.py (stops and
                     blocks a failed lane's leftover GPU work), profile_kernel.sh,
                     kb.py ... index      (regenerate a learned/INDEX.md from the cards' discovery
                     frontmatter; sink-agnostic -- takes the dir, so it also serves
                     e2e_workflow/knowledge/learned; `--check` for CI), test_learned_index.js (its guard),
                     test_mode_dispatch.js (regression guard: mode dispatch + bake-off lane
                     routing; stubs the runtime, no GPU/agent — `node scripts/test_mode_dispatch.js`),
                     test_config_aware.js (same harness for the config_aware family path),
                     test_family_lane.js (family args of kernel_lane.js), family_prepare.py (task inventory),
                     family_registry.py (cross-workload reuse and snapshot activation), family_search.py
                     (the config_aware search: every step's decisions and the final files),
                     family_tools.py (artifact export/bind/digest), geak_dispatch.py (dispatch_manifest resolver),
                     multi_rank_analysis/ (per-rank trace/counter aggregation for mode=mega),
                     mega/replay_runs.js (re-decide finished mega runs with today's gates, no GPU)
```
The bake-off references e2e's `op_benchmarker` role + `harness_lib.py` **in place** at
`../e2e_workflow/` (single source, no copy).
