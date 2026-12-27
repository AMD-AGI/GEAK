---
myst:
    html_meta:
        "description": "GEAK v4 reference: the Workflow tool, e2e_workflow and kernel_workflow arguments, helper scripts, the external-orchestrator contract, and run artifacts."
        "keywords": "GEAK, reference, Workflow, e2e_workflow, kernel_workflow, run_e2e, arguments, helper scripts, artifacts"
---

# GEAK API reference

GEAK v4's public surface is not a CLI or a Python package. It is: the Workflow scripts
(`e2e_workflow.js`, `kernel_workflow.js`), the helper scripts they call, and a stable
external-orchestrator contract (`interface/run_e2e.py`). For walkthroughs see
[Run a workflow](../how-to/run-agent.md).

## The `Workflow` tool

Claude Code runs a workflow by calling:

```js
Workflow({ scriptPath: "<absolute path to *.js>", args: { /* see below */ } })
```

`workflow_dir` is always required (a JS workflow can't read its own path). Natural-language prompts
are mapped onto `args`; there is no config file for workflow parameters.

| Workflow | scriptPath | Purpose |
|---|---|---|
| E2e | `e2e_workflow/e2e_workflow.js` | Whole-model sglang/vLLM serving-throughput optimization. |
| Single kernel | `kernel_workflow/kernel_workflow.js` | Optimize/author one AMD GPU kernel. |

## `e2e_workflow.js`

`meta.name = "e2e-workflow"`. Phases:
`Setup → Profile → Strategize → ConfigSweep → HeadKernel → Milestone → Finalize → Report → Validate`.

Owns the server, throughput metric, profiling, Amdahl triage, config/backend tuning, hot-kernel
extraction, and reversible reintegration; recursively calls `kernel_workflow.js` per kernel.

### Core args

| Arg | Default | Description |
|---|---|---|
| `model_path` | — (**required** for e2e) | Model weights directory. |
| `kernel_path` | — | Single-kernel pass-through (mutually exclusive with `model_path`); delegates straight to the kernel layer and returns `single_kernel` before the E2E final phase (does not apply E2E's `final_reserve_s` lane deadline). |
| `workflow_dir` | — (**required**) | This folder (`e2e_workflow/`). |
| `kernel_workflow_dir` | Sibling `kernel_workflow/` | Recursive kernel layer location. |
| `exp_root` | Sibling `exp/` | Output root. |
| `backend` | `sglang` | Serving adapter: `sglang` \| `vllm` (selects `scripts/adapters/<backend>.sh`). |
| `launch_script` | `""` | Optional custom launch script; else the stack default. |
| `gpu_ids` | `0` | CSV optimization-parallelism pool. |
| `tp` / `serving_tp` | `1` | Serving tensor-parallel size. |
| `serving_gpu` | First `tp` ids | Serving GPU set (distinct from `gpu_ids`). |
| `isl`, `osl`, `conc` | `1024`, `1024`, `64` | Workload; profiling and benchmarking share these. |
| `task` | `""` | Natural-language steer. |
| `apply_to_original` | `false` | If `true`, emit an apply bundle (overlay + launch); never edits site-packages. |
| `phases` | `all` | Run a subset: `{setup, config, head, kernel, final}`. `state` carries cross-phase state. |

### Budget and triage args

| Arg | Default | Description |
|---|---|---|
| `budget` | `6` | Max kernel-optimization tasks (config sweep is free). |
| `kernel_budget` | `6` (`3` in fast) | Budget passed down to each recursive single-kernel run. |
| `min_kernel_tasks` | `4` (capped by `budget`) | Milestone floor. |
| `milestone_min_pct` | `5` | Skip editable kernels below this %GPU time (Amdahl). |
| `config_tune` | `true` | Tier-0 flag, env, and backend sweep on/off (runs FIRST). |
| `head_threshold_pct` | `5` | Head-kernel selection threshold. |
| `head_budget` | `3` (≥ GPU count in fast) | Max head bake-offs. |
| `head_author_max` | `2` | Author languages per head (FlyDSL + Triton). |
| `head_protect_pct` | `30` | A dominant head is never silently dropped. |
| `head_corrective_max` | `2` | Corrective re-author retries. |

### Depth modes

Both default `false` → default mode. Mutually exclusive; deep takes precedence. With both off,
the run is byte-identical to an unmodified run (every mode knob is gated).

| Mode | Arg | Phases | Default budget |
|---|---|---|---|
| default | *(none)* | ConfigSweep + HeadKernel + Milestone | — |
| fast | `fast_mode: true` | HeadKernel only (parallel, time-boxed) | `fast_budget_ms` = 5h (`18000000`) |
| deep | `deep_mode: true` | ConfigSweep + HeadKernel (global cross-kernel×backend lane pool) | `deep_head_budget_ms` = 24h (`86400000`) |

Related timing/tuning args: `fast_head_deadline_ms`, `fast_head_workflow_ms`, `deep_wave_budget`,
`deep_max_reseeds`, `deep_converge_streak`, `deep_agent_budget`, `deep_e2e_target`, `deep_backends`.

### Accuracy gate

| Arg | Default | Description |
|---|---|---|
| `accuracy_gate` | `none` | `none` \| `gsm8k`. For quantized kernels, switch the bar to task accuracy. |
| `accuracy_limit` | `200` | Number of gsm8k questions. |
| `accuracy_tol` | `0.01` | Allowed exact-match drop (`cand_em >= baseline_em - tol`). |

### Measurement and misc args

| Arg | Default | Description |
|---|---|---|
| `noise_band_pct` | `0.5` | e2e acceptance band (%). |
| `measurement_mode` | `warm_server` | Lifecycle behind EVERY throughput number. `warm_server` = boot one server per leg, discard a full warmup round, time the next round (Hyperloom's protocol). An AgentX trace replay discards no round: each replay warms every lane before its window opens, so a leg is one pass, as in Hyperloom's AgentX baseline and rebench (`bench_summary.json.warmup_protocol: replay_per_lane`; `GEAK_AGENTX_OUTER_WARMUP=1` restores the discarded round). `isolated_server` = one fresh server per sample, for when boot-to-boot variance is what must be gated on. |
| `search_replicas`, `parity_replicas` | `1` | Timed samples per leg for search / parity legs. |
| `validation_measurement_mode` | `warm_server` | Lifecycle for the final re-measure; set to `isolated_server` to make validation stricter than the search that fed it. |
| `validation_replicas` | `3` | Fresh-server samples per leg when validation is `isolated_server`. Ignored under `warm_server`, which is one timed round per leg by definition. |
| `ab_finish_retries` | `3` | A/B leg completion retries. |
| `use_expert_skills` | `false` | Consult `perf_knowledge/expert_skills` (advisory priors). OFF = byte-identical. |
| `perf_knowledge_dir` | Sibling `perf_knowledge/` | Authoring knowledge base. |
| `kb_artifacts_dir` | Sibling `kb_artifacts/` | Warm-start patch store, forwarded to every recursive kernel lane so one run shares one store. |
| `warm_start`, `warm_start_match`, `warm_start_min_speedup`, `kb_mode`, `kb_store_dir`, `kb_framework_version` | See the kernel-layer table | Forwarded verbatim to the kernel lanes. Corrective re-authors are forced to `reference` (they must keep the isolated win). |
| `e2e_warm_start_min_speedup` | `1.0` | READ floor for the DEPLOYMENT store: a stored record whose speedup is under it never becomes a candidate. Reading is free, so this only drops records that lost — a small win still carries a config and, often, a tuned artifact worth hours to rediscover. Not the same knob as the kernel layer's `warm_start_min_speedup` (which still gates a verify slot at `1.05`); the bare name is honoured here as a fallback for older callers. |
| `e2e_warm_start_bench_min_speedup` | `1.02` | BENCH floor: a candidate under it is offered to the consumer roles as a reference but never costs a server launch to re-measure. Set below the box's own run-to-run drift and you are paying 20-40min to measure noise. Does not gate the stored-kernel replay, which is budgeted by `e2e_warm_start_kernels_n` and ranked on its own isolated speedup. |
| `time_budget_s`, `initial_extra_server_args`, `initial_extra_env`, `tracelens`, `agent_timeout_ms` | — | Forwarded from the external orchestrator. |
| `final_reserve_s` | `3600` (60min), capped at 20% of `time_budget_s` | Floor of wall-clock held back for the whole final phase — Finalize + Report + Validate + the `workflow_return.json` write; no mode starts new work inside it, each optimization agent's hung-guard is tightened toward `time_budget_s − reserve` (final-phase agents are exempt, though non-preemptible backend calls are only bounded by the runtime's `agentTimeoutMs`), and budgeted model-search kernel lanes outside AgentX (`HeadKernel` including fast/deep/corrective/KernelFusion, and `Milestone`; not direct `kernel_path` pass-through) receive a single conservative reserve-anchored `deadline_epoch` (accounting for the timer step plus 15s bounded scheduler lateness, or exact when optional host input `run_start_epoch` in `[1700000000, 4102444800]` is supplied — not yet wired into `interface/run_e2e.py`, while parent admission still keeps the elapsed-ladder lag allowance) with `round_tail_s: 0` (clamped on `mode=mega` to any shorter `mega_time_budget_s` or 8h default measured from a conservative elapsed floor at dispatch, including child setup time, so later mega dispatches never exceed their local cap and may finish earlier than the raw budget). On parent admission outside AgentX, a completed unparseable or unusable clock reply is retried once while time remains before the reserve, whereas a timed-out/hung clock is not retried and latches until the physical request settles so subsequent lanes pause without consuming additional runtime slots. Separately, the child lane (`kernel_workflow/kernel_lane.js`) still treats an unreadable child-side clock read as `Infinity`. Once the reserve boundary fires, remaining search-phase work and search-only retries (extraction recapture, null/rejected agent retries, queued extractions, first A/Bs, FINISH retries, reprofiles, experience updates, and deep harvest/curation/gates) are bypassed — preserving completed winners (including serial direct-light winners, ordinary Milestone winners with KernelFusion enabled, and already-harvested deep candidates) in `pending_integrations`, while unharvested deep sibling bursts record a resumable paused reference without claiming a vs-live speedup — and an in-flight lane stops being awaited so Finalize starts and `run_reaper.py` can run as a best-effort GPU fence (abandoning a lane promise does not synchronously kill the child OS process). In-flight A/Bs still rely on the per-agent hung-guard plus `adoptAbandonedVerdict`. Pre-existing runtime caveat: `interface/runtime/engine/run_workflow.mjs` does not preempt an in-flight backend call, so at `concurrency=1` (default on 1–3 CPUs) a hung backend request — including a hung parent clock read — holds the only slot until `agentTimeoutMs` (default 4h) unless `run_start_epoch` avoids the clock read. Sized off 85 historical runs (p50 40min, p75 50min, p90 77min, max 86min): 60min sits above p75 and below p90, and since Report writes both reports before Validate, a longer tail still ships them (only the Validate re-measure is at risk, and `run_e2e.py` falls back). The 20% cap stops the floor from eating a short budget whole; at budgets ≥5h it never binds. Env override: `GEAK_FINAL_RESERVE_S`. **An AgentX trace replay sizes its own floor** from its windows: Finalize's search leg plus Validate's canonical legs (two under `warm_server`, `2 × validation_replicas` under `isolated_server`), each window plus `agentx_leg_overhead_s`, plus 40min for Report and the agents — 235min at the default 900s/3600s windows. That floor outranks a smaller `final_reserve_s` and the cap. The run's minimum is Setup's baseline leg, one A/B on the search window (the KB warm start's) and that final phase — 405min (6h45m) at the defaults. Under it, Setup and that A/B keep their time and the final phase gets the rest, and the startup log warns that the run may not return a validated gain. With less left after the warm start than kernel extraction plus one kernel lane need (270min at the defaults), Profile/extraction and the kernel search are skipped and the run goes straight to Finalize and Validate. In the search before it, a lane or A/B whose cost no longer fits ahead of the reserve is not started: an A/B is deferred (kept in `pending_integrations`), a speedup review's confirmation A/B (each timed replica counted as a leg) is not started and leaves the candidate unconfirmed, and a lane stops starting rounds early enough to leave its A/B time and is abandoned if still running at the boundary. Validate is skipped in two cases only: a run that adopted nothing (no accepted head or kernel, and the carried throughput, flags, env and overlay still Setup's) returns Setup's canonical number at 1.0x as `skipped_final_is_baseline`; and with less time left than Validate's canonical windows alone (120min at the defaults) it is not started. A trace replay whose Validate gives no number after a head or kernel was accepted returns no final and no speedup, so `run_e2e.py` publishes that A/B's own same-window pair instead of a search-window leg over the canonical baseline. A trace replay's Validate that returned nothing, or was skipped for time, is `flagged_no_number_used_carried_ab`, which the KB write gate refuses. |
| `agentx_leg_overhead_s` | `1200` (20min) | AgentX only: per-leg boot, replay warmup and drain added to each window when sizing the final reserve and the search-side lane/A-B checks. |

> Throughput numbers are comparable only within one lifecycle, and both legs of any ratio must
> come from the same one. `bench_summary.json.measurement_mode` records which produced a given number;
> the full rule, with the measured evidence for it, is in the header of
> `e2e_workflow/scripts/bench_e2e.sh`.

### Example

```js
Workflow({
  scriptPath: "<REPO>/e2e_workflow/e2e_workflow.js",
  args: {
    model_path: "/models/Qwen3.5-27B-FP8",
    workflow_dir: "<REPO>/e2e_workflow",
    backend: "sglang", tp: 4, gpu_ids: "0,1,2,3",
    expected_gfx: "gfx950", expected_target: "unknown",
    expected_device_name: "AMD Instinct MI355X",
    expected_physical_cu_count: 256,
    isl: 1024, osl: 1024, conc: 64,
    budget: 6, config_tune: "true"
  }
})
```

For normal launches, prefer `interface/run_e2e.py`; it runs the structured GPU
identity probe and supplies these `expected_*` fields before backend or
architecture policy is selected. Direct `Workflow(...)` model-mode calls must
supply `expected_gfx` and `expected_target` themselves.

## `kernel_workflow.js`

`meta.name = "kernel-workflow"`. Phases:
`Setup → Author → Analyze → Benchmark → Profile → Optimize → Verify → Merge → Report → Validate`.

Director → TechLead → specialist engineers (algorithm, memory, compute, and host_runtime), multi-round,
budget-controlled, each patch independently verified.

| Arg | Default | Description |
|---|---|---|
| `kernel_path` | — (**required**) | Kernel task directory (or a kernel source to wrap). |
| `workflow_dir` | — (**required**) | This folder (`kernel_workflow/`). |
| `budget` | `6` | Optimization-task budget. |
| `min_improve` | `0.02` | Minimum accepted improvement (2%). |
| `deep_cost` | `2` | Budget cost of a deep-explore engineer. |
| `max_rounds` | unlimited | Hard cap on optimization rounds (`0`/unset = no cap). Budget alone does not bound rounds. |
| `fast_mode` | `false` | Time-boxed runs: skip the re-profile and memory update after the last round, and give optimize engineers a wall-clock time box. See `kernel_workflow/README.md` → *Time-boxed runs*. |
| `engineer_minutes` | `6` | Engineer time box in minutes (only with `fast_mode`). |
| `gpu_ids` | `0` | CSV GPU pool. |
| `gpus_per_job` | detected | GPUs each GPU command needs (multi-rank ops). Unset: Setup detects it from the task's test/benchmark (`scripts/detect_gpu_requirement.py`); a detected count that is unreadable or larger than `gpu_ids` runs single-GPU with a warning. `>1` leases any N of `gpu_ids` per command (`pool:N:<ids>`). Also read from `op_spec.resource`. Not supported by `mode=bakeoff`. |
| `job_gpu_ids` | — | Fixed GPU group for every command (`group:<ids>`); must be a subset of `gpu_ids`. Also read from `op_spec.resource`. |
| `task` | `""` | Natural-language steer. |
| `exp_root` | Sibling `exp/` | Output root. |
| `eval_dir` | — | Isolated evaluation directory. |
| `apply_to_original` | `false` | Emit apply bundle vs edit-in-place. |
| `mode` | `optimize` | `optimize` \| `author`. |
| `target_language` | `triton` | Author-mode language: `triton` \| `flydsl` \| `hip` \| `ck`. |
| `op_spec` | `{}` | Op specification (author mode). |
| `perf_knowledge_dir` | Sibling `perf_knowledge/` | Knowledge base. |
| `update_experience` | `on` | Curate ONE distilled card into `kernel_workflow/knowledge/learned/` after a measured win (every lane run; once centrally per bake-off). `off` skips it. The sink is always this workflow's own `learned/` — an e2e-opened lane never writes into `e2e_workflow/knowledge/learned/`. Cards carry a skill-style discovery header (`name`/`description`/`keywords`/`kernels`/`platforms`/`kernel_class`/`regime`) and `learned/INDEX.md` is regenerated from it by `kernel_workflow/scripts/kb.py ... index` (`--check` = fail-if-stale). Numbers on a card are relative only (ratios, % of achievable peak) — never wall-clock. |
| `warm_start` | `on` | Experience reuse from the KB (see `kb_mode` for which plane). `on` = read the top same-arch patches (one per optimization `direction`) through the verify gate; `reference` = prose only, no patch apply; `return_after_read` = apply+validate a candidate then return; `off` = cold start (byte-equivalent to pre-warm-start). |
| `kb_artifacts_dir` | Sibling `kb_artifacts/` | Lossless best-patch sink (machine-produced, code-carrying; gitignored, runtime-accumulated). Still written on every run and still the surface a curation pass edits; it is no longer what the default read addresses (see `kb_mode`), and `sync-local` carries it into the store. |
| `warm_start_match` | `fuzzy` | How a kernel name reaches a stored page: `exact` (canonicalized name only) \| `normalized` \| `fuzzy` (closest containing page; refuses when two pages fit equally well). Names are canonicalized first, so `fused_moe_kernel_task`, `triton_fused_moe_kernel.py` and a full task path all reach the same page. `kb_mode=local` only — a canonical id is an exact address, so there is nothing to match fuzzily on the default plane. |
| `warm_start_min_speedup` | `1.05` | Floor on a stored entry's recorded speedup before it is worth a verify slot. |
| `kb_mode` | `store` | Which plane warm start READS. `store` = a KB Store on disk, in the shape the KernelForge service uses, addressed by canonical id (`geak:kernel:<gfx>:<name>:<triton\|hip\|ck>:rocm:<ver>`) — the same addressing the service takes, so one scheme covers both planes. `local` = the `kb_artifacts/` tree addressed by slug, kept as an escape hatch. The WRITE is unaffected: it records the tree, the on-disk store and (when credentialed) the service in one call, so the planes cannot drift. Before each `store`-mode read the lane runs `experience_store.py sync-local`, which files the tree's backlog into the store — idempotent, and it keeps whatever the store already earned (attestation ledger, retraction, reproduction count). Phases, schemas and the verify gate are identical either way. |
| `kb_store_dir` | Sibling `kb_store_local/` | Root of the on-disk store plane. Ignored when `kb_mode=local`. |
| `kb_framework_version` | Measured stack | ROCm `<major>.<minor>` for the key's `framework_version` segment. Set it on a box with no `/opt/rocm`, where the measured stack is empty and every record would otherwise file under `unspecified` — splitting one kernel's history across two keys. Affects the key only, never the recorded stack. |
| `workload_spec_path` | — | Workload-alignment spec; makes the primary metric the time-weighted ratio-of-sums. |
| `agent_timeout_ms` | `3600000` | Per-agent timeout (1h). |
| `agent_retries` | `4` | Agent retry count (min 1). |

**Speedup metric** = `geomean(baseline_ms / optimized_ms)`; with a workload spec it becomes the
time-weighted ratio-of-sums. Author mode writes a fresh baseline against an immutable oracle, then runs
the same optimize loop.

```js
Workflow({
  scriptPath: "<REPO>/kernel_workflow/kernel_workflow.js",
  args: {
    kernel_path: "<REPO>/examples/tasks/knn",
    workflow_dir: "<REPO>/kernel_workflow",
    budget: 8, gpu_ids: "0"
  }
})
```

## Helper scripts

The following scripts are called by the workflows.

### `e2e_workflow/scripts/bench_e2e.sh`

Backend-agnostic e2e serving-benchmark dispatcher: server lifecycle, health-wait, and cleanup
(or `REUSE_SERVER=1`), warmup + N timed repeats + optional profiling trace, median throughput + spread.
Env-driven; `MODEL` is **required** (no rig default).

Key env vars: `MODEL`, `TP`, `GPU`, `ISL`/`OSL`/`CONC`, `REPEATS` (legacy-mode rounds: default 3, or 1
with `BENCH_CLIENT=agentx`, where one call is one full replay window), `MEM_FRACTION`,
`EXTRA_SERVER_ARGS`, `EXTRA_ENV`, `OVERLAY_PYTHONPATH`, `PROFILE`, `BENCH_CLIENT`, `PORT_BASE`/`PORT_SPAN`,
`NUM_PROMPTS`, `NUM_WARMUPS`, `SEED`, `PROFILE_NUM_STEPS`, `REUSE_SERVER`.

### `e2e_workflow/scripts/op_bench.py`

Single-op multi-backend bake-off and autotune for head kernels (GEMM and attention). Isolated; never touches
a server. Reads `meta.json` (+ optional `reference_io.pt`).

```bash
python op_bench.py --task <op_task_dir> \
  [--backends hipblaslt,tunableop,rocblas,aiter,triton] \
  [--repeats 50] [--warmup 10] [--tol 2e-2] [--triton-autotune] [--seed 0] [--out result.json]
```

### `e2e_workflow/scripts/parse_profile.py`

Standardized profile → per-kernel Top-N (JSON + MD). Merges a torch trace (op names + shapes) with the
rocprofv3 CSV (HW durations); also emits the workload-v1 spec.

```bash
python parse_profile.py --torch-trace <file.json[.gz]> --rocprof-dir <dir> \
  --top 25 --out <prefix> --workload-out <file> --target <name>
```

### `e2e_workflow/scripts/parse_regime.py`

Parse the online serving regime from launch flags + model config; emits a
quant / kv_cache_dtype / compile / cuda_graph / attention_backend descriptor into `meta.json`.

```bash
python parse_regime.py --server-args <...> --model-config <...> --out <file>
```

### `e2e_workflow/scripts/attribute_weights.py`

op_kind-aware weight attribution joining extractor `meta.json` shapes with profiled time; emits
workload-v1 JSON with `weight_source` ∈ {trace, regime, prior}.

```bash
python attribute_weights.py --meta <...> --profile-weights <...> \
  --name-match <...> --min-regime-share 0.0 --out <file>
```

### `e2e_workflow/scripts/gsm8k_eval.py`

Lightweight gsm8k accuracy eval against an OpenAI-compatible `/v1` endpoint (5-shot greedy exact-match).
Prints `GSM8K_EXACT_MATCH=<0..1>`.

```bash
python gsm8k_eval.py --base-url <url> --model <name> \
  [--limit 200] [--fewshot 5] [--max-tokens 1024] [--concurrency 32] [--seed 0] [--out <file>]
```

### `e2e_workflow/scripts/overlay_setup.py` and `capture_shapes.py`

Reversible-overlay tooling (never edits site-packages). `overlay_setup.py` builds a compounding
`sitecustomize`/monkeypatch overlay — subcommands `add-module` and `add-rebind`. `capture_shapes.py`
hooks a live server callable through the overlay to capture real serving shapes + a reference I/O oracle
(`reference_io.pt` + `meta.json`); imported through the overlay, not a standalone CLI.

### `kernel_workflow/scripts/gpu_lock.sh`

GPU lock + per-workspace build isolation. `flock` per GPU id (safe GPU sharing), per-workspace
`TORCH_EXTENSIONS_DIR`, pins `PYTORCH_ROCM_ARCH` to the local gfx, reaps orphaned enumerator processes.

```bash
bash gpu_lock.sh <gpu_id> <command...>              # one GPU
bash gpu_lock.sh <id,id,...> <command...>           # any one free GPU of the pool
bash gpu_lock.sh group:<id,id,...> <command...>     # exactly these GPUs, held together
bash gpu_lock.sh pool:<n>:<id,id,...> <command...>  # any n free GPUs of the pool, held together
```

The two multi-GPU forms go through `gpu_lease.py`. It takes the same per-GPU lock files, acquires
the whole group or nothing (no partial holds while waiting), serves older group requests first, and
applies the idle check to every GPU of the group. The command sees `HIP_VISIBLE_DEVICES` and
`GEAK_GPU_GROUP` set to the leased ids. It is stopped after `GEAK_GPU_RUN_TIMEOUT` seconds (default
900, `<0` = no limit); its process group and any reparented lease workers under `GEAK_GPU_REAP_ROOT`
(default: the working directory) are killed so a hung multi-rank job cannot keep the GPUs. A lease
left by a dead manager is reclaimed only when its processes are gone (or, from another PID namespace,
when its GPUs are idle). Nested `gpu_lock.sh` calls inside a lease are rejected.
`scripts/sweep_orphan_leases.sh --eval-dir <dir> [--kill]` lists (or stops) lease jobs a run left
behind.

### `kernel_workflow/scripts/profile_kernel.sh`

Thin profiling wrapper: warmup + `gpu_lock` + auto-detect best profiler + run + dump RAW output.
Output entry point: `<output_dir>/profile_report.txt`.

```bash
bash profile_kernel.sh <gpu_spec> <benchmark_cmd> <output_dir>   # gpu_spec: any gpu_lock.sh form
```

Env: `PROFILER_PRIORITY` (default: gfx1201 and gfx115x use `rocprofv3 rocprof metrix rocprof-compute omniperf`;
CDNA/other uses `rocprof-compute omniperf rocprofv3 rocprof metrix`), `WARMUP_RUNS` (3),
`RPC_PROFILE_ARGS`, `RPV3_TRACE_ARGS`, `RPROF_ARGS`, `METRIX_ARGS`.

## External-orchestrator contract (`interface/run_e2e.py`)

The only surface an external orchestrator (for example, Hyperloom) touches —
wraps `e2e_workflow.js` arg names behind one command and two JSON files. The
current result schema is version 2; handoff schema 1 remains accepted, while
schema 2 carries same-config alignment metadata.

```bash
python interface/run_e2e.py <handoff.json> <result.json> [--dry-run]
```

Stable `handoff.json` fields: `model_path`, `framework` (→ `backend`), `tp`, `gpu_ids`,
`workload{isl, osl, conc}`, `accepted_flags` / `env`, `exp_root`, `bench_client`, `bench_protocol`,
`inferencex_path`, `raw_baseline_tput`, `orchestrator_best_tput_same_config`.

Env knobs: `GEAK_CLAUDE_MODEL` (`claude-opus-4-8`), `GEAK_CLAUDE_EFFORT` (`ultracode`),
`GEAK_E2E_TIMEOUT_S` (`43200` = 12h), `GEAK_FINAL_RESERVE_S`, `GEAK_AGENTX_LEG_OVERHEAD_S`
(→ `agentx_leg_overhead_s`), `GEAK_ROOT`, `GEAK_EVAL_DIR`, `INFERENCEX_PATH`.

`GEAK_AGENTX_OUTER_WARMUP=1` is read by `bench_e2e.sh`: it puts the discarded full round back in
front of an AgentX leg, for comparing against numbers taken that way.

`BENCH_MAX_ATTEMPTS` (`2`; `3` when `GEAK_WORKLOAD_KIND=agentx_trace_replay`) is read by
`bench_e2e.sh` in `isolated_server` mode and bounds the attempts spent on one replica before it is
given up. The default of 2 (one retry) assumes a failed leg means a bad config; raise it when the
stack itself faults independently of the config — an intermittent GPU fault hitting ~20% of server
launches will exhaust 2 attempts on ~1 replica in 25 and lose the phase that needed it. The trace
replay starts at 3 for exactly that reason. A non-numeric or `<1` value falls back to the workload's
default.

`--timeout-s <seconds>` states the same wall-clock budget on the command line. When it and
`GEAK_E2E_TIMEOUT_S` are both given the **smaller** wins (both name a real kill); `43200` applies only
when neither is. The resolved value is forwarded to the workflow as `time_budget_s`.
See [External orchestrator contract](./run-e2e-contract.md) for the full contract.

## Output artifacts

The following output files are created during a run.

### e2e — `<exp_root>/e2e_<model>_<timestamp>/`

```text
env_report.{md,json}                     # preflight capability report (every phase routes on it)
baseline/bench_summary.json              # TRUE baseline throughput
config/baseline_flags.json               # baseline launch flags
config/sweep_results.json                # Tier-0 sweep results
profile/round_*/profile_topN.{json,md}   # standardized Top-N per round
strategy.md, insight_log.md
kernels/<name>_task/{kernel_src, reference_io.pt, unittest.py, meta.json}   # extracted tasks
kernels/_exp/…                           # recursive single-kernel runs (each verified)
overlay/…                                # candidate + accepted reversible overlays
final/{overlay, final_patch.diff, final_launch.sh}   # deliverable bundle
final_report.md                          # complete run report (Phases tree + artifacts tree)
architect_report.md                      # official verified throughput result
director_e2e_validation.json             # independent re-measurement
```

### Single kernel — `<exp_root>/team_<kernel>_<timestamp>/<kernel>/`

```text
COMMANDMENT.md                           # measurement contract
baseline_timing.json, baseline_metrics.json
analysis.json, codebase_context.md, roadmap.md, profiling_summary.md
round_N/engineer_i/{worker_result.json, report.md, best_patch.diff}
round_N/integrate/
insight_log.md, current_best.diff
tech_lead_report.md                      # run report
final_patch.diff                         # winning patch
optimized/                               # applied optimized source
director_validation.json                 # independent re-measurement
```

## Related topics

- [Run a workflow](../how-to/run-agent.md): install and first run.
- [Install GEAK](../install/install.md): prerequisites and environment setup.
- [Compatibility matrix](../compatibility.md): verified hardware/software combinations.
