# `interface/run_e2e.py` — external integration contract

`interface/` is the **only** surface an external orchestrator (e.g. Hyperloom)
touches. Everything volatile about the e2e workflow (the `e2e_workflow.js` arg
names, the Claude Code `Workflow` invocation, the `--effort ultracode`
requirement, the SDK-vs-CLI choice) is hidden behind one command and two JSON
files. The result schema is versioned so callers can distinguish contract
changes while the workflow evolves internally.

## Command

```bash
python interface/run_e2e.py <handoff.json> <result.json> [--timeout-s N] [--dry-run] [--checkpoint-search | --resume-search]
```

* Exit code `0` → `result.json.status` is `ok`, `no_gain` or `timeout`, or an
  opt-in search paused as described below.
* Exit code `1` → a crash; `result.json.status == "error"` with an `error` field.
* Exit code `2` → bad usage / unreadable handoff.
* `--dry-run` → print the mapped `e2e_workflow.js` args + the prompt and
  exit `0` (no GPU work). Use this to validate the mapping in CI.

Discovery: the installer should export `GEAK_E2E_RUNNER` pointing at this
file (`$GEAK_ROOT/interface/run_e2e.py`) so the caller has a single
hard-coded handle.

### Optional search continuation (version 1)

For a scheduler lending a single GPU, the standalone Node runtime can save
the search in progress. Use the same handoff, output path, checkout, device,
runtime selection and persistent working directory for every grant:

```bash
python interface/run_e2e.py handoff.json result.json --timeout-s 7200 --checkpoint-search
# Only after a scheduled SIGTERM, a valid pause receipt and a fresh exclusive grant:
python interface/run_e2e.py handoff.json result.json --timeout-s 3600 --resume-search
```

* Use a fresh result path and the default `all` phases, TP=1, one GPU,
  single node and the ordinary serial E2E workflow. The caller selects the
  standalone backend as usual (e.g. `GEAK_AGENT_BACKEND=claude`). The flag
  never switches backends. Native Workflow, fast/deep modes, AgentX, KernelFusion,
  experimental ablation arms and parallel runs do not produce pause receipts.
* GEAK atomically replaces `<eval_dir>/search_checkpoint.json` at phase
  boundaries, after each serial head and after each complete kernel milestone.
  This is search state, **not** a recovered measurement or a result. It includes
  the remaining work, accepted stack, pending integrations, history, counters
  and attribution. Keep the whole workspace, including referenced artifacts.
  Work since the last boundary can repeat; individual agent calls, unfinished
  milestones and GPU process state are not checkpointed.
* On SIGTERM with a valid boundary, a clean process cleanup and no terminal
  marker, the runner prints `status: paused`, exits 0 and writes
  `<result.json>.paused.json` **instead of** a final result or KB write.
  The receipt contains `version: 1`, `status: paused`, `eval_dir`,
  `checkpoint_sha256`, the original `budget_s` and the Unix `deadline` in seconds.
  Wait for the runner to exit and check device availability independently.
  Only continue a preemption requested by the scheduler, never an operator
  cancellation. Before the first boundary or after completion, use the normal
  result contract. A crash, timeout or SIGKILL is not permission to resume.
* `--resume-search` verifies the checkpoint, workflow, Python runner and
  standalone runtime, then consumes the receipt just before launch. A missing,
  changed, expired or terminal checkpoint fails closed (exit 2), never starts over.
* Time off-card and preflight count against the original deadline. The new
  timeout can shorten a grant but cannot extend it. The first grant sets
  the final-phase reserve and dispatch cutoff. For a two-hour search at
  default settings, the ordinary workflow reserves 24 minutes for the final
  phase and allows the wrapper 900 seconds of extra time. A checkpointed
  search instead reserves 36 minutes **inside** the grant: the same 24
  minutes plus 12 minutes for shutdown (10% of the original budget, capped
  at 900 seconds). Resuming does not recalculate that reserve.
* With 30 minutes left in that example, the workflow goes straight to
  Finalize. Validate may use the remaining grant but cannot extend it.
  If time runs out, the wrapper can stop the workflow without a validated
  result. A timeout does not produce a pause receipt.

### E2E KB recall policy

GEAK reads the deployment KB after the Setup baseline and before Profile/Strategize.
Normal runs default to `warm_start=on`; `reference` and fast mode offer references
without applying candidates. Resuming phases without Setup skips this read.

To select KB records independently of an orchestrator's metric, export this in the
environment that launches GEAK (or its parent orchestrator):

```bash
export GEAK_E2E_KB_METRIC_BASIS=e2e_norm_intvty_p50
```

The handoff/workflow argument `e2e_kb_metric_basis` takes precedence over this
environment variable. Both accept the metric bases and axis aliases supported by
GEAK, and require an exact recorded basis: other metrics and unlabelled legacy
records are excluded before ranking. Model, workload kind, hardware, TP/EP and
concurrency still use the normal identity ladder. This setting does not change
KB addresses, benchmark axes, acceptance rules, or the metric recorded by new writes.
Without an override, AgentX retains the measurement-derived filter and permits
unlabelled historical records; synthetic reads retain their existing behavior.

For example, a caller can measure `output` while GEAK recalls only p50 candidates.
Those candidates must still pass the current run's local A/B gate to be adopted.
An A/B on another metric does not attest or reject the stored p50 claim. Logs and
`workflow_return.json` → `kb_recall.e2e` report `recall_metric_basis`,
`measurement_metric_basis`, the policy source, and whether matching was strict.
Setting the recall filter alone does not make optimization or acceptance use p50.

For Hyperloom, point `GEAK_ROOT` and `GEAK_E2E_RUNNER` at this GEAK build and
provide `GEAK_KB_STORE_URL` / `GEAK_KB_STORE_TOKEN` to its parent environment.
No Hyperloom change is needed for this recall override. The installer overlays
created by GEAK also expose their real imports through `modules`, so consumers
of the original overlay manifest can load them. A source-tree hash in the manifest
includes nested installer/kernel files in those consumers' overlay fingerprints.

### Agent backend (swappable: Claude Code ↔ codex)

By default `run_e2e.py` drives the JS workflow through **Claude Code's `Workflow`
tool** (SDK preferred, `claude -p` CLI fallback). The SAME workflow can run on the
**standalone Node runtime** (`interface/runtime/engine/run_workflow.mjs`) against the
codex CLI instead — the runtime re-implements the Workflow globals
(`agent/parallel/pipeline/phase/workflow`) and dispatches each `agent()` to a
one-shot backend process, so the agent CLI itself does NOT need to support
parallel/nested subagents.

**Two orthogonal axes**, defined in `interface/runtime/engine/registry.json`:
`agents` (how to drive a CLI: `claude` / `codex`) × `models` (an endpoint). A
`profile` pins one `(agent, model)` combo. Adding a third agent is a data change
— a new `agents` entry plus a passing `conformance.mjs --agent <name>`; see
`runtime/SETUP.md` for the R1–R7 bring-up checklist.

| Selection (flag or env) | Effect |
| --- | --- |
| *(none, no provider key)* | Native Claude Code `Workflow` tool — unchanged |
| *(none, only `GEAK_AMDKEY` or `OPENAI_API_KEY` set)* | runtime on codex — **setting the key is the selection** |
| `GEAK_AGENT_PROFILE=codex-gpt56` | runtime, profile's agent+model |
| `GEAK_AGENT_BACKEND=codex` | runtime, agent `codex` (back-compat alias for `--agent`) |
| `GEAK_MODEL=<name>` | override the model axis (registry `models` key) |

Precedence: CLI flag (`--profile`/`--agent`/`--model`) > env > key-based
auto-selection > `registry.default_profile`. A key only selects codex while no
`ANTHROPIC_*` / `CLAUDE_CODE_OAUTH_TOKEN` is also set, so exporting a gateway key
next to an existing Claude setup does not hijack it; `GEAK_AGENT_AUTO=0` turns
key-based selection off entirely.

Env knobs (all optional):

| Env | Meaning | Default |
| --- | --- | --- |
| `GEAK_AGENT_PROFILE` | registry profile = (agent, model) | unset (native) |
| `GEAK_AGENT_BACKEND` | agent name (alias for `--agent`) | unset |
| `GEAK_MODEL` | model name (registry `models` key) | unset |
| `GEAK_REGISTRY` | path to a custom registry.json | shipped one |
| `GEAK_NODE_BIN` | node binary for the runtime | `node` |
| `GEAK_CONCURRENCY` | max concurrent agent subprocesses | `min(16, cpus-2)` |
| `GEAK_AGENT_TIMEOUT_MS` | per-agent hard timeout | `3600000` |
| `GEAK_LANE_AGENT_TIMEOUT_MS` | per-agent guard inside each kernel lane (forwarded as the lane's `agent_timeout_ms`) | unset (lane default `10800000`) |
| `GEAK_SCHEMA_RETRIES` | in-call structured-output retries | `2` |
| `GEAK_<CLI>_BIN` / `GEAK_<CLI>_MODEL` | per-CLI binary / model override | registry |
| `GEAK_<CLI>_APPROVE` / `GEAK_<CLI>_EXTRA_ARGS` | auto-approve flag / extra CLI args | registry |
| `GEAK_AMDKEY` | AMD gateway key; also selects codex. `GEAK_`-prefixed so it survives hyperloom's `.env` allowlist — see SETUP.md | inherited |
| `OPENAI_BASE_URL` / `OPENAI_API_KEY` | OpenAI-compatible provider auth (codex); the key also selects codex | inherited |
| `ANTHROPIC_BASE_URL` / `ANTHROPIC_*` | Anthropic provider auth (claude) | inherited |
| `GEAK_AGENT_AUTO` | `0` disables key-based backend selection | `1` |

Prereqs for the non-native backend: Node 20+ on `PATH` (the runtime itself needs
only 18; the codex CLI needs 20), plus `npm i -g @openai/codex@0.146.1` and a
reachable endpoint. The two `.js` workflows, `roles/`, `knowledge/`, and
`scripts/` are used **unmodified** on every backend. Full setup, knobs and
troubleshooting: `runtime/SETUP.md`.

The single-kernel `kernel_workflow.js` has no Python wrapper; run it on the
runtime directly:

```bash
node interface/runtime/engine/run_workflow.mjs kernel_workflow/kernel_workflow.js \
  --agent codex \
  --args '{"kernel_path":"/abs/kernel","workflow_dir":"/abs/kernel_workflow","budget":6}'
```

**Controlled (agent × model) experiments** are built in:

```bash
node interface/runtime/engine/experiment.mjs \
  --script kernel_workflow/kernel_workflow.js \
  --args '{"kernel_path":"/abs/knn","workflow_dir":"/abs/kernel_workflow","budget":6}' \
  --agents claude,codex --models default --repeats 3 --out ./exp_compare
# -> results.jsonl + summary.md/csv (speedup / success-rate / wall / schema-fails; no token/cost)
```

Runtime primitives + config resolution can be smoke-tested with no CLI/network/GPU:
`node interface/runtime/engine/selftest.mjs`. See `runtime/SETUP.md` for the full picture.

The fast-path artifacts live under `<exp_root>/geak_e2e_moe_int4/`
(`baseline/`, `validation/final/`, `final/` bundle, `director_e2e_validation.json`).

## `handoff.json` (caller → workflow)

```jsonc
{
  "schema_version": 2,
  "model_path": "/models/Qwen-Qwen3.5-27B",
  "framework": "sglang",                 // -> backend (sglang|vllm|atom)
  "gpu_type": "MI300X",
  "expected_gfx": "gfx950",              // optional pair; otherwise probed
  "expected_target": "unknown",          // r9700|r9600d|w7900|unknown; supply with expected_gfx
  "expected_device_name": "AMD Instinct MI355X",
  "expected_physical_cu_count": 256,
  "gpu_perf_level": "auto",              // optional; the operator-declared amdgpu perf level
  "tp": 8,                               // serving tensor-parallel size (honoured, no TP=1 lock)
  "gpu_ids": "0,1,2,3,4,5,6,7",          // optional; default 0..tp-1
  "workload": { "isl": 1024, "osl": 1024, "conc": 64 },
  "accepted_flags": "--attention-backend triton",  // best config from the caller's search
  "accepted_env": "SGLANG_USE_AITER=1",
  "launch_recipe": "/path/baseline_config.with_envs.yaml",  // optional launch script/recipe
  "raw_baseline_tput": 1485.4,           // caller's pre-change session baseline (audit reference)
  "orchestrator_best_tput_same_config": 1550.8, // caller best measured with accepted_flags/env
  "same_config_observed_identity": {     // optional observed upstream server facts
    "backend": "sglang",
    "server_args": { "model_path": "/models/Qwen-Qwen3.5-27B", "tp_size": 8 }
  },
  "exp_root": "/work/experiment/geak",   // basename MUST be `geak`; the timestamped run dir is created here
  "bench_client": "auto",                // auto|inferencex|native — see口径 alignment below
  "inferencex_path": "/opt/InferenceX",  // optional; else taken from $INFERENCEX_PATH
  "bench_protocol": {                    // optional; caller's measurement 口径 (see below)
    "random_range_ratio": 0,             //   fixed(0) vs variable(>0) sequence lengths
    "num_prompts": 192,
    "num_warmups": 8,
    "seed": 0
  }
}
```

Required: `model_path`, `exp_root`. Everything else has a default.

Before a real run selects a backend or architecture policy, `run_e2e.py`
requires structured GPU identity. It uses the explicit `expected_gfx` /
`expected_target` pair when present, otherwise `GEAK_GPU_IDENTITY_JSON`, and
otherwise runs `scripts/gpu_identity.py`. The environment override is a JSON
object with `gfx`, `target`, `marketing_name`, and `physical_cu_count`, for
example:

```bash
export GEAK_GPU_IDENTITY_JSON='{"gfx":"gfx1201","target":"r9700","marketing_name":"AMD Radeon AI PRO R9700","physical_cu_count":64}'
```

Exact `AMD Radeon AI PRO R9600D` detection produces `r9600d` and preserves
the observed CU count (48 on the recorded board). Like `r9700`, this target
requires `gfx1201` in explicit and detected identity pairs. The interface
preserves the product, ISA, device name and CU count in the workflow handoff.

Product identity selects product data, not separate logic. `r9700` and
`r9600d` share the gfx1201 ISA path (vLLM or SGLang serving, CDNA knowledge
isolation) and differ only in the `product:` block of
`e2e_workflow/knowledge/analysis_skills/roofline/peaks.md`; the R9600D block
holds its own datasheet peaks, not R9700's. The default backend is `vllm` for both.
gfx115x (Strix Halo) has no product key: the ISA alone selects `vllm`, and the workflow refuses any
other backend. Only a gfx1151 Radeon 8060S has been run; other gfx115x parts get the same policy.
Unknown gfx1201 products remain `unknown` and keep their existing refusal
behavior.

`w7900` is emitted only for the exact names `AMD Radeon Pro W7900` and
`AMD Radeon Pro W7900 Dual Slot` (either "Pro" or "PRO" casing) on `gfx1100`, and it
requires `expected_gfx=gfx1100`. `gfx1100` with any other target is refused, whether
it comes from the explicit pair, `GEAK_GPU_IDENTITY_JSON` or the probe. An explicit
`w7900` pin must also agree with the probe whenever `rocminfo` is available. The
W7900 accepts vLLM or SGLang (default `vllm`), uses its own product-scoped roofline peaks (no BF16, FP8
or INT4 entry), and does not inherit any R9700 calibration.

`gpu_perf_level` declares the amdgpu performance level the operator set on the
serving cards. GEAK does not read it itself: the sysfs getter fails (`EBUSY` or
`EPERM`, depending on the driver) while a card is runtime-suspended. The value is
lower-cased and forwarded as the workflow arg of the same name to every kernel
lane; when it is absent, nothing is forwarded. Only the W7900 acts on it: gfx1100
counters read correctly only at
`profile_standard` (amd-smi `STABLE_STD`), so `profile_standard`, `stable_std` or
`AMDSMI_DEV_PERF_LEVEL_STABLE_STD` gives a lane with profiling on
`COUNTER_GUIDANCE=gfx1100-safe-set` and any other value, or none, gives
`COUNTER_GUIDANCE=unavailable`. Kernel-lane profiling is off by default, and an
E2E run does not turn it on, so its lanes get `unavailable` whatever the level.
Even with the safe set, the agents use counters only if the installed Metrix has
IntelliKit's gfx1100 safe set (`amd_rdna3.md` §4). GEAK never changes the level.

`--dry-run` is host-only: when neither explicit nor environment identity is
provided it skips rocminfo and reports `gpu_identity_status:
unavailable_dry_run`. A real run never uses that placeholder and still fails
closed.

`bench_protocol` is optional and **partial-friendly**: only the keys present are
applied. Omit it entirely (standalone GEAK, no external orchestrator) and
`bench_e2e.sh` keeps its own defaults unchanged. When the caller (Hyperloom)
supplies it, those values are the EXACT knobs the caller's official baseline was
measured with — forwarding them is what makes the workflow's numbers
cross-harness comparable. The `random_range_ratio` convention is `0`=fixed-length,
`>0`=variable-length (lengths sampled in `[(1-ratio)*len, (1+ratio)*len]`); a
silent mismatch between the caller's value and the standalone default is otherwise
a ~10-15% 口径 gap. Both default to `0` (fixed) so the standalone and forwarded
口径 agree unless the caller explicitly requests variable lengths.

### How handoff maps to the workflow (owned by `run_e2e.py:map_args`)

| handoff field | `e2e_workflow.js` arg | note |
|---|---|---|
| `model_path` | `model_path` | required |
| `framework` | `backend` | `sglang` \| `vllm` \| `atom` |
| `tp` | `tp` | serving tensor-parallel (threaded to bench `TP`) |
| `gpu_ids` / `tp` | `gpu_ids` | defaults to `0..tp-1` |
| `expected_gfx` / `expected_target` | matching `expected_*` args | optional explicit structured identity pair; otherwise probe/env identity |
| `workload.{isl,osl,conc}` | `isl` / `osl` / `conc` | profile + bench workload |
| `accepted_flags` | `initial_extra_server_args` | seeds the baseline = caller best config |
| `accepted_env` | `initial_extra_env` | seeds baseline env |
| `launch_recipe` | `launch_script` | optional |
| `raw_baseline_tput` | result audit metadata | pre-change session baseline; never used as the measurement-alignment signal |
| `orchestrator_best_tput_same_config` | result alignment metadata | caller throughput on the accepted config GEAK uses for its baseline |
| `same_config_observed_identity` | result identity metadata | optional upstream observed server facts; compared to GEAK's Setup `ServerArgs` / Magpie launch evidence |
| `exp_root` | `exp_root` | run dir root |
| (derived from `exp_root`) | `tracelens` | auto-discovered upstream TraceLens / kernel-agent artifacts (see below); only non-null paths forwarded; key omitted entirely when none found |
| `bench_client` / `inferencex_path` | env `BENCH_CLIENT` + `INFERENCEX_PATH` | exported so every `bench_e2e.sh` call inherits it (not a JS arg) |
| `bench_protocol.{random_range_ratio,num_prompts,num_warmups,seed}` | env `RANDOM_RANGE_RATIO` / `NUM_PROMPTS` / `NUM_WARMUPS` / `SEED` | `run_e2e.py:apply_bench_protocol` exports ONLY the provided keys, overriding `bench_e2e.sh` standalone defaults; absent ⇒ defaults kept (not a JS arg) |
| — | `config_tune="false"` | caller already did config search; never double-run |
| — | `apply_to_original="true"` | so `final/final_launch.sh` + overlay are emitted for sweep reuse |

### TraceLens prior auto-discovery (owned by `run_e2e.py:resolve_tracelens_report`)

An upstream orchestrator may have already profiled the SAME baseline workload with
TraceLens and dropped its artifacts beside the handoff's `geak` dir (i.e.
under the experiment root = the parent of `geak`). `map_args` resolves them
by glob (each `**` is a randomly-named nested dir) and forwards the **non-null**
paths to the workflow as `args.tracelens`:

| key | glob (relative to the experiment root) | what it is |
|---|---|---|
| `analysis_md` | `kernel-agent/**/tracelens/analysis.md` | human TraceLens hot-kernel report |
| `kernel_candidates_json` | `kernel-agent/**/kernel_candidates.json` | machine-readable hot-kernel list (name/category/source_file/launcher/shapes/bound_type/…) |
| `tracelens_report_json` | `kernel-agent/**/tracelens/tracelens_report.json` | full TraceLens report (same `hot_kernels[]` shape) |
| `trace_file` | `runs/roofline/**/torch_trace` | the roofline torch-trace **directory** (per-TP-rank `*.pt.trace.json.gz`) |

Resolution prefers the parent of the `geak` segment in `exp_root`; if that
path is not present on the box it falls back to the on-disk grandparent of the
handoff file. The same four paths are also surfaced (with nulls) in the human
`tracelens_report` block of the driver prompt.

**How the workflow uses it (entirely additive — a tracelens-less run is byte-identical):**
the Profiler reads `args.tracelens` and, **only when `analysis_md` exists, SKIPS its
own warm-server trace collection** and builds the standardized Top-N from the
TraceLens artifacts; **when `trace_file` also exists it runs an ADDITIONAL
`parse_profile.py` pass** on the rank0 serving trace to recover real kernel
symbols + reliable per-launch shapes and reconcile them (TraceLens `analysis.md`
shapes are treated as a hint and double-checked). The System Architect uses
`kernel_candidates.json` as an advisory routing prior (enriching candidates with
`source_hint`/`launcher_hint`/`bound_type`) without ever overriding the measured
`%gpu`. When `args.tracelens` is absent (or for any post-config reprofile, where
the baseline prior is stale) the workflow profiles/strategizes exactly as before.

## `result.json` (workflow → caller)

```jsonc
{
  "schema_version": 2,
  "status": "ok | no_gain | error",
  "eval_dir": "/work/experiment/geak/e2e_<model>_<ts>",
  "baseline_throughput_tok_s": 1485.4,   // baseline leg, measured in the SAME session as the final
  "final_throughput_tok_s": 1551.4,      // hot median, always the same basis as the baseline
  "final_throughput_basis": "hot",
  "throughput_speedup": 1.044,           // ALWAYS equals final/baseline above (see invariant below)
  "output_parity": "pass | fail | n/a | unknown",
  "ttft_ms": 3598.0,                     // median, aligned with caller's ttft
  "tpot_ms": 39.5,                       // median, aligned with caller's tpot
  "final_launch_script": ".../final/final_launch.sh",  // self-contained: overlay/flags/env baked in
  "bench_script": ".../bench_e2e.sh",    // supports REUSE_SERVER=1 + CONC/ISL/OSL
  "final_patch": ".../final/final_patch.diff",   // "" when there is nothing to apply: no hunk, or final_overlay carries the change
  "final_overlay": ".../final/overlay",          // "" when the run produced no loadable overlay
  "metric_basis": "aggregate_output_tok_s",   // NOT per-GPU; matches Magpie output_throughput
  "bench_client": "inferencex",               // inferencex => identical client to caller; else native
  "validated_regimes": [ { "isl": 1024, "osl": 1024, "conc": 64 } ],  // redo parity outside these
  "accepted_kernels": [ /* what was optimized + how (per-kernel) */ ],
  "accepted_heads": [ /* head GEMM/attn winners */ ],
  "accepted_config": { "flags": "...", "env": "..." },
  "baseline_basis": {
    "geak_measured_baseline_tok_s": 1551.4,
    "baseline_basis_source": "validation_base_bench_summary", // which leg the denominator came from
    "setup_baseline_tok_s": 1498.2,        // Setup-time baseline, audit only
    "baseline_drift_pct": 3.55,            // how far the box moved between Setup and Validate
    "orchestrator_baseline_tok_s": 1485.4,
    "raw_session_baseline_divergence_pct": 4.44, // audit only; includes accepted config gain
    "orchestrator_best_tput_same_config": 1550.8,
    "current_best_same_config_divergence_pct": 0.04, // Setup seed vs upstream same-config reference
    "measurement_divergence_pct": 0.04 // backward-compatible alias
  },
  "baseline_alignment": {
    // compatibility alias: numeric Setup-seed comparison only
    "status": "aligned | warning | warning_recipe_unaligned | unavailable",
    "primary_metric": "setup_seed_same_config_divergence_pct",
    "divergence_pct": 0.04,
    "warning_threshold_pct": 3.0,
    "raw_session_divergence_is_measurement_signal": false,
    "recipe_aligned_with_orchestrator": true   // false => the two harnesses served different stacks
  },
  "handoff_alignment": {                // authoritative cross-handoff verdict
    "status": "aligned | warning | warning_recipe_unaligned | identity_mismatch | unverified | unavailable",
    "metric_status": "aligned | warning | warning_recipe_unaligned | unavailable",
    "primary_metric": "setup_seed_same_config_divergence_pct",
    "server_identity": {
      "expected": { /* upstream handoff observation, or orchestrator_server_log facts */ },
      "expected_source": "<handoff key> | orchestrator_server_log",
      "observed": { /* GEAK Setup: SGLang ServerArgs, ATOM Engine kwargs, or Magpie identity */ },
      "status": "matched | mismatched | unverified | unavailable",  // worst of Setup and every geak_launched leg
      "mismatches": [{"key": "...", "expected": "...", "observed": "..."}],  // Setup only, when it mismatched
      "geak_launched": [                // servers GEAK launched itself, judged against the orchestrator log
        {"leg": "profile | validation_base | validation_final", "path": "...",
         "status": "matched | mismatched | unverified", "mismatches": [ /* as above */ ]}
      ],
      "geak_launched_reference": "orchestrator_server_log | <handoff key>",
      "orchestrator_reference_problem": "<why no orchestrator log could be trusted>",  // only when set
      "evidence_paths": [".../baseline/server.log", ".../baseline/magpie_launch.log",
                         "<orchestrator server log actually read>", ".../profile/round_0/server.log"]
    }
  },
  "measurement_drift": {                // Setup vs Validate/base, never cross-handoff alignment
    "status": "measured | unavailable",
    "setup_baseline_tok_s": 1498.2,
    "validation_base_tok_s": 1551.4,
    "drift_pct": 3.55,
    "evidence_paths": [".../baseline/bench_summary.json", ".../validation/base/bench_summary.json"]
  },
  "server_identity": { /* same identity block as handoff_alignment.server_identity */ },
  "serving_stack": {                       // WHO launched the servers, and what they picked
    "launcher": "magpie | native",
    "launch_script": "/.../benchmarks/vllm_mi355x.sh",  // "" on the native path
    "launch_script_source": "handoff | env | launch_recipe",
    "recipe_aligned_with_orchestrator": true,
    "baseline": {
      "aiter_mentions": 5499,             // near-zero => the accelerated stack never came up
      "kernel_picks": ["Selected AiterFp8BlockScaledMMKernel for Fp8LinearMethod", "..."]
    },
    "validation_base": { "aiter_mentions": 5471, "kernel_picks": ["..."] }
  },
  "validation_evidence": {                 // audit only, except acceptance (see below)
    "validation_status": "validated_win",
    "speedup_basis": "workflow_return | final_over_baseline",
    "delta_pct": 4.4,
    "noise_band_pct": 1.0,                 // the Director's declared band for this box
    "baseline_spread_pct": 0.2,            // run-to-run scatter of each leg
    "final_spread_pct": 0.3,
    "significance_threshold_pct": 1.0,     // the widest of the three above
    "delta_exceeds_noise": true,
    "spreads_non_overlapping": true,       // null unless BOTH legs reported a spread
    "beats_orchestrator_same_config": true,
    "intermediate_win_not_confirmed": null, // true => Validate did not confirm an accepted A/B
    "validate_final_missing": null,         // true => the final number came from a disk A/B
    "acceptance": {                        // ONLY when a KEEP rule applies (see below); decides "ok"
      "objective": "e2e_norm_intvty_p50", "measured_basis": "e2e_norm_intvty_p50",
      "gain_pct": 4.4, "min_gain_pct": 3.0,
      "guards": { "e2e_norm_intvty_p90": { "reference": 81.9, "candidate": 80.7,
                                           "max_drop_pct": 5.0, "holds": true } },
      "keep": true, "reasons": []
    }
  },
  "report_path": ".../final_report.md",  // human report: per-kernel optimizations, changed params, TTFT/TPOT
  "kernel_journey_path": ".../kernel_journey.json",  // per-kernel journey contract (see below); absent if nothing accepted
  "recovered_from_disk": true,            // present+true only when the handoff was rebuilt from on-disk artifacts
  "tuning_skillset": { /* ADDITIVE; absent unless the tuning phase ran — see below */ }
}
```

### The reported speedup is always the reported pair

`throughput_speedup` equals `final_throughput_tok_s / baseline_throughput_tok_s`
to within 1e-3, without exception. A consumer may recompute it and will get the
same answer. Three rules keep that true:

* **Same-session pair.** The denominator is the unpatched leg re-measured during
  Validate (`validation/base`), not the Setup baseline. The box drifts by several
  percent within a session, and a Setup denominator reports that drift as
  optimization. `baseline_drift_pct` says how much drift there was, and
  `setup_baseline_tok_s` keeps the old number for audit.
* **One basis.** Both sides are hot medians. Cold rounds never become the
  promoted number: only the first bench of a session runs on a genuinely cold
  box, so a "cold" final measured hours later is a warm round wearing the label,
  and the ratio of the two is mostly cache-fill asymmetry. Cold numbers stay in
  `alignment_metrics` as a diagnostic, where `cold_pairing` says whether the two
  cold rounds are even comparable and `cold_penalty_pct_baseline` /
  `cold_penalty_pct_final` show what each leg paid.
* **The pair has the last word.** If anything upstream reports a speedup the
  published pair contradicts, it is rebuilt from the pair and
  `alignment_metrics.speedup_basis` becomes `final_over_baseline`, with the
  original preserved in `speedup_as_returned`.

A measured Validate verdict is never overridden. When Validate re-runs an
accepted change and does not confirm the gain, that verdict is what ships, with
`validation_evidence.intermediate_win_not_confirmed` recording the disagreement.
Only a **missing** final (the Validate bench crashed, so there is no verdict at
all) falls back to the best accepted intermediate A/B on disk.

`final_patch` and `final_overlay` are empty strings unless the run produced
something loadable — a diff with at least one hunk, an overlay with importable
code. Finalize writes both unconditionally, so their existence proves nothing.

`final_patch` is also empty when a loadable `final_overlay` carries the whole
product. Every code change travels in the overlay, and the overlay alone is what
the run was measured with. The diff Finalize writes beside it concatenates the
kernel lanes' patches with the working-copy paths they were made against, so it
matches no installed tree, and applying it would deploy the overlay's change a
second time. The patch is published only for what an overlay cannot carry: a
product with no loadable overlay, and the data half of an accepted tuning win
(see `tuning_skillset` below). The file stays at `final/final_patch.diff` either
way, as the record of what changed.

### A KEEP rule decides "ok": the caller's, or GEAK's own on AgentX

Without a rule, `status` is `ok` whenever the published final beats the published
baseline. A caller that re-measures and keeps only bigger wins can hand its own
rule in `workload_spec.acceptance`. Hyperloom does this on AgentX sessions graded
on interactivity:

```jsonc
"acceptance": {
  "objective": "e2e_norm_intvty_p50",      // must equal the metric_basis measured
  "min_gain_pct": 3.0,                     // (final - baseline) / baseline * 100 >= this
  "guard_max_drop_pct": {                  // each guard may fall at most this far below the reference
    "e2e_norm_intvty_p90": 5.0,
    "aggregate_output_tok_s": 5.0
  }
}
```

The rule is applied to the published pair. Guards are read from the
`guard_<basis>_median` fields of the two legs' `bench_summary.json`
(`validation/base` or the Setup baseline, and `validation/final`). A guard
missing from either leg fails, so a recovered intermediate win, which has no such
legs, cannot pass. When the rule does not keep the pair, `status` is `no_gain`
and `validation_evidence.acceptance.reasons` says why. The throughput numbers and
the speedup are reported unchanged. Per-kernel gates keep GEAK's own noise band,
so small wins can still stack up to the caller's bar. A block that does not parse
is ignored, with a warning on stderr, and GEAK's own rule is not put in its place.

An AgentX handoff (`workload_spec.kind` `agentx_trace_replay`) that states no rule
is held to GEAK's own, on Hyperloom's bars. Whatever axis the run is graded on,
except total token throughput itself, the objective must gain 3% and each guard
`bench_summary.json` carries beside it may fall at most 5% below the reference. On
the default axis that is Hyperloom's rule plus total token throughput:

```jsonc
"acceptance": {
  "objective": "e2e_norm_intvty_p50",      // the graded axis: declared, else E2E_METRIC, else this default
  "min_gain_pct": 3.0,
  "guard_max_drop_pct": {
    "e2e_norm_intvty_p90": 5.0,
    "aggregate_output_tok_s": 5.0,
    "aggregate_total_token_tok_s": 5.0
  }
}
```

On `e2e_norm_intvty_p90` and `p90_intvty_inferencex` the guards are output and
total tok/s; on output, total alone. The trace fixes the work each request asks
for, so every other axis can rise while the server completes less of it: the
decode-only axis by shedding prefill, any of them by finishing short requests in
place of long ones. A trace replay's `bench_summary.json` carries
`guard_aggregate_total_token_tok_s_median` beside every axis but total for this,
and the KB write waits for the verdict as it does for a caller's rule. A synthetic
run has no rule of its own.

Unlike a caller's rule, GEAK's own does not fail a guard it cannot read. A recovered
intermediate win is judged on its own A/B legs (`overlay/cand_<name>/ref` and
`/cand`) when their medians are the published pair. Otherwise, as for a leg
summarized before a guard existed, the guard is listed in
`validation_evidence.acceptance.not_checked`, the verdict rests on the objective,
and the KB records nothing (`e2e_store.win_gate`). Only this interface applies the
rule. A direct `Workflow` call gets the guards as an instruction to the Director at
Validate, where the gain bar is the run's noise band.

### Choosing a headline out of a candidate pool

When a run dies before Validate, the result is salvaged from the intermediate
A/Bs on disk. Choosing one candidate out of several can manufacture a gain by
itself, because taking a maximum over a noisy pool preferentially selects
whichever candidate drew the most favourable reference leg. The selection rules
mirror what `e2e_workflow.js` requires before it banks a candidate live:

* `accepted` outranks `stack`. The integrator writes `stack` to mean
  "non-negative, engaged, parity-safe — carry it forward to compound, but not a
  standalone win". A stack-only salvage ships as `result_source:
  "disk_stack_provisional"`.
* Candidates are ranked by their own `e2e_delta_pct`, never by absolute
  throughput, which is not comparable across candidates measured at different
  points in the session.
* A soft-gated (sampled-accuracy) candidate whose delta exceeds twice its
  Amdahl ceiling is excluded, exactly as `integAccepted()` excludes it live.
  Byte-exact parity outranks the ceiling and is trusted.
* Parity failures and incomplete A/Bs are skipped.
* Every distinct kernel in the stack is credited, and competing backends of one
  kernel are counted once.

`validation_evidence.recovery` records the pool size, the pick, its gate, its
delta-over-ceiling ratio, and anything excluded, so the choice is auditable.

### A trace replay killed during Validate

Validate measures a trace replay in canonical-window legs, so a run can be
killed after `validation/base` and `validation/final` both finished but before
the Director returned. That pair is the same-session measurement of the final
stack, so it replaces the number the salvage above carried: `result_source` is
`"disk_validation_legs"`, `validation_evidence.validation_status` is
`"recovered_validation_legs"`, the baseline comes from
`validation_base_bench_summary`, and the KEEP rule judges those two legs. The
stack and its evidence stay the salvage tier's, and `validation_evidence.recovery`
adds the two leg paths and the status the salvage had. Both legs must be
complete, usable for acceptance, measured for validation, on one axis and newer
than the eval dir's `.final_phase_fence` (a resumed run's earlier Validate does
not count), and only a trace replay's leg records the `warmup_protocol` this
requires; otherwise, and for a no-gain salvage, nothing changes. No Director
arbitrated the pair, so the KB records it unverified and does not promote it.

### `tuning_skillset` (additive)

Emitted only when the standalone tuning phase ran. It is **purely additive**: every key above keeps its
name, type and meaning, and a run without the phase produces a byte-identical `result.json`. A consumer
that does not know about tuning is unaffected.

The tuning gain is **already inside** `throughput_speedup` — the phase runs mid-pipeline and every later
measurement is taken on top of its accepted config. This block **attributes** part of the headline, it
does not add to it; summing the two double-counts.

```jsonc
"tuning_skillset": {
  "phase": "TuningSkillset",
  "ran": true,
  "gate": "accepted | no_win | rejected | incomplete | skipped | not_run",
  "explanation": "prose: what the phase did and what it means for the headline",
  "pre_tune_throughput_tok_s": 1000.0,   // the phase's OWN in-session interleaved A/B,
  "post_tune_throughput_tok_s": 1080.0,  //   not re-derived from the run baseline
  "tuning_delta_pct": 8.0,
  "share_of_total_gain_pct": 40.0,       // null when the run had no net gain to apportion
  "engagement_verified": true,
  "engagement_evidence": "...",          // an accept is withheld without this
  "ops_tuned": [ /* per-op: backend, tuner, shapes, isolated speedup, engaged */ ],
  // Accepted gates only — how the win reaches production:
  "deploy_bundle": ".../tuning/deploy",
  "cache_invalidation": ["rm -rf /tmp/aiter_configs"],
  "live_tree_files": ["aiter/configs/model_configs/..."],  // DATA written inside an installed package
  "apply_overlay": "",                   // non-empty if tuning also needed a routing/dispatch code
                                         //   change to make the artifact bind; merged into final_overlay

  "in_final_bundle": true,
  "reaches_production_via": { "final_patch_includes_tuning": true, "final_launch_runs_deploy": true, ... }
}
```

**Deployment.** A tuning win is usually *data* (a config table a library reads from inside its own
package dir, plus a derived cache that must be dropped or the new rows are silently ignored), so it
cannot travel in `final_overlay`, which is a `PYTHONPATH` overlay for *code*. It ships through the same
two handles you already use: its diff is concatenated into `final_patch`, and `final_launch_script` runs
the bundle's idempotent `deploy.sh` before starting the server. **Reusing `final_launch_script` requires
no extra steps.** Applying `final_patch` by hand also requires the `cache_invalidation` commands.
An accepted tuning win is the one case where `final_patch` is published beside a loadable `final_overlay`.
`in_final_bundle: false` means Finalize could not get the tuning into the bundle — the headline number
will not reproduce from it.

`raw_session_baseline_divergence_pct` compares GEAK's Setup seed baseline
with the caller's pre-change session baseline. It is audit-only because it
includes configuration gains accepted before GEAK started.

`current_best_same_config_divergence_pct` compares the Setup seed and the same
accepted configuration in both harnesses. It is the numeric compatibility
metric for the cross-handoff comparison; `handoff_alignment` is the
authoritative verdict and is `unverified` until actual Setup launch evidence
matches an upstream observed identity. GEAK reads that evidence from
`baseline/server.log` (parsed SGLang `ServerArgs`, ATOM `Engine kwargs` or vLLM
`non-default args`) or
`baseline/magpie_launch.log` (an emitted launch identity). When the handoff names
the orchestrator's own baseline server log
(`baseline_env_spec.measurement_evidence.actual_server_log_path`), GEAK parses it
too, falling back to the newest `attempts/<NNN>/server.log.gz` that holds a complete
launch record when Hyperloom has rotated the live file; attempts that disagree make
it untrusted (`orchestrator_reference_problem`). Those facts judge Setup when the
upstream identity is an opaque digest, and always judge the servers GEAK launched
itself (`geak_launched`: profile round 0, validation base and final), because a
matching Setup says nothing about a later launch. `server_identity.status` is the
worst of all checks (mismatched > unverified > matched); a launch field logged in a
form the parser does not know is recorded under `unparsed` and makes that check
unverified. For vLLM, whose `non-default args` line lists every argument that
differs from its default, every field is compared, including one the parser has
never seen, except the run-scoped `host`, `port`, `model_tag` and the
`profiler_config` of GEAK's own profile servers. Two servers that differ in a
field are `mismatched`; when both sides are complete parsed vLLM records, a field
logged by only one side is also `mismatched`. Partial caller-supplied identities
keep their subset comparison. An item that is not a `key: value` pair is recorded
under `unparsed`. Every evidence path
actually read is recorded in
`server_identity.evidence_paths`.
`measurement_divergence_pct` remains an exact compatibility alias for existing
callers. If the handoff omits `orchestrator_best_tput_same_config`, both
same-config fields are `null` and `handoff_alignment.status` is `unavailable`;
GEAK never falls back to the raw-session divergence as a drift signal.

`measurement_drift` separately compares the Setup baseline with the
Validate/base leg. It is `unavailable`, not zero, when Validate did not
re-measure a base leg. The Validate/base → final pair remains the optimization
metric and the source of the headline `throughput_speedup`; it cannot replace
the Setup-derived handoff verdict.

### Same config is not the same stack

Both harnesses can apply the identical flags and environment and still serve
different engines, because the orchestrator launches its server through its own
script and that script — not the transferred config — owns the platform kernel
preset, `--trust-remote-code`, and the gpu-memory-utilization default. When GEAK
launches through its native backend adapter instead, the accelerated kernel
stack can silently fail to come up and the same configuration serves around ten
percent slower. The divergence metric then measures the launch recipe, not the
box or the bench client.

`serving_stack` makes that legible without reading a server log. `launcher`
says who launched (`magpie` = the orchestrator's own script, `native` = GEAK's
adapter), and each leg's `aiter_mentions` / `kernel_picks` record which kernels
the engine actually selected. A near-zero `aiter_mentions` next to a large
negative divergence is the signature of an unaligned recipe, and
`baseline_alignment.status` reports `warning_recipe_unaligned` for exactly that
case so the number is not read as a measurement problem.

Set `BENCH_LAUNCHER=native` in the environment to force the adapter launch; it
outranks every other resolution path and is the escape hatch when the
orchestrator's script cannot run.

### When there is no result to report

When no workflow return exists and none can be rebuilt from disk (see Handoff
resilience below), `result.json` reports the failure instead:

```jsonc
{
  "schema_version": 2,
  "status": "timeout | error",
  "error_class": "timeout | llm_unreachable | agentx_client_unavailable | workflow_parse_error | cli_failed | sdk_import_failed | interrupted | normalize_failed | runner_error",
  "error": "no workflow return within the 32400s budget (furthest phase on disk: search)",
  "phase_reached": "setup | search | finalize | validate"
}
```

* `llm_unreachable` → Claude Code could not reach the model API (connection
  refused or dropped, DNS, no route, proxy or TLS failure). `error` keeps the
  original message, which contains Claude Code's `API Error: ...` reply.
* `agentx_client_unavailable` → an AgentX handoff's aiperf cannot start, so the
  run stopped before any server launch. `error` names the client and why: it is
  missing, not executable, or in a venv whose interpreter is gone.
* `phase_reached` → the furthest phase the eval dir shows: `setup` until Setup's
  baseline summary exists, `search` until the final phase fences the GPUs
  (`.final_phase_fence`), then the fenced stage. Absent when the eval dir does
  not exist.

## Handoff resilience (the workflow return is never the single point of failure)

The workflow return (the JSON object carrying `eval_dir` + `accepted_*`) is the
only value scraped from the agent transcript. A failed scrape used to discard
the **entire** run as `workflow_parse_error` even though every artifact
(`director_e2e_validation.json`, the `final/` bundle, the measured gain) is on
disk. `run_e2e.py` now removes that fragility, layered:

1. **Robust capture** — the SDK path accumulates the *full* transcript (every
   text fragment from every message, incl. tool-result blocks), not just the
   last assistant text.
2. **Robust extraction** — the parser scans the whole transcript for the last
   JSON object carrying `eval_dir` (tolerates compact single-line, ```json```
   fences, pretty-printed multi-line, and trailing prose).
3. **On-disk sentinel** — on success the parsed return is persisted to
   `<eval_dir>/workflow_return.json`, so any later read never re-scrapes.
4. **Disk recovery** — if capture/extraction still fails (or the run timed out
   after the measured leg), the return is **rebuilt from on-disk artifacts**:
   `workflow_return.json` if present, else reconstructed from
   `director_e2e_validation.json` (throughput/speedup/parity/overlay/launch +
   `accepted_config` from `serving_config`) with accepted-kernel names recovered
   from the stable `overlay/cand_*` layout. A real win is therefore never lost
   to a lost handoff line. Recovery returns nothing only when no completed
   `eval_dir` exists (the run genuinely produced nothing). Recovered runs set
   `result.recovered_from_disk = true`.

These are general (no model/run-specific assumptions) and key only off the
stable artifact layout the workflow always writes.

## Claude call telemetry (mirrored into the run)

GEAK issues almost no LLM calls itself: `run_e2e.py` hands one prompt to Claude
Code, which runs `e2e_workflow.js` and tags every `agent()` call with its phase
and label. The token, cost and tool-call record of the entire run therefore
lives in **Claude Code's** config home — `$CLAUDE_CONFIG_DIR` if set, else
`~/.claude` — as `projects/<slug>/<session>/workflows/wf_*.json` plus the
per-agent transcripts under `subagents/workflows/<runId>/`.

That home is a directory the run does not own and whose lifetime it does not
control. When it is a container overlay, an 18-hour run's entire cost record
dies with the container while `exp_root`, on durable storage, sits there
holding everything except the bill.

So the run mirrors it into its own output:

```
<eval_dir>/llm_trace/
  manifest.json
  projects/<slug>/<session>.jsonl
  projects/<slug>/<session>/workflows/wf_<id>.json
  projects/<slug>/<session>/subagents/workflows/wf_<id>/agent-*.jsonl
```

The layout is not free-form — it reproduces the Claude home from `projects/`
down, because run discovery globs `projects/*/*/workflows/wf_*.json` and derives
the transcript directory *relative to the record it found*. A flat dump would be
unreadable. Read it back as an extra Claude home:

```bash
python3 interface/geak_report.py --eval-dir <eval_dir> --claude-home <eval_dir>/llm_trace
```

| When | What happens |
| --- | --- |
| Every `TaskNotificationMessage`, at most once per `GEAK_TRACE_MIRROR_INTERVAL_S` | Incremental copy of whatever grew. Cheap: unchanged files are skipped by size+mtime. |
| `_emit()` — the guaranteed final flush | Full pass, then the run's report page (`<eval_dir>/report/geak_run_report_<model>.html`) is re-rendered by `interface/geak_report.py`, now that the workflow record exists. Reported in `result.json` as `claude_trace`. |

Selection is an identity match on the record's own `args.eval_dir` /
`args.exp_root`, never a guess by mtime, so a session driving several runs
mirrors each run's transcripts into that run's directory and no other's.

The whole path is best-effort by construction: every failure is recorded in the
manifest or in `result.claude_trace_error` and none of it can raise into the
run. Telemetry must never be the thing that kills an optimization job.

| Env var | Default | Effect |
| --- | --- | --- |
| `GEAK_TRACE_MIRROR_INTERVAL_S` | `900` | Mid-run mirror period. `0` disables the mid-run pass; the final one always runs. |
| `GEAK_TRACE_MIRROR_MAX_MB` | 4096 | Per-pass byte ceiling. An over-budget file is named in the manifest, never truncated — a truncated `wf_*.json` fails to parse and a truncated transcript silently understates a token total. |
| `GEAK_TELEMETRY_WARN` | `1` | `0` silences the startup durability warning. |
| `GEAK_CLAUDE_CONFIG_DIR` | unset | Opt-in: sets `CLAUDE_CONFIG_DIR` for the Claude child process only. Point it at a *seeded* directory — a fresh empty one has no credentials. |

At startup the runner compares the filesystem of the resolved Claude home with
that of `exp_root` and warns on stderr when they differ, since a ledger on a
different device has a different lifetime from the run that produced it. It
warns and continues, always. Note that `CLAUDE_CONFIG_DIR` is read by Claude
Code **at session start**: exporting it after the fact has no effect, which is
precisely why the mirror does not depend on anyone having set it.

## Outcome report (what the run bought)

The call telemetry above answers what a run *cost*. `interface/geak_outcome_report.py`
answers the other half — what each phase *bought* — and `_emit()` writes it at
the end of every run:

```
<eval_dir>/reports/geak_outcome.json     machine-readable
<eval_dir>/reports/geak_outcome.md       the tables
<eval_dir>/reports/SKILL.md              how to rebuild and read both reports
```

It reads only this run's own measured artifacts — `baseline/bench_summary.json`,
`config/sweep_results.json`, `kernels/*/opbench_result.json`,
`tuning/tuning_result.json` — and joins them to the per-phase spend when
the run's own ledger, `reports/trace/llm_calls.jsonl`, is present. Two rules keep it honest:

- **Absent is not zero.** A missing artifact renders as `—`. "We did not measure
  it" and "it contributed nothing" are different claims and conflating them is
  how a phase that spends most of the budget for a measured 0.00 % ceiling stays
  invisible.
- **Phases do not join end to end.** Each measures its own before/after in its
  own server session, so one phase's `after` need not equal the next phase's
  `before`. Those seams are printed, and the compounded speedup is marked an
  estimate whenever one exists. `observed_delta_pct_first_to_last` is the
  measured figure.

It runs on a run whose Claude ledger was lost, since it needs none of it, and it
can be re-run over an archived run at any time:

```bash
python3 interface/geak_outcome_report.py <EVAL_DIR> [--stdout]
```

## `kernel_journey.json` (per-kernel journey contract → orchestrator)

Because GEAK-e2e is a whole-pipeline e2e optimizer (not a per-kernel backend),
its authored kernels were invisible in the orchestrator's kernel-journey view
(`KERNEL_JOURNEY_SCHEMA.md`), which only saw upstream `tracelens` discovery.
`run_e2e.py` now emits `<eval_dir>/kernel_journey.json` (path echoed in
`result.kernel_journey_path`). It is self-contained and its per-kernel
sub-objects are shaped EXACTLY as the orchestrator recorder's
`record_kernel_{dispatch,backend_result,e2e}` inputs, so the orchestrator
replays them verbatim — all mapping lives here, once.

```jsonc
{
  "schema_version": 1,
  "producer": "kernel-agent",
  "eval_dir": ".../e2e_<model>_<ts>",
  "versions": { "geak": { "tool": "geak", "root_dir": "...", "commit": "<sha>", "version": "<sha>" } },
  "kernels": [
    {
      "kernel_id": "int4_w4a16_fused_moe_grouped_gemm",
      "name": "int4_w4a16_fused_moe_grouped_gemm",
      "gpu_pct": 0.57,
      "dispatch":       { "dispatched": true, "backends": ["geak"], "skip_reason": "", "task_group": null },
      "backend_result": { "kernel_id": "...", "run_id": "...", "attempts": [ { "backend": "geak", "attempt_id": "...", "status": "succeeded", "decision": "KEEP", "micro_speedup": 1.6316, "compile_passed": true, "correctness_passed": true, "optimized_path": ".../final_patch.diff", "error": null, "error_type": null } ], "verification": { "micro_speedup": 1.6316, "best_attempt_id": "...", "best_backend": "geak" }, "metadata": { "root_dir": "...", "version": "<sha>" } },
      "e2e":            { "integrated": true, "e2e_gain_pct": 12.21, "validated": true, "decision": "KEEP", "patch_path": ".../final_patch.diff", "target_file": null, "extra_server_args": "--kv-cache-dtype fp8" }
    }
  ]
}
```

On the recovery path, per-kernel `micro_speedup` may be `null` (it only existed
in the scraped return) — never fabricated; but when exactly one kernel was
accepted it is credited with the whole measured e2e delta (sound attribution).

## Reusing the deliverables for a workload sweep

`final_launch.sh` is self-contained (it bakes `OVERLAY_PYTHONPATH`, accepted
flags/env, `BACKEND`, `TP`) and delegates server launch + bench to
`bench_e2e.sh`. To sweep workloads on the optimized server without rebuilding
the overlay:

1. Start the optimized server once via `final_launch.sh`.
2. For each `(CONC, ISL, OSL)` point, call `bench_e2e.sh` with
   `REUSE_SERVER=1 CONC=.. ISL=.. OSL=..` against the warm server.
3. For any point outside `validated_regimes`, redo a greedy/temp=0 parity probe
   (the kernels were only validated at the single handoff workload point).

## Measurement-口径 alignment (vs Hyperloom Magpie)

The workflow must measure on the **same口径** as the caller's official baseline so
`final` and sweep curves are comparable to the caller's raw baseline:

| knob | aligned value |
|---|---|
| primary metric | aggregate `output_throughput` (output tok/s, **not** per-GPU) |
| latency | `ttft_ms` / `tpot_ms` median |
| dataset | `random`; `random-range-ratio` from `handoff.bench_protocol.random_range_ratio` (caller-driven: `0`=fixed, `>0`=variable), else standalone default `0` (fixed) |
| workload | same `ISL/OSL/CONC`; `NUM_PROMPTS` from `bench_protocol.num_prompts`, else `max(CONC*factor, CONC)` |
| warmups | `NUM_WARMUPS` from `bench_protocol.num_warmups`, else `min(CONC, 8)` (the materialize default) |
| seed | `SEED` from `bench_protocol.seed`, else fixed `0` |
| TP | same tensor-parallel as the caller (no TP=1 lock) |
| parity | greedy / temp=0 fixed-seed output diff vs baseline |
| **bench client** | `BENCH_CLIENT=inferencex` → the **exact same** `benchmark_serving.py` as Hyperloom |

### Bench-CLIENT adapter (closes the last口径 residual)

The serving stack is launched through the selected backend adapter
(`adapters/sglang.sh`, `vllm.sh`, or `atom.sh`). The **client** that drives the timed bench is
selected independently by `BENCH_CLIENT`:

* `native` (default standalone) — each backend's built-in bench
  (SGLang, vLLM, or ATOM). Small cross-harness差异 may remain. On a multinode run
  it is the one client that runs on rank0 rather than the driver.
* `inferencex` — `adapters/clients/inferencex.sh` redefines `adapter_bench` to
  call **Hyperloom/Magpie's own** `InferenceX/utils/bench_serving/benchmark_serving.py`
  (`--backend vllm --dataset-name random --request-rate inf --ignore-eos
  --num-warmups $NUM_WARMUPS --percentile-metrics ttft,tpot,itl,e2el`). This is
  byte-for-byte the same client Hyperloom uses, so the only remaining difference
  is `REPEATS`-median vs single-run — not the client.

`run_e2e.py` resolves `handoff.bench_client` (`auto` → `inferencex` when an
InferenceX checkout is discoverable via `INFERENCEX_PATH`, else `native`) and
exports `BENCH_CLIENT` + `INFERENCEX_PATH` so every `bench_e2e.sh` the agents run
inherits it. On one host the profile-round fallback (`PROF=1`) delegates back to the
backend's native bench; on a multinode run it is a fresh load under the launcher's
window. The chosen client is echoed in `result.bench_client` (on a multinode run,
where it ran in `result.bench_client_host`: `driver` | `rank0`), and
the sweep reuse path carries it forward so sweep points use the same client.

### Server-LAUNCHER adapter (closes the launch-recipe residual)

The client adapter above aligns *who measures*; this one aligns *what is being
measured*. `BENCH_LAUNCHER=magpie` makes `adapters/launchers/magpie.sh` run the
orchestrator's own launch script for every fresh server, with the authored-kernel
overlay prepended to `PYTHONPATH` (which the orchestrator's own path cannot do),
so recipe parity and overlay application coexist. One adapter serves every
backend, because the scripts share one server-phase contract.

ATOM additionally keeps a GEAK-owned supervisor around the process group returned
by the Magpie script. ATOM's multiprocessing leader can exit before its rank workers
on SIGTERM; the supervisor drains that external group through SIGKILL when necessary,
preserving the native ATOM adapter's worker-safe teardown behavior.

The script itself is resolved most-explicit-first: `handoff.bench_launcher` /
`$BENCH_LAUNCHER` decide the launcher, then the script comes from
`handoff.launch_server_script`, `$MAGPIE_LAUNCH_SCRIPT`,
`$MAGPIE_<BACKEND>_SCRIPT`, or — the case that actually fires — is derived from
`handoff.launch_recipe`. No handoff has ever named the launch script, but every
one names the recipe, and the recipe names both the InferenceX checkout and the
script filename inside its `benchmarks/` directory.
`serving_stack.launch_script_source` records which of those sources won.

Resolution degrades to `native` rather than failing whenever the script cannot
be confirmed usable — recipe unreadable, checkout not present on this box, or
the script's `benchmark_lib.sh` sibling missing. `BENCH_LAUNCHER=native` forces
that degrade explicitly and is the escape hatch.

`MAX_MODEL_LEN` is forwarded to the script on the `magpie` path only, because
the script's own default (4096) has nothing to do with the run and the
orchestrator overrode it by env when it measured the reference. GEAK does not
invent a separate gpu-mem-util value on this path; the selected SGLang/vLLM/ATOM
recipe script and its recorded `EXTRA_<BACKEND>_ARGS` remain authoritative. The script writes the server
to `$LOG` and its own trace to `magpie_launch.log` next to it, because the
script's redirect truncates `$LOG` and would otherwise destroy anything the
adapter wrote there.

GPU pinning on the magpie path is **shape-dependent**. If
`ROCR_VISIBLE_DEVICES` is already set in the launcher's shell (GEAK CI:
`run_local.sh` docker `-e ROCR_VISIBLE_DEVICES=<physical ids>` while `/dev/dri`
is fully passed through), `$GPU` is a *logical* index into that already-sliced
set — the launcher keeps the inherited ROCR and stacks `HIP_VISIBLE_DEVICES=$GPU`
on top (and re-asserts the outer ROCR after `$EXTRA_ENV` so an accepted-env leak
cannot clobber the mask). If no outer ROCR is present (bare Magpie / whole-box
Hyperloom), `$GPU` is *physical*: pin with `ROCR_VISIBLE_DEVICES=$GPU` alone and
clear HIP/CUDA so Magpie can derive the logical HIP range. Unconditionally
rewriting ROCR in the nested-CI shape would re-index the full physical set and
land on cards the job was never given.

Recorded recipe `PATH` entries are existence-checked before replay: missing
directories are dropped, and `PATH` is omitted entirely when nothing remains so
the ambient process `PATH` stands. GEAK's own CI entrypoint
(`ci/node/run_geak_e2e.sh`) exports `BENCH_LAUNCHER="${BENCH_LAUNCHER:-native}"`
and pins the same value into the patched handoff, so a shipped
`baseline_config.with_envs.yaml` cannot silently flip the CI server start path
to magpie.

### Multi-node serving (`MULTI_NODE_STATE`)

When the environment variable `MULTI_NODE_STATE` names a `node_state.json`, the run
serves one instance on the pods it lists instead of on this host, and the launcher is
`multinode` regardless of `handoff.bench_launcher`. The file's `backend` must equal
`handoff.framework`, `service_url` must point at the router pod (or the first engine
pod without one), and every pod needs `podIP` and `launch_command`; anything else
stops the run with a `!!! MULTI_NODE_STATE ...` message before a Workflow is
started.

Before Setup, `run_e2e.py` runs `e2e_workflow/scripts/multi_node/mn.py check` on the
block: it probes every node over ssh, writes the pin under `shared_fs/pins/`, and
exports `GEAK_MN_STATE` so every later `bench_e2e.sh` serves from it. A refused check
returns `error_class: multinode_check_refused` with the problems listed. GPU identity
is read from the nodes, not the driver. The full contract, the environment reference
and the failure table are in
[`e2e_workflow/docs/multi_node.md`](../e2e_workflow/docs/multi_node.md).
