# `kernel_workflow/layer/`: whole-layer (L4) monokernel

Replaces one decoder layer kind of a deployed model (vLLM or SGLang, any TP) with a persistent kernel: each rank launches it only once per decode
step, stages hand off to each other inside the kernel, and the TP all-reduce is also done inside the kernel; it is then plugged back into the framework by class rebinding
(`kernel_src/mk_adapter.py`). The criterion is always the frozen whole-layer unittest: the native layer is both the correctness reference and the timing denominator.

This directory has two parts:
- **UT**: freezes one layer kind into a multi-GPU layer task directory (prefix-lite: `ut_mode=lite`, `input_source=prefix`; no server is started,
  no activations or weights are dumped, and the reference is generated on the fly in-process by a truncated model). Driven by the kernel-ut skill; it is a set of CLIs, not a workflow.
- **author**: `layer_author.js`, which runs Contract → stages or direct → Fuse → Optimize →
  walkback → handback on a frozen layer task; run at top level, or nested one level as `mode=layer` (direct only, no Optimize; section 2).

Dump, server capture, skeleton, and template development tools are not here, only in the development tree; scripts here fail with an explicit error when asked for those modes.

## 1. Layout

```text
kernel_workflow/layer/
  README.md               this file
  layer_author.js         the workflow: Contract → stages|direct → Fuse → Optimize → walkback → handback (top level, or nested=true)
  layer_mode_args.js      mode=layer argument shaping (layerModeArgs), inlined by kernel_workflow.js and e2e_workflow.js
  roles/                  layer_architect.md (Contract)  fusion_engineer.md (Fuse / direct)
  knowledge/              op_templates/ backends/ contract_recipes/ mk_skills/
                          stage_author_addendum.md monokernel_optimize_addendum.md reference_sources.json
                          handback_template/ (KF handback template)
  runtime/                mk_runtime/ (FlyDSL device-side runtime)  tests/ (require GPU)
  scripts/                all Python scripts for UT and author, plus handback.py
  freeze_docker/          self-repairing freeze driver (python3 -m freeze_docker; docs/freeze_docker.md)
  docs/                   per-phase documentation (section 9)
  tests/                  CPU tests (part of L0) and GPU tests (*_gpu.py etc., not part of L0)
```

UT usage is documented in `e2e_workflow/knowledge/kernel_extraction_skills/kernel-ut/references/layer-ut.md`.
The UT and author scripts import each other (`freeze_layer` ↔ `contract_stage` ↔ `cases_vllm`), so they live in the same `scripts/`.
This directory is not covered by the coverage settings in `pyproject.toml`.

## 2. Two entry points

| Entry point | What it does | Who runs it |
|---|---|---|
| UT: `kernel-ut/references/layer-ut.md` | `freeze_plan.py` (direct arguments / `from-kf <info package>` / arguments filled in by hand from `profile_handoff.json`) → `freeze_layer.py init --ut-mode lite` → `run` (scaffold, prefix generation, generate, pin, smoke, controls, static) → another agent independently runs `verify_freeze.py` → `run/*.json` | The kernel-ut skill (humans, e2e's kernel-ut stage, KF) |
| author: `layer_author.js` | Runs Contract, stages or direct, Fuse, Optimize, walkback, handback on a frozen layer task | Humans or KF, as a **top-level** workflow (all features); or `mode=layer` (nested, below) |

### Two ways to run `layer_author.js`

| | Top level (level 0) | `mode=layer`: nested (`nested: true`, level 1) |
|---|---|---|
| Called by | Humans / KF: `scriptPath: .../layer/layer_author.js` | `kernel_workflow.js mode=layer` (dispatcher = level 0), or `e2e_workflow.js mode=layer` (e2e = level 0, calls layer_author directly) |
| Route | `direct` (default) or `stages`; `direct_fallback` `none` / `stages` (hybrid) | `direct` only, `direct_fallback=none` |
| Speed | direct speed refines (`direct_speed_refines` 3 below `direct_speed_target` 1.0x, `direct_speed_minutes` 60), then Optimize (`budget`, default 8) | the same direct speed refines; **no Optimize** (`budget` fixed to 0) |
| `workflow()` calls | `kernel_lane.js`: one per stage (StageAuthor), one for Optimize | **none** (`laneWorkflow()` throws when nested) |
| Run report (`geak_report.py`) | written by layer_author | written by the level-0 caller from the returned `llm_timeline` |

**Why nesting is limited**: the Workflow runtime allows only one level of `workflow()` nesting (a hard limit; dispatcher = level 0,
worker = level 1). At top level `layer_author.js` nests `kernel_lane.js` (once per stage with `mode=author`, once for Optimize with
`mode=optimize`), so it is level 0 there (D5). Nested (`nested: true`), it calls no `workflow()` at all, so it can be level 1: the
argument checks refuse everything that would reach `kernel_lane` (`route=stages`, `direct_fallback=stages`, `budget` > 0,
`start_from` / `stop_after` `stageauthor` / `optimize`, `stage_ids`), and every `workflow()` goes through `laneWorkflow()`, which throws
when nested (a static test keeps it the only call site). e2e therefore runs the L4 author as `mode=layer` by calling `layer_author.js`
**directly** (D7): through the dispatcher it would be e2e → kernel_workflow → layer_author, two levels. Both callers build the args with
`layerModeArgs` (`layer_mode_args.js`; workflow scripts cannot import, so each inlines the region between the `LAYER-MODE-ARGS` sentinels,
and `tests/test_layer_mode_args.js` checks the copies are identical and that both forward the same args). e2e freezes the L4 task in its
kernel-ut stage and keeps apply-back and serving A/B.

## 3. Invocation

`layer_author.js` is executed by the Workflow tool (requires `enableWorkflows`). `args` is a real JSON object; do not encode it as a string.
Example: a vLLM TP4 layer task, using the group GPUs 0–3:

```text
scriptPath: <GEAK_ROOT>/kernel_workflow/layer/layer_author.js
args: {
  "workflow_dir": "<GEAK_ROOT>/kernel_workflow",
  "task_dir": "<EVAL_DIR>/layers/<model>_<kind>_tp4_task",
  "gpu_ids": "0+1+2+3",
  "expected_gfx": "gfx942",
  "budget": 8
}
```

The frozen task must satisfy: `run/RETURN.json` has `status` `frozen`, and there is an independently re-verified `FREEZE_VERIFY: PASS` report.
The eval directory is always two levels above `task_dir` (`<eval_dir>/layers/<task>`); Contract, stages, Fuse, Optimize, and the handback are all written there.
Running in segments: use `stop_after=contract` to accept Contract first, then continue with the same `task_dir` plus `start_from=stageauthor` (pass the same `route` in every segment).

**`mode=layer`** (nested, direct only, no Optimize) through the dispatcher:

```text
scriptPath: <GEAK_ROOT>/kernel_workflow/kernel_workflow.js
args: {
  "workflow_dir": "<GEAK_ROOT>/kernel_workflow",
  "mode": "layer",
  "task_dir": "<EVAL_DIR>/layers/<model>_<kind>_tp4_task",
  "gpu_ids": "0+1+2+3",
  "layer_mode": "author"
}
```

The dispatcher forwards `layerModeArgs(args)` to `layer/layer_author.js`: every `layer_author.js` argument of section 4 that was passed
(`task_dir`, `gpu_ids`, `direct_*`, `fit_params`, `prune_cache`, `start_from`, `stop_after`, `old_*`, ...), plus `nested: true`,
`mode` = `layer_mode` (`author` default / `requalify`), `budget: 0`, `route: "direct"` and `direct_fallback: "none"` unless given (a nested
run refuses other values), and `direct_speed_refines` / `direct_speed_target` / `direct_speed_minutes` at 3 / 1.0 / 60 unless given.
`kernel_path` is not needed; `optimizer`, `backends`, `gpus_per_job`, `job_gpu_ids`, `kernel_lane_script` and `budget` > 0 are refused.
The dispatcher returns layer_author's result as is (with `nested: true`) and renders the run report from its `llm_timeline`.
`e2e_workflow.js` takes the same args (`"workflow_dir": "<GEAK_ROOT>/e2e_workflow"`, no `model_path` / `kernel_path`) and calls
`layer_author.js` directly with the same `layerModeArgs`.

**Optimize after `mode=layer` (KF flow).** `mode=layer` installs the direct kernel (after up to 3 speed rounds) and packs the handback, but
runs no Optimize. KF continues on the same task at top level with the existing features (no new code):

```text
scriptPath: <GEAK_ROOT>/kernel_workflow/layer/layer_author.js
args: {
  "workflow_dir": "<GEAK_ROOT>/kernel_workflow",
  "task_dir": "<EVAL_DIR>/layers/<model>_<kind>_tp4_task",
  "gpu_ids": "0+1+2+3",
  "route": "direct",
  "start_from": "optimize",
  "budget": 8
}
```

It reads the installed fused seed (`kernel_src/`, its install record in `<eval_dir>/direct/<kind>/`), runs `kernel_lane mode=optimize`
against it (section 6), then `fuse_gate walkback --install` against the native layer and Handback again.

## 4. Parameters

Matches the argument parsing at the top of `layer_author.js` (the code is authoritative). The Freeze-related parameters (`model_path`, `framework`, `tp`, `widths`, etc.)
moved to UT: these facts are already recorded in the frozen task's `meta.json` / `run/requested_kernel.json`.

| Group | Parameter | Default | Description |
|---|---|---|---|
| Required | `workflow_dir` | — | Absolute path of `kernel_workflow/`. roles, scripts, and knowledge are looked up under `<workflow_dir>/layer/`; `kernel_lane.js` and `scripts/gpu_lock.sh` under the directory itself |
| | `task_dir` | — | The frozen layer task directory (absolute path, located at `<eval_dir>/layers/<task>`; `run/RETURN.json` is `frozen`, `level` is L4, `ut_mode` is lite). Kernels are written into its `kernel_src/` only via install after passing the gate; Optimize creates a separate task directory |
| | `gpu_ids` | — | `+` joins one TP group, `,` separates groups, e.g. `"0+1+2+3"`, `"0+1+2+3,4+5+6+7"`; you can also give card numbers without `+`, which are split in order into groups of TP cards each. Cards per group = the task's `required_gpu_count`; the same card must not appear twice. When TP > 1, every group must be one of the `tp_groups` the task was frozen with (`meta.json` / `freeze_spec.json`), otherwise Load fails and lists the frozen groups (the unittest in a lane only accepts frozen groups). All GPU work is leased on these cards via `gpu_lock.sh` |
| General | `task` | empty | Free-text instructions for the agents |
| | `exp_root` | `eval_dir` | Root of kernel_lane run directories (stage lanes, `optimize/<kind>`) |
| | `prune_cache` | not passed (inherits process environment) | The `MK_PRUNE_CACHE` used at Freeze (the directory holding pruned checkpoints). If passed, it is exported to every command this script builds (task_info, collect, draft, refresh, gate, handback); at Load, task_info checks that the task's pruned checkpoint exists under the effective cache directory, and if not found fails with an error naming `MK_PRUNE_CACHE`. kernel_lane does not accept environment variables; lanes inherit the process environment, so the process environment must hold the same value too |
| | `exec_wrap` | empty | Optional command prefix (e.g. a `docker exec` wrapper script) under which every command this script starts runs (`runOnce`: task_info, collect, draft, refresh, gates, probe, handback), for a Workflow host whose GPU Python stack lives in a container mounting the same paths. Also handed to the agents as `EXEC_WRAP` (their own `python3` / `$GPU_LOCK` commands must use it). Empty = commands run directly (unchanged behaviour) |
| | `run_tag` | empty | Optional suffix for this run's eval-dir-level files (`layer_author_<tag>/` run dir with task_info / collect, `final_report_<tag>.md`; the run report timeline `reports/trace/agent_timeline.json` stays shared, last writer wins), so runs on different kinds of one eval dir can run concurrently; the kind-scoped dirs never collide. Empty = the unsuffixed names (unchanged behaviour) |
| Contract | `framework_src` | empty | Framework source checkout (its `csrc/` contains C++/HIP kernels not shipped in the wheel), handed to Contract and to the splitting layer_architect as `FRAMEWORK_SRC` |
| | `contract_draft` | `true` | First produce a draft from recipes with `contract_stage.py draft`, which the agent reviews and edits; with `false` it writes from scratch |
| | `fit_params` | `auto` | `auto`: the Contract architect runs check-refs first and `contract_stage.py fit-params` (role step 3a) when the draft reports a `version_mismatch`, check-refs fails on a template stage, or check-refs' `ar_evidence` has a stage with `differs: true`; fit-params fits only the template stages a covering check-refs check fails on (a version mismatch alone fits nothing): the template's declared switch values are evaluated against the Freeze capture with check-refs' own checks and tol, and the selection is written into this run's `stages.json` only (`C/fit_params.json`, `C/table_delta.json`); never writes `knowledge/`. Stages that pass keep their op_params, recorded `skipped_refs_pass` with one finish warning ("version mismatch, old op_params pass check-refs, not re-fitted"); if check-refs itself cannot run (`refs_check.error`), auto fits every template stage, as `--all` does. All-reduce stages without a template (`tp` > 1, `allreduce.round`) are fitted on `@allreduce.round` alone (record `allreduce.fit`); auto also fits that key where the checks pass but check-refs' `ar_evidence` (bit agreement of the captured all-reduce output with the truncated vs RNE sum) decisively names the other rounding. `all`: every template stage is re-fitted, whether or not its table is mismatched (`fit-params --all`, the V2 behaviour). `off`: never runs it (the architect checks table-derived op_params against the source). Any other value is an error |
| | `fit_params_hints` | (empty = off) | Opt-in: an absolute dir (not under `knowledge/`; not with `fit_params=off`). `fit-params --hints <dir>` reads the `table_delta.json` copies of earlier runs at `<dir>/<framework>/<image digest>/<table with / -> __>.json` (same image digest first, else same framework version) as EXTRA candidates (provenance `hint:<path>`), judged by the same comparison; hint values stay outside the swept domain and the `--cap` budget (run after the search), so a failing hint changes neither mode nor selection and a passing one is one more ranked candidate; the fit is never skipped, and copies this run's `table_delta.json` there after a PASS |
| | `reuse_refs` | `false` | Give the Contract agent the `ref_stages.py` and `stages.json` that last passed check-refs, for reference; requires `fresh_contract=true` |
| | `fresh_contract` | `true` | When starting from Contract, first revert old Contract artifacts. Fixed to `false` when `start_from` is a phase after Contract; explicitly setting `true` is an error |
| Route | `route` | `direct` | `direct` = `fusion_engineer` writes the whole layer directly (vLLM or SGLang); `stages` = write stage by stage, then Fuse. Without `route`, `stop_after=stageauthor` takes `stages`; resuming a stages run (`start_from=fuse` / `optimize`) needs `route=stages` |
| | `direct_minutes` | 120 | direct: time budget (minutes) for one author call. Requires `agent_timeout_ms` ≥ (`direct_minutes` + 60) minutes, otherwise an error at startup |
| | `direct_fixes` | 2 | direct: number of times a failed gate is handed back to the author with GATE_FEEDBACK; no_verdict does not count |
| | `direct_speed_refines` | 3 | direct: a kernel that passes the gate below `direct_speed_target` goes back to the author for this many speed rounds, each fully gated; the fastest passing kernel is installed (not Optimize; 0 = off) |
| | `direct_speed_target` | 1.0 | direct: the gate speedup (x native) below which the speed rounds run |
| | `direct_speed_minutes` | 60 | direct: time budget of one speed round; requires `agent_timeout_ms` ≥ (`direct_speed_minutes` + 60) minutes |
| | `direct_fallback` | `none` | `none`: if it still fails after fixes, `direct_failed`, and the state is kept. `stages`: hybrid; stages named by the gate go to StageAuthor, the rest are split out of the whole-layer kernel and reused |
| | `direct_resume` | `false` | Skip prepare and the initial author call; directly gate the existing whole-layer kernel in `<eval_dir>/direct/<kind>/workspace` |
| | `probe_steps` | 4 | direct: number of multi-step steps for the probe |
| | `probe_repeats` | 3 | direct: number of probe reruns per block count (to detect races) |
| stage | `stage_budget` | 0 | Number of further optimization rounds each stage lane does after its first correct kernel; either a number or `{"default": n, "<stage id>": n}` |
| | `stage_refines` | 2 | Number of rewrites with the failure reason after a stage fails; only if it still fails is layer_architect asked to split it |
| | `stage_parallel` | 4 | Number of stages written concurrently |
| | `stage_ids` | empty | Write only these stages (comma-separated), for pilots; requires `stop_after=stageauthor` |
| | `gate_lock_retries` | 2 | Number of reruns when stage_gate / fuse_gate / walkback cannot get the GPU lock or hit an IPC error (no_verdict) |
| | `fuse_gate_fixes` | 1 | Number of times a failed Fuse gate is sent back to fusion_engineer for fixing |
| Optimize | `budget` | 8 | Number of Optimize lane rounds; 0 = skip Optimize |
| | `optimize_walkback` | 4 | Maximum number of states walkback tries after Optimize (`--max`); the lane's latest state (worktree) counts as the first, so at most N−1 steps back (same as the development tree); if none pass, the fusion seed is kept |
| | `candidate_floor` | 0.5 | Passed through to the lane. The lane's timing baseline is now the fusion seed (section 6), so this is a multiple **relative to the seed**: 0.5 = a candidate is no slower than half the seed's speed |
| | `progress_delta` | -0.02 | Passed through to the lane |
| | `deep_cost` | 2 | Passed through to the lane |
| | `workload_spec_path` | empty | Passed through to the Optimize lane |
| Lane passthrough | `expected_gfx` | empty | e.g. `gfx942`; an error if it differs from the device architecture recorded at Freeze (the lane receives the recorded architecture) |
| | `use_learned_kb` | not passed (lane default) | Whether the lane reads learned cards |
| | `llm_stats` | `true` | Record a timeline for each agent |
| | `agent_timeout_ms` | 4 hours | Hard cap for a single agent |
| | `agent_retries` | 3 | Number of retries on API errors |
| | `agent_stall_ms` | 600000 | layer_author's own agents are restarted if they complete no tool call for this long; 0 = runtime default (180 s, too short when writing large files). Not passed to lanes: kernel_lane does not read this parameter, and agents in lanes use the runtime default |
| Nesting | `nested` | `false` | `true` = run as level 1 of `mode=layer` (section 2): `route=direct` and `direct_fallback=none` only, `budget` fixed to 0 (a value > 0 is an error), `start_from` / `stop_after` not `stageauthor` / `optimize`, no `stage_ids`; never calls `workflow()`; no run report of its own (`llm_timeline` is returned); the return value carries `nested: true`. Set by `layerModeArgs`, not by hand |
| Resume | `eval_dir` | empty (= two levels above `task_dir`) | Optional; if passed it must equal `task_dir`'s eval directory, otherwise an error |
| | `start_from` | `contract` | `contract` / `stageauthor` / `fuse` / `optimize`. `stageauthor`: reuse the completed Contract on disk (refreshes stage directories; `finish` must pass; with route=direct, starts from direct); `fuse`: with route=stages, first gate the already prepared `<eval_dir>/fuse/<kind>/workspace` (with route=direct, same as `stageauthor`); `optimize`: the `kernel_src` already installed in the task is the seed, and none of the earlier phases run. When not `contract`, explicitly setting `fresh_contract=true` is an error |
| | `stop_after` | empty | `contract` / `stageauthor` / `fuse` / `optimize`; returns `stopped_after_<phase>` after finishing that phase, without writing a report. Must not be earlier than `start_from`; `stageauthor` cannot be used with route=direct |

Old parameters that are rejected if passed: `model_path`, `framework`, `tp`, `widths`, `layer_kinds`, `ut_mode`, `input_source`,
`verify_freeze` (Freeze belongs to the kernel-ut skill, and the facts are in the frozen task), `stage_min_speedup` / `stage_perf_budget` (the stage performance
pass was removed; performance is left to whole-layer Optimize), `skeleton`, `parallel_kinds` / `contract_parallel` (one layer kind per run). Deployment smoke,
GSM8K, Harden, and Adapt no longer exist.

## 5. Return value

Fields are taken from `layer_author.js`'s result object (numbers are only examples):

```json
{"status": "delivered | load_failed | contract_failed | no_feasible_width | direct_failed | stage_author_failed | stage_author_partial | fuse_failed | handback_failed | crashed | stopped_after_<phase>",
 "validation_status": "same as status", "reason": "failure reason", "no_verdict": true,
 "contract_problem": true, "contract_notes": "the fix turn's notes: what to change in the Contract (direct_failed only)",
 "layer_kind": "swa_moe", "task_dir": "...", "eval_dir": "...", "route": "stages | direct | hybrid",
 "draft": {}, "finish": {}, "refresh": {}, "resumed_contract": true, "recovered_from_disk": true,
 "version_mismatch": [{"table": "<fw>/<table>", "op": "...", "stages": []}],
 "contract": {"stages": [], "widths_feasible": [], "refusals": [], "refusals_json": "<eval_dir>/contracts/<kind>/refusals.json",
              "stages_json": "...", "ref_stages": "...", "numerics": {}, "cu_plan": {}, "notes": "",
              "fit_params": {"ran": true, "file": "<eval_dir>/contracts/<kind>/fit_params.json", "table_delta": "...",
                             "stages": {"<sid>": {"status": "confirmed | changed | uncovered | unbound | skipped_refs_pass | ...", "changed": {}}},
                             "consistent": true, "warnings": []}},
 "direct": {"...": "route=direct only: fix_rounds, gates, categories, template_fills, template_drift, probe, agent, resumed, fallback",
            "contract_problem": true, "resume_dirty": ["M kernel_src/mk_adapter.py", "?? kernel_src/dbg.pt"],
            "author_timeout": {"round": 0, "minutes": 240, "workspace": "<eval_dir>/direct/<kind>/workspace", "commits": 3,
                               "kernel_changed": true, "head": "abc1234", "dirty": [], "resumable": true,
                               "last_gate": "<gate.json> (fix turn only)", "changed_since_gate": "true | false | null (fix turn only)"}},
 "stages": [{"id": "...", "eval_dir": "...", "speedup": 1.0, "validation_status": "...", "tries": 1}],
 "failed_stages": [{"id": "...", "tries": 3, "reason": "..."}],
 "fuse": {"seed_speedup": 0.37, "launches_per_layer": 1, "native_launches_per_layer": 40, "gate": "<gate.json>",
          "gate_warnings": [], "agent_speedup": 0.4, "milestone": "...", "route": "direct (route=direct only)",
          "gate_problems": ["only when fuse_failed (fuse then has only gate_problems and milestone)"],
          "resumed": "true (start_from=fuse|optimize)", "seed_dir": "<eval_dir>/fuse|direct/<kind> (start_from=optimize only)"},
 "optimize": {"status": "skipped | optimize_task_failed | accepted | unchanged | rejected | lane_failed | no_verdict",
              "final_speedup": 2.0, "lane_speedup": 5.4, "seed_speedup": 0.37,
              "accepted": "...", "walked_back": 0, "gate": "...", "gate_warnings": [], "rejected": [],
              "task": "<eval_dir>/optimize/<kind>/task", "perf_baseline": {}, "seed_sha256": "...", "accept_dir": "...",
              "validation_status": "...", "eval_dir": "...", "final_patch": "...", "rounds": 8},
 "handback": {"status": "ok | failed | pack_failed", "dir": "<eval_dir>/deliverables/<kind>/handback", "accept": "...",
              "check": {"ok": true, "problems": [], "refusals_added": []}},
 "identity": {}, "framework": "vllm", "tp": 4, "tp_groups": "0+1+2+3", "widths": [],
 "report_path": "<eval_dir>/final_report.md (absent with stop_after)", "llm_timeline": {},
 "nested": "true (only with nested=true / mode=layer, on every return path)"}
```

A nested run (`mode=layer`) returns the same object as a top-level run with `budget: 0`, plus `nested: true`: `optimize` is the
`skipped` shape (`final_speedup` = `seed_speedup`, `lane_speedup` null), `direct.speed` records the speed rounds, and `report_path`
is still `final_report.md` (only the `geak_report.py` run report is left to the caller).
`e2e_workflow.js mode=layer` wraps it as `{mode: "layer", task_dir, layer_mode, validation_status, status, adopted, fallback, speedup,
direct_speed, guard: {gate, gate_warnings}, handback: {status, dir, check}, reason, eval_dir, layer_args, layer_result}`: `adopted` is true
when the status is `delivered` / `requalified` / `repaired` and the handback check passed (else `fallback: "native"`); `speedup` is
`optimize.final_speedup` (= the installed kernel's gate number vs native); `guard.gate` is the path of the installed kernel's gate JSON,
whose `guard.engagement` field is the guard engagement record. e2e renders the run report from the returned `llm_timeline`
(`<eval_dir>/reports/trace/agent_timeline.json` + `geak_report.py`), as the dispatcher does.

`version_mismatch` appears only when the draft reported a backend table read at another framework / package version than the
task was frozen on (V1); `contract.fit_params` is finish's record of fit-params (null when finish has none; `skipped_refs_pass`:
a template stage `fit_params=auto` kept because its old op_params pass check-refs, named once in `warnings`).
`contract_problem` / `contract_notes` appear only on a route=direct run that ends `direct_failed` because the last gate
failed with category `contract` (a stage reference raised on probed data) and the fix turn after it left `kernel_src` as that
gate saw it: the kernel is not gated again, `direct_fallback=stages` is not tried (re-authoring the stages of that Contract
cannot pass), `reason` keeps the gate's feedback and `contract_notes` (at most 4000 characters) is what the fix turn said
has to change in the Contract; `direct.contract_problem` is the same flag.
`direct.resume_dirty` appears only with `direct_resume: true` when the resumed workspace had uncommitted changes: its
`git status --porcelain` lines (`"<XY> <path>"`, at most 50). They are gated as they are, nothing is reverted or stashed.
`direct.author_timeout` appears only when the direct author did not return within `agent_timeout_ms` (not in `mode=requalify`):
`round` (0 = the first turn, n = fix turn n), `minutes`, `workspace`, `commits` after prepare's commit (null when the workspace
could not be read), `kernel_changed` (`kernel_src` of HEAD differs from prepare's; null when not read), `head`, `dirty` (as
`resume_dirty`) and `resumable`: whether a new run with `direct_resume: true` has a kernel to gate that no gate has judged.
In the first turn that is a boolean (a commit that changes `kernel_src`). In a fix turn it is `changed_since_gate`: `kernel_src`
now against the `kernel_src_sha` of `last_gate`, `true` / `false`, or `null` when one of the two hashes is missing (not known).
See `docs/direct_layer.md`.
`draft`/`finish`/`refresh`/`direct`/`stages`/`fuse`/`optimize`/`handback` appear only when the run reaches the corresponding phase;
when Optimize did not run successfully (`skipped`, `optimize_task_failed`), `final_speedup` equals `seed_speedup` and `lane_speedup` is null.

- `optimize.final_speedup`: the number measured by walkback's gate against the **original frozen task** (baseline is native), weighted when there is a workload;
  the seed's number when no lane state was installed. **The only absolute number reported externally.**
- `optimize.lane_speedup`: self-reported by the lane, relative to the fusion seed; used only to decide which round to commit.
- `optimize.seed_speedup`: the fusion seed as measured by Fuse's gate, relative to native.
- Speeds are always taken from gate measurements, never from agent self-reports.

## 6. Optimize uses the fusion seed as its baseline (D6)

The lane's `cumulative` starts at 1.0, and it commits only when the speedup exceeds it. If the baseline were native, on a 0.37× seed every improvement still below 1× could only be tracked,
never committed; `candidate_floor` only relaxes the candidate threshold, not the commit threshold. So `kernel_lane` stays unchanged and the baseline is switched instead:

1. After Fuse passes, `fuse_gate.py optimize-task --task <frozen task> --out <eval_dir>/optimize/<kind>/task` builds the Optimize
   task directory: all other entries are symlinked to the frozen task, plus a seed snapshot `seed_src/`, and `meta.json` carries
   `perf_baseline: {"kind": "kernel_src", "dir": "seed_src", "sha256": "<sha256 of the seed tree>"}`. The frozen task is unchanged.
2. When `mp_harness` sees `perf_baseline`: correctness is still checked against the native reference; the timing leg's baseline becomes `seed_src/` (bound with the same overlay
   as the candidate), it prints seed_ms / candidate_ms, and the receipt records `perf_baseline` (kind, dir, seed sha256). If the contents of `seed_src/` do not match
   the marker's sha256, it gives `PERF_BASELINE: FAIL` immediately and runs no legs. The task's `unittest.py` (mp_harness) accepts upstream's
   `--validation-mode correctness|performance` (correctness only / correctness plus timing, the same as no argument); the `--correctness` /
   `--benchmark` flags used by the gate are kept, but cannot be combined with it.
3. The lane (`mode=optimize`, `apply_to_original=false`, `harness_addendum=knowledge/monokernel_optimize_addendum.md`)
   faces "optimize an existing kernel": it commits only when the speedup is greater than 1. Each lane command leases **a whole TP group** (`gpu_ids` = `job_gpu_ids` =
   the first group, `gpu_lock` leases `group:<ids>`, and `tp_group_lock` lets it through as is).
4. Afterwards, `fuse_gate.py walkback --task <original frozen task> --lane-workspace <lane eval_dir>/workspace --max <optimize_walkback>
   --out <dir> --install` judges the lane's latest state against the native baseline, and walks back if it fails. The number from this step is `final_speedup`.

Details in `docs/optimize.md`.

## 7. Deliverables (handback, KF template format)

After walkback, `handback.py pack --task <frozen task> --eval-dir <eval_dir> --accept <walkback's --out directory; when no lane
state was installed, the directory of the seed's fuse/direct gate> --out <eval_dir>/deliverables/<kind>/handback` assembles the handback directory, and
`handback.py check --handback <dir> --task <frozen task> --gpu` validates it:

| File | Contents |
|---|---|
| `kernel_src/` (including `mk_adapter.py`) | The round finally adopted by walkback |
| `support.json` | Generated from Contract's refusals (`<eval_dir>/contracts/<kind>/refusals.json`) and the frozen parameters: which cases fall back to native |
| `init.py` | Calls `prepare(ctx)`: before the split is complete it only imports the fused module `mk_<kind>`, and calls `prepare(ctx)` only if the module defines it; currently it does no warm-up kernel launch (explained in `notes.md`) |
| `ut_result.json` | The verdict obtained by running this `kernel_src`, recording its hash |
| `notes.md` | Notes and known limitations |
| `handback.json` | sha256 and source of each file (not in the KF template; KF may ignore it) |

`check` verifies that all files are present and match their schemas, that the adapter's class name and parent class match `candidate_bind`, the hash in `ut_result.json`, that `support.json`
matches the adapter's behavior, and whether the contract KV layout matches the server layout (LHBNC backends such as Qwen3's ROCM_ATTN currently fail and are written into
refusals; when the backend cannot be determined it only gives a warning and **does not fail**). The `--gpu` fallback check runs the harness at tol 1e-12 (KV writes are still judged by
"at most one code apart"); it is not a byte-for-byte comparison. When `check` fails, it returns `status=handback_failed` and all artifacts are kept. e2e consumes the handback for A/B: the overlay installs
`mk_adapter.py` according to `meta.candidate_bind`. The format is described in `docs/handback.md`.

## 8. Environment prerequisites

- **Container**: an image with the framework (vLLM or SGLang), torch, aiter, and FlyDSL installed, with the target GPUs visible. The image must be the same as at Freeze:
  `verify_freeze` and the harness check pins such as the framework commit.
- **GPU leasing**: all GPU work goes through `kernel_workflow/scripts/gpu_lock.sh` using `/tmp/team_gpu_locks` (or
  `KERNEL_EXTRACT_LOCK_DIR`); whole groups are extended by `scripts/tp_group_lock.py` using the same lock files. When a multi-GPU lane has already leased the whole group, it lets it through directly.
  When sharing the machine with other jobs, `gpu_ids` may only be the cards assigned to this run.
- **Model and pruning cache**: prefix tasks do not store weights; every leg rebuilds them from the pruned checkpoint. The model path used at Freeze and
  `MK_PRUNE_CACHE` (the pruning cache, reusable across runs) must also be readable during author.
- **Claude**: the container has the `ANTHROPIC_*` / `CLAUDE_*` environment variables, and the Workflow settings enable `enableWorkflows`.
- **Time**: Contract takes about 1.5–3 hours, then hours per the `budget`; callers should set timeouts in hours.
- **SGLang**: experimental (the UT reproduction gate is marginal); `route=direct` (the default) works on SGLang since 2026-11-26 (`<dev>/sgl_direct` E2E-S: SGLang MiMo full_moe, TP4, from scratch, direct gate PASS 1.80x the native layer, 1 launch vs 25, 0 fix rounds).

## 9. Documentation index

| Document | Contents |
|---|---|
| `docs/layer_contract.md` | Contract: splitting the layer into stages, writing each stage's contract and reference, calibrating tol, refusals |
| `docs/stage_smoke_scheduling.md` | Contract's stage smoke scheduling: C (multiple stages in parallel within one whole-group lease), D (layer weights built only once and shared with each rank via GPU memory, not written to disk), switches and `--serial` |
| `docs/stage_author.md` | StageAuthor: writing FlyDSL kernels stage by stage with upstream `kernel_lane mode=author` |
| `docs/fuse.md` | Fuse: putting the stages into one persistent kernel, `fuse_gate` verdict and install |
| `docs/direct_layer.md` | `route=direct` and the hybrid fallback |
| `docs/optimize.md` | Optimize (seed as baseline) and walkback |
| `docs/op_templates.md` | Interface and conventions of the op template library |
| `docs/handback.md` | Handback format, `pack` / `check` |
| `docs/framework_versions.md` | vLLM / SGLang images validated (tag, digest, versions, what ran, known issues, needed commits); checking a new image with `scripts/framework_compat.py` |
| `docs/framework_port.md` | `framework_port.js`: bounded automatic port of the Freeze harness to a new framework build (probe, freeze + verify, classify, harness_porter rounds under the `port_guard.py` diff guard); `ported` (snapshot = layer_author's `workflow_dir`) or `port_failed` report |
| `docs/ut_contract.md` | The framework-neutral UT contract of a Freeze harness and the per-framework shims (`scripts/fw_vllm.py`, `scripts/fw_sglang.py`): capability-probed branches, `probe/probe.json` in the Freeze, loading / vendoring, what is still framework-specific |
| `docs/freeze_docker.md` | `freeze_docker/`: the self-repairing freeze driver (plan → init / from-kf → run → verify in a sibling container or in place; failure signature table, config-level repairs incl. the BASELINE_NOISE ladder, code-level repairs as overlay patches under `<run>/harness_patches/`, `freeze_docker_report.json`, the fault-injection recipe) |
| `kernel-ut/references/layer-ut.md` | UT: Freeze and independent re-verification (under `e2e_workflow/knowledge/kernel_extraction_skills/`) |

## 10. Where this directory comes from

This directory is regenerated from the development tree by a port script in the development tree (`port.py gen`, not in GEAK), according to a manifest and pruning patches; do not hand-edit the carried-over
files here. Changes should go into the development tree or the patches, followed by regeneration.
