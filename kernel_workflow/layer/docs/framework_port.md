# framework_port: bounded automatic port of the Freeze harness to a new framework build

When a new vLLM / SGLang image breaks the Freeze (the kernel-ut layer freeze: `freeze_layer.py` + `verify_freeze.py`)
because the harness no longer matches the framework, `layer_author.js` cannot start: it needs a frozen, verified task.
`framework_port.js` closes that gap. It starts from a git snapshot of a harness revision, probes the installed framework,
freezes and verifies the preset task with the snapshot, classifies the result and, only for a harness / API drift, lets
an agent edit the snapshot's harness, round by round, under a deterministic diff guard. It ends in one of two states:

- `ported`: a Freeze + full `verify_freeze` PASS with the snapshot. `port_result.json` names the snapshot (layer_author's
  `workflow_dir`), the frozen task, the verify report and the diff.
- `port_failed`: a structured report (reason, class, failing READS entries, tracebacks, new-source locations the agent
  found, diffs tried, verify errors). Nothing goes to layer_author.

Pieces: `scripts/framework_port.py` (deterministic driver, all state on disk), `scripts/port_guard.py` (the diff guard,
pure functions), `framework_port.js` (Workflow: orchestration + agents), `roles/harness_porter.md` (the porting and
classifying agent). The probe is `scripts/fw_probe.py static` (`probe.json`, `mk.probe/1`).

## Usage

Run the workflow in the framework image whose Freeze broke (every step imports the framework):

```js
workflow({ scriptPath: '<GEAK>/kernel_workflow/layer/framework_port.js', args: {
  workflow_dir: '<GEAK>/kernel_workflow',           // the TOOL tree: its framework_port.py / fw_probe.py / port_guard.py run
  run_dir: '/abs/runs/port_dsv4_new_vllm',           // new; everything of the run lives here
  repo: '<GEAK>', rev: 'fbe8bf15',                   // the harness to port (git archive of this revision)
  framework: 'vllm', preset: '/abs/presets/dsv4_csa_moe.args', gpus: '4+5+6+7',
  facts_ref: '/abs/<old eval>/layers/DeepSeek-V4-Flash_csa_moe_tp4_task',   // optional: silent facts drift check
  framework_src: '/abs/src/vllm-5aea30579',          // optional: the new source the porter reads
  scope: 'harness',                                  // harness (default) | shim
  cache_root: '/abs/cache/vllm_cold',                // optional: VLLM_CACHE_ROOT for the freezes (cold cache)
  max_rounds: 3, wall_hours: 8,
  exec_prefix: '/abs/bin/in_ctr.sh fp-vllm-new /abs/runs/port_dsv4_new_vllm' } })   // optional, see below
```

`exec_prefix` (optional): when the orchestrator (the Workflow and its agents) runs outside the framework image, every
driver command becomes `<exec_prefix> python3 <TOOL>/framework_port.py ...` and the porter runs its `python3` /
pytest commands (and `GUARD_CHECK`) the same way (`EXEC_PREFIX` input of the role). It must be an absolute executable
followed by plain tokens (no quotes or shell syntax); typically a wrapper that `docker exec`s the command into the
framework container and hands the files it wrote back to the orchestrator's user. Empty (default) = run directly.

The driver alone (one JSON object per command on stdout; exit 0, or 1 with `{ok: false, crashed: true, error}`):

    S=<GEAK>/kernel_workflow/layer/scripts
    python3 $S/framework_port.py init --run R --repo <GEAK> --rev fbe8bf15 --framework vllm --preset P.args --gpus 4+5+6+7 \
        [--max-rounds 3] [--wall-hours 8] [--facts-ref TASK] [--framework-src DIR] [--scope harness|shim] \
        [--cache-root DIR] [--prune-cache DIR] [--tool-scripts DIR]
    python3 $S/framework_port.py probe    --run R --n 0 [--seal S --tree T]
    python3 $S/framework_port.py freeze   --run R --n 0 [--timeout-s 10800] [--seal S --tree T]
    python3 $S/framework_port.py classify --run R --n 0 [--attempt K --outcome-sha H --probe-sha H] [--seal S] [--agent-json FILE]
    python3 $S/framework_port.py budget   --run R [--seal S]
    python3 $S/framework_port.py guard    --run R --round 1 [--seal S --tree T] [--dry-run]
    python3 $S/framework_port.py finish   --run R --status ported|port_failed [--reason rounds|wall|not_port|guard|unknown|error]
                                          [--n N --attempt K --outcome-sha H --probe-sha H --seal S --tree T] [--force]
    python3 $S/framework_port.py drift    --ref OLD_TASK_OR_KV --new NEW_TASK_OR_KV
    python3 $S/port_guard.py --scope harness [--repo DIR --base REV] < diff.patch   # the guard on any git diff

`--seal` / `--tree` / `--outcome-sha` / `--probe-sha` are values init / guard / freeze / probe returned; the workflow
keeps them outside the run dir and passes them back, and the driver refuses (`{ok: false, tampered: true}`) when the
run dir disagrees (see "Tamper resistance").

The preset is a ut_freeze `.args` file (one argument per line, `@GL@ @TPG@ @POOL@` substituted by init with the
snapshot's `gpu_lock.sh`, the group and its first GPU). Its `--framework` / `--framework-info.name` must equal
`framework`. The task dir name is `<basename(--model)>_<--kind>_tp<--tp>_task`.

## Flow

```
init -> probe 0 -> freeze 0 -> classify 0
loop:  unknown       -> classifier agent (PHASE=classify) -> classify --agent-json; still unknown -> port_failed(unknown)
       pass          -> finish ported
       not_port      -> finish port_failed(not_port)
       harness_drift -> budget (rounds, wall) exhausted -> port_failed(rounds | wall)
                        porter agent (PHASE=port, round n) -> guard n
                          rejected                 -> snapshot restored, round spent, next round (sees guard.json)
                          empty, nothing explained -> round spent
                          empty + drift explained  -> classify n --attempt <last freeze> (-> not_port drift_explained)
                          committed                -> probe n -> freeze n -> classify n
```
Every await of the workflow is wrapped: an agent returning null, a script printing no JSON, a crash or a throw ends in
`finish port_failed --reason error`; a probe that checked nothing (`ok` false) also ends `error`; a tampered step ends
`port_failed --reason guard`. A `run_dir` that is already initialised is never touched: the workflow returns
`port_failed` (reason `error`, empty `port_result`) without running finish. The porter's and the classifier's hung-agent
bound is `min(agent_timeout_ms, seconds the wall has left)`, with a single try when the wall is short. The workflow's return is always `{status: ported|port_failed, port_result, reason,
review_required, workflow_dir, task_dir, run_dir, snapshot}`.

### Freeze (`freeze`)
`ut_freeze.sh` (ver_robust) in Python, with the snapshot's scripts: the same exports (`HIP_VISIBLE_DEVICES`,
`GEAK_GPU_ALLOWED`, `GPU_POOL`, `GPU_LOCK`, `MK_TP_GROUPS`, `GEAK_GPU_POOL_WAIT=7200`, `KERNEL_EXTRACT_LOCK_DIR`,
`OMP/MKL_NUM_THREADS=16`, `MK_POOL_PARALLEL` default 6, `MK_PRUNE_CACHE` from `--prune-cache` or the environment,
`MK_PREFIX_WEIGHTS_CACHE` unset, plus `VLLM_CACHE_ROOT=--cache-root` for vLLM); refusal when `$IMAGE_DIGEST` differs from
the preset's `--framework-info.image_digest`; `freeze_layer.py init`, `run` in the task dir, at most 2 reruns when the smoke
failed on the timing band only ("noisy GPU", ut_freeze's rule), `FREEZE_EXIT`, then `bash gpu_lock.sh <pool> python3
verify_freeze.py --task .` with `VERIFY_EXIT` and the `FREEZE_VERIFY:` line. Every command runs in its own session
(setsid) and only that process group is killed when the step timeout (`--timeout-s`, default 3 h) or the wall deadline
is reached; a timeout at or past the wall deadline sets `wall_exhausted` (the workflow ends `wall`). `MK_KEEP_RANK_LOGS`
is set to `attempt_<n>/rank_logs` (a tree whose mp_harness keeps full rank logs writes them there; others ignore it). `ok` =
FREEZE_EXIT 0 + VERIFY_EXIT 0 + `FREEZE_VERIFY: PASS`, on the accepted tree (checked before and after the freeze).
`outcome.json` adds the failing step, the freeze status per step, the verify report and errors, the error lines, every
Python traceback found in the freeze / verify logs, the eval dir's `*.out` / `rank*.log` files and `attempt_<n>/rank_logs/`
(frame paths kept; `[rankN]:` prefixes and truncated tails handled), the facts drift and the tree digest.
`outcome.json.rank_logs` = `{dir, files, tracebacks}` of the kept full rank logs (`mp_harness.keep_rank_logs`: one
dir per pool / leg, e.g. `synth_ref/rank3.log`, `leg_correct/rank0.log`); their tracebacks are also appended to
`tracebacks` (up to 10 beyond the first 20), so a cause the 1500-char failure tail cut off still reaches classify.

### Facts drift (silent drift, P5)
With `facts_ref`, `facts/kv.json` of the new task is compared with the reference task's, per cache key: every field
except `value_profile`, `spec`, `scales`, `cls`, `metadata_cls`, plus the top-level scalars and the set of cache keys.
Class names (`cls`, `metadata_cls`, `spec.cls`) are framework facts: reported as `info`, never drift. Example: vLLM
0.34 moved the sliding window from `SlidingWindow*Spec` into the manager params; the pre-port harness then records
`window_source: module` instead of `spec` (3 caches of DSv4 csa_moe) while verify passes. When `facts_ref` is a task
dir, the structural keys of `facts/layer.json` (layer class, layer index, boundaries, call names, top / step keys,
argument / output structure, arg roles, boundary args, streams), `facts/steps.json` (`n_steps`, the step list) and
`facts/checkpoint.json` (`layer`, `keep_layers`; paths and hashes are image-local) are compared too (a file absent on
either side is listed in `skipped`). A Freeze PASS with drift is classified `harness_drift` (rule `facts_drift`). The
porter either ports the reader (the drift is gone after the refreeze) or explains each drifted field with a framework
source citation in `round_<n>/drift_explained.json`; an explained but unfixed drift is `not_port` (rule
`drift_explained`, `review_required: true`) and ends `port_failed` with the explanations in `port_result.json`: it never
reaches layer_author without a human (DESIGN §6).

### Classification (`classify`, rules first)
| order | class | rule |
|---|---|---|
Classify reads only what the driver recorded: the attempt (`state.json` attempts, outcome sha256) and the probe of
the same index (probe sha256); a probe is current only when it probed the tree the attempt froze.

| order | class | rule |
|---|---|---|
| 1 | pass | Freeze + verify PASS, a current probe with status `ok` / `degrade` (`inconclusive` only with its reasons), no `missing`, no facts drift |
| 1b | harness_drift / not_port / unknown | an `ok` attempt that is not a pass: `probe` (missing names, block bits), `facts_drift`, `drift_explained` (not_port, review_required), `probe_unavailable` (no current / clean probe: unknown); the other rules are skipped |
| 2 | not_port / unknown | `preset_digest`: the preset was frozen for another image; `tampered`, `wall_exhausted` |
| 3 | not_port | `timing`: the smoke failed only on the timing band / contention, or every verify error is a timing error |
| 4 | harness_drift | ImportError / ModuleNotFoundError / AttributeError / TypeError / NameError RAISED by a harness frame (the innermost frame, `<frozen importlib>` skipped, is in the snapshot scripts or a vendored task file; or a call-signature TypeError of the callable a harness frame called); `UNKNOWN_INTERFACE` (ut_contract); argparse error on a harness-injected flag (not one of the preset's serve flags) |
| 5 | not_port | `infrastructure:{gpu_lock_timeout, oom, hip_fault}` (last 300 lines of the logs) |
| 6 | not_port | `numerics`: the failing step is smoke / controls / verify and correctness / controls / stub / noise failed with no harness frame in any traceback (probe degrade bits are evidence only) |
| 7 | harness_drift | `probe`: missing names, rejected harness flags, keyword mismatches, ServerArgs keys, unknown interfaces, hazards |
| 8 | harness_drift | `facts_drift` |
| 9 | not_port | `framework_error`: tracebacks only in framework code and the probe is `ok` |
| 10 | unknown | anything else -> classifier agent; it may only say harness_drift or not_port, with evidence |

### Guard (`guard`, `port_guard.py`)
The round's diff is computed from the files themselves: the snapshot's working tree (caches purged; the top-level
`.git` excluded) against the driver's kept copy of the last accepted tree (`R/trees/<digest>`, verified by hash before
use). The snapshot's git index, ignore files, attributes, hooks and config play no part, so skip-worktree /
assume-unchanged flags, `.git/info/exclude` patterns or hooks hide nothing. The diff is rejected, and the snapshot
restored from the kept copy (then `git reset --hard` / `git clean -fdx` for a clean index), when it
- touches a file outside the scope: scope `harness` = `frameworks.py`, `cases_vllm.py`, `cases_sglang.py`,
  `layer_capture.py`, `layer_capture_sglang.py`, `prefix_live.py`, `prefix_live_sglang.py`, `mp_harness.py`,
  `freeze_layer.py` (not its verdict functions), `freeze_plan.py`, `prune_checkpoint.py`, `fw_*.py`, `ut_contract.py`;
  scope `shim` = `fw_*.py` and `ut_contract.py`; both may add / append `tests/test_*.py` and `tests/fixtures/`;
- touches a protected file: `verify_freeze.py`, `harness_lib.py`, `leg_runner.py`, `overlay_setup.py`, `task_scaffold.py`,
  `tp_group_lock.py`, `contract_*.py`, `fuse_gate.py`, `stage_probe.py`, `stage_gate.py`, `synth_ref.py`,
  `layer_compare.py`, `fw_probe.py`, `fw_detect.py`, `knowledge/`, presets, `*.json` task files;
- adds or removes a code line (comments excluded) with a protected token: `tol` / `atol` / `rtol` / `tolerance` /
  `below_tol`, `band` / `SPEED_BAND` / `SPEEDUP_BAND`, `control(s)` / `CONTROLS` / control bodies, `negative`,
  `noise_ratio`, `stub_ratio`, draws (`random_draws`), `widths`, `context_buckets`, case lists (`*_cases`, `CASES`),
  `FREEZE_VERIFY` / `CORRECTNESS`;
- changes a verdict function of `freeze_layer.py` (`smoke_verdict`, `plan_controls`, `write_controls`, the Driver's
  `step_smoke` / `step_controls` / `step_static` / `_verify` / `run` / `result`, `run_status`, `write_run_fields`,
  `collect`, ...): every changed line is mapped to its enclosing functions by an `ast` parse of the old and the new
  file (git's hunk header names `class Driver:` for a method); any line naming `STEPS` / `JUDGED_STEPS` or rebinding a
  verdict name (assignment, attribute assignment, import alias, `setattr`) is rejected; without the files
  (`port_guard.py` with no `--repo`) every freeze_layer.py change is rejected;
- deletes (or renames away) a test file or a protected file, or removes a test function / assertion;
- adds a version-string branch (`__version__`, `packaging.version`, `importlib.metadata`, `version("vllm")`);
- adds a broad handler that only passes (`except:` / `except Exception:` + `pass`) around a framework import;
- adds a symlink or a special file, sets index flags, or moved the snapshot's HEAD itself (only the guard commits).
An accepted round becomes the new accepted tree (copy + digest) and a git commit (hooks disabled; the commit is history
for humans, the copy is the record). `--dry-run` checks without recording (the porter's `GUARD_CHECK`).
A rejected round counts as a round. ver_robust's 8 manual port commits (P1-P5: c5b4e642, d25cd952, 5c85e9cf, c3d608d3,
c1ec2196, 115ce037, 8380fb2c, 38cf708f) all pass the guard (CPU test).

## Run dir layout
```
R/state.json                    rounds_used / max_rounds, deadline_epoch, seal, tree, attempts (+ outcome sha256), probes, status, history
R/preset.args                   the preset, @GL@ @TPG@ @POOL@ substituted (preset.orig.args: as given); both sealed
R/snap/                         git repo; commit 0 = git archive <rev> kernel_workflow e2e_workflow/scripts; one commit per accepted round
R/trees/<digest>[.json]         kept copy + manifest of every accepted tree (start tree and each accepted round)
R/probe/probe_<n>.json|.log     fw_probe static of the snapshot's scripts (TOOL tree's probe)
R/attempt_<n>/eval/layers/<task>[.freeze.log|.verify.log]   the freeze + verify of attempt n; outcome.json
R/round_<n>/classification.json rules (+ agent) class of attempt n (or the latest attempt <= n)
R/round_<n>/notes.md            porter notes: failing READS, new-source locations (path:line), change, old behaviour, tests
R/round_<n>/diff.patch, guard.json, drift_explained.json, agent_classification.json
R/wf/<step>.{json,err,exit}     the workflow's raw step outputs
R/attempt_<n>/rank_logs/        MK_KEEP_RANK_LOGS target (trees that keep full rank logs)
R/port.diff                     start tree .. the passing attempt's tree, from the kept copies (ported)
R/port_result.json              the result (always written by finish; also when finish itself crashed)
R/port_result.rerun_<ts>.json   a finish on an already finished run (the first result is kept; --force overrides)
```

## Failure contract
- At most `max_rounds` porter rounds (driver `rounds_used`, and a second bound in the workflow) and `wall_hours` of wall
  time (checked before every round; the freeze and probe timeouts are capped by the deadline).
- Exit is `ported` or `port_failed`; `port_result.json` is always written. `finish --status ported` re-derives the
  classification of the recorded attempt and refuses (writes `port_failed`, reason `error`, or `guard` when anything
  was tampered with) unless it is `pass` on an `ok` attempt whose tree is still the snapshot.
- Classification precedes porting; `not_port` never ports; `unknown` ports only after the classifier agent said
  `harness_drift` with evidence.
- The guard enforces the hard constraints whatever the agent was told.
- A facts drift is `port_failed` unless the porter removes it (an explanation alone ends `port_failed`,
  `review_required`).

### Tamper resistance
The porter can write the run dir and the snapshot's `.git`. Init seals the judge parameters: sha256 over the init-time
state fields (max_rounds, deadline, scope, task, gpus, tool dir, facts_ref, ...) and the bytes of `preset.args`,
`preset.orig.args` and the facts_ref files. budget / probe / freeze / classify / guard / finish check the seal (and the
workflow's held copy); probe / freeze also check that the snapshot is the accepted tree; classify and finish use only
attempts / probes the driver recorded, by hash. Any mismatch: `{ok: false, tampered: true}` and the workflow ends
`port_failed` (reason `guard`). Not covered: code outside the run (a `usercustomize` in the user site, a changed
installed framework) and edits of `tool_scripts` itself.

## How layer_author consumes a ported snapshot
The frozen task was vendored from `R/snap`, and `freeze_layer.py collect --verify-static` compares the vendored harness
bytes with the scripts it runs. So layer_author must run from the snapshot:

```js
args: { workflow_dir: '<R>/snap/kernel_workflow', task_dir: '<port_result.task_dir>', gpu_ids: '4+5+6+7', ... }
```
`port_result.json` carries both (`workflow_dir`, `task_dir`); a `ported` result is never `review_required` (an
explained drift ends `port_failed` with `review_required: true` and the explanations, for a human). The snapshot's diff (`port.diff`, `round_*/notes.md`) is promoted into the repository only
after human review; framework_port never writes back to the repo or to `knowledge/`.

## Limits
- The porter fixes what a Freeze + verify + facts comparison can see. Decode-call eligibility, the SGLang owed all-reduce
  protocol, MTP / speculative calls and semantic drift with unchanged names and unchanged numerics at the captured shapes
  need source reading and review (DESIGN.md §8); `review_required` and the notes are the hand-off.
- Facts drift: kv.json class names (`cls`, `metadata_cls`, `spec.cls`) are info only (they are framework facts); the
  layer class in `layer.json` is compared.
- Rank logs: `MK_KEEP_RANK_LOGS` is set, but no harness tree implements it yet; until one does, `mp_harness` deletes its
  per-rank log dir and the outcome parses the step `.out` files and the freeze log, which hold only a 1500-character
  rank tail. A cause hidden past that tail (P3) reaches the porter through the probe hazard, not the traceback.
- The rules classify by log patterns; anything else is the classifier agent's call, and its `unknown` ends the run.
- The guard's swallowed-import rule sees direct import statements / `import_module("vllm...")` only, not imports through
  a helper; the token rule is strict (a legitimate edit of a control body or a case list is rejected: a human change).
- A third framework needs a hand-written shim family before anything here can port it.
