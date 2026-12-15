# freeze_docker: the self-repairing freeze driver

`kernel_workflow/layer/freeze_docker/` runs the layer freeze end to end (`freeze_plan.py` → `freeze_layer.py init` or
`freeze_plan.py from-kf` → `freeze_layer.py run` → `verify_freeze.py`), in a sibling container or in the current
image. It classifies each failure against a signature table, repairs it (a config change, a retry, or a harness patch
in an overlay), resumes, and records every attempt. The freeze rules of `kernel-ut/references/layer-ut.md` still
apply; freeze_docker only automates what an operator would do after a failed step:

- it never edits `freeze_spec.json`. A config repair reruns `init` / `from-kf` with other parameters, then
  `freeze_layer.py run --from STEP`;
- it never writes to the source repo. A code repair patches `<run>/geak_overlay` and saves the patch;
- it never relaxes a check: no tolerance, band, `--no-*` or `--controls` flag is changed;
- it kills only the process groups it started, and only the containers it named.

Never point it at a task whose kernel was installed (`fuse_gate --install`): `verify_freeze` must not run on that task
again (copy a frozen task instead). The driver enforces this before the first attempt and exits 2 with a
`FREEZE_DOCKER_REFUSED:` line (nothing started) when the task is installed: an `install.json` under the eval dir (the
fuse / direct / accept dirs, up to four levels) whose `task_dir` is this task, a `kernel_src/mk_runtime/`, or a
`kernel_src/mk_adapter.py` that is not the generated stub. It also refuses a task that is already frozen
(`run/RETURN.json` status `frozen`) unless `--resume` or `--from STEP` is given. `--force` overrides both.

## 1. CLI

From `kernel_workflow/layer` (`python3 -m freeze_docker ...`), or `scripts/freeze_docker.py ...` from anywhere:

```bash
# direct arguments (freeze_plan + init); GLM-5.3-Flash kda_moe, TP4 on GPUs 0-3, in a sibling container
python3 -m freeze_docker run --docker --model $MODEL --gpus 0+1+2+3 \
  --task $EVAL/layers/GLM-5.3-Flash_kda_moe_tp4_task \
  --kind kda_moe --target vllm.models.glm5next.common.model:Glm5NextDecoderLayer --index 4 \
  --layer-indices 4,5,6,8,9,10,12,13,14,16,17,18,20,21,22,24,25,26,28,29,30,32,33,34,36,37,38,40,41,42 \
  --contexts 1024,20480,131072 --widths 1 --framework vllm --prune-cache $MK_PRUNE_CACHE \
  --env VLLM_ROCM_USE_AITER=1 -- --tensor-parallel-size 4 --max-model-len 139264

# a KF L4 info pack (from-kf); regime overrides go through from-kf's own options
python3 -m freeze_docker run --in-place --model $MODEL --gpus 4+5+6+7 --task $TASK --kf-pack $PACK \
  [--variant V] [--kind K] [--index N] [--env K=V] [--drop-flag F] [--serve-flag F[=V]] [--widths W] [--contexts C]

python3 -m freeze_docker run ... --dry-run            # print the phases, scripts and docker commands; start nothing
python3 -m freeze_docker classify <log> [<log> ...]   # which signature a log matches (JSON)
python3 -m freeze_docker infer-prefix --model M --index N [--scripts S]   # the served layer prefix (JSON)
python3 -m freeze_docker report <run dir>             # one line per attempt
```

| Option | Default | Meaning |
|---|---|---|
| `--docker` / `--in-place` | (one is required) | a sibling container of `--image` per phase / the current image |
| `--image` | `vllm/vllm-openai-rocm:nightly-rocm101-70b67cf8...` | the freeze image (must be the one later stages run in) |
| `--model`, `--gpus`, `--task` | required | checkpoint, one TP group (`0+1+2+3`, physical ids), `<eval_dir>/layers/<task>` |
| `--run` | `<eval_dir>/freeze_docker/<task name>` | the driver's run dir (attempts, report, overlay, patches) |
| `--kind --target --index --layer-indices --contexts --widths --framework --tol --steps` | | `init` arguments; `--target` defaults to freeze_plan's `layer_class`. `--init-arg X` (repeat) passes anything else verbatim |
| `--kf-pack`, `--variant`, `--kf-arg` | | the from-kf path (no serve flags after `--`) |
| `--env K=V`, `--drop-flag F`, `--serve-flag F[=V]` | | init: the env and edits of the serve flags after `--`; from-kf: overrides of the pack's regime |
| `--prefix`, `--synth-ref-timeout S`, `--deterministic` | | passed when the harness has the option (section 4) |
| `--max-attempts` | 12 | total attempts |
| `--max-code-repairs` | 2 | code repairs per signature |
| `--patch-lib DIR` | `$FREEZE_DOCKER_PATCH_LIB` or `freeze_docker/patch_lib` | section 5 |
| `--agent-cmd CMD` | `$FREEZE_DOCKER_AGENT_CMD`, else off | the code-repair agent hook, e.g. `'claude -p'` |
| `--no-code-repair`, `--overlay-mode copy\|worktree`, `--source-repo` | on, copy, this checkout | section 5 |
| `--prune-cache`, `--lock-dir`, `--mount P`, `--pass-env NAME`, `--docker-arg A` | `$MK_PRUNE_CACHE`, `$KERNEL_EXTRACT_LOCK_DIR` or `/tmp/team_gpu_locks` | execution |
| `--poll`, `--timeout-hours`, `--phase-timeout-hours` | 30 s, 12 h, none | polling and deadlines |
| `--from STEP`, `--resume`, `--force` | | first attempt: `run --from STEP` / keep the steps already ok (default: `--from scaffold` when the task has a `freeze_status.json`, since init has just rewritten the spec); `--force`: run on an installed / already frozen task (section 0) |
| `--fault-inject`, `--fault-timeout S`, `--fault-prefix empty\|default` | off, 30, empty | section 7 |

Exit status 0 only for `frozen_verified` (the last line is `FREEZE_DOCKER: FROZEN_VERIFIED ...`).

## 2. Execution

One **attempt** is the phases `[plan] → spec → run → verify`; a phase that fails ends the attempt.

| Phase | Command (`S` = `<geak>/kernel_workflow/layer/scripts`, `GL` = `<geak>/kernel_workflow/scripts/gpu_lock.sh`) |
|---|---|
| `plan` | direct path, first attempt only: `S/freeze_plan.py --model M --exp-root <eval_dir>/.. --eval-dir <eval_dir> --tp TP --gpu-lock GL --gpu-pool <leader> --env ... -- <flags>`; its `plan_draft.json` gives init `--framework-info`, `--gfx` (and `--target` when not given) |
| `spec` | `S/freeze_layer.py init --task T --ut-mode lite ...` or `S/freeze_plan.py from-kf PACK --out T/freeze_spec.json ...` |
| `run` | `S/freeze_layer.py run --task T [--from STEP]` (cwd T) |
| `verify` | `bash GL <leader> python3 S/verify_freeze.py --task T` (cwd T), the independent verification |
| `infer_prefix` | `python3 -m freeze_docker infer-prefix ...` (cwd `<geak>/kernel_workflow/layer`), only for the prefix repair |

Each phase is written to `<run>/attempts/NNNN/<phase>.sh` and started detached in its own session
(`Popen(start_new_session=True)`, the `setsid` of the CLI; PGID = PID, recorded in `<run>/processes.json`), output in
`<phase>.log`. The driver polls it every `--poll` seconds, prints the `freeze_status.json` step verdicts as they
change, and on the deadline sends SIGTERM then SIGKILL to that process group only (docker: then `docker rm -f` of the
container it named, `freeze_docker_<run>_<pid>_aNNNN_<phase>`). SIGTERM to the driver does the same for the live
phase and writes the report (`interrupted`).

**Docker mode** (`docker run --rm --entrypoint /bin/bash <image> <phase.sh>`): `--device /dev/kfd --device /dev/dri
--group-add video --ipc=host --network=host --security-opt seccomp=unconfined`; bind mounts at identical paths for
the GEAK root in use (source repo, or the overlay once there is one), the model (read only), the eval dir (task and,
by default, the run dir), the run dir, the prune cache, the lock dir, the KF pack, `--framework-src` and `--mount`
paths (a path inside another mounted one is folded into it); `-w` the phase's cwd; the phase env with `-e`. The
driver may itself run in a container with the docker socket: the paths must be the host's (the task environment
mounts every path under its host name for this reason).

**GPU scheme** (both modes). Every device is visible and nothing restricts or remaps `HIP_VISIBLE_DEVICES`. The group
goes to the harness as `MK_TP_GROUPS=<group>` and `GPU_POOL=<leader>` (and `--tp-groups <group> --gpu-pool <leader>`
of init / from-kf). `gpu_lock.sh <leader>` leases the leader by its physical id and sets `HIP_VISIBLE_DEVICES`;
`tp_group_lock.py` widens the lease to the group on the lock files of `KERNEL_EXTRACT_LOCK_DIR`, which is bind-mounted
at the same path, so the leases serialize with every other user of the host's GPUs (`-e KERNEL_EXTRACT_LOCK_DIR`).
Remapping (a container with `HIP_VISIBLE_DEVICES=<group>`, ids `0..TP-1` inside) would make the recorded `tp_groups`
and the lock-file names disagree with the host's. When the driver runs in a container (`/.dockerenv`), `--docker`
refuses (`FREEZE_DOCKER_REFUSED:`, exit 2) unless the lock dir is given explicitly (`--lock-dir` or
`KERNEL_EXTRACT_LOCK_DIR`) and sits on a mount from the host (`/proc/self/mountinfo`: not the container's root
overlay, its own tmpfs such as `/dev/shm`, or `/proc` etc.). The default `/tmp/team_gpu_locks` is this container's
private `/tmp` while the sibling containers lock the host's, so the two never serialize. Use a dir under a
same-name mount (for example `/home/liuji/mk_glm53_mtp/gpu_locks`), and export the same `KERNEL_EXTRACT_LOCK_DIR` for
the in-place jobs of this container.

**Phase env**: `MK_TP_GROUPS`, `GPU_POOL`, `GPU_LOCK`, `KERNEL_EXTRACT_LOCK_DIR`, `MK_PRUNE_CACHE`,
`HF_HUB_OFFLINE` (default 1), `PYTHONDONTWRITEBYTECODE=1`, `MK_SYNTH_REF_TIMEOUT` when a timeout is configured, and the
`--pass-env` names that are set (default `MK_POOL_PARALLEL HF_HOME GEAK_GPU_POOL_WAIT MK_KEEP_RANK_LOGS`). The
freeze regime env goes through init / from-kf `--env` into the spec, not through the phase env.

## 3. Failure classification

`freeze_docker/signatures.json` (data, `freeze_docker.signatures/1`). A failed run phase is classified on the failed
step's own evidence first: its `freeze_status.json` detail and its `<eval_dir>/<step>_<kind>.out` rewritten in this
attempt. Only when nothing matches there is the whole evidence used (the failing phase's log tail, every failed step's
detail and every step output rewritten in the attempt). So a harmless `out of memory` / `weight_scale_inv` line of
vLLM's or of an earlier step cannot beat the failed step's real signature (`attempts[].classified_on` = `failed_step`
/ `phase`). Signatures are tried in `priority` order; the first match is the primary one (its action runs), every
match in the whole evidence is recorded. Each evidence regex lists both the interface tokens of
the A-fixes and the messages of a harness without them.

| id | owner | evidence (regex, abridged) | action | cap |
|---|---|---|---|---|
| `harness_capability` | harness | `FREEZE_DOCKER_UNSUPPORTED:` (the harness lacks an option the config needs) | code repair | 1 |
| `docker_error` | environment | `docker: Error response from daemon`, `Unable to find image` | give up | 0 |
| `disk_full` | environment | `No space left on device`, `inline_container.cc ... unexpected pos` | give up | 0 |
| `synth_ref_timeout` | config | `SYNTH_REF_TIMEOUT:`, `pool synth_ref: ... exceeded \d+s` | raise the timeout to max(limit x2 / x4 / x4, 3600 s, 2 x elapsed); rerun from `capture`, or from the later step that timed out (verify: rerun verify) | 3, then code |
| `layer_prefix` | config | `LAYER_PREFIX_UNRESOLVED:`, `layer weights do not match`, `weight_scale_inv` reported missing (`missing` / `KeyError` / `not found` / `unexpected` before it), `FREEZE_PREFLIGHT: ... "weights"` | infer the prefix, re-init with `--prefix`, rerun from `scaffold` | 2, then code |
| `oom_kv` | config | `out of memory`, `OutOfMemoryError`, `hipErrorOutOfMemory`, vLLM's KV-cache-too-small messages, `max-model-len ... larger than` | `--max-model-len` = max context + 8192; then `--gpu-memory-utilization` -0.05 (OOM) / +0.05 (KV too small); rerun from `capture` | 3 |
| `baseline_noise` | config | `BASELINE_NOISE_HINT:`, `BASELINE_NOISE max_rel_err ... is not well below tol`, `native run-to-run noise ... >`, `UT_HARNESS_INCOMPLETE`, `FREEZE_PREFLIGHT: ... "determinism"` | the determinism ladder (below); rerun from `scaffold` | 4, then code |
| `timing_contended` | environment | `timing contended`, `noisy GPU? rerun --from smoke` | retry the step (back-off 120 s) | 2 |
| `gpu_lock_timeout` | environment | `Failed to acquire GPU ... lock after`, `no free+idle GPU in pool`, `GPU_GROUP: FAIL` | retry (back-off 300 s) | 2 |
| `leg_timeout` | environment | `leg(...) under ... exceeded`, another rank pool's timeout | retry once, then code | 1 |
| `hip_fault` | harness | `Memory access fault`, `illegal memory access`, `HSA_STATUS_ERROR` | code repair | 2 |
| `unknown_interface` | harness | `UNKNOWN_INTERFACE` | code repair | 2 |
| `import_error` | harness | `ImportError`, `ModuleNotFoundError` | code repair | 2 |
| `argparse_error` | harness | `error: unrecognized arguments` | code repair | 1 |
| `rank_crash` | harness | `rank N exited RC` | code repair | 2 |
| `verify_fail` | harness | `FREEZE_VERIFY: FAIL` (after the specific ones) | code repair | 2 |
| `harness_traceback` | harness | `Traceback (most recent call last)` | code repair | 2 |
| `unclassified` | harness | (fallback) | code repair | 1 |

`python3 -m freeze_docker classify <log>` prints the verdict of a log, for checking a new signature.

## 4. Repairs

**Config level** (`owner: config`): a new configuration, then `init` / `from-kf` rewrites the spec and
`freeze_layer.py run --from STEP` resumes; the attempt records the config (env, serve flags, prefix, timeout, grid,
and the spec values init wrote, including `deploy_regime` when the harness keeps one).

- **Deployment regime vs freeze regime (direct arguments).** The serve flags and env the run starts from (after
  `--drop-flag` / `--serve-flag` and `--fault-inject`) are pinned as the deployment regime (`inputs.deploy_regime`,
  `attempts[].config.deploy_regime`); the repairs (ladder rungs, memory changes) only change the freeze regime handed
  to init. As soon as the two differ, init gets `--deploy-regime '{"serve_flags": [...], "env": {...}}'` (A3), so
  `freeze_spec.deploy_regime` stays the deployed one for land / A/B. An init without `--deploy-regime` would record the
  freeze regime there instead: that is `FREEZE_DOCKER_UNSUPPORTED` (`harness_capability`), never a silent loss. The KF
  path needs nothing: from-kf records the pack's deploy regime itself.

- **synth_ref timeout.** The new timeout goes to the phase env (`MK_SYNTH_REF_TIMEOUT`, read by every caller after
  A1, above `meta.synth_ref_timeout`) and to `--synth-ref-timeout` when init / from-kf has it. The new value is
  `max(limit x factor, 3600 s, 2 x elapsed)` (factors 2, 4, 4): a start from a tiny limit (the B5 fault,
  `--fault-timeout 30`) goes straight to the 3600 s default on the first raise (a GLM-5.3 capture takes about an
  hour), and only then multiplies. A timeout in `capture` reruns from `capture`; one in a later step (`generate`,
  `smoke`, `controls` run synth_ref too) resumes at that step with the run + verify phases only (the env value wins
  over meta at run time, so no re-init / re-scaffold and no second capture). When the timeout
  message names another limit than the configured one, the harness does not honor the knob (a harness without A1:
  `synth_ref.build` fixed at 3600 s): that is a code repair, not another raise.
- **Prefix.** The `infer_prefix` phase (in the image, so vLLM's mapper is the deployed one) asks, in order: the
  harness's own inference (A2; a `freeze_layer` function named `infer_layer_prefix` / `infer_prefix` /
  `infer_served_prefix` / `served_layer_prefix` / `resolve_layer_prefix`), else the checkpoint's weight names
  (`model.safetensors.index.json`, else the safetensors headers: exactly one `<p>.layers.<index>` prefix, else
  ambiguous) mapped by the architecture class's `hf_to_vllm_mapper` (vLLM's `ModelRegistry`), else, without vLLM, a
  built-in map of the common wrapper prefixes (`model.language_model.` → `language_model.model.`). GLM-5.3-Flash:
  checkpoint `model.language_model.layers.4` → served `language_model.model.layers.4`. The layer index is the one
  in the spec this attempt wrote (`spec.index`), else `--index`, else the KF pack's `meta.json` (a KF run needs no
  `--index`); "the one in use" is the spec's prefix, else `--prefix`, else `model.layers.<that index>`. An inferred
  prefix equal to the one in use, or no answer, escalates to a code repair.
- **Determinism ladder** (BASELINE_NOISE, UT_HARNESS_INCOMPLETE, determinism preflight), one rung per attempt, in
  the order the user specified, skipping rungs the config / spec already has, and recording the BASELINE_NOISE each
  attempt measured (`attempts[].baseline_noise`; the noise before each rung is also in the repair detail; an attempt
  that stops in the capture preflight records the preflight's `max_rel_err` -- on byte-identical inputs, else on
  differing ones -- since the smoke never ran):
  1. `VLLM_ROCM_USE_AITER_MOE=0`,
  2. `VLLM_ROCM_USE_AITER_LINEAR=0`,
  3. `--no-enable-prefix-caching` (an `--enable-prefix-caching` goes),
  4. `MK_SORTED_MOE_TOPK=1`, MoE layers only (the kind / target names MoE or the config has expert counts); the
     detail says whether the top-k-order symptom (noise below tol, ulp level) was seen.

  The rungs are per framework (`spec.framework.name`, else `--framework`, else vllm): rungs 1-4 are vLLM's (the
  `VLLM_ROCM_USE_AITER_*` variables, `--no-enable-prefix-caching` and the `cases_vllm` top-k sort mean nothing to
  SGLang); an SGLang freeze gets `--disable-radix-cache` and then escalates.
- **Memory.** The max length down to the largest context + 8192 first, then the memory fraction (vLLM:
  `--max-model-len`, `--gpu-memory-utilization`; SGLang: `--context-length`, `--mem-fraction-static`; the table's
  `knobs`). A framework without knobs gives up with that reason instead of adding flags it does not know.
- **from-kf.** Overrides need from-kf's `--env` / `--drop-flag` / `--serve-flag` / `--widths` / `--contexts` (A3);
  freeze_docker reads which options the harness has (`HarnessCaps`, from the source) and, without them, reports
  `FREEZE_DOCKER_UNSUPPORTED:` (signature `harness_capability`, a code repair) instead of editing the spec.

**Retry** (`owner: environment`, retry actions): the same config, `run --from <failed step>` (or verify again).

**Code level** (`owner: harness`, or a config signature past its cap with `escalate: code_repair`):

1. The overlay `<run>/geak_overlay` is built once: `copy` (default) = `git archive HEAD` of the source, extracted,
   with a private `git init` + base commit (nothing is written to the source's `.git`; uncommitted changes of the
   source are not in it); `worktree` = `git worktree add --detach` (adds a worktree entry to the source's `.git`).
   From then on every phase runs the overlay's harness (and docker mounts it).
2. The patch library first: every `*.patch` indexed under the signature (and whose optional evidence regex matches)
   that `git apply --check`s in the overlay is applied, one per repair.
3. Else the agent hook, when configured (`--agent-cmd` / `FREEZE_DOCKER_AGENT_CMD`; off by default): the command
   runs through `bash -c`, cwd = the overlay, in its own process group, killed after `--agent-timeout`, with the
   prompt on stdin and in `FREEZE_DOCKER_PROMPT_FILE` (`FREEZE_DOCKER_OVERLAY`, `FREEZE_DOCKER_SIGNATURE`,
   `FREEZE_DOCKER_TASK` set). The prompt names the signature, the failed phase / step, the evidence excerpt, the
   overlay, the logs and the earlier repairs, and the rules (fix the harness in the overlay only, no relaxed checks,
   keep the CPU tests passing). Example: `--agent-cmd 'claude -p --permission-mode acceptEdits'`.
4. The overlay's change is staged, saved as `<run>/harness_patches/NNNN-<signature>.patch` (paths relative to the repo
   root) and committed in the overlay (so the next patch is incremental), and `patches.json` gets an entry. The
   freeze reruns from `scaffold` (re-vendors the patched harness). No change = the repair failed (give up).

**Caps.** `max_attempts` config / retry repairs per signature (table), `--max-code-repairs` code repairs per
signature, `--max-attempts` attempts in all, `--timeout-hours` overall. Past a cap the signature escalates
(`escalate`) or the run ends `failed`.

## 5. Outputs

```text
<run>/
  freeze_docker_report.json     every attempt + the final verdict
  processes.json                pid / pgid / container of every phase started
  attempts/NNNN/<phase>.sh|.log the phase scripts and their output; prefix.json of the prefix inference
  geak_overlay/                 only after a code repair
  harness_patches/              NNNN-<signature>.patch + patches.json
  agent/                        the agent hook's prompts and logs
```

`freeze_docker_report.json` (`freeze_docker.report/1`): `mode`, `image`, `source_repo`, `task`, `inputs` (the start
config), `fault_inject`, `limits`, `code_repair`, `overlay`, `patches`, and per attempt `n`, `started`, `mode`,
`geak_root`, `from_step`, `config` (env, serve flags or flag ops, prefix, synth_ref timeout, grid, deterministic, and
`spec`: the values init / from-kf wrote), `phases` (argv, log, pid / pgid / container, rc, seconds, timed_out),
`freeze_status` (step → ok), `failed_phase`, `failed_step`, `baseline_noise`, `frozen`, `freeze_verify`
(`PASS` / `FAIL` / null) and `verify_line`, `signatures` (all matches), `signature` (primary), `owner`, `evidence`
(excerpt), `prefix_inference`, `agent`, `repair` (`level` config / retry / prefix / code / none, `action`, `detail`,
`rung`, `from_step`, `phases`, `reason`, `escalated`), `outcome`. `final`: `status` (`frozen_verified` / `failed` /
`timeout` / `interrupted`), `reason`, `frozen`, `freeze_verify`, `baseline_noise` per attempt, `patches`.

`harness_patches/patches.json` (`freeze_docker.patches/1`): `source_repo`, `source_head`, `overlay`, and per patch
`id`, `file`, `signature`, `source` (`patch_lib:<file>` / `agent`), `attempt`, `evidence`, `changed_files`, `created`,
`verification` (`pending` until a later attempt settles it: `passed` when the freeze verified, or when a later attempt
failed with another signature *after* getting past the phase / step where the patched failure happened, so the
patched code ran; `failed` when the same signature comes back; an attempt that stopped earlier, such as an
unsupported spec, a GPU lease or docker error, or an earlier step, leaves it `pending`). To take the patches into the branch, review them, then in the source repo:
`git apply --check <run>/harness_patches/0*.patch && git apply <run>/harness_patches/0*.patch`, run the tests, and
commit by hand.

## 6. Patch library

`--patch-lib DIR`: `*.patch` files (repo-root relative, `git apply`-able) with an index, one of:
`index.json` = `{"patches": [{"file", "signatures": ["<id>", ...], "evidence": "<optional regex>", "description"}]}`;
the `patches.json` of an earlier run's `harness_patches/` (so one run's verified patches seed the next); or, with
neither, the file name `NNNN-<signature>.patch` / `<signature>__<anything>.patch`. The shipped
`freeze_docker/patch_lib/` is empty: a patch reviewed into the branch is not needed there. Code repair is on only when
the library has an entry or an agent command is given.

## 7. Acceptance recipe: fault injection (GUIDE B5)

`--fault-inject` (`freeze_docker/fault.py`) starts from the three failures the GUIDE reports, so the run has to find
and fix each:

1. the deployment regime: `VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1 VLLM_ROCM_USE_AITER_LINEAR=1`, no
   `MK_SORTED_MOE_TOPK`, `--enable-prefix-caching`, no `--deterministic` → the BASELINE_NOISE ladder;
2. the prefix, `--fault-prefix` (default `empty`): `empty` = no `--prefix`, as GUIDE B5 specifies (a harness without
   A2 falls back to `model.layers.<index>` and the capture fails on the weights; a harness with A2 infers the prefix
   itself, or stops with `LAYER_PREFIX_UNRESOLVED:`); `default` = `--prefix model.layers.<index>` passed explicitly,
   so a harness with A2 inference still builds the layer under the wrong name → the prefix repair;
3. `--fault-timeout` (default 30 s) as the synth_ref timeout → the timeout raise (needs A1: without it the harness
   ignores the knob and the attempt escalates to a code repair).

With a small grid it is quick:

```bash
cd $GEAK/kernel_workflow/layer
python3 -m freeze_docker run --docker --model $MODEL --gpus 4+5+6+7 \
  --task /home/liuji/mk_glm53_mtp/eval/fi/layers/GLM-5.3-Flash_kda_moe_tp4_task \
  --kind kda_moe --target vllm.models.glm5next.common.model:Glm5NextDecoderLayer --index 4 \
  --layer-indices 4,5,6,8,9,10,12,13,14,16,17,18,20,21,22,24,25,26,28,29,30,32,33,34,36,37,38,40,41,42 \
  --contexts 1024,20480 --widths 1 --framework vllm --prune-cache $MK_PRUNE_CACHE \
  --lock-dir <host lock dir> --fault-inject --fault-timeout 30 \
  -- --tensor-parallel-size 4 --max-model-len 28672
python3 -m freeze_docker report /home/liuji/mk_glm53_mtp/eval/fi/freeze_docker/GLM-5.3-Flash_kda_moe_tp4_task
```

Expected attempt sequence (the order the failures surface in; the CPU test `tests/test_freeze_docker_exec.py`
replays it on a fake harness): `layer_prefix` (capture) → prefix inferred → `synth_ref_timeout` (30 s → 3600 s, the
default a capture fits in) → `baseline_noise` rungs `aiter_moe_off`, `aiter_linear_off`, `no_prefix_caching`, `sorted_moe_topk`
(BASELINE_NOISE recorded per attempt) → `FREEZE_VERIFY: PASS`. A harness without the A-fixes may also show
`harness_capability` / a timeout escalation; with a patch library or an agent hook those become code repairs, whose
patches land in `harness_patches/`.

Without `--fault-inject`, the same faults by hand: `--env VLLM_ROCM_USE_AITER=1 --env VLLM_ROCM_USE_AITER_MOE=1
--env VLLM_ROCM_USE_AITER_LINEAR=1 --prefix model.layers.4 --synth-ref-timeout 30 -- ... --enable-prefix-caching`.

## 8. Tests

CPU only: `tests/test_freeze_docker_signatures.py` (the table against log excerpts of the GLM-5.3 run and the new
tokens), `tests/test_freeze_docker_repair.py` (repair selection, ladder order, caps, commands, flags, fault
injection), `tests/test_freeze_docker_patches.py` (overlay, patch records, `git apply --check` in a clean clone,
library, agent hook), `tests/test_freeze_docker_exec.py` (docker / in-place commands, dry run, prefix inference, the
whole loop on a fake harness: the fault-injected start to `FREEZE_VERIFY: PASS`, a library code repair, the caps,
the report). The loop tests set `FREEZE_DOCKER_NO_VLLM=1` so the prefix inference never imports vLLM.

## 9. Troubleshooting: host faults no repair fixes

### 9.1 `SYNTH_REF_TIMEOUT` with one rank that never gets ready (amdgpu-dkms 6.19.13)

- **Symptom.** The capture preflight (or any later synth_ref build) ends with `SYNTH_REF_TIMEOUT: ... pool
  synth_ref: setup exceeded <limit>s`, and the rank list at the end of that message shows one rank alone not done
  while the others were ready within minutes, e.g. `; done: rank 1 after 118 s, rank 2 after 121 s, rank 3 after
  119 s; not done: rank 0 (log 5310 bytes, last written 2 s ago)`. Raising the timeout (the `synth_ref_timeout`
  repair above) does not help: seen on a Qwen3.8 QSA layer, TP 4, the slow rank needed about 85 minutes for the
  weights the other ranks loaded in two.
- **Cause.** A host driver fault, not the harness and not that card: with amdgpu-dkms 6.19.13, a HIP copy from
  pageable host memory whose first page the CPU has already read (mapped read-only) pins that page, the pin takes a
  copy-on-write fault, and the driver's HMM retry then spins to its 1 s timeout before the copy goes through. The
  rank whose weight slice starts at the first byte of each tensor (rank 0) pays that second on every per-expert
  copy (5120 of them on that checkpoint).
- **Workaround.** Export `GPU_PINNED_MIN_XFER_SIZE=128` (a HIP runtime variable, in MiB) in the shell that starts
  the freeze / the workflow; every rank inherits it. Copies below that size then go through HIP's own staging
  buffer and nothing of the host mapping is pinned; the bytes on the GPU are the same. With it the same preflight
  passed in 307.7 s (two builds, 156.0 s and 151.7 s, `max_rel_err` 0.0 on identical inputs), and in 301.7 s in
  the freeze run after it.
- **Scope.** Verified on one 8 x MI300X host with amdgpu-dkms 6.19.13 only. It is a workaround for that driver
  fault, so GEAK does not set it by default and it does not belong in `freeze_spec.json`'s `env` (the frozen deploy
  regime); the fix proper is a driver without the fault.
