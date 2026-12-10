# Layer UT (L4: one decoder layer, one monokernel)

A `level=L4` task freezes one decoder layer kind of a served model into a multi-rank
**layer task dir**. The native layer of the installed framework is both the correctness
oracle and the timing denominator, run on all TP ranks under the deployed graph regime.
Everything later (Contract, stages, Fuse, Optimize, the reported speedup) is judged by
this UT, so a UT that passes a wrong kernel makes every later number fake.

This path differs from the per-kernel steps of [SKILL](../SKILL.md):

- The candidate is new code bound by rebinding the layer class
  (`meta.candidate_bind.kind = rebind`), not extracted native source:
  `source_delivery_required=false`.
- Inputs come from the **in-process truncated model** (UT-lite with prefix input:
  `ut_mode=lite`, `input_source=prefix`). The checkpoint is pruned to layers `0..L`,
  the manifest's seeded token streams run through the prefix layers, layer `L` prefills
  its own KV history and its decode steps are recorded live. No server is launched and
  no activation or weight dump is written; every harness leg rebuilds the layer from the
  pruned checkpoint in memory.
- vLLM is the reference framework. **SGLang is experimental**: its reproducibility gate is
  marginal (a ratio of 1.06 against the 1.05 band in 3 of 5 runs). Report it with that
  caveat; never widen the band to pass.
- Dump mode and server capture are not part of this tree. The scripts refuse any other
  `--ut-mode` / `--input-source` and any task whose `meta.ut_mode` is not `lite`;
  those modes live in the development tree.

All tools are under `kernel_workflow/layer/scripts` and each has `--help`:

```bash
GEAK=/absolute/path/to/GEAK
MK_SCRIPTS=$GEAK/kernel_workflow/layer/scripts
GPU_LOCK=$GEAK/kernel_workflow/scripts/gpu_lock.sh
TP_GROUP_LOCK=$MK_SCRIPTS/tp_group_lock.py
export MK_TP_GROUPS=0+1+2+3          # this run's TP group(s), comma between groups
GPU_POOL=0                           # the group leaders, comma list
export MK_PRUNE_CACHE=/path/to/pruned_checkpoint_cache   # reused across runs
```

## GPU discipline

Every GPU command runs under `gpu_lock.sh`, and anything that needs the whole TP group
widens the lease with `tp_group_lock.py`, which takes the other members' locks in the
same lock directory (`/tmp/team_gpu_locks` or `KERNEL_EXTRACT_LOCK_DIR`):

```bash
bash $GPU_LOCK $GPU_POOL python3 $TP_GROUP_LOCK --tp $TP -- <multi-rank command>
```

The task's `unittest.py`, `synth_ref.py` and `verify_freeze.py` widen by themselves (they
read `meta.tp_groups` or `MK_TP_GROUPS`), so they need only `bash $GPU_LOCK $GPU_POOL ...`.
`freeze_layer.py run` locks each of its GPU steps itself; do not wrap it. Never choose GPU
ids yourself and never run GPU work outside these wrappers. When the pool is already a
whole leased group (multi-GPU `UT_MR` lanes), `tp_group_lock` lets the command through.

## 1. Declare the boundary

One task per **layer kind**: the layer indices whose forward runs the same code path with
the same shapes (attention type and window, MoE vs dense, per-layer special cases).
`freeze_plan.py` drafts the kinds from the config (step 2); check the draft against the
model source, because a code path the config does not show splits a kind. The
representative index is the kind's smallest index other than 0 (layer 0 gets
`residual=None` and runs another branch); layer 0 is a kind of its own or stays native.
A Mamba-style state cache (a linear-attention layer: a `MambaBase` module whose `kv_cache`
is a tuple of state tensors) counts as the layer's KV cache and is frozen like one; deploy
such a hybrid model with `--no-enable-prefix-caching` for the freeze
(`kernel_workflow/layer/docs/framework_versions.md`). A layer kind with no cache of either
sort cannot be frozen on this path: report it as a blocker.

The task binds `meta.target_callable = <module>:<LayerClass>.forward` by rebinding the
class to a subclass `Mk<LayerClass>` in `kernel_src/mk_adapter.py`. Prove that this class
is the one the deployment calls: `$SHARED_TOOLS/seam_trace.py` markers on the profile's
diagnostic traces, or the KF pack's `live_call_path`. A class name alone is not proof.
Record one entry per kind in `task_plan.json`; the task dir is
`$EVAL_DIR/layers/<model>_<kind>_tp<TP>_task` (the driver writes its logs to the task's
grandparent, `$EVAL_DIR`).

## 2. Build the UT

The input is one of three; all end in the task's `freeze_spec.json`.

**Direct arguments.** Resolve the deployed serve flags and environment once, then:

```bash
python3 $MK_SCRIPTS/freeze_plan.py --model $MODEL --exp-root $EXP_ROOT --tp $TP \
  --gpu-lock $GPU_LOCK --gpu-pool $GPU_POOL [--framework vllm|sglang] [--framework-src $SRC] \
  [--image-digest $DIGEST] [--expected-gfx gfx942] --env VLLM_ROCM_USE_AITER=1 ... \
  -- <deployed serve flags>
```

It probes the device under the lock, records the installed framework identity, creates
the run dir and writes `<eval_dir>/plan_draft.json` (`deploy {serve_flags, env,
unknown_flags}`, `layer_class`, `draft_kinds`). An unknown flag is a typo unless it belongs
to the API server. Then, per kind:

```bash
python3 $MK_SCRIPTS/freeze_layer.py init --task $TASK --ut-mode lite --kind $KIND \
  --target <module>:<LayerClass> --index $INDEX --layer-indices 1,2,3 --model $MODEL \
  --tp $TP --tp-groups $MK_TP_GROUPS --gpu-pool $GPU_POOL --gpu-lock $GPU_LOCK \
  --contexts 1024,20480,131072 --widths 1 [--prefix <module prefix>] [--framework sglang] \
  [--framework-info '<plan_draft framework json>'] [--gfx gfx942] [--workload weights.json] \
  [--tokens text|random_ids] [--compress-ratios 4,128] [--synth-ref-timeout S] [--deterministic] [--no-preflight] \
  --env K=V ... -- <deployed serve flags>
```

`--tokens text` (default) feeds one continuous stream of built-in text, sentence order
shuffled per round; `--compress-ratios` adds a correctness-only compress-edge case for
layers with compressed KV. `--prefix` is the layer's served module prefix (e.g. `language_model.model.layers.<index>`).
It matters when the checkpoint's quantization config lists modules to skip
(`modules_to_not_convert` / `ignored_layers`): vLLM matches those names against the module's
full name, so under another prefix a fused module whose parts are skipped is built quantized
and the `capture` step fails with `layer weights do not match: missing=[... weight_scale_inv]`.
Without `--prefix`, `init` (and `from-kf`) resolves it once and writes it into the spec
(`prefix`, `prefix_source`, `prefix_evidence`), so `capture` and `generate` use the same one
(`scripts/served_prefix.py`):

- vLLM: the checkpoint's weight names of layer `<index>` (`model.safetensors.index.json`,
  else the safetensors headers; MTP and encoder towers skipped) through the architecture
  class's `hf_to_vllm_mapper` (config.json `architectures` -> vLLM's registry, looked up in a
  child process with no GPU visible, timeout `MK_PREFIX_ARCH_TIMEOUT` s, default 600; the
  WeightsMapper rules regex, substr, prefix, suffix), cut at `layers.<index>`
  (`packed_modules_mapping` only renames leaves). GLM-5.3-Flash: checkpoint
  `model.language_model.layers.4` -> `language_model.model.layers.4`. An architecture without
  a mapper keeps the checkpoint names; without an importable architecture class only the
  plain `model.layers.<index>` is accepted.
- SGLang (no generic name mapper): its models build `model.layers.<index>` and rename the
  checkpoint names in `load_weights`, so that default is kept (`prefix_source: sglang_default`);
  a wrapped checkpoint name (`model.language_model.layers.<index>`) is named in
  `prefix_evidence` as unverified. Pass `--prefix` when the served model builds the layer elsewhere.
- `from-kf`: a module path the pack names (`meta` or `meta.live_call_path` key `layer_prefix`,
  `module_prefix`, `module_path` or `prefix`; `{index}` substituted, another layer's index
  moved to `--index`) wins over the inference (`prefix_source: kf_pack`); `--prefix` wins
  over both.

No silent fallback (vLLM): when it cannot be inferred (wrapped names and no mapper, several
candidate prefixes, a mapper that drops the layer) `init` fails with `LAYER_PREFIX_UNRESOLVED: <why>;
pass ... --prefix`. A checkpoint whose weight names cannot be read at `init` leaves
`prefix: ""` (`prefix_source: unresolved`) and `capture` infers again and fails the same way.
What the capture records is the served model's own name for the layer: the capture vehicle's
constructor prefix (`facts/prefix_rank<r>.json` `prefix`, read off its KV-cache registry names)
and, for a multi-cache layer, the recorded KV cache names. The lite replay
(`cases_vllm.LayerEnv.build`) refuses to rebuild a single-cache layer under another prefix than
the vehicle's (`LAYER_PREFIX_UNRESOLVED: ... --prefix <vehicle prefix>`; a multi-cache layer is
rebuilt under its recorded cache names anyway). `generate` writes cases.py with the recorded
prefix when there is one (a note says when it replaces the spec's inferred prefix); an explicit
`--prefix` wins. A `layer weights do not match` whose names are quantization scales
adds a hint to check the prefix.

**Freeze regime and deployment regime (A3).** The native layer is the oracle, so the freeze
must run it deterministically (`BASELINE_NOISE` at most `tol / 10`). A deployment tuned for speed
often is not: on ROCm vLLM the AITER MoE / linear kernels accumulate atomically, and prefix caching
on a hybrid model copies states the prefix engine does not model (GLM-5.3-Flash: BASELINE_NOISE
60.99 against tol 0.02). The spec therefore keeps two regimes: the **freeze regime** (top-level
`serve_flags` / `env`, parsed into `meta.regime`; every UT leg runs it) and the **deployment
regime** (`deploy_regime = {"serve_flags": [...], "env": {...}}`, always written, equal to the
freeze regime when nothing overrides it; copied to `meta.deploy_regime`, the handback's
`handback.json`, and `kf.deploy_regime` for from-kf). The land / serving A/B runs the installed
kernel under the deployment regime (`kernel_workflow/layer/docs/handback.md`). `init --deterministic`
(and `from-kf --deterministic`) freezes under the known deterministic regime of the framework, the
model's architecture (`config.json`) and the gfx (`--gfx` / the pack's `meta.gfx`, else `device.gfx` of
`<eval_dir>/plan_draft.json` written by `freeze_plan.py`; a feature suffix such as `gfx942:sramecc+:xnack-`
is ignored; no gfx at all is an error) (`kernel_workflow/layer/knowledge/deterministic_regimes.json`;
GLM-5.3-Flash `Glm5NextForConditionalGeneration` on gfx942, verified: `VLLM_ROCM_USE_AITER_MOE=0`,
`VLLM_ROCM_USE_AITER_LINEAR=0`, `MK_SORTED_MOE_TOPK=1`, `--no-enable-prefix-caching`; other vLLM
models on gfx9 get the same as an unverified generic entry, with a warning; no entry is an error)
applied to the deployed flags / env given, which stay the deployment regime. It is an explicit switch,
not the default: without it a spec is what it always was (from-kf passes the pack's regime through),
and turning AITER off changes the native the speedup is measured against. Every override applied is
recorded in `freeze_spec.json` `freeze_overrides` (`[{source: pack | deterministic | cli, env,
drop_env, drop_flags, serve_flags, + key / verified / evidence of a table entry}]`, absent without
one) and in `meta.freeze_overrides`. `init --deploy-regime '<json>'` gives the deployment regime when
the flags passed are already the freeze regime. Never hand-edit `freeze_spec.json`: rerun
`init` / `from-kf` with the options.

**Speculative decode (MTP, `target_verify`).** In an MTP / spec-decode deployment the layer's decode steps are
verify batches: R requests x q = k + 1 tokens (the bonus token + k drafts), Mamba-style state caches with 1 + k state
slots per request. `init --spec-k K --verify-reqs 1,2,4` (vLLM only) adds `target_verify` cases: sig
`w<T>_ctx<C>_q<Q>` with T = R x q tokens (decode sigs `w<R>_ctx<C>` are unchanged, the timing regexes match both),
manifest fields `reqs`, `q` and `accept` (a seeded acceptance schedule: per step and request the accepted drafts
a in [0, k], every request takes both 0 and k). `--widths` is refused with `--spec-k`, and vLLM serve flags with a
`--speculative-config` are refused without `--spec-k`: in that deployment a decode row is a spec row
(`num_decode_draft_tokens` 0, the previous accepted offset applied), not the plain decode batch the layer UT builds,
so a spec task holds target_verify cases only. The serve flags must carry the deployment's `--speculative-config '{"method":"mtp","num_speculative_tokens":K}'`
(init checks the k), so the prefix vehicle and every leg build their VllmConfig with it (reorder threshold, KDA conv
state of 3 + k rows, spec blocks). The vehicle runs layers 0..L in genuine verify mode: per request the stream's next
q tokens with the drafts after the accepted prefix replaced by seeded random ids, `num_accepted_tokens` 1 at the
first step then a_{t-1} + 1, the next step a_t + 1 tokens later; the Mamba builders get `num_accepted_tokens` /
`num_decode_draft_tokens_cpu` as the worker's model state passes them. The recorder keeps the pre-write pages of all
q state columns of every request plus the spec inputs (`extra.spec_decode`); the replay rebuilds the same metadata
(each verify state row followed by an unused block, so rows are not one contiguous run), the sequence check runs
consecutive verify steps of the sig with the most requests, and the KV-write check runs fresh verify steps of that
batch (request i accepted (t-1+i) % q + 1) comparing every state column and the conv rows. The graph replay captures
the step with the most distinct accepted counts on the server's capture build (accepted placeholder q) and, before
each replay, rewrites the captured metadata in place with a fresh build (the server's persistent FULL-graph buffers),
rotating through the accepted vectors of every step of that sig (case sigs `..._acc<a0-a1-..>`). `meta.verify` = {k, q, reqs, decode_widths}; `meta.widths` are
the TOKEN widths of every case. Add hand controls for the verify-only paths (e.g. a recurrence that writes only the
last token's state, an initial state read from column 0 instead of num_accepted - 1, a conv window at offset 0).
A KF pack's `target_verify` cases are kept by from-kf when the pack is vLLM, its serve flags carry
`--speculative-config` (k; `regime.speculative.num_speculative_tokens` must agree) and the case width is a multiple
of k + 1: they become `--spec-k k --verify-reqs <width / (k + 1)>` and workload sigs `w<T>_ctx<C>_q<k+1>`
(`kf.verify`); `draft` (the MTP module's own layer), `prefill_chunk` and the pack's `decode` cases (spec rows,
above) are excluded with their reasons; a spec pack without such a verify case is refused. The Contract stage path
(`stage_gate` / `stage_cases`) builds decode rows only and still refuses a target_verify task.

**KF L4 info pack.** `from-kf` writes the same spec `init` writes, plus the pack's facts
under `kf` (regime, weighted cases, `target_callable`, `required_gpu_count`,
`layer_variants`, `live_call_path`). Without `--workload`, the pack's `cases[].weight`
(summed per `w<width>_ctx<context>`) is written to `<dir of --out>/kf_workload.json`
(`{"weights": ..., "evidence": "<pack>/meta.json cases[].weight"}`) and becomes the task's
workload; an explicit `--workload` wins. Decode only (but see target_verify below): the layer UT builds decode batches
(`ForwardMode.DECODE` / `max_query_len=1`), so cases whose `step_type` is not absent, empty or
`decode` (`prefill_chunk`, `target_verify`, `draft`) are not frozen. They go to
`kf.excluded_cases` (`sig, step_type, width, context, weight, reason`) with
`kf.excluded_step_types` and `kf.excluded_weight`; `--widths` / `--contexts` narrow to the
decode cases' (meta order; the pack's lists stay in `kf.pack_widths` /
`kf.pack_context_buckets`), and `kf_workload.json` holds the decode weights normalized to sum 1
(+ `normalization`, `excluded_step_types`, `excluded_weight`; nothing is moved to another
phase). The narrowed grid is a cross product, so some cells may have no decode weight. A pack
with cases but no decode case is refused. A pack with no other step type gives exactly the old
output. The handback refuses each excluded step type (`docs/handback.md` §4); `run/ut_result.json`
and the gate reports carry `excluded_step_types` (informational). It replaces `init`:

```bash
python3 $MK_SCRIPTS/freeze_plan.py from-kf <pack> --tp-groups $MK_TP_GROUPS \
  --gpu-pool $GPU_POOL --gpu-lock $GPU_LOCK [--variant V] [--kind K] [--index N] \
  [--model $MODEL] [--synth-ref-timeout S] [--deterministic] [--env K=V ...] [--drop-env K ...] [--drop-flag FLAG ...] \
  [--serve-flag FLAG[=VALUE] ...] [--widths 1,2] [--contexts 1024,20480] [--no-preflight] \
  --out $TASK/freeze_spec.json
```

The pack's `meta.regime` is the deployment regime (`kf.regime` keeps it as given). The freeze
regime is that with, in order: the pack's own `meta.regime.freeze_overrides` (`{"env": {K: V},
"drop_env": [K], "drop_flags": [FLAG], "serve_flags": ["FLAG" | "FLAG=VALUE"]}`, every key optional),
then `--deterministic`, then the explicit `--env K=V` (set / override), `--drop-env K`,
`--drop-flag FLAG` (removes the flag and its value, any form) and `--serve-flag FLAG[=VALUE]`
(adds a switch, or replaces the flag's value in place; `--no-X` and `--X` replace each other).
`--drop-flag` / `--serve-flag` take a serve flag as their value (`--drop-flag --enable-prefix-caching`).
`--widths` / `--contexts` replace the pack's grid (after the decode split); the cases outside it
leave the workload (`kf.grid_override` = new and old lists, `dropped_cases`, `dropped_weight`,
`missing_points`, `weighting`). When every grid point has a kept pack case, the kept weights are
normalized to sum 1 (`weighting: "pack"`). When a grid point has none (a context the pack never
measured, e.g. freezing 1024 / 20480 / 131072 from a pack measured at 184521 / 219418 / 289712),
the pack's weights do not describe the grid: the workload is uniform over the grid's points
(`weighting: "uniform"` + `why`, a `WARNING` on stderr; pass `--workload` to weight it yourself),
never a weight 0 for a captured and timed point nor a silent default. `kf_workload.json`
`normalization` names the decode split and the grid, and carries `grid_override`. With none of these options the spec is exactly what
it was before, plus `deploy_regime` / `kf.deploy_regime`.

**`profile_handoff.json`.** No converter: derive the `init` arguments by hand. Model,
serve flags, environment and TP come from the workflow inputs (`MODEL_PATH`,
`CURRENT_FLAGS`, `CURRENT_ENV`, `SERVING_TP`); run the direct `freeze_plan.py` for
identity and draft kinds. Take `--widths` and `--contexts` from the decode-phase shapes of
the handoff's ranking rows so the buckets cover the observed decode mass, and write the
observed weights as `{"weights": {"w1_ctx1024": 0.6, ...}, "evidence": "<handoff path>"}`
for `--workload` (sigs are `w<width>_ctx<ctx>`). Say in the report which mass the buckets
leave out. Never hand-edit `freeze_spec.json`; rerun `init`.

**Run the driver**, detached, and poll `$TASK/freeze_status.json` in bounded loops:

```bash
cd $TASK && setsid nohup python3 $MK_SCRIPTS/freeze_layer.py run --task $TASK \
  > $EVAL_DIR/freeze_$KIND.out 2>&1 < /dev/null &
```

`FREEZE_LAYER: DONE` means every step passed. A failed step stops with its reason and the
tail of `$EVAL_DIR/<step>_<kind>.out`; fix the cause and rerun the same command (passed
steps are kept; `--from STEP` reruns STEP and every later step. `--only STEP` reruns just
that step and clears the status of every later step without running it, so the task is not
frozen again (`FREEZE_LAYER: PARTIAL`, `run/RETURN.json` / `run/ut_result.json` removed)
until a `--from` run finishes; use `--only` for diagnosis only). The build steps:

- `scaffold`: vendors the harness (`harness_lib`, `leg_runner`, `overlay_setup` unchanged
  from e2e, `mp_harness`, `tp_group_lock`, `layer_capture`, `cases_vllm`, the lite
  generators; SGLang adds `cases_sglang`, `layer_capture_sglang`, `prefix_live_sglang`),
  the `unittest.py` shim, the stub adapter (subclass calling `super().forward`) and
  `baseline_ref/`.
- `capture` (historical name; it is the prefix generation, no server): prunes the
  checkpoint (`prune_checkpoint.py`, cached under `MK_PRUNE_CACHE`, pinned shard by shard
  in `facts/checkpoint.json`), writes `meta.json`, `cases.py` and `ut_manifest.json`, runs
  the **preflight** (A4, below), then runs `synth_ref.py build` under the lock to record the live reference into `cache/`
  (not pinned, regenerable). One generation has a timeout (`synth_ref.resolve_timeout`, the
  same for `capture`, `mp_harness` and `verify_freeze`): `synth_ref.py build --timeout S` >
  `MK_SYNTH_REF_TIMEOUT=S` > `meta.synth_ref_timeout` (`init` / `from-kf
  --synth-ref-timeout S`) > an estimate. The estimate follows what the build does (one
  setup, then per manifest case x seed a prefill of width x ctx tokens through layers
  0..L and the decode steps): `2 x (600 + sum(30 + 2 x steps + 5e-5 x (L+1) x width x
  ctx x (1 + ctx/131072)))` s (SGLang: L+2 layers, its cut keeps layer L+1), never below 3600 (GLM-5.3-Flash layer 4, w1 x
  1024/20480/131072, built in 95 s: 3600; widths 6/12/18 x ctx 184521-289712: about
  10.4 h). An explicit value or the env var has no floor. A generation that runs out
  fails with one line, which the `capture` step puts first in its failure:
  `SYNTH_REF_TIMEOUT: elapsed E s, limit L s (source: ...) ... Raise it: export
  MK_SYNTH_REF_TIMEOUT=... or ... --synth-ref-timeout S` (an exported value also wins
  over a `MK_SYNTH_REF_TIMEOUT` in the spec's `env`; when the source is an explicit
  `--timeout`, the line says to rerun with a larger `--timeout` instead); raise it and rerun
  `--from capture`. `verify_freeze` builds twice more (the reproducibility check), each
  with the same limit.
- The capture **preflight** (`freeze_preflight.py`, a few minutes before a build of up to two
  hours) builds the reference of a reduced copy of the task (the shortest context at the
  smallest width, one seed, 2 decode steps) twice, in two native processes: the first build is a
  weight-load dry run of layer `<index>` from the pruned checkpoint (a wrong `--prefix` /
  quantized-module mismatch, `layer weights do not match ... weight_scale_inv`), the comparison of
  the two references catches a nondeterministic native layer, on the smoke's element metric
  (`max_rel_err`): byte-identical layer inputs whose outputs differ by more than `tol / 10` (the
  BASELINE_NOISE bar), or, when the prefix layers already make the inputs differ, outputs that
  differ by more than `max(tol, 10 x the inputs' difference)`, element-wise or norm-wise (a flipped
  expert or an atomic accumulation is a large element error inside a small norm error), or inputs that
  themselves differ element-wise by more than 1.0 (`max_rel_err`; the prefix layers run the same framework
  kernels, so the native oracle is nondeterministic -- GLM-5.3 under AITER MoE / linear: 4.6-5.0). A failure
  stops the capture with a line `FREEZE_PREFLIGHT: {"ok": false, "check": "weights" | "determinism"
  | "build", ..., "hint"}` (also in `$EVAL_DIR/preflight_<kind>.out` and
  `$EVAL_DIR/capture/<task>/preflight/preflight.json`); `check` is one of these three values only:
  `weights` and `determinism` are the two checks, `build` is everything else (the reduced task
  could not be set up, `"stage": "setup"`, or a build failed without a weight mismatch). A passing
  one is recorded in `capture_result.json` `preflight`. It is not a step of its own
  (`freeze_status.json` keeps the same steps) and is on by default; it runs on every capture (the
  capture removes `cache/` first and rebuilds it); `init` / `from-kf --no-preflight`
  (`freeze_spec.preflight: false`) or `MK_FREEZE_PREFLIGHT=0` turn it off (`=1` forces it on; `=0`
  also gets past a failure known to be a false alarm), `MK_FREEZE_PREFLIGHT_TIMEOUT` (s, default
  1800) bounds each reduced build.
- `generate`: derives compare / io / router-tie / index-set facts from the live reference,
  writes `facts/*.json`, the final `cases.py` / `meta.json` and the generated negative
  controls.

Manual tools, for diagnosis only: `prune_checkpoint.py --model M --keep-layers K`,
`ut_manifest.py validate|sha --task T`, `synth_ref.py status|ensure|build|gc --task T`
(GPU subcommands under `gpu_lock.sh`).

`generate` never overwrites `cases.py` or a control without its generated marker. If
`DecoderCases` does not fit the layer, write `cases.py` yourself, remove the marker, rerun
`--from pin` and say so in the report. Never edit `kernel_workflow/layer` or the vendored
harness: other agents run the same files, and the verifier compares the vendored copies
byte for byte. Report a tool defect as `TOOL_BUG:` with command, traceback and diagnosis.

## 3. Judge

The same `run` continues with the judging steps:

- `pin`: `meta.integrity` = sha256 of the vendored harness, `cases.py`, `synth_ref.py`,
  `ut_manifest.json`, `facts/`, the json summaries. Nothing pinned may change afterwards.
- `smoke`: `unittest.py` with the stub must print `CORRECTNESS: PASS` with every rank's
  eager, random, graph_replay, sequence and independence checks; one `case w*_ctx*` line
  per timing case with speedup in 0.90-1.10 and `rank_ms` for every rank; a primed
  `GEAK_TIMING_RECEIPT` under `read-evict`; `BASELINE_NOISE` well below `tol` (recorded in
  `meta.numerics.baseline_noise`). A smoke that fails on BASELINE_NOISE adds a line
  `BASELINE_NOISE_HINT: ...` with the deterministic-regime steps the freeze regime has not applied
  yet, in the order to try them (one at a time, recording each BASELINE_NOISE):
  `VLLM_ROCM_USE_AITER_MOE=0` (with `MK_SORTED_MOE_TOPK=1`), then `VLLM_ROCM_USE_AITER_LINEAR=0`,
  then `--no-enable-prefix-caching`; or all at once with `--deterministic`. Apply them through
  `init` / `from-kf` and rerun `run --from capture`; the deployment regime is unchanged. The native oracle leg screens every random / replay draw
  before it becomes a reference and redraws (seed + k*1000) a draw that cannot judge a candidate:
  a router near tie without an alternative branch, or an indexer top-k boundary tie (the k-th and
  (k+1)-th score of a row equal in a per-row top-k op the native call made, so the kept KV set is
  the kernel's run-time fill order, not a function of the inputs; `cases_vllm.TopkTieWatch`). The
  decisions and their reasons go to `_baseline_random.seeds.rank<r>.json` (`screened`,
  `screen_stats`, `screen_log`) and to `BASELINE_NOISE.draw_screen` (so to
  `meta.numerics.baseline_noise.draw_screen`); `verify_freeze` recomputes them and fails when they
  differ. Do not hand-write a reproducibility screen in `cases.py` for this. The stub timing only proves the timing harness; it is
  not a performance result. `unittest.py` takes upstream's `--validation-mode
  correctness|performance` (correctness only / correctness then timing, as a bare run); the
  gates' `--correctness` / `--benchmark` stay, and cannot be combined with it.
  Timing alternates native (B) and candidate (C) legs in pairs (`--timing-mode`, bands
  unchanged): `candidate` (default; gates, Optimize) = exactly 3 pairs, speedup = ratio of the
  legs' medians; `stub` (smoke, `verify_freeze`, stage native-vs-native smoke) = at least 5
  clean pairs (at most 9), speedup = median of the clean pair ratios. A pair is *contended*
  when only one leg shows dispersion (slowest/fastest rank or sample p90/p50 > 1.25 and
  1.25x the other leg's): it is logged and skipped with a back-off; the case line says
  `timing=contended` when too few clean pairs remain or they spread too much. Freeze smoke
  and `verify_freeze` then report an out-of-band stub case as "timing contended" (rerun when
  the GPUs are quiet), distinct from a stub that is really slower; the stage smoke keeps its
  own band / re-time rules and only logs the marker.
- `controls`: `verify_freeze.py --controls-only --record` runs the generic controls and the
  task's own. The generated ones cover what the layer holds (TP all-reduce, norms, router,
  attention sink, fp8 KV scale). Add one or two by hand for what they miss (softcap, q/k
  norm, shared expert) as `controls/<name>/mk_adapter.py`, listed in
  `controls/controls.json` as `{"<name>": {"checks": [...], "bug": "..."}}` with checks
  from `eager`, `random`, `graph_replay`, `sequence`; a KV-write bug names at least
  `sequence`. Find the task through `os.environ["MK_TASK_DIR"]` (controls run only inside the
  harness; a delivered `kernel_src` file locates itself instead, `kernel_workflow/layer/docs/handback.md`
  §3.1). Then
  `run --from controls` (it reruns `controls` and `static`, so the task ends frozen). A passing wrong control means `cases.py` is blind; "changed
  nothing" means the control never ran. A real bug that stays below tol is kept as
  `{"below_tol": "<why>", "bug": "..."}`. Never delete a control, and never use `--no-kv`
  or `--controls` to get around a crash.
- `static`: `verify_freeze.py --static-only` (seconds).

**Independent verification.** A different agent, which did not build the task and does not
trust its report, runs `verify_freeze.py` and returns its verdict unchanged. It never edits
the task.

```bash
cd $TASK && python3 $MK_SCRIPTS/verify_freeze.py --task . --static-only [--framework-src $SRC]
mkdir -p $EVAL_DIR/verify && cd $TASK && setsid nohup bash $GPU_LOCK $GPU_POOL \
  python3 $MK_SCRIPTS/verify_freeze.py --task . [--framework-src $SRC] \
  > $EVAL_DIR/verify/$KIND.out 2>&1 < /dev/null &
```

Stop at a static FAIL. Otherwise wait in bounded loops and read the last `FREEZE_VERIFY:`
line and the report (`$EVAL_DIR/verify/<task>.json`). `ok` is true only for
`FREEZE_VERIFY: PASS`; a crash or timeout is a failure with the tail of the `.out`. Never
rerun with relaxed flags (`--no-timing`, `--controls`, `--controls-only`,
`--no-task-controls`, `--record`, `--no-kv`, `--no-lite-repro`, ratios). The GPU run
checks: the live reference is generated and regenerated twice byte-identically (or, for
long-context prefill accumulation order, within the 1.05 statistics band with an explicit
warning); the reference checks per rank and bucket (the deployment statistics band is
skipped for prefix input, with the reason in the report); stub and native noise at most
0.1 tol; the six injected controls (`noop`, `within_tol` pass; `scale_out`, `rank_skew`,
`stale_output`, `skip_kv_write` fail in the check that can see them); the task's own
controls; stub timing in 0.90-1.10. An OOM warning with fewer legs alive is not a failure.
On FAIL the builder resumes with the findings (at most three verification rounds per
kind), keeping verified steps.

## 4. Deliver

`freeze_layer.py run` writes the run records when it stops; nothing is hand-written:

| File | Content | Read by |
|---|---|---|
| `run/requested_kernel.json` | `level: L4`, `op_kind: decoder_layer_monokernel`, `entity_kind: decoder_layer`, `required_gpu_count` (= TP), `target_callable`, `source_delivery_required: false` | `detect_gpu_requirement.py`, `layer_author.js` |
| `run/RETURN.json` | `status` (`frozen` or `failed`), `required_gpu_count` | multi-GPU lanes, e2e |
| `run/ut_result.json` | `mk.layer_ut_result/1`: per-step verdicts (pin, smoke, controls, static), task sha (of `meta.integrity`), manifest sha, tol, baseline noise, negative controls | handback, e2e |
| `meta.json` | `capabilities.multi_rank = {world_size: TP}` when TP > 1 | `detect_gpu_requirement.py` |

`run/RETURN.json` does not include the independent verification: deliver a task only
with `status: frozen` **and** a `FREEZE_VERIFY: PASS` report, and cite that report path.
`freeze_layer.py result --task T` prints the per-kind result;
`freeze_layer.py collect --eval-dir E --verify-static` summarizes a multi-kind run dir. The
per-kernel source-delivery gate does not apply (`source_delivery_required=false`). In the
UT report, list per kind: task dir, verdicts, verify report, tol and noise, the controls
you added, hand-written files, uncovered buckets and, for SGLang, the experimental status.

## Hand-off to the author

The frozen task is immutable from here. Its authoring runs as a separate **top-level**
workflow, `kernel_workflow/layer/layer_author.js` (Contract, stages or direct, Fuse,
Optimize, walkback, handback), started by a human or by KF, never from inside e2e or
another workflow, because it nests `kernel_lane` itself:

```text
scriptPath: <GEAK>/kernel_workflow/layer/layer_author.js
args: {"workflow_dir": "<GEAK>/kernel_workflow", "task_dir": "<frozen task>", "gpu_ids": "0+1+2+3"}
```

`gpu_ids` is the task's TP group. Keep the model checkpoint and `MK_PRUNE_CACHE`
reachable: every leg reloads the layer from the pruned checkpoint. Arguments, return value
and deliverables are in `kernel_workflow/layer/README.md`.
