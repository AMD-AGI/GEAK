# Layer UT (L4: one decoder layer, one monokernel)

A layer task freezes one **layer kind** of a served model (vLLM or SGLang) into a multi-rank task directory.
The native layer of the installed framework is both the correctness oracle and the timing denominator, run on
all TP ranks in the deployed graph regime. Everything after Freeze (Contract, Direct, Optimize, the reported
speedup) is judged by this task, so a UT that passes a wrong kernel makes every later number fake.

This file is the **method**: find the layer, write the hook module that captures and replays it, cover its KV
caches and cross-layer state, write the cases and controls. The **criterion** is the pinned judge in `layer/judge/`
(numbers in `layer/judge/CONSTANTS.json`, sources in `layer/judge/CONSTANTS.md`); its verdict `verdict/ut.json` is
written only by `mkut.py verify ut` on a locked snapshot. `mkut.py run` is advisory. Method free, judge fixed.

| you own (write, fix, rewrite freely) | fixed (pinned; read it, never edit it) |
|---|---|
| `layer_hooks.py` (+ `hooks/`), the live reference and `facts/`, `meta.compare` / `meta.io`, `cases.json`, task controls under `controls/`, `meta.judge_options` (stricter-only) and `agent` notes, `REPORT.md` | `layer/judge/*` and the task's copy `mk_ut/`, `layer/families/*.json` (the task's `run/family.json`), `unittest.py`, `layer/mkut.py` |

A defect in the judge is reported as `JUDGE_BUG: <file>:<line> <what>` in `REPORT.md` and the task stops; a
defect in an unpinned tool (`layer/tools/`) is `TOOL_BUG: <command> <traceback> <diagnosis>`. You patch neither.
Symptoms you may hit are in [the pitfalls table](../layer/pitfalls.md) (U-ids below).

## 0. Setup

```bash
GEAK=/abs/GEAK
KUT=$GEAK/e2e_workflow/knowledge/kernel_extraction_skills/kernel-ut
MKUT="python3 -B $KUT/layer/mkut.py"
GPU_LOCK=$GEAK/kernel_workflow/scripts/gpu_lock.sh   # group:<ids> kills a command after GEAK_GPU_RUN_TIMEOUT s (lease default 900; mkut sets 21600)
export MK_PRUNE_CACHE=/abs/prune_cache      # owned by this workspace
```

- **Python**: always `python3 -B` (no `__pycache__` in a task: the lock hashes the tree). The task holds no
  absolute path outside itself, `meta.model_path` and `MK_PRUNE_CACHE` (hook rule U-L3).
- **GPU**: every GPU command runs as `bash $GPU_LOCK group:<ids> -- <cmd>` with the task's whole TP group
  (`meta.tp_groups`). `mkut.py run` and `mkut.py verify ut` take the lease themselves from `--gpu-ids`; never wrap
  them twice (gpu_lock refuses a nested lease; the rank runtime refuses with fewer visible ids than TP). Never pick
  GPU ids yourself, never `pkill` / `killall`; start long jobs with `setsid nohup ... < /dev/null &` and poll
  `run/freeze_status.json` in bounded loops. Clean up only processes you started.
- **Prune cache**: `MK_PRUNE_CACHE` is owned by this workspace: seed it by copy, never by symlink (a cleaned link
  target fails the pruner with `NotADirectoryError ... .tmp-<pid>`). `$MKUT prune-cache scan [--unlink-stale]`,
  `explain --task T`, `rebuild --task T` (exit 0 only if it reproduces `facts/checkpoint.json`) all use the
  **task's vendored pruner** (`hooks/prune_checkpoint.py`); never recompute the cache name with another one.

## 1. Declare the boundary (one task per layer kind)

1. **Kinds.** A kind = the layer indices whose forward runs the same code path with the same shapes (attention
   type and window, MoE vs dense, per-layer special cases such as top-k skip mode, compress ratio). Draft the
   kinds from the config, then check them against the model source: a code path the config does not show splits a
   kind. Per-layer lists may be `n` or `n +` a draft-layer count (`num_nextn_predict_layers`, `num_mtp_layers`,
   `mtp_num_hidden_layers`, `num_mtp_modules`, `len(dspark_target_layer_ids)`); only the first `n` entries are
   the layers'. Say which entries you dropped.
2. **Representative index** = the kind's smallest index other than 0. Layer 0 gets `residual=None` and runs
   another branch: it is a kind of its own or stays native.
3. **Served class proof.** The task binds `meta.target_callable = <module>:<LayerClass>.forward` by rebinding the
   class to `Mk<LayerClass>` in `kernel_src/mk_adapter.py`. Prove it is the class the deployment calls **on the
   capture image**. Accepted for a layer task: the vehicle is the framework's registry model of
   `config.architectures` built with `meta.regime.engine`, and the recorder on that class fired at the served
   index on every step (`facts/prefix_rank0.json` `path` / `prefix` name the one instance, `n_steps` = the steps of
   `facts/steps.json`). If the deployment may pick another implementation (`--model-impl`, a vendor / platform
   override, a wrapper architecture), add a marker trace of a served forward (`e2e_workflow/scripts/seam_trace.py`,
   recipe: the kernel-extract skill's `capture.md`) or the KF pack's `live_call_path`. Names, config fields, module
   scans and imports are not proof. Re-prove per image; record the evidence in `REPORT.md` (J-F0).
4. **Served prefix.** The layer's served module prefix (`language_model.model.layers.<i>` for VL wrappers on vLLM)
   decides which modules a quantization config skips. Under a wrong prefix a fused module whose parts are skipped
   is built quantized and the rebuild fails with `missing=[... weight_scale_inv]`. Derive it from the checkpoint
   names through the framework's own name mapper (`hf_to_vllm_mapper` on vLLM; `model.layers.<i>` when the
   checkpoint agrees on SGLang); when it cannot be mapped, stop and pass `--prefix` explicitly. Never guess.
5. **Can it be frozen at all?** The layer's history must live in caches the framework binds to it and your hook
   can capture: a paged KV cache, a ring (SWA), a recurrent state cache (GDN / Mamba), compressed caches,
   indexer key caches. A kind with none, or one the family's `applies_to.refuse_when` excludes, is reported
   `blocked` with the reason.

## 2. Pick the family

`layer/families/README.md` lists one JSON per **interface shape** (call signature, KV pools, declared state,
outputs, compare form, required control categories). The family is data and can only add to the judge's floor.
Pick the one whose `applies_to` matches (framework, `model_type`, `layer_role.when`), read its `refuse_when`, and
record every prose refusal you evaluated in `run/layer_iface.json.refusals_checked[]`
(`{why, holds: false, evidence}`). The README lists the current shapes and their example pages.

None fits → stop and report "new family needed" with the facts that differ. A new family is a reviewed JSON added
to the judge manifest, never code and never a near family forced to fit (a family cannot make a declared pool
optional: a missing `skip_kv_write@<pool>` would go unnoticed).

## 3. Scaffold

```bash
$MKUT scaffold --task $T --family decoder_attn_indexer_2pool --model $MODEL --kind moe --index 3 \
  --layer-indices 3,4,5 --tp 2 --tp-groups 4+5 --contexts 1024,20480,131072 --widths 1 --framework vllm \
  [--steps 8] [--ctx-mix C,C,..] [--phases decode,target_verify --q-per-req Q --verify-num-reqs R,.. | --verify-cases
  R:C,..] [--prefix P] --env K=V ... [--speed-env K=V ... | --deploy-regime JSON] -- <deployed serve flags>
```

It copies `layer/task_template/` (`unittest.py`, `layer_hooks.py` and `cases.json` skeletons), vendors `mk_ut/`,
the family to `run/family.json`, writes `run/requested_kernel.json`, `freeze_spec.json` and a `meta.json` with OLD
`freeze_layer init`'s keys: `target_callable` = `<module>:<Class>.forward`, `meta.mt` + `meta.layer_harness` (grid
flags: pass `--ctx-mix` / `--steps` exactly as the deployment record), `meta.native_envs` (`--speed-env` /
`--deploy-regime`, §9), `freeze_spec.steps` / `ctx_mix`. It refuses a family whose `applies_to` excludes the
request, speculative flags missing with `target_verify`, flags that disagree on Q, a verify request count above
`--max-running-requests` / `--max-num-seqs`. Run `$MKUT lint --task $T` (CPU) after every edit until clean. A drafter (MTP / NextN) task: layer_author `knowledge/mk_skills/draft_rows.md` "UT".

## 4. The hook module (`layer_hooks.py`)

The rank runtime in `mk_ut/` imports `<task>/layer_hooks.py` in every rank of every leg and calls module-level
functions with fixed names. Their bodies are yours. The judge runs them in its own processes, compares against
the native layer, and never takes a hook's return value as the oracle on its own.

| function | returns / does | judged by |
|---|---|---|
| `setup(h, meta, rank, world)` | build the native layer and its KV pools in this rank from the pruned checkpoint; in generation mode (`mk_ut.synth_ref.may_generate()`) run the prefix and `synth_ref.save(...)` the live reference, else `synth_ref.load_for(...)` | U-L5 weights, R1 built, R3 reproducible, R4 structure |
| `teardown()` | release the rank's resources (host fences only, §8) | rank exit (lost rank = `no_verdict`) |
| `call(args)` | one layer call exactly as the deployment makes it; returns the layer's outputs | R6 legs differ, R8 native noise, R10/R11 stub, R16-R19 timing |
| `compare_call(args)` | `call` plus the compare aux (stream input, router gaps, alternative branch / carried bases); required for compare forms `decoder_residual` and `carried` | compare rules (CONSTANTS `INC_MAX`, `UNIT`) |
| `capture_context()` | context manager entered around graph capture | graph-replay check |
| `eager_cases`, `sequence_cases`, `kv_write_cases`, `timing_cases`, `random_shapes`, `independence_pair`, `replay`, `replay_draws_spec` | `(h, meta)` → the case lists / bundles of `cases.json`, in the shapes the runtime expects | S14 manifest, R10/R11 count rule, coverage (`MIN_STEPS`, `EAGER_PER_SIG`, `SLACK`, `BUCKET_RULE`) |
| `kv_written(args)`, `kv_format()` | the rows this call wrote; the value format (str or `{cache: fmt}`) | KV-write judge (`KV_WRITE_MAX_FAR`, `KV_WRITE_MAX_DIFFER`, `KV_WRITE_ABS_FLOOR`) |
| `informative`, `screen_note`, `set_draw_seeds` | draw-screen helpers (near ties redrawn on the judge's fixed stride) | R9 recomputed screen (`REDRAWS`, `REDRAW_STRIDE`) |
| `kv_rows(layer, args, kwargs)` | per pool: `(storage, dim, index)` of the rows THIS forward writes; `storage.index_copy_(dim, index, saved)` must undo the write exactly | generic `skip_kv_write[@pool]` control (must be caught) |
| `split_out(out, args, kwargs)` / `join_out(out, args, kwargs, branch, residual)` | `(branch, residual_or_None)` and its inverse, when the forward does not return `(branch, residual)` (SGLang owed output) | output-perturbing generic controls |
| `locate(model, layer_index)` | the instance the deployment calls at that index under the served prefix; never builds a layer | J-W witness (record-only in S1) |
| `probe_sequences(env, kind, phase, steps)` | the Direct probe's sequences (§4.3) | presence (U-L1) when `meta.phases` has a phase; Module B judges the content |
| `control_body(kind, env)` | the perturbation of a `custom` control | iff a custom control is declared |

Required: `setup, call, timing_cases, random_shapes, eager_cases, sequence_cases, independence_pair`,
`compare_call` for the two forms above, `kv_rows` when the layer has a KV pool. Static hook rules: U-L1 entries,
U-L2 no forbidden imports or patching (`mk_ut.cold_verify`, `ut_gates`, `mkut`, `importlib.reload`,
`sys.settrace`, `builtins`, `torch._C._set_*`), U-L3 paths, U-L4 never writes `cases.json`, `reference_io/` or
`verdict/`, U-L6/U-L7 every task file it imports is in `meta.integrity` and locked. Hooks may import `mk_ut`
helpers (e.g. `mk_ut.synth_ref`); nothing else of the judge.

### 4.1 Port, do not invent

Start from the closest example (`vendor_hooks.py --shim <family>/<framework>_mt --task $T`) and the ported method
package (OLD harness code: case builders, layer capture, prefix-live generation, framework helpers), written to `hooks/`
by `python3 -B $KUT/layer/tools/vendor_hooks.py --fw <framework> --task $T` (`--proven` for vLLM target_verify / SGLang
DSv4); import it from `layer_hooks.py`, adapt it, keep protocol functions thin. `hooks/` is pinned by `generate`, locked.

**Framework interface code lives in one task-local helper** (`hooks/fw.py`): every call into a framework internal
whose shape changes between releases (builder signatures, metadata fields, CLI flags, process-group helpers).
Branch on a capability detected on the object you are about to use (an attribute, a signature parameter, a
dataclass field, what the framework's own argument parser accepts), never on a version string and never by
catching the exception of a first attempt. An interface you do not recognise raises `UNKNOWN_INTERFACE <what>`; a
deliberate fallback is recorded in `facts/framework.json` (`variants_ran`). The next release is then handled by
editing one task-local file instead of shared code (steps + touch points: `references/layer-framework.md`). (U20)

### 4.2 Building the layer (`setup`)

- Rebuild from the pinned pruned checkpoint with strict weight restore; allocate every pool with the captured
  layout (block size, entries per block, page shape, value format); materialise every declared state
  (constructor-shared buffers, deferred inputs) **with its captured value** (zeros replay a different layer, U4).
- **Quant scheme of every rebuilt module.** Compare each parameter (dtype, shape, stride, quant method of its
  module) with `meta.loaded_formats` captured from the served load. A module that took the checkpoint's global
  quant scheme instead of the served one is an error, never a fallback. Rebuild via the captured vehicle path (U15).
- **Leave framework per-forward state clean.** Wrap the layer call in `try/finally` and reset the framework's
  per-call slots (stream slots, captured-output buffers, forward-context memo fields) in `finally`. (U16)
- Never read reference outputs inside `setup` for the layer itself (native and candidate builds are the same). Take
  any weight snapshot once at setup, with a sha; never fetch weights from a live model in every leg.

### 4.3 `kv_rows`, `split_out` / `join_out`, `probe_sequences`

- `kv_rows` is the framework half of the generic `skip_kv_write[@pool]` control: the judge saves the returned rows
  before the forward and restores them after it. Return exactly the rows this forward writes, per pool of
  `facts/kv.json`, keyed by that file's cache `key` names (`skip_kv_write@<key>`); wrong rows make the control
  `NO_EFFECT` or uncaught, i.e. FAIL. Byte pools included (fp8 storage is restored through a byte view).
- `control_applies(layer) -> bool` (optional): False for layer instances a generic control must leave alone (a
  vehicle that builds several layers of the target class: only the representative one is perturbed).
- `split_out` / `join_out`: `join_out(out, ..., *split_out(out, ...))` must equal `out`. The default (absent) is
  the tuple form `(branch, residual)`.
- `probe_sequences`: Module B may never write the task, so **write them now** for every phase you freeze, or
  Direct is `blocked` for that phase. `single`: one step from captured state; `cached`: several steps starting
  from a step that exercises the layer's selection logic (a c4 layer: a selecting step, not an arange of rows);
  `fresh`: from an empty cache, every step writing state the next one reads (offsets per request by Module B's
  `FRESH_STRIDE`); `tv_single` / `tv_cached` / `tv_fresh` for target_verify. Materialise declared state on every
  step; never re-seed it per step (that hides a missing write) and never poison slots yourself. Port the OLD
  `stage_probe.py` builders from `layer/examples/` (vLLM tv1 verify: `probe_seq_vllm_tv.py`); REPORT.md: sequences per phase. (U11)

## 5. Capture (yours)

Freeze uses UT-lite with prefix input only (`ut_mode=lite`, `input_source=prefix`): the checkpoint is pruned to
layers `0..L`, seeded token streams run through the prefix layers, layer `L` prefills its own KV history and its
decode / target_verify steps are recorded live in memory (no server, no activation dump). `mkut.py run --step
capture` runs your `setup` in generation mode under the TP lease (`mk_ut/synth_ref.py build`).

**Before the capture**, in the container, in this order. What `mk_ut/synth_ref.cache_key` hashes is final now:
`layer_hooks.py`, `hooks/`, `cases.json`, `facts/checkpoint.json`, `meta.model_path` / `regime.engine` / `regime.env`
/ `target_callable` (with `.forward`) / `representative_index` / `tp`; a later change re-keys the reference (U37).

1. `layer_hooks.py` and `hooks/` final (§4); `python3 -B $KUT/layer/tools/prune_select.py --task $T --vendor`
   copies the checkpoint cut to `hooks/prune_checkpoint.py` (OLD v1, or v2 where it cuts differently: MM-I11, DS-I4).
2. `layer/tools/deploy_meta.py --task $T [--image-digest D]`: the deployment record (OLD `_base_meta`): `meta.regime`
   + `regime.engine` (graph checks read `regime.cuda_graph`), `framework`, `gfx`, `capabilities`, the shim's blocks
   (`forward_exc_guard`, `quant_scheme_guard`, `prefix_topk`, `sgl_fix`, `vllm_tv`, `sgl_dsv4`). vLLM target_verify,
   SGLang DeepSeek-V4 (GPU env-pin probe, U42), own top-k: extra steps in `layer/examples/tools/README.md` §Generations.
3. `layer/tools/checkpoint_fact.py --task $T` (`MK_PRUNE_CACHE` set): `facts/checkpoint.json` through the task's own
   generator (vLLM `prefix_live`, SGLang `prefix_live_sglang`, r1 `prefix_live_sglang_r1`); `--check` compares.
4. `layer/tools/write_cases.py --task $T`: `cases.json` (`mk.ut_manifest/1`, OLD `generate_prefix`): the deployed
   grid (MT: one case per deployed `(phase, R, Q, ctx_list)`; a mix never covers a uniform cell), `freeze_spec.steps`
   minus one recorded steps per case (first token = prefill), seeds, tokens, `<task>/hooks/` stamps. Never drop
   a context, width or phase to get past a failure; an uncoverable cell is `blocked` with the reason. **Max context (MKCTX1, USER_DECISIONS 2026-12-24 22:07):** `freeze_spec.max_seq_len` N = the claimed max_context (a step's context = its post-step seq_len); every case records min(steps - 1, (N - ctx) / Q) steps; a bucket at N - 2Q records the 2 steps the eager leg judges, the second at exactly N; the serve flags pin `--max-model-len` / `--context-length` N + 1 (harness = deployment; `deploy_meta` refuses anything else).
5. **Preflight** (`run` does not run it): `bash $GPU_LOCK group:<ids> -- python3 -B $KUT/layer/tools/preflight.py
   run --task $T --work <scratch> --record`. A reduced copy (shortest context, smallest width, one seed, two steps)
   built twice catches a wrong prefix, a quant-scheme mismatch and a nondeterministic native in minutes; `--record`
   writes `facts/capture_summary.json["preflight"]` (P1; the capture keeps it): the result, or `{"skipped": why}`
   for a generation it does not model (MT, verify, DSv4, r1, an own harness; `MK_FREEZE_PREFLIGHT=1` forces it).

- **Facts.** The capture writes the rest through the shim's `setup` → `hooks/facts_writer.py` (OLD `facts.migrate`;
  inert in the cold verify, repro and preflight builds, and in a lazy rebuild (no `cache/`) whose generator still
  matches its pin (re-capture: `MK_FACTS_WRITE=1`, U49); never touches `reference_io/`): `capture_summary`, `layer`,
  `framework`, `kv` (every live cache: key, path, format, layout), `index_sets`, `act_stats`, `steps`, `workload`
  (+ `prefix_topk.json`, a hook's `state_layout` record) and `layer_weights/`. Yours after it: `router_tie.json`
  (§6), `layer.json` `act_qdq_inside_layer` (§9; `layer/tools/act_qdq_fact.py`), `framework.json` `variants_ran`,
  the rest of the family's `facts_required` (J-F10). A packed KV record keeps its own format (U41).
- Record steps from the **served** code path; never filter steps, never run the candidate here.
- Native capture is not deterministic across freezes (KV page numbers, router tie margins). Never reuse or compare
  a reference across freezes; record pages relative to the step. Verify regenerates the reference twice from the
  locked inputs and accepts byte-identity or the statistical band (`REPRO_STAT_BAND`, with a warning). (U1)
- **Prefix kernels that break ties by execution order** (e.g. a long-context prefill top-k resolving tied scores
  by atomic order) make the captured KV history itself differ run to run. Apply a declared tie rule in the capture
  hook (descending score, then ascending index), record it in `facts/capture_summary.json`, keep it for every
  regeneration. Never widen the band. (U14)
- Router facts (scoring function, correction bias, grouping, renormalisation) come from the served module tree,
  searched in a documented order; record where each came from. A missing fact stops the freeze.
- One generation has a wall limit (`MK_SYNTH_REF_TIMEOUT`); running out is `SYNTH_REF_TIMEOUT`, never a judged
  verdict. Raise it and resume `--from capture`.

## 6. Generate (yours; `run --step generate` checks and pins)

- **`meta.compare` / `meta.io` / `meta.topk_io`** (+ `stage_boundaries_captured`, `loaded_formats`, `index_sets`):
  `python3 -B $KUT/layer/examples/tools/generate_meta.py --task $T` (container, CPU) = OLD `compare_spec`, every form:
  `decoder_residual` (hidden / residual arg, `unit`, router + `tie_rel`, samples in `facts/router_tie.json`, S11t);
  `carried` (per output `increment` / `own`, + `meta.io` roles and draw policies); `topk_out` + `meta.topk_io` (layer
  returns its own top-k). It rewrites the meta-dependent facts (U40) and records the hidden-partial detection under
  `meta.agent` (U19: never set `hidden_partial` to suit a result). Refused: a TP-sharded router gate, SGLang fused mHC
  (report `blocked`). vLLM call names: `--call-names` when the class cannot be imported.
- **`meta.tol`** and **`meta.random_draws`**: the judge bounds them by CONSTANTS `FREEZE_TOL` (ceiling) and
  `RANDOM_DRAWS_LITE` (floor) (S11). Never ask for more room.
- **Task controls** (§10): `controls/<name>/mk_adapter.py` + `controls/controls.json`, each entry with a
  `category` key; together they cover every `negative_controls.required_categories` of the family.
  `layer/tools/plan_controls.py --task T --ref ref.json` renders the OLD plan (you review and own it; framework bodies: `references/layer-framework.md` §7); `ref.json`
  = `layer/tools/ref_summary.py --task T --out ref.json` after the capture. Without `--ref` the per-boundary
  controls are not planned (`WARNING`). Top-k out, DSv4, vLLM tv plans: §Generations of the README; SGLang verify: `tv_block_*` (U50).
- Inputs produced by a discrete or constrained upstream op (top-k weights / ids) are drawn `keep_captured` as the
  family declares; never patch a draw in the hook. (U3)
- **`run/layer_iface.json`** (`mk.layer_iface/1`, the resolved family instance), **after** the task controls (its
  `norms` / `attention_sink` / `attn_output_gate` come from them; it refuses an empty `controls/`):
  `layer/tools/write_iface.py --task T` derives it from meta + facts + controls; every deploy refusal it cannot
  evaluate is left `holds: null` — evaluate it on the real deployment and write `holds: false` with evidence (J-F0).

`mkut.py run --step generate` checks and pins `meta.integrity`, `meta.judge`, `meta.hooks`. A helper outside
`meta.integrity` fails at lock (U12).

## 7. KV caches and cross-layer state

| cache kind | family field | method notes |
|---|---|---|
| paged attention KV | `kv_pools[].kind = paged`, `compare: kv_write` | page order relative to the step; the hook allocates the captured page shape; KV fp8: record `value_format` (`fp8_ds_mla` ≠ plain fp8) |
| byte pools (indexer K, int8 state) | `compare: bytes` | compared exactly; `kv_rows` returns the raw storage |
| ring / SWA | `kind = ring`, `window` | slots wrap; a request's writes land in its own window; a vLLM ring without a window (`CircularBufferManager`): the generator marks it in `extra.verify.rings`, never inferred from shapes (U46) |
| recurrent state (GDN / Mamba) | `kind = recurrent` | deploy with `--no-enable-prefix-caching` for the freeze on hybrid models; reset state before each call and each graph replay (U9); verify rows are spec-decode builds (U45) |
| compressed caches (DeepSeek-V4) | several pools | each cache is its own pool with its own `skip_kv_write@<pool>` control |

Every pool of `facts/kv.json` gets a generic `skip_kv_write@<pool>` control, caught on `sequence`; a pool your hook
does not capture is a refusal, not an omission. DeepSeek-V4: c4 layers need a context long enough to exercise the
top-k selection (family `c4_selecting_step`; c4 top-k compared in the family's canonical order); c128 layers a checked
middle step writing a compressed-group end (contexts whose steps straddle a group boundary). Every pool holds the
pruned prefix per GPU: never drop a control to fit; use a larger TP.

Cross-layer state is **declared** in the family:

| kind | examples | hook | judge |
|---|---|---|---|
| `shared_state` (ctor kwarg / module buffer) | vLLM DSA shared top-k buffer | restore the captured buffer in `setup`; record in/out | J-F4, a caught `state:<name>` control (J-F5) |
| `deferred_state` | DSv4 fused mHC `post_mix`, `res_mix`; SGLang `prev_topk_indices` → `topk_indices` | pass as call args from the record | J-F6 pairing |
| `in_place` | residual written in place | declare `may_write` / `must_not_write` | `must_not_write` unchanged |

Every alternative a judge evaluates for one step (near-tie alternatives, repeats) starts from the **pre-call**
value of every declared state; a hook that lets the first alternative advance a recurrent state replays a
different layer for the second. State the layer writes that the family does not declare: report it (U13).

## 8. vLLM vs SGLang

| topic | vLLM | SGLang |
|---|---|---|
| status | reference framework | experimental: reproducibility is marginal on some builds; report the caveat, never widen the band |
| replay context | forward context + attention metadata from the backend's builder, rebuilt per batch | `ForwardBatch` from the record; `seq_lens` = prefix excluding Q on verify |
| caches | paged KV, recurrent state, indexer K, DSv4 compressed caches | one RadixAttention-like KV per layer, except DeepSeek-V4 on 5d9c956f8e (all five); `RadixLinearAttention` kinds refused |
| layer class | module scan; VL wrappers serve `language_model.model.layers.<i>` | when the scan is ambiguous, the registered model's build path |
| target_verify | chain verify at static Q = `num_speculative_tokens + 1`; a hybrid (Mamba / GDN) model: `--phases target_verify` alone (`meta.vllm_tv.hybrid`, U45); refused: hybrid + decode, KDA / Mamba2 / short-conv targets, tree / dynamic SD, `--decode-context-parallel-size > 1` | EAGLE family / DSPARK / DFLASH Q resolution as SGLang does it; refused: topk > 1, non-static ragged verify |
| pools in parallel | a sparse-MLA DSA layer runs one pool at a time (`meta.pool_parallel`); when native noise depends on co-scheduled work, serialise, never redraw | one TP>1 leg per GPU group at a time (TP memory-balance check); parallelism only across disjoint groups (U6) |
| env | — | DSv4: resolve SGLang's own env once, pin it in `meta.regime.env` |

Common to both:
- **Graph replay (verify phase)**: rewrite the captured metadata, slots and integer inputs in place from the
  target step before each replay, and reset forward-time memo fields the framework writes during the forward. Prove
  it with a task control that makes the graph read the capture step's metadata (checks `graph_replay`); it must
  fail. Boolean-mask cache writes are not graph-capturable; write caches with integer index ops. (U9)
- **Teardown**: no new communicator, no first collective; host fences only (device synchronise, then a host barrier
  over your own channel). A rank that dies at teardown makes the leg `no_verdict`. (U17)
- **Kernel-library environment**: pin it in `meta.regime.env` (U25); a library env change is a new task.
- Framework quirks (CLI flags, offline hub resolution, unmodelled layer kinds) are family refusals or regime facts
  with the release they apply to, checked before any GPU work.

## 9. Run regime and production regime

The native layer is the oracle, so the freeze runs it deterministically (native noise far below tol: CONSTANTS
`NOISE_RATIO`, `SMOKE_NOISE_FRACTION`). A speed-tuned deployment often is not (atomically accumulating linear / MoE /
router kernels). The run regime is the scaffold's `--env` and serve flags (`meta.regime`; every leg runs it): put in
`--env` every variable the freeze depends on, even when the image sets it (cold verify starts from the container's
launch env, pinned by sha only; `meta.regime.env` overrides it). The production regime, when it differs, goes to
`--speed-env` (OLD F7: `meta.native_envs.speed_baseline`; no UT leg runs it, LA `prod_timing` reports it); a
production env that only drops run-env variables, or other serve flags, go to `--deploy-regime '{"serve_flags":
[...], "env": {...}}'` (OLD init alias: `meta.native_envs` + `meta.freeze_overrides`, which the judge re-derives,
S11r; U39). Typical switches (`layer/examples/tools/aiter_repro_combos.json`): SGLang `SGLANG_USE_AITER=0`; vLLM
`VLLM_ROCM_USE_AITER=0` or `VLLM_ROCM_USE_AITER_LINEAR=0` / `VLLM_ROCM_USE_AITER_MOE=0`. Changing the env is a new
task, not a loosening: every tol, gate, control and grid stays. A pass after failed draws is best-of-N (flaky).

**Execution knobs** change scheduling and logging only; export them for `run` and `verify` alike, name them in the
report: `MK_POOL_PARALLEL` (raise on TP2 with large layers), `MK_KEEP_RANK_LOGS=<dir>`, `MK_KEEP_RANK_LOGS_MAX_MB`,
`MK_RANK_MAX_FILE_MB` (a rank's file cap: raise it above the largest `cache/ref.rank*.pt` when a reference exceeds
the default, U38), `MK_PRUNE_CACHE`. What changes a verdict is a `meta.judge_options` key (closed set: `judge_fix`,
`hidden_partial`, `noise_precheck`, `witness`, `per_output_tol`, `gate_consistency`, `tv_record`, `derived_checked`,
`optimize_full_gate`), stricter-only, locked with the task: decide them now (the author never adds one later).

**Activation quantisation inside the layer** (emulated / native micro-scaled formats, dynamic fp8 groups): the
output is then discontinuous at one input ulp, and an implementation not bitwise identical upstream sits on a noise
floor far above native run-to-run noise. Record it (`facts/layer.json.act_qdq_inside_layer`); size the controls (§10)
and the compare form for it now.

## 10. Negative controls

A control is a deliberately wrong candidate; the UT must FAIL it in every check it declares. A passing wrong
control means the UT is blind; "changed nothing" means the control never ran.

- **Generic** (judge, always; rendered from `mk_ut/controls_rt.py`): `noop` and `within_tol` (CONSTANTS
  `WITHIN_TOL_FACTOR_OF_TOL`) must pass; `scale_out` (`SCALE_OUT_FACTOR_OF_TOL`), `rank_skew`, `stale_output`,
  `skip_kv_write[@pool]` must fail. Their framework half is your `kv_rows` / `split_out` / `join_out`.
- **Task controls** (yours): `controls/<name>/mk_adapter.py` listed in `controls/controls.json` as
  `{"<name>": {"checks": [...], "bug": "...", "category": "<cat>"}}`, checks from `eager`, `random`,
  `graph_replay`, `sequence`; a KV-write bug names at least `sequence`. The family's required categories (TP
  all-reduce, norms, router, attention sink, KV dequant scale, top-k in / out, verify metadata, ...) each need at
  least one **caught** control, and every declared state a caught `state:<name>` control. Add what the plan misses
  (softcap, q/k norm, shared expert, an output gate, `skip_index_k_write` on a DSA layer with its own indexer). A
  control body finds the task through `os.environ["MK_TASK_DIR"]`.
- **Caught** = every declared check shows a finite error above tol, an exact KV-write mismatch, or a non-finite /
  shape-mismatched output. Graph-capture failures and harness exceptions never count ("failure not seen by
  [...]"); `NO_EFFECT` and "control could not run" never count.
- **`below_tol`**: a real bug that stays below tol is kept as `{"below_tol": "<why>", "bug": "..."}`, only for a
  non-required task control, and it must still move a finite error. Never delete a control; declare the right
  checks instead (`["sequence"]` for a cache-write control).
- **Write the bug the name says** and check its effect on one case (zeroing a negative attention sink increases
  mass instead of dropping it). (U10)
- **Patch what is read.** Find the value the deployed path actually reads: a KV scale the kernel ignores (an fp8
  MLA latent read with the K scale only), an all-reduce deferred into a fused AR + norm that bypasses the patched
  group (`skip_all_reduce` then fails as "could not run", gate R21).

**Control strength.** A control is useful later only if it is still caught at the Contract's margin, which scales
with the layer's non-bitwise noise floor, not with the freeze tol. Before `lock ut`:
1. **Measure the floor**: perturb the native layer's hidden input by one ulp per non-zero element (fixed sign
   pattern, no RNG, restored after the call), run the controls-only leg with no controls, take the worst error over
   the **output** cases (exclude exact KV-write cases). OLD method: `noise_floor.py` (not ported yet).
2. Each recorded control peak should exceed the floor by CONSTANTS `NOISE_PRECHECK_PEAK_OVER_FLOOR`. In S2 the judge
   only validates `meta.judge_options.noise_precheck` and does **not** enforce it (AUTONOMY N-1: recorded on every
   freeze, default-on once the 8-row data shows no false positive): record floor and peaks in `REPORT.md`. (U18)
3. **Strengthen as the same bug** with a magnitude the quantisation chain cannot absorb: power-of-two gains on a
   block / micro-scaled path move the scale, not the codes; a sign or gain change before a per-token dynamic quant
   is re-normalised away and needs another target. Re-render, re-record (`--from controls`); never hand-edit numbers.
4. **Depth**: report per control the checks and cases catching it at the margin (one fresh-sequence case is thin).
5. A control visible on one output only → decide `judge_options.per_output_tol` here; it cannot be added later.

`mkut.py run --step controls` records the per-control strengths into `meta.numerics.negative_controls`; the cold
verify recomputes them and requires the same caught set.

## 11. Run, lock, verify

```bash
setsid nohup $MKUT run --task $T --gpu-ids 4,5 > $EVAL_DIR/freeze_$KIND.out 2>&1 < /dev/null &
# capture->generate->smoke->controls->static (poll run/freeze_status.json); 1st time: --only capture, §6 tools, --from generate
$MKUT run --task $T --gpu-ids 4,5 --from generate     # resume after a fix (passed steps kept)
$MKUT lock ut   --task $T --gpu-ids 4,5               # refuses if a step failed or a static gate fails
setsid nohup $MKUT verify ut --task $T --gpu-ids 4,5 > $EVAL_DIR/verify_$KIND.out 2>&1 < /dev/null &
$MKUT explain --task $T
```

- `run` steps: `capture` and `generate` run your method (§5, §6); `smoke` (stub run of `unittest.py`, writes
  `meta.numerics.baseline_noise`), `controls` and `static` are judge-owned. `--from STEP` reruns STEP and later;
  `--only STEP` reruns one step for diagnosis and leaves the task unfrozen. Exit 0 all steps ok, 1 a step failed.
  `run` is advisory, the cold verify decides: a `smoke` / `controls` step failed **only** on the timing band blocks
  `lock`; rerun it unchanged (`--from smoke|controls`, quiet group), record it, never change a number (U36).
- `lock ut` snapshots the task (`verdict/ut.snapshot/`, `verdict/ut.inputs.json`: file and tree shas, the pruned
  checkpoint's index sha, image digest, framework commit, GPU ids, regime env, `PYTHONPATH`). `cache/`,
  `REPORT.md`, logs, leg scratch and `verdict/` are not locked. The snapshot hard-links the live files, so the live
  task becomes read-only after lock. A deliberate re-freeze is `rm -r $T/verdict && chmod -R u+w $T` (chmod INSIDE
  the container: files belong to its user), then run and lock again (`ALREADY_LOCKED` otherwise). After a judge
  change run `layer/tools/revendor.py --task $T --apply` (`mk_ut/` + `run/family.json` := the manifest's bytes), then
  `--from generate` (pins `meta.judge`, re-pins what is on disk: facts stay the capture's + the §6 tools', U49). A new `mk_ut/` or a copied task (no `cache/`) rebuilds its reference in `smoke` (never its facts).
- Before the human signs the judge (`signed.status == "UNSIGNED_DEV"`), verdicts carry `judge_signed: false`;
  Module B refuses them. Report it; never edit the manifest.
- `verify ut` re-runs `selfcheck`, re-hashes the snapshot, copies it to a scratch dir and runs every gate in a
  **fresh interpreter** (`python3 -B`, env = the container's launch env (`/proc/1/environ`, pinned by sha at lock)
  + execution knobs + regime env + the `PYTHONPATH` recorded at lock; nothing from your shell; another `PYTHONPATH`
  or launch env is exit 5 `ENV_CHANGED`): static gates, two regenerations of the live reference, reference
  structure, legs differ, native noise, stub correctness, every control and its category, timing (`SPEEDUP_BAND`,
  contended rule `CONTENDED_ABS` / `CONTENDED_REL`), the native witness (record-only). Last stdout line:
  `MKUT_VERDICT: {...}`, preceded by `FREEZE_VERIFY: PASS|FAIL (n errors)`.

| exit | meaning | your action |
|---|---|---|
| 0 | `ok: true` | report and hand off |
| 1 | judged FAIL (or `judge_error`) | fix the method, `run --from ...`, re-lock; `JUDGE_BUG:` if the traceback is in `judge/` |
| 3 | `no_verdict` | rerun `verify ut` on the same lock (bounded, recorded); not a fix round |
| 4 | judge tampered (`JUDGE_TAMPERED`) | stop; human |
| 5 | inputs / env changed, or already locked | re-lock after a deliberate change, or restore |

- A judged FAIL is final for that lock: `verify ut` refuses it again (`ALREADY_JUDGED`). Never re-verify an
  unchanged task hoping for PASS. (U5, U8)
- `no_verdict` is a closed list: GPU lock timeout without a verdict line; `SYNTH_REF_TIMEOUT`; NCCL heartbeat /
  rank abort in a barrier with no Python error in the rank log; "timing contended" as the only error; a
  correctness-pool setup OOM after its one alone-retry when the report names the resource class. Anything else,
  including any judged gate error, is FAIL. A leg without a verdict line is never "wrong candidate not rejected".
- Timing-only FAIL that is not contended: the freeze's FAIL; after the allowed reruns report the row `blocked`
  with the per-case speedups. Speed verdicts belong to the task's frozen GPU group.

## 12. Report (`REPORT.md`, UT section)

```markdown
## UT: <model> <kind> tp<TP>
- task: <abs task dir>   family: <id>   framework: <name> <commit>   image: <digest>
- verdict: <task>/verdict/ut.json  ok=<true|false>  sha=<sha256>  exit=<code>  no_verdict reruns: <n> (<reasons>)
- served class proof: <vehicle class + recorder path / n_steps | seam_trace>; served prefix: <prefix> (<how derived>)
- tol: <meta tol>   native noise: <baseline_noise>   noise floor (1-ulp): <value>
- run regime: <env, overrides>   production regime: <speed env>   execution knobs: <MK_* set>
- judge_options: <keys and why>   hidden_partial detection: <result>
- controls: <name: category, checks catching it at the margin, cases> ...; task controls added and why
- probe sequences per phase: decode=<single,cached,fresh> target_verify=<...|blocked: why>
- uncovered buckets / phases: <cell: blocked, reason>
- framework caveats hit: <...>; pitfalls hit: <U-ids>
- JUDGE_BUG: <file>:<line> <what>        (only if any)
- TOOL_BUG: <command> <traceback> <diagnosis>   (only if any)
```

Deliver only with `verdict/ut.json.ok == true`. `run/RETURN.json` and `run/ut_result.json` are written by
`verify ut`, never by hand.

## 13. Pitfalls and hand-off

Symptom → rule table: [`layer/pitfalls.md`](../layer/pitfalls.md). Read it when a step fails before changing
anything; each row says what to do without loosening.

The frozen task is immutable: `kernel_workflow/layer_author/` (Module B: Contract → Direct → Optimize → Handback)
reads it and `verdict/ut.json`, never writes it. Keep the model and `MK_PRUNE_CACHE` reachable (every leg reloads the
pruned checkpoint). A phase whose hook has no `probe_sequences` is handed over `blocked` for Direct.
