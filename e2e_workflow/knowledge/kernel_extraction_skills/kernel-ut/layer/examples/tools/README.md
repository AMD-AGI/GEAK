# layer/examples/tools -- the OLD capture / generate method the agent now owns (DESIGN_DELTAS D-6)

OLD `freeze_layer.py run` (6.4k lines) captured, generated and pinned. In S1, `mkut.py run --step capture` builds the
live reference through the hook (`setup` in generation mode) and writes `facts/`; `--step generate` only CHECKS and
pins (`meta.integrity`, `meta.judge`, `meta.hooks`). Everything OLD `step_generate` wrote is agent-owned and
re-judged (S11 check_meta, S11t, S14, S15, R4, R8-R12). Ported here: `generate_meta.py` (OLD `compare_spec` with all
three forms -- `decoder_residual`, `carried` + `meta.io`, the returned top-k `topk_out` + `meta.topk_io` -- the router
near-tie band + `facts/router_tie.json`, and the generate-step CLI below). The rest is listed below to port as needed
(OLD repo paths, @044c6464, OLDS = `kernel_workflow/layer/scripts`). Every def of `generate_meta.py` carries a
`# from:` / `# new:` tag; `tests/test_from_tags.py` holds the cut-less ones AST-equal to OLD.

**Generate step (after the capture, in the container or any CPU python with torch):**
`python3 -B layer/examples/tools/generate_meta.py --task T [--call-names a,b,..] [--no-facts] [--print]`

* `meta.compare`: OLD `compare_spec` -- `decoder_residual` when the call has `hidden_states` / `residual` and returns
  two tensors shaped like `hidden_states`, else `carried` (`io_roles` / `fold_bases` / `carried_spec`); then
  `add_topk_out` (the reference's steps return their own top-k: `topk_out.spec_of_ref`, consumers = the following
  layers the config marks `shared`). Form keys are replaced, every other `meta.compare` key is kept. No form = refused.
* `meta.io` (carried; popped out of the compare as OLD did; removed for any other form), `meta.topk_io` (an MT SGLang
  task whose `layer_hooks.py` names `cases_sglang_topk` and whose `hooks/` hold `topk_out.FILES`, or
  `layer_harness == cases_sglang_topk`; removed otherwise), `facts/router_tie.json` (a score router, decoder_residual
  or a carried `own` branch), `meta.stage_boundaries_captured`, `meta.loaded_formats` (`layer_weights/rank0.json`,
  else `facts/loaded_formats.rank0.json`), `meta.index_sets` (`facts/index_sets.json`),
  `meta.agent.hidden_partial_detection` (decoder_residual only; U19 recorded, never an option).
* The generate-time facts (OLD `lite_convert` ran `facts.migrate` AFTER generate; the capture now writes facts
  before `meta.io` / `meta.compare.topk_out` exist): `facts/act_stats.json` (its `pools` of the resample-drawn
  carried args; S11 refuses a resample arg without one) and `facts/topk_out.json` (its `declaration` must equal
  `meta.compare.topk_out`) are rewritten through `<task>/hooks/facts_writer.generate_facts` from every rank's cached
  reference. Refused on a locked task. `--no-facts` skips it.
* Call names: `--call-names`; SGLang: the reference's `call_names`; vLLM: `Class.forward` by import (OLD), else
  parsed from `<task>/baseline_ref/*.orig`, else `facts/layer.json` `call_names`.
* vLLM target_verify (`meta.vllm_tv` declared; OLD: the vendored tv files): a carried layer's roles come from the decode
  steps and the verify positions are checked by `<task>/hooks/vllm_tv_guard.py` (refused when missing).
* `--plan` (before the capture): from the config alone, `returns_own_topk` / `topk_consumers` -- True means the shim
  must use the top-k harness (`TOPK_HARNESS` in `../sglang_dsa_decoder/sglang_mt/layer_hooks.py`) so `write_cases.py`
  stamps `generator.sglang_topk` and the capture records `extra.topk_out`.

Refused: a TP-sharded gate (the gate's rebuilt shape != the checkpoint's: OLD read rank 0's rebuilt shard through
`contract_stage.Session.w(0, ..)` on the GPUs; the CPU equivalent would need the framework's shard rule per gate
class, not ported), `meta.sgl_mhc` (OLD DS-I12 mhc1: `compare_spec` twice over the deferred tuple), a returned
top-k whose shim loads neither `cases_sglang_topk` nor the MT harness with the top-k files (OLD `unchecked_topk`).

Checked against the OLD frozen tasks (`tests/test_generate_meta_old.py`, CPU, OLD data): T03 (vLLM DSv4 carried),
T05 (SGLang DSv4 carried), T07 (SGLang DSA returned top-k), T26 (vLLM target_verify decoder_residual): `meta.compare`
/ `meta.io` / `meta.topk_io` equal OLD; the CLI on new-layout copies of T03 / T07 equals OLD incl. the facts
(act_stats pools, topk_out.json); T15 `tie_rel` = OLD, T13 compare = OLD (MKUT8).

## Ported (`generate_meta.py`)

| function | OLD | writes |
|---|---|---|
| `router_spec`, `routing_table`, `router_table_modules` | `freeze_layer.py:router_spec:474`, `routing_table:437`, `router_table_modules:468` | `meta.compare.router` {module, input_boundary, topk, bias, scoring, n_group, topk_group}; None for a hash / table router |
| `router_tie_fact` | `freeze_layer.py:tie_threshold:532` (`TIE_DRAWS` 200 :355, quantile 0.999, `UNIT` :354) | `facts/router_tie.json` (`mk.router_tie/1`: router, dtype, unit, draws, quantile, steps [{step, p999}], tie_rel) -- the samples S11t recomputes `tie_rel = 2 x max p999` from |
| `with_tie`, `_with_tie` | `freeze_layer.py:_with_tie:658` | `meta.compare.router.tie_rel` / `tie_from` (gate from the pinned checkpoint) |
| `compare_spec`, `_decoder_residual_spec`, `_forward_names` | `freeze_layer.py:compare_spec:579`, `_decoder_residual_spec:604`, `_forward_names:571` | `meta.compare` (decoder_residual first, else carried) |
| `io_roles`, `draw_policy`, `fold_bases`, `_base_value`, `carried_spec` (+ `_flat`, `_param_values`, `_step_seq_lens`, `_same`, `_rel`, `_median`; INC_MAX 0.5, SUM_RTOL 1e-4, RESAMPLE_SIGMA 0.1) | `freeze_layer.py:io_roles:746`, `draw_policy:721`, `fold_bases:797`, `_base_value:826`, `carried_spec:832` | `meta.compare` form `carried` {outputs [{arg, name, rule own / increment, unit, ratio, ratio_max, base}], branch / router}, `meta.io` {args roles carried / context / none, outputs} |
| `skips_topk`, `topk_consumers`, `returns_own_topk`, `add_topk_out`, `unchecked_topk`, `_mt_topk`, `topk_io` | `freeze_layer.py:skips_topk:2195`, `topk_consumers:2264`, `returns_own_topk:2286`, `add_topk_out:2355`, `unchecked_topk:2369`, `_mt_topk:2386`, `step_generate` topk_io block | `meta.compare.topk_out`, `meta.topk_io` {prev_topk_in, topk_out, consumers} |
| `hidden_partial`, `compare_meta`, `generate` / `main`, `write_generate_facts` | `freeze_layer.py:hidden_partial:624`, `step_generate:3216` (+ `lite_convert:3760`) | the CLI above |

OLD read the gate weights through `contract_stage.Session(task).w(0, ...)` (rank 0, rebuilt from the checkpoint on the
task's GPUs, `prefix_live.fetch_weights` / `prefix_live_sglang.fetch_weights`) and the router input from
`ref["steps"][i]["boundaries"][input_boundary][0]["args"][0]`; `router_gaps` is `mk_ut/compare.py:router_gaps`
(= OLD `layer_compare.router_gaps`).

## To port (file:function:line -> what it wrote)

| OLD function | writes |
|---|---|
| `freeze_layer.py:index_sets_spec:1741` | `meta.compare.index_sets` / facts of index-set outputs (indexer top-k, tie screen) |
| `freeze_layer.py:topk_io_of:2300`, `topk_handoff_problems:2315` | the cross-kind top-k handoff check of a collection (U3; not a UT step) |
| `freeze_layer.py:random_draws_for:414` (RANDOM_DRAWS_LITE 8) | `meta.random_draws` |
| `freeze_layer.py:mt_grid_meta:1987`, `verify_spec:2072`, `parse_ctx_mix:2009` | `meta.mt` {phases, ctx_mix, verify {q_per_req, num_reqs, ...}} -- ported: `mkut.py scaffold` (`--ctx-mix`, `--phases`, verify flags; + `meta.layer_harness`, `freeze_spec.steps`) |
| `freeze_layer.py:layer_prefix:941`, `prefix_spec_fields:927` | SPEC `prefix` / `freeze_spec.prefix_source` (vehicle constructor prefix) |
| `freeze_layer.py:render_cases:1015` (+ `forward_exc_guard.py`, `quant_scheme_guard.py`, `prefix_topk_guard.py`, `state_guard.py` `apply`) | the task's `cases.py` -> now `layer_hooks.py` (see `../decoder_*/*/layer_hooks.py`) |
| `freeze_layer.py:Freeze._base_meta:2740` | meta skeleton: target_callable, candidate_bind, framework, regime, tol, widths, context_buckets, layer_indices, representative_index -- `mkut.py scaffold` writes the flag-derived part (+ `native_envs` from `--speed-env`); `regime` (+ `engine`), `framework`, `gfx`, `capabilities`, guard / `sgl_fix` / `prefix_topk` declarations -- ported: `layer/tools/deploy_meta.py` (container, before the capture; equal to OLD T13 / T15) |
| `freeze_layer.py:Freeze.step_generate:3216` | orchestration of all rows above + controls; reads the cached reference (`synth_ref.cached`); its meta part is `generate_meta.py` (the guards `quant_scheme_guard` / `forward_exc_guard` / `prefix_topk` / `sgl_fix` are `layer/tools/deploy_meta.py`) |
| (none: MKUT8 OPEN 6) | `facts/layer.json.act_qdq_inside_layer` -> `layer/tools/act_qdq_fact.py` (derived from the rebuilt layer's quantised weights + the config's activation scheme; weight-only / unknown configs refused, `--value --evidence` by hand) |
| `freeze_layer.py:plan_controls:1284`, `write_controls:1529`, `sglang_controls:1358`, `dsv4_controls:1382`, `write_topk_controls:2393` | `controls/<name>/` + `controls/controls.json` -> `layer/tools/plan_controls.py` (unpinned, D-8); SGLang DSv4 (`dsv4_controls`, `dsv4_audit_plan:1490`, `SGL_DSV4_CONTROL_*`, `router_table_modules:468`, no `norm_control_plan`, `meta.controls_not_generated`, `remove_generated_controls`): `plan_controls.generate_sgl_dsv4` (= OLD T05 controls); `--topk-out --ref` reproduces OLD T07's 9 controls byte for byte (`tests/test_generate_meta_old.py`) |
| `freeze_layer.py:Freeze._base_meta:2777` DSv4 block, `_sgl_dsv4_apply_env_pin:2843`, `SGL_DSV4_POOL_PARALLEL:1894` | `meta.sgl_dsv4` (+ `env_pin`), `meta.regime.env` pin, `meta.pool_parallel` -> `layer/tools/deploy_meta.py` (= OLD T05); the probe `_sgl_dsv4_probe_env_pin:2859` = `hooks/prefix_live_sglang_r1.py resolve-env` (GPU, by hand) |
| `freeze_layer.py:finalize_verify_facts:3873`, `_prefix_capture:3036` (`sgl_dsv4.env_pin_fact_problems`) | `facts/verify.json` completed + the DSv4 env pin check -> `../shared/hooks/facts_writer.capture_finalize` (SGLang), called by `write_capture_facts` |
| `ut_manifest.py:_sgl_dsv4_files:236`, `generate_prefix:626` (sgl_dsv4 stamp), `freeze_layer.py:_sgl_dsv4_refusal:2622`, `sgl_dsv4_c128_refusal:1969`, `sgl_dsv4_ratio_refusal:5809` | `cases.json` `generator.sgl_dsv4` + the DSv4 refusals -> `layer/tools/write_cases.py` (= OLD T05) |
| `freeze_layer.py:_integrity_sha:3821`, `Freeze.step_pin:3530` | `meta.integrity` sha -> `mkut.py run --step generate` pins now |
| `ut_manifest.py:generate_prefix:557`, `compress_cases:523`, `sig_of:93` | `cases.json` (= OLD `ut_manifest.json`, `mk.ut_manifest/1`: layer_cases, sequence, eager_per_sig, inputs, seed, input_source, generator) -- ported: `layer/tools/write_cases.py` (equal to OLD T11 / T13 / T15, and T03 / T07 with the `dsv4_hc_vllm` / `sglang_dsa_decoder` shims, apart from the stamped file shas) |
| `ut_manifest.py:problems:681` | (judge S14 re-checks the manifest; use it as a pre-check) |
| `mt_cases.py:identity:566`, `prefix_live_sglang.py:identity:217`, `cases_sglang_r1.py:identity:138` | `cases.json` `generator.mt` / `generator.sglang` / r1 stamp (sha256 of the generator files in `<task>/hooks/`) |
| `facts.py:kv_facts:488`, `act_facts:560`, `steps_facts:641`, `arg_roles:334`, `migrate:751` | `facts/kv.json`, `act_stats.json`, `steps.json`, ... -- ported: `../shared/hooks/facts_writer.py`, called by the shims' `setup` during `mkut.py run --step capture`; `generate_facts` (act_stats pools, topk_out.json) after `generate_meta.py`; `merge_kv_format` (a shim's `kv_format.rank0.json` record: the harness's judged KV format for a spec-less capture record, MKUT8 T03) |

PORT-NOTE: the `generator.*` stamps hash files the hooks load from `<task>/hooks/` (`mt_cases.identity(src_dir)`
with `src_dir = <task>/hooks`); OLD hashed the task root.

## Generations (what each one adds to references/layer-ut.md §5-§6)

Every generation below is OLD method code ported with `# from:` tags; its CPU tests show the tool output on the OLD
frozen row's inputs equals OLD's (`tests/test_generate_meta_old.py`, `test_tools_sgl_dsv4.py`, `test_tools_vllm_tv.py`).

| generation (OLD row) | shim to start from | extra steps |
|---|---|---|
| carried form (DeepSeek-V4 hyper-connections; T03 vLLM, T05 SGLang) | `dsv4_hc_vllm/vllm_mt`, `dsv4_hc_unfused_sglang/sglang_mt` (proven-only: `vendor_hooks.py --shim .. --proven`) | none: `generate_meta.py` picks `carried` when the layer is not `decoder_residual` and writes `meta.io`. vLLM DSv4: keep the shim's `RECORD_KV_FORMAT = True` (facts/kv.json = `bytes:fp8_ds_mla`, U41) |
| returned top-k (SGLang DSA; T07) | `../sglang_dsa_decoder/sglang_mt` | BEFORE the capture `generate_meta.py --task T --plan` (config only) says whether the layer returns its own top-k; then set the shim's `TOPK_HARNESS` and `KV_POOL_KEYS` (latent + `index_k`) so `write_cases.py` stamps `generator.sglang_topk`. After it: `generate_meta.py` writes `meta.compare.topk_out` + `meta.topk_io`; `plan_controls.py --ref ref.json --topk-out` adds corrupt / drop / unsort controls |
| SGLang DeepSeek-V4 `sgl_dsv4` (T05) | `dsv4_hc_unfused_sglang/sglang_mt` (proven-only; hooks: `vendor_hooks.py --fw sglang --proven`) | `deploy_meta.py` writes `meta.sgl_dsv4`, `pool_parallel` 2 and reports the env pin missing; `checkpoint_fact.py` (builds the pruned checkpoint the probe loads), then probe the pin on the task's GPUs: `bash $GPU_LOCK group:<ids> -- python3 -B $T/hooks/prefix_live_sglang_r1.py resolve-env --task $T` (-> `facts/sgl_dsv4_env_pin.json`), then `deploy_meta.py` again (pin -> `meta.regime.env`, a cache-key input: before `write_cases` / the capture; `checkpoint_fact.py --check` = SAME; re-probe: `deploy_meta.py --no-env-pin` first; U42). `write_cases.py` checks the c4 / c128 grid rules and stamps `generator.sgl_dsv4`. The capture's `facts_writer.capture_finalize` completes `facts/verify.json` and refuses a missing / mismatched pin. `plan_controls.py` uses the OLD DSv4 plan (no per-boundary norm controls; `wrong_v_scale` recorded in `meta.controls_not_generated` with evidence: do not hand-write it back). Export `MK_POOL_PARALLEL=2` |
| vLLM target_verify tv1 `vllm_tv` (T26) | `decoder_attn_indexer_2pool/vllm_tv` (proven-only; hooks: `vendor_hooks.py --fw vllm --proven`) | scaffold with `--phases decode,target_verify --q-per-req Q --verify-num-reqs .. [--verify-ctx-mix ..]` and the deployed `--speculative-config`; `deploy_meta.py` IN the container declares `meta.vllm_tv` (refuses hybrid models, no decode phase, wrong speculative flag form / method, DCP); `write_cases.py` stamps `generator.vllm_tv`; the shim clears / finalises `facts/verify.json` at the capture; `plan_controls.py --ref ref.json` adds `tv_skip_last_kv_slot` / `tv_decode_metadata` and writes `meta.vllm_tv.controls_not_applicable` / `control_template_sha`. An edited tv harness file needs its sha in `hooks/cases_vllm_tv.py:KNOWN_SHA` (U43). Direct route: blocked (tv stage files / probe not ported) |
| vLLM tv1 hybrid verify `meta.vllm_tv.hybrid` (OLD efb9aa57, no frozen OLD row; CPU-equal to OLD's own tests) | start from the proven `decoder_attn_indexer_2pool/vllm_tv` (its tv prelude / `control_body`) and adapt the pool keys and `kv_rows` to the layer's caches; family `linear_state_decoder` (GDN layer) or `decoder_residual_1pool` (a full-attention layer of the hybrid model) | scaffold `--phases target_verify` ALONE (a decode phase is refused, U45) with the deployed `--speculative-config` and `--no-enable-prefix-caching`; `deploy_meta.py` writes `meta.vllm_tv.hybrid`; the capture's `facts/kv.json` marks state caches `state: true`; `plan_controls.py` adds `tv_state_accepted` / `tv_state_columns` (else records them not applicable). Nested decode metadata (MiniMax-M3, U44) and the Qwen4Exp QSA ring / own index buffers (U46, U47) need no extra step: the tv files handle them; a QSA layer has no family yet (3 caches: main, ring, compressed) -> refused at family resolution |

Still refused (no OLD row proves a port): vLLM tv2 (`meta.vllm_tv2`), vLLM stk1 (`meta.consumer_topk`), SGLang DSv4
ratio 0 (`meta.sgl_c0`, DS-I10) and fused mHC (`meta.sgl_mhc`, DS-I12), gfx95x DSv4 layouts, a DSv4 layer with a
top-k harness, a TP-sharded router gate (OLD read rank 0's rebuilt shard on the GPU).

**Adapting to a new framework version.** The generation tools read only the task (`meta.json`, `facts/`, the cached
live reference, `hooks/`); the framework-facing code is in the copied `hooks/` package. When a framework release
moves an internal, edit the task's `hooks/` copy (fw / layer_capture / prefix_live files; one helper per interface,
references/layer-ut.md §4.1), then re-stamp: `write_cases.py` hashes `hooks/` again, and a harness file under a
`KNOWN_SHA` registry (`cases_vllm_tv`, `cases_sglang_r1`) needs its new sha after you re-check its patch points.
Never edit the generation tools or the judge for a framework change; a refusal they raise is a fact about the row.

## `aiter_repro_combos.json` (deterministic-reference env combos, version-labelled)

OLD `aiter_env.REPRO_COMBOS` + the U3 `when` lists (`doctor_rules.VERDICT_REINIT_PINNED`), moved out of the
layer-contract tools (MKSLIM3-T4; no tool reads it): served framework + model where AITER made the native reference
nondeterministic and the listed switches off gave native noise 0.0 + verify PASS. Each row has `written_for` (the
build the evidence was measured on) and `evidence`; use a row's `suggest_env` as `--env` (+ `serve_flags`) and the
AITER-on env as `--speed-env` (references/layer-ut.md §9). On another build it is a hint, not a fact: measure the
noise first; re-derive / append per its `_rederive` text, never edit an existing row.
