# Layer task interface: what the hooks produce and fixed code reads

A frozen layer task is judged by fixed code that must not know which framework (vLLM, SGLang, ...) or which
version captured it. The only coupling is the files below. The task's hooks (`layer_hooks.py` + `hooks/`) and the
capture they run write them. **Fixed code** means the UT judge (`layer/judge/`, vendored into `<task>/mk_ut/`), the
layer-author judge (`kernel_workflow/layer_author/judge/`), `layer_author/runtime/mk_runtime/`, the
`op_templates/*/mk_stage.py` device glue, and `layer-direct/tools/prepare_direct.py`. Adapting to a new framework
version means making the hooks write these files again with the same meaning. It never means editing fixed code.

* Field-level JSON Schemas (draft 2020-12): `schemas/`. "Required" in a schema means fixed code reads the field
  unconditionally. Every schema allows extra properties, so hooks may add fields.
* CPU validator: `python3 -B layer/tools/check_interface.py --task T [--json] [--records]`. It checks every
  artefact against its schema, then the cross-file invariants of §10. Exit codes: 0 ok, 1 problems, 2 usage error.
* Columns used below. **req**: `U` = read unconditionally, `C(x)` = read only when x holds, `-` = never read by
  fixed code (validator only). **absent**: what fixed code does without the field. **FK**: framework-keyed (the key
  name or the value is a framework name; the neutral meaning is in §9).
* Reader abbreviations. UT judge: UG `ut_gates.py`, SR `synth_ref.py`, FA `family.py`, CT `controls.py`,
  MT `mt_cases.py`, RX `rank_exec.py`, CP `compare.py`, KC `cold_verify.py`. Author judge: PB `probe.py`,
  RL `ref_lib.py`, DG `direct_gate.py`, HC `handback_check.py`, HL `handback_lib.py`, TR `tol_rule.py`.
  Others: PD `prepare_direct.py`, GD `mk_runtime/guard.py`, ST `mk_runtime/step.py`.

## 1. Artefact index

| path | schema | written by | required when | main readers |
|---|---|---|---|---|
| `facts/{capture_summary,layer,framework,kv,index_sets,act_stats,steps,workload}.json` | `facts.<stem>` | capture (`facts_writer`) | always (UG:79 `FACT_FILES`, UG:833) | UG `facts_check`:827 |
| `facts/checkpoint.json` | `facts.checkpoint` | `tools/checkpoint_fact.py` | `cases.weights_source == checkpoint` (UG:1174) | UG:1117, FA `_jf9`:1511, SR `cache_key`:146, KC:271 |
| `facts/verify.json` | `facts.verify` | capture (verify recorder) | `target_verify` in phases (UG:890); forbidden otherwise (UG:901) | UG `verify_fact_problems`:931, DG:2449 |
| `facts/draft.json` | `facts.draft` | capture (draft recorder, e.g. `examples/sglang/hooks/fw_sglang_draft.draft_facts`) | a drafter task: `meta.mt.schema` `mk.mt/2` (UG `facts_check`); a target task (`mk.mt/1` / no mt) is not checked for it | UG `draft_fact_problems`, `draft_informativeness_problems` (family `informativeness`, `facts.draft.*`), family `facts_required` |
| `facts/topk_out.json` | `facts.topk_out` | capture | `meta.compare.topk_out` declared (UG:915) | UG `topk_facts_problems`:1261 |
| `facts/router_tie.json` | `facts.router_tie` | capture | `meta.compare.router.tie_rel > 0` (UG:707) | UG `tie_rel_problems`:658 |
| `facts/sglang_capture.json` | `facts.sglang_capture` | capture | **FK**: framework name `sglang` (UG:917) | presence only |
| `facts/weight_stats.json` / `weight_strides.json` | `facts.weight_stats` / - | capture | `weights_source seeded` (UG:905) / a weight index without strides (UG:919) | UG `facts_check` |
| `facts/model_config.json` | - | capture (optional) | family expressions on `cfg` | FA `load_cfg`:1286 (else `<model_path>/config.json`) |
| `facts/<any>.json` named by the family | - | capture | family `facts_required` / expressions | FA `_jf10`:1529, `_LazyFacts`:1241 |
| `facts/prefix_rank<r>.json`, `prefix_topk.json` | `facts.prefix_rank` / `facts.prefix_topk` | prefix generator | never (hook method records) | (family `decoder_attn_indexer_2pool` names `prefix_topk.json`) |
| `cache/ref.rank<r>.<key20>.pt` + `.json` | `record` (projection) / `record_meta` | `mk_ut/synth_ref.py build` running the hook | live reference for the current `cache_key` (SR:131) | UG `check_reference_io`:1785, RL `Session`:1566, PB `_extra`:376 |
| `reference_io/rank<r>.json` | `reference_summary` | OLD tasks only | never required; `reference_io/**/*.pt` is refused (UG:1142) | FA `_jf2`:1412 (`steps[].args/out` if present) |
| `cases.json` | `cases` | agent / `tools/write_cases.py` | always | UG `ut_manifest_problems`:994, SR:111, MT:638, HC:233, RL:1625, PD:550 |
| `run/layer_iface.json` | `layer_iface` | `tools/write_iface.py` / hook | always (family judged) | FA `resolve_instance`:1085 (via `mkut.py`:405), `static_family_problems`:1572 |
| `meta.json` | `meta` (read subset) | `mkut.py run`, `tools/deploy_meta.py`, `generate_meta.py` | always | everything |
| `layer_hooks.probe_sequences(...)` return | `probe_step` (projection) | hook | `phases` needs Direct (DG:2460) | PB `_probe_call`, J-P6 |
| `layer_weights/rank<r>.json` | - | prefix generator | optional | UG:919 (strides), PD `_weight_index`:601, `_recorded_backends`:349 |
| `hooks/mk_fields.json` | `{classes: {KV class: {role: path(s)}}}` | `tools/vendor_hooks.py --proven` | a hooks package whose KV handles predate `mk_fields` (§6) | PD `write_fields` -> `kernel_src/mk_fields.json`, the op template launchers |

## 2. `facts/kv.json` (`mk.facts/1`): the KV / state pools

Top level: `caches` (list, U: UG:847), `multi_cache` (bool, never read; it says whether the record uses
`extra.kv_caches[]`, not how many caches there are), `seq_lens_source` (key of the cache whose metadata gives the
step `seq_lens`; recorded, not read).

| `caches[]` field | type | req | meaning (neutral) | readers | absent |
|---|---|---|---|---|---|
| `status` | str | U | `no_cache` = binds no live cache; every reader skips it | UG:850 / `_need_kv`:289, CT:110, HC:258 | live cache |
| `key` | str | U | unique cache id. Same id as the record's `extra.kv_caches[].key` / flat `layer_name` / `attn_module`, `skip_kv_write@<key>`, hook `kv_rows` keys | UG:852, UG `_kv_fact_of`:2227, CT:110, HC:281, PD:516 | problem `no key` |
| `path` | str | C | module path of the cache inside the layer. It is also the `mk_guard.json` tensor key the adapter passes | CT:111, UG:2228, PD:500 (fallback) | pool dropped from `skip_kv_write@`; PD skips the entry |
| `block_size` | int | U | tokens per block-table entry (`block = slot // entries_per_block`) | UG:852, UG `_kv_entry_problems`, HC:281, PD:507, GD:704 | problem |
| `entries_per_block` | int | C | rows per block. The rule is `entries_per_block * tokens_per_entry == block_size` | UG `_kv_entry_problems` (record), PB `_entry_slots`:466 (record) | record value / `block_size` |
| `tokens_per_entry` | int | C | tokens folded into one row (compressed cache > 1) | PD:507, PB:466 (record) | 1 |
| `page_shape` | int[] | U | shape of one block of the backing tensor, without the block dim | UG:852, PD:499-517 (`tail_shape`, contiguous strides) | problem; PD skips |
| `page_dtype` | str | U | torch dtype of the backing tensor (no `torch.`) | UG:852, PD:502, HC:280 | problem |
| `kv_cache_dtype` | str | C | storage dtype as the engine names it (second allowed dtype) | PD:502, HC:280 | `page_dtype` |
| `value_format` | str | U | `bf16 fp16 fp32 fp8_e4m3fnuz fp8_e4m3fn` (judged element-wise) or `bytes:<layout>` (packed, judged as bytes) | UG:852, UG `kv_format_problems`:2255 | problem |
| `value_profile` | obj | C(plain fmt) | per-column RMS of captured pages, used to draw seeded pages | UG:855 | problem |
| `window` | int\|null | - | sliding-window / ring length; null = full history | (record `window` is read, UG `_kv_entry_problems`) | - |
| `state_layout` | [{dtype,shape,offset,bytes}] | C | in-page layout of a recurrent state page | PD `state_span`:287 (fallback) | exact tail check only |
| `pages_phase`, `state_cache`, `cache_geometry` | str/bool | C(router) | `pre_write` / state cache: recorded pages are the state before the write | UG `check_state_guard`:808 | not a state cache |
| `kv_layout` | str | C | backend KV layout name | HC `_recorded_layout`:545 | (None, None) |
| `legacy` | bool | C | flat single-cache record. A `[1,..,1,C]` page then means `tokens_per_entry = block_size` | PD:509 | no override |
| `spec`, `cls`, `metadata_cls`, `framework`, `layer_name`, `scales`, `*_source` | any | - | engine objects as captured (provenance) | - | - |

**KV pool description for Direct (PD / GD).** The normal route takes the pool geometry from the Contract
(`stages.json kv_write.layout{kv_strides, v_strides, block_size, kv_fmt}`), not from facts. The fallback route
(`guard_doc`, PD:497-541) builds `mk_guard.json tensors[path]` from `path`, `page_shape` (contiguous
`tail_shape` + strides, free page stride), `page_dtype` / `kv_cache_dtype` (`elem_bytes`), `block_size`,
`tokens_per_entry` (or `legacy`) and `state_layout` (span). At run time GD:704 checks
`block_size == shape[1] * tokens_per_entry`. The op_templates `mk_stage.py` files read the live pool from the
KV handle passed in at run time, by role (§6 "KV handle fields"). They never read task files.

## 3. Other facts files

| file.field | type | req | meaning | readers | absent |
|---|---|---|---|---|---|
| `layer.boundaries` | str[] | U | captured sub-module boundaries (may be `[]`) | UG:839 | problem |
| `layer.args` / `layer.arg_roles` | list / enum[] | U | one role per positional arg: `positions ids act none other` | UG:841-845 | problem |
| `layer.out` | sig | C | output dtype (support record) | HC `dtypes_of`:265 | no `activations` |
| `steps.steps[]` | list | U | one entry per captured step, in record order | UG:887, FA `family_env`:1305 | problem `no steps` |
| `steps.steps[].{phase,num_reqs,q_per_req,tokens,width}` | str/int | C(verify) | verify step shape: `tokens == num_reqs * q_per_req`, `width == num_reqs` | UG:892-899 | mismatch problem |
| `steps.n_steps`, `steps[].{index,case,seq_lens,bucket}` | int/str | - | step count, case sig, per-request lengths | validator (§10) | - |
| `workload.runs[].ctx` | int | U | context of a run. Must cover `meta.context_buckets` | UG:873 | problem |
| `workload.runs[].sig` | str | C(MT) | must cover the MT deploy grid | UG:883 | problem |
| `act_stats.args[].{index,profile}` | int/obj | C(role act) | activation profile of each `act` arg | UG:859 | problem |
| `act_stats.pools[<i>].rows` | any | C(carried resample arg) | resample pool | UG:865 | problem |
| `index_sets.declaration` | obj | U | top-k / index buffers `{name: {rule, width, writers}}`; must equal `meta.index_sets` | UG:902 | problem |
| `framework.*` | obj | presence | engine capture facts; content read only through family expressions | UG:834 | problem |
| `capture_summary.preflight` | obj | U | `{ok:true, rows, tol}` or `{deferred\|skipped: reason}` | UG `check_preflight_record`:1314 | problem |
| `checkpoint.{pruned_name,index_sha256,config_sha256,shards}` | str/obj | C(checkpoint) | pin of the pruned checkpoint | UG `pruned_checkpoint_problems`:1116 | problem |
| `checkpoint.{layer,keep_layers}` | int | C(family vehicle) | target index + layers kept after it | FA `_jf9`:1511 | J-F9 problem |
| `verify.{schema,phase,framework}` | str | C(verify) | `mk.facts/1`, `target_verify`, engine name (**FK**) | UG:937-942 | problem |
| `verify.{spec_algorithm,q_per_req,topk,ragged_verify_mode,seq_lens_semantics,num_reqs,widths,source.meta_mt_verify}` | | C(verify) | the verify batch shape; must equal `meta.mt.verify` and its grid | UG:943-983 | problem |
| `verify.spec_input_class` | `mod:cls` | C(**FK** sglang) | the engine's speculative-batch input class | UG:944 | problem (sglang only) |
| `verify.seq_lens_semantics` | enum | C(verify) | `prefix_plus_q` / `prefix_excl_q`: whether step seq_lens include the Q tokens. Checked against a table keyed by engine name (**FK**, UG:68, :968) | UG | problem |
| `topk_out.{declaration,problems,cross_rank_equal}` | | C(topk_out) | the returned top-k record; `declaration == meta.compare.topk_out` | UG:1261 | problem |
| `router_tie.*` | | C(tie_rel>0) | `{schema mk.router_tie/1, router, dtype, unit, draws, quantile, steps[{step,p999}], tie_rel}`; `tie_rel = 2*max p999` | UG:658 | problem |

## 4. The capture record (`cache/ref.rank<r>.<key20>.pt`)

`synth_ref.build` runs the hook capture once per rank and `torch.save`s one dict. `<key20>` is the first 20
characters of `synth_ref.cache_key(task)` (SR:131), the sha of the hook sources, `cases.json`, the checkpoint pin and
`meta.{model_path, regime.engine, regime.env, target_callable, representative_index, tp}`. The JSON side
(`record_meta` schema) records `{key, rank, n_steps, manifest, tp, ...}`. The S1d design's `StepRecord` dataclass was
not adopted; the record keeps OLD's `layer_capture` dict format.

| record field | type | req | meaning | readers | absent |
|---|---|---|---|---|---|
| `steps` | list | U | captured steps, in `cases.json` order | UG:1803, RL `Session.io`:1585 | problem / KeyError |
| `layer_index` | int | C | must equal `meta.representative_index` | UG:1808 | problem |
| `mk_cases[]` `{sig,seed,phase,R,Q,T,ctx_list,first_step,steps}` | list | C(MT verify) | the case → step index; contiguous and in manifest (sig, seed) order | MT `ref_index_problems`:638, UG:1815 | problem |
| `layer`, `boundaries`, `framework`, `skipped`, `call_names` | any | C(repro) | compared between two generations only | SR `schema_diff`:562 | - |
| `steps[].args` / `kwargs` | list / dict | C | call args (`compare.hidden_arg` / `residual_arg` index them) | UG:1957, RL:602-649 | step error |
| `steps[].out` | tensors | U | native outputs: finite, non-zero, cross-rank | UG:1846 | problem |
| `steps[].boundaries[name][call].{args,out}` | | C | sub-module I/O (router input, carried bases) | RL `Session.boundary`:1616 | KeyError |
| `steps[].stream_out.owed` | bool | U | the output is an un-reduced per-rank partial | UG `_stream_owed`:1562 | False |
| `steps[].extra` | dict | U | engine metadata for replay + KV windows, read through UG `kv_entries`:1379 (two shapes, below) | UG:1822, PB:376 | `{}` |
| `extra.kv_caches[]` | list | C | **multi-cache shape**: one record per cache, `key` = kv.json key | UG:1385, PB `_extra_multi`:493, RL:1146 | flat shape |
| flat `extra.{layer_name\|attn_module, block_size, kv_window, slot_mapping, ...}` | | C | **flat shape**: one cache, id = `layer_name`, else `attn_module` (UG:1390) | UG, PB:507 | no KV pages |
| `<cache>.kv_window[]` `{seq_len, first_block, block_ids, pages}` | | U(need_kv) | per request: post-write length, first logical block, recorded pages | UG `_kv_entry_problems`:1700, `has_pages`:1409, PB `_window_extra`:400 | `no KV window pages` |
| `<cache>.{slot_mapping, entries_per_block, tokens_per_entry, slot_unit, window, kv_block_dim, status}` | | C | slot → block mapping of the step's writes | UG:1700-1781, PB:466 | check skipped |
| `extra.seq_lens` | tensor | C | per-request lengths (bucket coverage) | UG `step_seq_lens`:1400, :1828 | bucket problem |
| `extra.verify.{q_per_req,draft_token_num,topk,prefix_lens,positions,out_cache_loc_rows,seq_lens_semantics,seq_lens_cpu}` | | C(verify step) | the step's verify batch | UG `_verify_step_problems`:1589, PB `_verify_extra`:445 | `a target_verify step without extra.verify` |
| `extra.verify.{rings, windows}` | | C(verify, prefix_plus_q) | ring caches / recorded window rows | UG:1702-1736 | - |
| `extra.index_sets.<name>` | obj | U | index-set writes per step | UG `check_index_sets`:1544 | must match `meta.index_sets` |
| `extra.topk_out.{kind,positions}` | | C(topk_out) | the layer's own returned top-k | UG:1897, RL `layer_topk_out`:821 | problem |
| `extra.positions`, `extra.num_kv_splits` | tensor | C | dtype templates for probe re-materialisation | PB:458, :541 | int64 / skipped |
| `extra._error` | str | U | capture error of the step | UG:1823 | - |
| `extra.probe.<point>` | any | - | design (J-P2) only; nothing reads it today | - | - |

## 5. `cases.json` (`mk.ut_manifest/1`; the S1d name `mk.layer_cases/1` was not adopted)

| field | type | req | meaning | readers | absent |
|---|---|---|---|---|---|
| `schema` | const | U | `mk.ut_manifest/1` | UG:997 | problem |
| `layer_cases[]` | list | U | the cases; `sig` unique, `seeds` globally unique | UG:999-1005 | problem |
| `.{sig,regime,width,steps,seeds,roles}` | | U | case id, phase (`decode` / `target_verify`), tokens per step, consecutive steps, seeds, roles (`timing` = deployment case) | UG:1034, :1046, HC:233, PD:550 | problem |
| `.ctx` | int | C(uniform case) | context; within `SLACK` of each (width, bucket) | UG:1049 | coverage problem |
| `.{ctx_list,num_reqs,q_per_req}` | | C(MT case) | per-request contexts / requests / Q; refused without `meta.mt` | UG:1017-1041, MT `case_shape`:107 | problem |
| `input_source` | `prefix` | U | the only judged source | UG:1093, SR:124 | refused |
| `weights_source` | `checkpoint`\|`seeded` | U | where the rebuilt layer's weights come from | UG:1095, RL:1625 | refused |
| `inputs.tokens.{kind,order}` | enum | U | `random_ids`\|`text`; `cycle`\|`cycle_shuffle` | UG:1097-1101 | problem |
| `multi_rank.tp` | int | C | must equal `meta.tp` | UG:1090 | problem |
| `seed`, `generator.{synth_ref, mt}` | | C | default seed; generator identity | SR:153, UG:1157, :1201 | default 0 / problem when MT |

## 6. `probe_sequences` (Direct probe, PB)

`layer_hooks.probe_sequences(env, kind, phase, n)`, `kind in {single, cached, fresh}`. `env` =
`{h, meta, rank, world, task, hooks, phase, n_single, steps, fresh_stride}` (PB:1602). It returns a list of case dicts
(`None` → `[]`). `NotImplementedError`, a missing entry, or a module literal `PROBE_KINDS` / `PROBE_PHASES` that
leaves a phase out marks that phase **blocked** (PB:1568-1629, DG:2460). Steps per sequence: `single >= 1`,
`cached`/`fresh >= steps` (PB:1636).

| case key | type | req | meaning | readers |
|---|---|---|---|---|
| `args` | tuple | U | what the hook's `call(args)` takes; `args[2]` is the KV object for a KV layer (PB `_kv_of`:1156) | PB:1185, :1247 |
| `src` | int\|null | U | captured step whose `extra` is the base record | PB `_extra`:376 |
| `window` | [{seq_len, first_block, base, n}]\|null | C(KV) | the blocks the step writes. The judge poisons them, so the hook must not | PB:1255-1303, :1418 |
| `mwin` | {cache: [{first_block, n}]} | C(multi-cache) | per-cache windows | PB:1193-1212 |
| `sig` | str | - | label only | - |

KV object shapes PB duck-types: single `{cache, slots, seq_lens, block_size?}`; multi `{bufs{n:(view,bound)}, tables,
slots, seq_lens, q?, accepted?}`; split token-row pools `{kv_buffers=(K,V), rows, slots, seq_lens, token_ids,
q_per_req?}` (PB:1252, :1312, **FK** in practice: the SGLang pool form). PB also reads the hook module's `_C`
(`_C.env.caches[].{name, block_size, uses_slot_mapping, geom.state, tokens_per_entry}`, `_C.env.index_k`,
`_C.steps[0].extra.block_size`, `_C.kv_format()`) (PB:1142-1181, :1366, :1404, :1844) and
`hooks/layer_capture_sglang.py` (index-K gather, PB:1343). J-P6 runs `fresh` twice on the native layer, poisons
what step 0 wrote, and requires step 1's output to change (PB:1763-1812).

**KV handle fields (`mk_fields`), mandatory.** An op template launcher (`layer_author/knowledge/op_templates/<op>/
mk_stage.py`, `run(layer, kv=...)` / `slot_args(layer, width, kv=...)`) reads everything that is not a port by ROLE,
only as the handle DECLARES it: `kv.mk_fields = {role: dotted path | [paths] (first non-None) | None (has none)}`,
from the handle for a handle role, from the layer for a layer role (`k_scale`, `v_scale`, `sinks`, `cos_sin_cache`,
`module`), from the role's module for a module role (`a_log` / `dt_bias` / `norm` from `module`; `module_cache` /
`module_name` from the cache module at the stage's `C_*` path). Roles: `cache`, `metadata`, `block_table` (int32),
`seq_lens` (int32), `slot_mapping` (int64, -1 = padding row), `k_cache` / `v_cache` (token-row buffers),
`token_table` (int32 request x position -> row), `table_rows` (int64), `seq_lens_i32`, `q_per_req` (int, a verify
step), `verify_seq_lens` (present = the lengths are the prefix P, `prefix_excl_q`), `state` / `state_indices`
(recurrent state pool, int32 slots), the multi-cache dicts `cache_bufs` / `cache_tables` / `cache_slots` +
`cache_seq_lens`; each launcher's `ROLES` lists the roles it reads and its comment which are optional. A role the
launch needs and the handle does not declare is REFUSED (the message names it); an undeclared optional role
(`metadata`, `q_per_req`, `verify_seq_lens`, ...) is absent, so a verify handle must declare `q_per_req`. The
launchers name no framework field. The example hooks declare it on their handles (`cases_vllm.DecodeKV` /
`MultiKV`, `cases_sglang.DecodeKV`, `cases_sglang_mt.VerifyKV`); a handle class without the attribute is declared by
class name in the workspace's `kernel_src/mk_fields.json` `classes`, which prepare_direct copies from the task's
`hooks/mk_fields.json` (`vendor_hooks.py --proven` writes it for the proven package from
`examples/proven_mk_fields.json`). A stage called without a handle passes `kv=SimpleNamespace(mk_fields=...)` for its
layer roles. **Deprecated shim**: a task frozen before its hooks declared `mk_fields` gets the old names only through
`prepare_direct --legacy-fields` (`MK_LEGACY_FIELDS=1`; layer_author arg `legacy_fields`), which writes
`op_templates/legacy_fields.json` into `kernel_src/mk_fields.json` `legacy` (inventoried per name in
`fixed_code_symbols.json`, kind `fallback_field`); removed once no task in use predates `mk_fields` (trigger:
`layer_author/skills/layer-direct/tools/legacy_fields_report.py` exits 0, MKSLIM4-C). A hook for
another framework version edits its `mk_fields` paths, never fixed code; `layer_author/tests/
test_op_templates_launchers.py` pins declared == opt-in == c3832199 arguments, and the refusals.

## 7. `run/layer_iface.json` (`mk.layer_iface/1`)

| field | req | meaning | readers |
|---|---|---|---|
| `schema`, `family` | U | `mk.layer_iface/1`; equal to `meta.family.id` | FA:1092-1095 |
| `framework.name` | U | engine name. It selects `family.call.framework_args[<name>]` (FA:1054), `applies_to.framework` (FA:1334) and `vehicle.by_framework[<name>]` (FA:1508) (**FK**) | FA |
| `framework.gfx`, `layer.{index,attrs,class,prefix}` | C | arch; layer identity / attrs for `applies_to` | FA:1307, :1350, :1379 |
| `call.{positional,kwargs,returns}` | U | call argument names in order, return form | FA `call_names`:1048, :1107-1114 |
| `inputs.<arg>` | U | `{shape, dtype}` or null; checked against the family shapes / `null_when` | FA:1115-1145 |
| `pools[]` `{name,path,kind,fmt,page_size,entries_per_block,window}` | U | family pool bound to a kv.json cache (`path`), kind `paged\|ring\|recurrent` | FA:1150-1170 |
| `state.{shared,deferred}` | U | declared shared / deferred state | FA:1178-1188 |
| `outputs[]` `{name,shape,dtype}` | U | outputs in family order | FA:1189-1207, `_jf2`:1428 |
| `compare.{form,router,topk_out,index_sets}` | U | compare form of the instance | FA:1208-1225 |
| `iface.{tp,norms,router,kv_fp8,attention_sink,attn_output_gate,own_indexer,hash_router}` | U | resolved layer facts (also family expressions, CT:626) | FA:1226-1233 |
| `refusals_checked[]` `{why,holds,evidence}` | C(deploy refusals) | evaluated deploy refusals | FA:1234, :1380-1390 |

## 8. `meta.json`: the subset fixed code reads (`mk.layer_task/1`)

`mkut.py run` writes meta.json (not the hook), but the hook's facts are checked against it. Always required
(UG `check_meta`:376): `schema tp tp_groups widths context_buckets phases candidate_bind target_callable regime
framework family hooks judge`, `ut_mode == lite`, `input_source == prefix`, `tol` (> 0, <= FREEZE_TOL),
`random_draws`, `integrity` (pins `mk_ut unittest.py layer_hooks.py cases.json reference_io facts`, + `hooks`
`layer_weights`), `numerics.baseline_noise`; `numerics.{fresh_tol,layer_tol,layer_tol_derivation}` absent at freeze.

| field | req | meaning | readers |
|---|---|---|---|
| `framework.{name,version,commit,image_digest,packages}` | U | installed engine identity; `name` is the pip dist checked by `importlib.metadata` and the root of every **FK** branch (`_fw_name`, UG:278: `framework.name`, else `regime.framework`, else `"vllm"`) | UG `check_framework`:744, KC:231, PD `framework_stamp`:266, GD:321, HC:554, RL:1629 |
| `framework.version_attrs`, `framework.moe_topk_order.{router_modules,sorted_flags}` | C | the framework internals the runtime guard reads, as DATA (MKSLIM4-B): attribute chains holding the version when the dist has no metadata; the native MoE router module(s) and the flag chain(s) meaning "sorts its top-k". prepare_direct copies them into `mk_guard.json` (`framework.version_attrs`, `moe_topk_order.*`); absent = the inventoried defaults `guard.VERSION_ATTRS`, `MOE_TOPK_ROUTER`, `MOE_TOPK_SORTED_FLAGS` (every task frozen before MKSLIM4) | PD `framework_stamp` / `guard_doc`, GD `installed_framework` / `moe_topk_order` |
| `regime.{serve_flags,env,engine,cuda_graph,enforce_eager,compile,kv_cache_dtype,attention_backend}` | U | deployed regime (env / flags replayed by every leg) | UG:296, :570, RX `regime_env`:302, SR:151, HC:204, :519 |
| `tp`, `widths`, `context_buckets`, `phases`, `representative_index`, `layer_indices` | U | deployment grid / identity | UG, SR, MT, HC, DG:2432 |
| `candidate_bind.{kind,file,target,impl_module,impl_attr}`, `target_callable`, `layer_kind` | U | rebind of the native class; the call target | CT:147, HC:121, DG:509, PD:860 |
| `hooks.{module,entries}` | U | hook module; `entries` must contain `probe_sequences` for Direct | PB:2063, DG:2460, FA:1864 |
| `mt.{phases,ctx_mix,verify.{q_per_req,num_reqs,cases,ctx_mix,context_buckets,topk,ragged,algorithm}}` | C | MT case model / verify grid | MT:246-456, UG:868-1083, HL:93-157 |
| `compare.{form,hidden_arg,residual_arg,unit,router,outputs,branch,topk_out,out_scale,hidden_partial}` | U | compare form of the layer output | CP, RX:1224, RL:602-929, TR, CT:133, UG:698-819 |
| `io.args[]`, `index_sets`, `judge_options`, `loaded_formats` | C | carried-arg draws; index-set declaration; closed stricter-only options; loaded param formats | UG:863, :902, :417, TR:39, HC:268 |
| `numerics.{baseline_noise,negative_controls,below_tol_controls}` | U | freeze noise and control strengths | UG:409, :437, TR:92-403 |
| `layer_harness` | C | **FK**: `cases_vllm_mt` / `cases_sglang_mt` makes a task MT without `meta.mt` | MT `is_mt`:261, HL `is_mt`:111 |
| `sgl_dsv4.env_pin.env` | C | **FK**: env vars pinned by the harness, not regime overrides | HC `_without_harness_pin`:164 |
| `vllm_tv` (presence) | C | **FK**: a verify spec next to it is refused (two sources of the verify shape) | PD:544 `SPEC_DECODE_NOT_FOR`:583 |
| `sgl_fix` | - | **FK** method record; no fixed-code reader | - |
| `verify.{k,reqs}`, `regime.env.MK_SORTED_MOE_TOPK` | C | spec-decode guard; native MoE top-k sorted by expert | PD:543-575 |

## 9. Framework-keyed fields and their neutral meaning

| where (file:line) | framework-keyed thing | neutral meaning | neutral field that would replace it |
|---|---|---|---|
| UG:68, :968, :1796 (+ :1596, :1635, :1665, :1703) | `SEQ_LENS_SEMANTICS = {sglang: prefix_excl_q, vllm: prefix_plus_q}` | do a step's seq_lens include its own Q tokens (post-write length)? | `facts/verify.json seq_lens_semantics` (already captured) |
| UG:917 | `facts/sglang_capture.json` required iff name == sglang | the engine's capture metadata record exists | none needed (no reader of its content) |
| UG:941, :944 | `verify.framework == name`; `spec_input_class` required for sglang | the record belongs to this engine; the speculative-batch class is named | `verify.spec_input_class` required when the engine has one (`facts/framework.json`) |
| UG:2459 (+ :64-65, :2308) | `sglang` flag picks OOM / pool-refusal log patterns | the engine refused to size its KV pool = resource OOM | hook-reported `oom_patterns` |
| UG:744, KC:231, GD:300-342, PD:266 | `framework.name` as the pip dist + exact version | the installed engine build equals the frozen one | `framework.{dist, version, commit}` (already neutral data) |
| FA:1054, :1334, :1508 (family JSON) | `call.framework_args[<name>]`, `applies_to.framework`, `vehicle.by_framework[<name>]` | the engine's extra non-tensor call args; the layers the vehicle keeps after the target | `layer_iface.call.framework_args` + `facts/checkpoint.json keep_layers` |
| MT:41-43/:263, HL:100-113 | `meta.layer_harness in {cases_vllm_mt, cases_sglang_mt}` | the task has the MT case model | `meta.mt` (already the primary key) |
| RL:1629-1631 | sglang → `hooks/prefix_live_sglang*.fetch_weights` | which hook fetches checkpoint weights | a hook entry `fetch_weights` |
| HC:56, :554-569 | `LHBNC_BACKENDS = {vllm: {ROCM_ATTN}}`; warning only for vllm | attention backend → KV layout | `facts/kv.json caches[].kv_layout` |
| HC:526 | env `VLLM_ATTENTION_BACKEND` | the attention backend | `meta.regime.attention_backend` |
| HC:164 | `meta.sgl_dsv4.env_pin.env` | harness-pinned env vars | `meta.regime.harness_env` |
| PD:544/:583 | `meta.vllm_tv` presence | the task was frozen in per-call verify form | `meta.mt.verify` |
| PB:454 | default `prefix_excl_q` when the record has none | same as UG:68 | require `extra.verify.seq_lens_semantics` |
| PB:1252-1508, :1343 | split K/V token-row pool branch; `hooks/layer_capture_sglang.py` | block-size-1 split pools; index-K gather | KV object `kind` + hook entry `index_k_pages` |
| GD `BACKEND_PROBES*`, `MOE_TOPK_ROUTER`, `MOE_TOPK_SORTED_FLAGS`, `VERSION_ATTRS`; :2007 | vLLM module / probe names (defaults only) | backend identity; the router sorts its top-k; where the version is; num spec tokens | data: `mk_guard.json backends_probes` (recorded with the facts; `backend_record(layer, probes)`), `moe_topk_order.{router_modules,sorted_flags}` and `framework.version_attrs` (from `meta.framework`, §8); absent: the defaults; router absent: refused unless the adapter declares `MK_TOPK_ORDER_INDEPENDENT` |
| ST (done, MKSLIM) | was: `forward_mode` duck-type → `sglang_step` | the step's (phase, T, R, Q) | `mk.step_view/1` written by the adapter's reader (`layer_author/knowledge/framework_views/<fw>_v<ver>/step_view.py`, layer-direct `references/step_view.md`) |
| op_templates `mk_stage.py` (done, WP-T; MKSLIM3-T1) | metadata / module attribute names (`block_table`, `req_to_token`, `_k_scale`, `non_spec_state_indices_tensor`, ...) | where a non-port stage argument lives | `kv.mk_fields`, mandatory (§6 "KV handle fields"); the old names only in the deprecated opt-in `op_templates/legacy_fields.json` |
| record `extra.layer_name` / `attn_module` (UG:1390) | flat-record cache id spelled per engine | cache id | `extra.kv_caches[].key` (multi shape) |

Every framework name still in fixed CODE is listed with a class and a reason in `fixed_code_symbols.json`
(`tools/fixed_code_symbols.py check`; `tests/test_fixed_code_neutral.py` fails on an unlisted one).

## 10. Cross-file invariants the validator checks

`kv.json` live caches have unique keys and `entries_per_block * tokens_per_entry == block_size`. A plain
`value_format` has `entries_per_block` as a dim of `page_shape`. Every `capture_summary.kv_caches[].path` and every
`layer_iface.pools[].path` is a kv.json cache path, and a pool's `fmt / page_size / entries_per_block` equal the
cache's `value_format / block_size / entries_per_block`. These fields agree across files: `meta.family.id` with
`layer_iface.family` and `run/family.json`; `meta.framework.name` with `layer_iface.framework.name` and
`verify.framework`; `meta.tp` with `cases.multi_rank.tp`, `layer_iface.iface.tp` and the record JSON `tp`;
`checkpoint.layer` with `meta.representative_index`. In `steps.json`, `n_steps == len(steps)` and `index` runs
0..n-1. The step count equals the sum over cases of `steps x seeds`, and the set of step `case` names equals the case
sigs. `workload.runs` cover every sig and every `meta.context_buckets`. Step phases are within `meta.phases`
(`== meta.mt.phases`). The facts_check rules of UG:827 apply (arg_roles, act profiles, index_sets, topk_out,
verify q). The record JSON of the current cache key has `n_steps` equal to the step count and `manifest` equal to
the sha of `cases.json`. With `--records`, the `.pt` is checked as well: its projection fits `record`, its step count
and `layer_index` match, its cache ids are kv.json keys / paths, `multi_cache` matches its shape, the `mk_cases`
index matches the manifest, and its verify steps carry `extra.verify` with the facts' `seq_lens_semantics`.
