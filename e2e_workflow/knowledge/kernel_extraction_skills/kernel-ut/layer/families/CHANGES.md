# families/: changes vs the mks1d drafts

Base: `$T/scratch/mks1d/10_ut_module/families/*.json` + `family.schema.json`, copied byte-for-byte first
(2026-12-21), then only the defects below were fixed. Defects were found by `judge/family.py:lint` (F-L1..F-L9),
by `tools/port_old_task_iface.py` (S1.3: 25 OLD frozen rows vs their families, report
`$T/scratch/mkdev/s13_family_resolve.md`), and by reading the OLD frozen rows' `meta.json` / `facts/*.json`.
No criterion was changed: every `record_only` flag kept its value, no required category / control / informativeness
rule was removed or made record_only, and no family rule was relaxed to make an OLD row pass. Two entries were added
as `record_only` because F-L4 requires them (C-10, C-23). The OLD rows still failing a family rule are OLD data gaps,
listed in section 3.

## 1. Fixes

| id | file | what | why | evidence |
|---|---|---|---|---|
| C-1 | family.schema.json | `facts_required` items: `string` became `oneOf [string starting with "<file>.json", object {file, when, keys, require, about}]` | J-F10 is a static rule (judge_specs 8.3) but the drafts' entries were prose with conditions ("when target_verify is frozen") and value constraints ("topk == 1") that no code could check | drafts' `facts_required` text; `family.py:_jf10` |
| C-2 | decoder_attn_indexer_2pool | layer_role `kv.caches[*].path matches 'indexer'` became `kv.caches[0].path matches 'indexer' or kv.caches[1].path matches 'indexer'` | F-L5: `[*]` is not in the language. The meaning is the same because the sibling condition fixes `kv.caches.length == 2` | lint |
| C-3 | decoder_attn_indexer_2pool | `model_type` + `minimax_m3_vl` | J-F0 contradicted T19: its served config's model_type is `minimax_m3_vl` and its `text_config` has no model_type | T19 `meta.model_path/config.json` |
| C-4 | decoder_attn_indexer_2pool | `facts_required` changed to objects: `verify.json` when `'target_verify' in task.phases` (keys q_per_req, layer_builders; require speculative_config_source == 'engine_args' and topk == 1); `prefix_topk.json` when `task.prefix_topk is not null` | C-1. The draft's conditions and constraints are kept. `prefix_topk.json` stays required (see 3.1) | T26 `facts/verify.json` |
| C-5 | decoder_residual_1pool | added refusal `cfg: layer_types[j] == 'linear_attention'` | the facts refusal `kv.caches[0].kind == 'recurrent'` can never hold on OLD facts (`facts/kv.json` has no `kind`), so T16 / T17 (linear) would be admitted. This only tightens membership. S1.3 cross-check: each of the 25 rows is accepted by exactly its own family | T16 / T17 `facts/kv.json`; `config.json` `text_config.layer_types` |
| C-6 | linear_state_decoder | informativeness `state_carried`: the prose became `exists step: index >= 1 and state_in.linear_state is not null and state_in.linear_state != steps[0].state_in.linear_state` | F-L5. `record_only: true` is unchanged | lint |
| C-7 | linear_state_decoder | `facts_required` changed to the object `{file: kv.json, keys: [caches[0].state_layout]}` | C-1 (same content) | — |
| C-8 | sglang_dsa_decoder | `call.args`: removed `forward_batch`; it stays in `framework_args` | it is a framework argument, not a captured tensor argument. OLD call_names are `positions, hidden_states, residual[, prev_topk_indices]`, so with it in `args` every SGLang row failed resolve / J-F2. Same layout as decoder_residual_1pool / dsv4_hc_unfused_sglang | T06 / T07 / T08 `facts/layer.json call_names` |
| C-9 | sglang_dsa_decoder | `outputs.topk_indices` / `inputs.prev_topk_indices` / `... present` became `iface.outputs.topk_indices is not null` / `iface.inputs.prev_topk_indices is not null` (informativeness + 2 category `when`s) | F-L5: `outputs` / `inputs` are not roots and `present` is not an operator. The meaning is unchanged | lint |
| C-10 | sglang_dsa_decoder | added category `state:prev_topk_indices`, `record_only` (`_src` names S-5), same `when` as `prev_topk` | F-L4 requires a `state:<name>` entry per deferred input. It is record_only because `controls.category_problems` matches by category name: a non-record-only entry would be stricter than OLD, whose criterion is the unchanged `prev_topk` category (corrupt_prev_topk) | lint; `judge/controls.py:category_problems` |
| C-11 | sglang_dsa_decoder | `facts_required`: `index_sets.json: {topk_out: ...}` became `topk_out.json` (keys declaration.width / pad / sentinels) when the top-k output is present; `verify.json` when target_verify (keys + require topk == 1 and ragged_verify_mode == 'static') | the draft named the wrong file. The OLD fact is `facts/topk_out.json` (`topk_out.facts_problems`:419); T07's `facts/index_sets.json` declaration is `{}` | T07 facts; T06 / T08 `facts/verify.json` |
| C-12 | dsv4_hc_vllm | `outputs` order changed to `x, residual, post_mix, res_mix` (was x, post_mix, res_mix, residual) | `outputs` are the returned values in order. OLD T01-T04 return `[T,H], [T,hc,H], [T,hc,1], [T,hc,hc]`, and `meta.compare.outputs` (OLD `freeze_layer.io_roles`:746, return order) is x, residual, post_mix, res_mix | T01-T04 `facts/layer.json out`, `meta.compare.outputs` |
| C-13 | dsv4_hc_vllm, dsv4_hc_unfused_sglang, dsv4_hc_fused_sglang | `ratio_filter: "any"` became `"true"`; `compress_ratio in (4, 128)` became `compress_ratio in [4, 128]` | F-L5: `any` is not a name and tuples are not literals | lint |
| C-14 | dsv4_hc_vllm | informativeness `c4_selecting_step` became `if compress_ratio == 4: every ph in task.phases: exists step: phase == ph and max(seq_lens) >= 4 * (index_topk + 1)` | F-L5 ("exists step per phase" is not in the language). Steps record `seq_lens`, not `seq_len`. `record_only` is unchanged | OLD `facts/steps.json` |
| C-15 | dsv4_hc_vllm | `facts_required`: "kv.json multi_cache true ..." became `{file: kv.json, keys: [...], require: length(facts.kv.caches) == length(iface.pools)}` | "multi_cache true" contradicted T03 (swa_hash binds ONE cache, `multi_cache: false`). The draft's intent (one entry per bound cache) is kept as the `require` | T03 `facts/kv.json` |
| C-16 | dsv4_hc_unfused_sglang | `call.returns` changed `tensor` to `tuple`; `call.args` + `prev_residual?, prev_post?, prev_comb?` (inputs: optional, `null_when: "true"`); added refusal `arg: prev_residual is not null or prev_post is not null or prev_comb is not null` | resolves F-O1. OLD T05 calls the layer with those three names (all None) and gets `[hidden_states, None, None, None]` back. Without them the instance names undeclared arguments. A non-null prev_* is the fused path (the existing deploy refusal); the `arg` entry is its machine-checkable half | T05 `facts/layer.json call_names / out` |
| C-17 | dsv4_hc_unfused_sglang | informativeness `c4_selecting_step`: the prose became `if compress_ratio == 4: every ph in task.phases: exists step: phase == ph and max(seq_lens) >= 4 * (index_topk + 1)`; `c128_group_end`: the prose became an expression over the step-record fields `case_rank`, `seq_step`, `positions` (documented in `_fields`) and `task.steps` | F-L5. Neither is record_only, both before and after | lint |
| C-18 | dsv4_hc_unfused_sglang | `facts_required` changed to objects; `sgl_dsv4.json` keys = `compress_ratio, decode_deployed, index_k_preshuffle, index_k_fp8` | C-1. OLD `sgl_dsv4.json` has no `index_topk` / `index_k_layout` / `caches`: index_topk is `cfg.index_topk`, the layout is `index_k_preshuffle` / `index_k_fp8`, and the caches are `facts/kv.json`'s | T05 `facts/sgl_dsv4.json` |
| C-19 | dsa_topk_consumer_vllm | refusal `cfg: "producer unresolvable"` became `deploy: "producer unresolvable"` | F-L5: prose in a machine key. It is still enforced: J-F0 requires it in `refusals_checked` with `holds: false` | lint |
| C-20 | dsa_topk_consumer_vllm | informativeness `max(seq_lens) > shared_state.topk_indices_buffer.width` became `> index_topk` | inside `exists step:` the name resolves to a (missing) step field, so the draft rule could never hold. `width_from` of that buffer is `cfg.index_topk` | lint; the family's `shared_state[0].width_from` |
| C-21 | dsa_topk_consumer_vllm | controls `stk_stale`, `stk_drop_last`: category `diagnostic` became `state:topk_indices_buffer` | F-L3: `diagnostic` is not a category (and is an F-L6 word). `required: false` is unchanged, so they still never satisfy a category | lint |
| C-22 | dsa_topk_consumer_vllm | `facts_required` changed to the object `{file: consumer_topk.rank{r}.json, keys: [...]}` | C-1 | — |
| C-23 | dsv4_hc_fused_sglang | added category `state:prev_post`, `record_only` (`_src` names S-5) | F-L4 (the draft's own `_open` note: prev_post has no OLD control) | lint |
| C-24 | dsv4_hc_fused_sglang | informativeness `prev_state_nontrivial`: the prose became `every step: state_in.prev_post.absmax > 0 and state_in.prev_comb.offdiag_absmax > 0` (summary fields in `_fields`) | F-L5. Still not record_only. The draft hint calls it an S0 proposal to be confirmed in S2 (open: decide whether it should be record_only) | lint |
| C-25 | dsv4_hc_fused_sglang | `facts_required` changed to objects (`sgl_mhc.json` require hc_fused == true and mhc_fusion in the list; `sgl_dsv4.json` in the OLD format of C-18 + require `index_topk in [512, 1024]`) | C-1, C-18 | T05 `facts/sgl_dsv4.json` |
| C-26 | linear_state_decoder | refusal `deploy: phase target_verify` replaced by four refusals (target_verify with decode; not vLLM tv1; a non-GDN state builder; a windowed cache); `phases_supported` + `target_verify`; required categories + `tv`, `tv_state` (when `'target_verify' in task.phases`); controls `tv_decode_metadata`, `tv_state_accepted`, `tv_state_columns`; `facts_required` + `verify.json`, `kv.json caches[0].state` | MKSYNC: OLD efb9aa57 hybrid verify generation (c89819e9, dabd9a49); the refusal it replaces was OLD 044c6464's `vllm_tv` hybrid refusal, OLD lifted it for `--phases target_verify` alone | OLD efb9aa57 cases_vllm_tv.init_problems / STATE_CONTROL_*; tests/test_tools_vllm_tv_hybrid.py |
| C-27 | decoder_residual_1pool | required category `tv` when `'target_verify' in task.phases and task.vllm_tv is not null` | MKSYNC: OLD judged the tv controls on every tv1 task (verify_freeze `_vllm_tv_control_pin`), incl. a full-attention layer of a hybrid model; stricter than before (the family had no tv requirement) | tests/test_ut_gates_tv_ring.py |
| C-28 | (catalogue) | category `tv_state` = `tv_state_accepted`, `tv_state_columns` (`judge/controls.py:CATEGORIES`, `judge/family.py:CATALOGUE`) | MKSYNC: OLD efb9aa57 VLLM_TV_STATE_CONTROLS | — |

## 2. Language as implemented (`judge/family.py`, families.md 1.3)

The drafts needed these forms, which `family.py` accepts. All are closed and none runs Python:
- arithmetic `+ - * // %`, used by `4 * (index_topk + 1)`
- `is not null` and `not matches`
- `exists x in <path>: E` / `every x in <path>: E`, alongside `exists step:` / `every step:`
- `.length` as a path suffix, alongside `length(..)`
- integer subscripts `[0]` / `[-1]`, alongside `[j]`
- the root `steps`
- name lookup inside a list of `{name: ..}` objects (`iface.outputs.topk_indices`)

A cond's `cfg` / `facts` / `arg` key sets the default root for bare names. `gfx` refusals are globs (`gfx95*`).

## 3. OLD rows that still fail (no family defect)

| row(s) | rule | why |
|---|---|---|
| T09 T10 T11 T25 T26 | J-F10 `prefix_topk.json` | OLD data gap: the GLM-I11 prefix top-k stamp lives in `meta.prefix_topk`; OLD never wrote `facts/prefix_topk.json`. The new capture step must write it (kept: not relaxed) |
| T16 T17 | J-F10 `kv.json caches[0].state_layout` | OLD data gap: only guard_record tasks recorded `state_layout`; the new capture must write it (kept: not relaxed) |

## MKDRAFT-3 (drafter family)

| id | family | change | why | evidence |
|---|---|---|---|---|
| D-1 | sglang_dsa_draft (new) | DRAFTER_DESIGN 3.2 with section 11: `call.order` `declared` (the schema has no `fixed`), the per-phase notes of inputs / outputs moved into `meaning` / `_note` (the closed schema has no `phases` key there), informativeness written in the expression language over `facts.draft.*` and the facts/steps.json evidence fields, controls targeting `input:<declared input>` (new F-L3 target form), refuse_when gains the seed chain-reuse shape (11.6) | the design sketch was not lintable as written; meaning unchanged | tests/test_family_draft.py |
| D-2 | (schema / catalogue) | `phases_supported` enum + `draft_extend` / `draft_decode`; family.CATALOGUE and controls.CATEGORIES + the eight drafter categories; `TARGET_PREFIXES` + `input:` | the drafter family needs them; no existing family uses them | tests/test_family_draft.py::test_target_families_unchanged_by_the_new_forms |

## MKDRAFT3-tv (SGLang target_verify negative control)

| id | family | change | why | evidence |
|---|---|---|---|---|
| V-1 | (catalogue) | category `tv_block` = `tv_block_*` (`judge/family.py:CATALOGUE`, `judge/controls.py:CATEGORIES`); `controls.PHASE_AIMED = {"tv_block": "target_verify"}`: a `tv_block` control satisfies the category only when one of its failing cases in a check it declares (finite error or exact KV-write evidence) has a target_verify sig (`eval_task_control` records `aimed_phase` / `failing_phases` for such controls only; `category_problems` filters on it) | a frozen SGLang verify task had no negative control aimed at the verify step (OLD's `tv` controls are vLLM tv1 only); the phase filter keeps a control caught only on decode cases from standing for it (stricter) | tests/test_tv_block_sglang.py |
| V-2 | sglang_dsa_decoder, dsv4_hc_unfused_sglang, dsv4_hc_fused_sglang | required category `tv_block` when `'target_verify' in task.phases`; controls `tv_block_pos0` (kind shift, target `framework:self_attn.positions`, checks eager + sequence) and `tv_block_skip_last_slot` (kind skip_write, target the token pool, checks sequence), both `required: false` (the requirement is the category: at least one caught on a target_verify case) | the families an SGLang target_verify task can resolve to; non-`custom` kinds so no `control_body` hook is demanded (U-L1 unchanged); bodies `examples/sglang/control_bodies_sglang.py` `TV_BLOCK_CONTROL_BODIES` (labelled ca4bedfffa / 5d9c956f8e) | tests/test_tv_block_sglang.py; `$T/scratch/mkmtp/draft3/logs/tv_equiv.*` |
| V-3 | decoder_residual_1pool | the same, when `'target_verify' in task.phases and task.framework.name != 'vllm'` | the one family both frameworks use: a vLLM verify task keeps exactly its `tv` rule (C-27); an unknown framework is required (fail closed) | as V-2 |

Not changed: every decode-only task and every vLLM task (tv_equiv: 194 metas under `$S/runs`; the vendored-family view
is identical old vs new code for all 173 with a `run/family.json`; with the branch family the effective view changes
only for the 12 SGLang target_verify metas: T05 copies, T07V, T07V_r5diag). Those were frozen without the control:
after the re-pin S1f refuses their old `run/family.json`, the re-vendor copies these bytes, and J-F5 then refuses them
until a `tv_block` control is added and caught (re-freeze of the controls step + its meta record); no scoping by
freeze date or version.

| V-4 | (tool) | `tools/plan_controls.py` `tv_block_plan` (called from `generate` and `generate_sgl_dsv4`): a task whose family (`families/<meta.family.id>.json`) requires `tv_block` with its `when` holding on the task (as J-F5 evaluates it; unevaluable: required; no family recorded yet: phase target_verify and the framework example has the bodies) gets `tv_block_pos0` / `tv_block_skip_last_slot` rendered from `TV_BLOCK_*` (kind = name, controls.json `{checks, bug, category: tv_block}`); an example copy without them: SystemExit | a new SGLang verify freeze gets them without hand edits; every other task's controls/ is byte-identical (`$T/scratch/mkmtp/draft3/logs/tv_gen_equiv.json`: 149 metas run (75 vLLM, 60 SGLang decode-only: byte-identical), only the 14 SGLang target_verify ones differ, and only by the two tv_block dirs + entries) | tests/test_tv_block_sglang.py, test_tools_sgl_dsv4 |
