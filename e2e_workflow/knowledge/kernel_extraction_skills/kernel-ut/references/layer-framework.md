# Layer hooks and the framework: where the internals live, what each example touches, how to adapt

A layer task is judged by fixed code (the UT judge vendored as `<task>/mk_ut/`, the layer-author judge,
`mk_runtime`, op_templates device code, `prepare_direct`) that reads only the framework-neutral task interface:
`layer/interface/README.md` (artefacts, schemas) checked by `layer/tools/check_interface.py`. Everything that knows a
vLLM / SGLang module path, class, attribute, metadata field, CLI flag or backend is **method**: the task's own
`layer_hooks.py` + `hooks/`, started from the examples under `layer/examples/`. A new framework release is handled by
editing the task's copy of those files, never fixed code (U20; `layer/interface/fixed_code_symbols.json` lists every
framework name left in fixed code and why it is version-independent).

## 1. Version labels (what each example was written for)

| example | framework build (commit) | rows frozen + cold-verified with it |
|---|---|---|
| `vllm/hooks/` + `shared/hooks/`, shims `decoder_residual_1pool/vllm_mt`, `decoder_attn_indexer_2pool/vllm_mt` | vLLM `0.32.1rc1.dev602+g5d35ce393` (5d35ce393) | T13, T13n, T16, T16n, T19, T19n (MKUT8) |
| same files, unchanged | vLLM `0.34.1rc1.dev173+g5aea30579` (5aea30579) | T11, T03 (MKUT8; T03 with the proven `dsv4_hc_vllm` shim) |
| `sglang/hooks/` + `shared/hooks/`, shim `decoder_residual_1pool/sglang_mt` | SGLang `0.5.23.dev20261126+g512127045d` (512127045d) | T15, T15n |
| same files, shim `sglang_dsa_decoder/sglang_mt` | SGLang `0.0.0+gca4bedfffa` (ca4bedfffa) | T07 |
| same files + the drafter extras (`vendor_hooks.py` on a drafter task: `probe_seq_draft.py`, `control_bodies_sglang.py`, `mt_cases_draft.py`), shim `sglang_dsa_draft/sglang_draft` (MKDRAFT3 G3; its drafter generator / replay harness `HARNESS` not written yet) | SGLang `0.0.0+gca4bedfffa` (ca4bedfffa) | none yet (T07D, DRAFT_RUNBOOK) |
| proven-only (§5): vLLM tv1 files + `decoder_attn_indexer_2pool/vllm_tv` | vLLM `0.32.1rc1.dev602+g5d35ce393` | T26 (MKGEN) |
| proven-only (§5): SGLang DSv4 files + `dsv4_hc_unfused_sglang/sglang_mt` | SGLang `0.0.0+g5d9c956f8e`, gfx942 HIP radix | T05 (MKUT8, MKGEN, MKE2E) |

A frozen task records its build in `meta.framework` (`name`, `version`, `commit`, `packages`); the in-tree shim
headers say `WRITTEN FOR ...`. The hooks detect capabilities on the objects they use (`ut_contract.variant`, the
`CAPS` of `fw_vllm.py` / `fw_sglang.py`) and stop with `UnknownInterface` on a shape they do not know.

## 2. The neutral half (stays code, framework-free)

| code | consumes / produces | note |
|---|---|---|
| `shared/hooks/facts_writer.py` | writes `facts/*.json` (interface §2-§3) from the capture's records | reads records the harness made; its framework words are record keys (`sglang_capture`) and opt-in registries (`sgl_dsv4`, `topk_out`) loaded only when meta declares them |
| `probe_sequences/probe_seq.py` | builds the `probe_sequences` return (interface §6, `probe_step`) from a `DecoderCases` | framework calls go through the harness object it is given |
| `shared/hooks/mt_cases.py`, `ut_contract.py` | the MT case grid (`cases.json` rows) / the capability mechanism | stdlib only; also the bodies of the layer-author layer-contract tools |
| `examples/tools/generate_meta.py`, `layer/tools/*` | read only the task (meta, facts, the cached reference, `hooks/`) | run as-is; a refusal is a fact about the row |

## 3. Adapting the hooks to another framework version (steps)

1. **Identify the build.** In the container: the installed version and commit (`python3 -c "import vllm;
   print(vllm.__version__)"`, `pip show`, the `+g<sha>` suffix) and the source tree at that commit (an image's
   `/sgl-workspace/sglang` checkout may sit at another commit than the installed package: read the installed one).
   `deploy_meta.py` records it in `meta.framework`.
2. **Vendor the nearest example.** `layer/tools/vendor_hooks.py --fw <fw> --task T` (add `--proven` for a vLLM
   target_verify or SGLang DeepSeek-V4 task) and `--shim <family>/<fw>_mt`; pick the row in §1 closest in version
   and family (`vendor_hooks.py --list [--proven]` names every package file and shim it writes; each is byte-checked
   against the c3832199 snapshot by `tests/test_materialise_all.py`).
3. **Find what moved.** For each file you will run, take its touch points (§4, §5) and look them up in the
   installed source: `grep -rn "<class or attribute>" <site-packages>/<fw>/`, the module path still importable, the
   dataclass / msgspec fields, the builder signature, the parser flags. A CPU import check of the shim (`python3 -B
   -c` loading `layer_hooks.py` with the task's meta) shows a missing module before any GPU work.
4. **Edit one task-local helper per interface.** Change the task's `hooks/fw_vllm.py` / `hooks/fw_sglang.py` (or
   the file that owns the touch point); branch on a detected capability (attribute, signature parameter, field),
   never on a version string; an unrecognised shape raises `UNKNOWN_INTERFACE <what>`; a deliberate fallback is
   recorded in `facts/framework.json` `variants_ran`. Keep the record shapes the interface fixes.
   **KV handle roles (`mk_fields`, mandatory).** Every KV handle class the hooks build (`DecodeKV`, `MultiKV`,
   `VerifyKV`, a new one) declares where each op template role lives, `mk_fields = {role: dotted path(s)}`
   (`layer/interface/README.md` §6; `cases_vllm.MK_LAYER_FIELDS` for the layer roles): when a metadata field or
   module attribute is renamed, edit these paths with it. The layer-author launchers refuse an undeclared role
   (no fallback); `layer/tests/test_mk_fields_hooks.py` checks the in-tree classes.
5. **Re-stamp what pins bytes.** A file under a `KNOWN_SHA` registry (`cases_sglang_r1`, proven `cases_vllm_tv`)
   needs its new sha256 after you re-check the registry's patch points; `write_cases.py` re-hashes `hooks/`.
6. **Capture, then validate the interface.** `mkut.py run --step capture` writes the reference and `facts/`; then
   `python3 -B $KUT/layer/tools/check_interface.py --task T` must exit 0 (schemas + cross-file invariants). A field
   the new version cannot produce is a refusal to report, not a field to drop.
7. **Let the unchanged judges decide.** `mkut.py run` through generate / controls / lock and `verify ut`: the
   generic controls (`skip_kv_write@<pool>`, ...) catch a wrong `kv_rows` / pool mapping, R-gates a wrong replay.
   Never edit `layer/judge/`, `mkut.py`, the generation tools or the families to get past a framework change.
8. **Record it.** Say in `REPORT.md` which touch points changed and keep the edited files in `meta.integrity`
   (pinned by generate). When the change is general, port it back into the example with a new `WRITTEN FOR` label.

## 4. Touch points of the in-tree harness (where to look in the installed source)

vLLM (`shared/hooks/`, `vllm/hooks/`):

| file | does | framework internals it reads (look these up) | interface it feeds |
|---|---|---|---|
| `fw_vllm.py` | the vLLM shim: engine args / config, TP init, forward context, KV-cache spec + views, graph capture, workspace | `vllm.engine.arg_utils.EngineArgs`, `vllm.config.set_current_vllm_config`, `vllm.distributed` (`init_distributed_environment`, `initialize_model_parallel`, `get_tp_group`, `parallel_state.graph_capture`), `vllm.forward_context.{get,set}_forward_context`, `vllm.v1.kv_cache_interface.AttentionSpec`, `vllm.v1.attention.backend.CommonAttentionMetadata`, `vllm.v1.worker.utils.AttentionGroup`, `vllm.v1.worker.workspace`, `vllm.v1.core.single_type_kv_cache_manager.SlidingWindowManager`, batch invariance | `facts/framework.json` variants, the rebuilt layer |
| `cases_vllm.py` | `LayerEnv` (one TP worker, one layer, captured tensors restored, decode metadata by the backend's own builder on a compact KV cache) + `DecoderCases` (every hook) | `vllm.v1.kv_cache_interface.{KVCacheTensor, create_kv_cache_views, compute_layout_strides}`, `vllm.v1.core.kv_cache_planning.get_global_kv_cache_groups`, `vllm.model_executor.model_loader.utils.get_model_architecture`, `vllm.platforms.current_platform`, the fused-MoE grouped-top-k router module, `vllm.ir.op.IrOp`, `vllm_config.{cache,model,compilation}_config` | the hook protocol; `kv_rows` keys = `facts/kv.json` `caches[].key`; `DecodeKV` / `MultiKV` `mk_fields` (backend metadata names) |
| `layer_capture.py` | forward hooks on the layer and its submodules: inputs / outputs / boundaries per step, KV layer configs | `vllm.forward_context.get_forward_context` (`attn_metadata`), `vllm.config.get_current_vllm_config`, `vllm.v1.worker.gpu.attn_utils.{get_kv_cache_spec, customize_attention_spec}`, `model_loader.utils.process_weights_after_loading` | the capture record (interface §4), `facts/kv.json`, `steps.json` |
| `prefix_live.py` | the vehicle: model truncated at L built from the pruned checkpoint, its prefix layers make the inputs and KV history | `model_loader.utils.initialize_model`, `utils.torch_utils.set_default_torch_dtype`, `EngineArgs`, `set_forward_context`, `CommonAttentionMetadata`, `KVCacheTensor` views | `cache/ref.*` via `mk_ut/synth_ref.py`, `layer_weights/`, `facts/prefix_rank<r>.json` |
| `cases_vllm_mt.py`, `prefix_live_mt.py` | MT (per-request contexts) harness / generator over the two above | `set_forward_context`, `set_current_vllm_config` only | `cases.json` MT rows |
| `fw_vllm_verify.py` | spec-decode verify metadata (R x Q rows) | `vllm.config.SpeculativeConfig` (+ `speculative.SpeculativeMethod`, `MTPModelTypes`), `v1.attention.backends.utils.split_decodes_and_prefills`, `CommonAttentionMetadata.max_decode_query_len`, `kv_cache_interface.MambaSpec` | `facts/verify.json` (with tv1) |

SGLang (`sglang/hooks/`):

| file | does | framework internals it reads | interface it feeds |
|---|---|---|---|
| `fw_sglang.py` | the SGLang shim: `ServerArgs` / CLI parse, `TpModelWorker`, parallel runtime, decode `ForwardBatch`, graph capture, KV buffers | `sglang.srt.server_args.ServerArgs`, `managers.tp_worker.TpModelWorker`, `distributed.bootstrap.init_parallel_runtime`, `distributed.get_tp_group` / `parallel_state.graph_capture`, `model_executor.forward_batch_info.{ForwardBatch, ForwardMode}`, `model_executor.forward_context`, `runtime_context.{publish, SpawnRanks, get_model}`, `models.registry.ModelRegistry`, `mem_cache.kv_index_translator.KVIndexTranslator.bind_runner_slots`, `pool.get_{key,value}_buffer`, `runner.spec_algorithm` | `facts/framework.json`, the rebuilt layer |
| `cases_sglang.py` | `LayerEnv` / `DecoderCases` with `cases_vllm`'s interface; residual stream, deferred all-reduce | `layers.layer_boundary.{factories, output.UnreducedOutput, residual.stream.ResidualStream, residual.add_norm.PLAIN_ADD}`, `model_executor.forward_context.ForwardContext`, `model_loader.loader._modules_with_quant_method`, `utils.common.BumpAllocator`, `forward_batch.{seq_lens, positions, req_pool_indices, residual_stream}` | the hook protocol; K under the kv.json key, V under `<key>:v` |
| `layer_capture_sglang.py`, `layer_capture_sglang_mt.py` | the recorder: `layer(positions, hidden_states, forward_batch)` with the residual in `forward_batch.residual_stream` and owed (un-all-reduced) partials; verify recorder | `layers.radix_attention`, `mem_cache.swa_memory_pool` (`full_to_swa_index_mapping`), `forward_batch.{out_cache_loc, seq_lens, req_pool_indices, spec_info}`, `speculative.{eagle_info, dflash_info}` | capture record, `facts/kv.json`, `facts/sglang_capture.json` |
| `cases_sglang_mt.py` | MT (per-request contexts, verify) harness over `cases_sglang` / `cases_sglang_topk` | `forward_batch.{seq_lens, positions}` only | `cases.json` MT rows |
| `prefix_live_sglang.py`, `prefix_live_sglang_mt.py` | the vehicle inside SGLang's own `TpModelWorker` truncated after L+1; prefill / extend batches; MT and verify batches | `forward_batch_info.{ForwardBatch, ForwardMode, compute_position, enable_num_token_non_padded}`, `forward_batch.extend_*`, `mem_cache.kv.alloc.{runner_ids, iteration_ids}`, `kv_loc_plan.KVLocPlan.bind`, `KVIndexTranslator.own_plan`, `runtime_context.get_schedule`, the aiter MoE runner | `cache/ref.*`, `layer_weights/`, `facts/prefix_rank<r>.json` |
| `fw_sglang_verify.py` | `TARGET_VERIFY` batches the way SGLang's own synthetic verify batch is built | `speculative.{eagle_info.EagleVerifyInput, dflash_info.DFlashVerifyInput, eagle_utils, spec_info}`, `forward_batch_info.CaptureHiddenMode`, `layers.attention.{base_attn_backend, verify_mask}`, `runner.{attn_backend, decode_num_tokens_per_req}`, `environ.envs` | `facts/verify.json` |
| `cases_sglang_r1.py`, `fw_sglang_r1.py`, `prefix_live_sglang_r1.py` | opt-in repairs (`meta.sgl_fix` r1) patched onto the task's loaded modules: vehicle config, KV pool request, hybrid state slots, MRoPE, deterministic inference | `fw_sglang_r1.SGLANG_READS` (every read probed with getattr): `configs.model_config`, `mem_cache.memory_pool`, `batch_invariant_ops`, `speculative.spec_utils`, `forward_batch.{mrope_positions, forward_mode}`, `pool.get_index_k_buffer` | refusals with reasons; `KNOWN_SHA` pins the harness bytes it patches |
| `cases_sglang_topk.py`, `topk_out.py` | a layer that returns its own top-k (DSA indexer) | `model_executor.forward_context`, `forward_batch.seq_lens` | `facts/topk_out.json`, `meta.compare.topk_out` / `meta.topk_io` |
| `fw_sglang_draft.py` | DRAFTER tasks (`meta.mt.schema` `mk.mt/2`, MKDRAFT-3; new, not an OLD port; WRITTEN FOR ca4bedfffa): the two draft step kinds, the seed a draft decode consumes, the entry checks (`rot_weight` refused), `draft_facts` read from the live entry owner / draft worker / runners + `observe_*` on eager draft steps | `fw_sglang_draft.SGLANG_READS` (resolved in the ca4 tree by `tests/test_fw_sglang_draft.py`): `models.deepseek_nextn.DeepseekModelNextN.{forward, enorm, hnorm, eh_proj, decoder, shared_head, rot_weight}` + `_is_cuda`, `ForwardMode.is_draft_extend_v2`, `forward_batch.reuse_dsa_topk_indices`, `spec_info.{hidden_states, dsa_topk_indices, dsa_seed_topk_capture, dsa_seed_topk_select, select_index}`, `layers.attention.index_topk_share`, `EagleDraftWorker.{index_share_for_mtp_iteration, dsa_seed_topk_width, seed_dsa_topk_from_draft_extend}`, `configs.model_config.get_dsa_mtp_topk_width`, `residual.batch.final_norm` | `facts/draft.json`, the steps evidence fields |
| `draft_capture_sglang.py` | the DRAFTER capture harness (MKDRAFT3 G3; new, WRITTEN FOR ca4bedfffa): `check_draft_worker` (the live draft worker vs meta.mt.draft before anything runs), `DraftRecorder` on the live entry owner (every draft step: positions, seq_lens, h, the seed the decoder got, the extend's accept counts / select / seed capture, post / pre-norm outputs) -> observations + per-step evidence, `capture_finalize` (facts/draft.json + `observed`, evidence merged into facts/steps.json 1:1), `control_body` (DRAFT_CONTROL_BODIES as context managers), the vehicle map (prune_checkpoint `draft=True` result `draft_layer`) | `draft_capture_sglang.SGLANG_READS` (resolved in the ca4 tree by `tests/test_draft_capture_sglang.py`): `DeepseekModelNextN.{forward, decoder}`, `DeepseekV3ForCausalLMNextN.model`, `DeepseekV2DecoderLayer.forward` (`prev_topk_indices`), `forward_batch.{seq_lens, batch_size, spec_info}`, `EagleDraftExtendInput.{num_accept_tokens, num_front_tokens, select_index, dsa_seed_topk_capture}`, `EagleDraftWorker.{draft_runner, target_worker, speculative_num_steps, speculative_num_draft_tokens, topk, ...}`, `TpModelWorker.model_runner`, `ModelRunner.{model, is_draft_worker}` | `facts/draft.json` (+ `observed`), the steps evidence fields |
| `draft_harness_sglang.py` | the drafter generator / probe-env driver (the shim's `HARNESS`; MKDRAFT3 G3; WRITTEN FOR ca4bedfffa, never run on a GPU): the G1 vehicle (`prune(..., draft=True)`), the engine from the serve flags (speculative flags == meta.mt.draft), the capture plan + reference index, `EagleDraftWorker` over the target `TpModelWorker`, cycles through the worker's own `_draft_extend_for_decode` / `draft`; `ProbeEnv` (probe_seq_draft ENV_CALLS + `window_of` / `mwin_of`), `draft_seed` / `draft_bind`. Unverified (NotImplementedError naming the unknown): the cycle batches (`BATCH_READS`), the replay, `call` / `call_native` / `draft_carry`, the probe's live pools | `draft_harness_sglang.SGLANG_READS`, `BATCH_READS` (derived from the ca4 source by `tests/test_draft_harness_sglang.py`) | the capture's draft steps, the probe sequences |
| `draft_replay_sglang.py` | the drafter REFERENCE RECORD and REPLAY (MKDRAFT5; WRITTEN FOR ca4bedfffa, proven on GPU: 70/70 T07D steps native replay == record bit for bit, eager and CUDA graph): `RefTap` over the DraftRecorder records per reference step args (e, h, positions, seed) / out (branch, residual at `residual_batch.complete_output`, seed) / the draft pool KV window / the seed as canonical sequence positions (`extra.topk_out`) / the router input; the replay re-runs the same scheduler driver for the batch STRUCTURE (forward batch copy, ForwardContext, owned metadata, req_to_token rows; checked against the record) and reads every DATUM from the record; `canonical_indexer` (SGLang's top-k order is run-dependent at long context); `DraftCases` = the rank protocol (eager / random / sequence / kv_write / graph replay / timing / independence), `kv_rows` | `draft_replay_sglang.SGLANG_READS` | the cached reference (synth_ref), every UT check of a drafter task |

## 5. Proven-only variant harnesses (not in the tree)

`vendor_hooks.py --fw <fw> --task T --proven` writes them (rev `vendor_hooks.PROVEN_REV`, byte-exact; also in every
frozen task of that generation), plus `hooks/mk_fields.json`: its KV classes predate `mk_fields`, so they are declared
by class name (`layer/examples/proven_mk_fields.json`; prepare_direct gives it to the launchers). Extra steps per generation: `layer/examples/tools/README.md` §Generations.

| generation | files | does | framework internals | interface |
|---|---|---|---|---|
| vLLM target_verify tv1 (`meta.vllm_tv`, T26) | `cases_vllm_tv` (registry, `KNOWN_SHA`, control plan, `install`), `vllm_tv_guard` (every verdict-bearing check, both tv controls), `fw_vllm_tv` (replay: subclasses of the pinned bases), `prefix_live_vllm_tv` (generator wrapper) | freeze and replay of spec-decode verify steps on the MT harness | `kv_cache_interface.{KVCacheTensor, create_kv_cache_views, compute_layout_strides, get_block_table_width}` (or `v1.worker.block_table`), `forward_context.get_forward_context`, `v1.attention.backends.utils`, `kv_cache_interface.AttentionSpec`; hybrid / QSA models: `models.qwen4_exp.amd.{model, qsa}` | `facts/verify.json`, `meta.vllm_tv`, controls `tv_skip_last_kv_slot` / `tv_decode_metadata` (+ hybrid `tv_state_*`) |
| SGLang DeepSeek-V4 (`meta.sgl_dsv4`, T05) | `sgl_dsv4` (registry + pure helpers), `cases_sglang_dsv4_mt` (mixins over the MT harness), `layer_capture_sglang_dsv4` (decode + verify with every cache), `prefix_live_sglang_dsv4` (generator) | one layer with five logical caches keyed by `self_attn.attn_mqa`'s layer id: SWA ring rows of the unified KV, compressed rows, compressor state, c4 indexer K + its compressor state | `models.deepseek_v4` (`DeepseekV4DecoderLayer`, keyword call `positions, hidden_states, forward_batch, input_ids, input_ids_global, prev_residual, prev_post, prev_comb` -> 4-tuple), `models.deepseek_v4_boundary`, `layers.attention.{deepseek_v4_backend_hip_radix, dsv4.indexer, dsa.utils}`, `mem_cache.{deepseek_v4_memory_pool, deepseek_v4_compress_state}` (`get_unified_kv`, `get_attention_compress_states`, `get_indexer_compress_states`, `get_index_k_page_size`, `request_window`, `unified_swa_ring_size`), `kernels.ops.quantization.fp8_kernel.is_fp8_fnuz`, `environ.envs` | `facts/sgl_dsv4.json`, `facts/sgl_dsv4_env_pin.json`, five `kv.json` pools, `meta.sgl_dsv4` |
| vLLM DeepSeek-V4 shim (T03) | shim only: the 2-pool vllm_mt shim + `PREFIX_TOPK = False`, `RECORD_KV_FORMAT = True` (`_record_kv_format`) | records the harness's live KV format | the live `kv_cache_spec` (`fp8` = packed `fp8_ds_mla` in that build) | `facts/kv.json` format `bytes:fp8_ds_mla` (U41) |

## 6. Where the knowledge of every retired / condensed example file lives

| file (state at 6b20dde5) | now |
|---|---|
| `vllm/hooks/{cases_vllm_tv, vllm_tv_guard, fw_vllm_tv, prefix_live_vllm_tv}.py` | proven package (`--proven`); §5 row 1; `examples/tools/README.md` §Generations tv1 rows; `examples/README.md` plumbing notes; tests `test_tools_vllm_tv*.py`, `test_tv_sync_old_tests.py` run on the proven bytes |
| `sglang/hooks/{cases_sglang_dsv4_mt, layer_capture_sglang_dsv4, prefix_live_sglang_dsv4, sgl_dsv4}.py` | proven package; §5 row 2; `examples/dsv4_hc_unfused_sglang/README.md`; `examples/tools/README.md` §Generations; `test_tools_sgl_dsv4.py` on the proven bytes |
| `decoder_attn_indexer_2pool/vllm_tv/layer_hooks.py` | `--shim ... --proven`; `examples/README.md` §Proven-only; `test_tools_vllm_tv.py`, `test_examples_tv_shim.py` |
| `dsv4_hc_unfused_sglang/sglang_mt/layer_hooks.py` | `--shim ... --proven`; `examples/dsv4_hc_unfused_sglang/README.md` (kv_rows, control_applies) |
| `dsv4_hc_vllm/vllm_mt/layer_hooks.py` | `--shim ... --proven`; = in-tree 2-pool shim + two flags (§5 row 3, `examples/dsv4_hc_vllm/README.md`) |

## 7. Control bodies (what a generated task control patches inside the framework)

`layer/tools/plan_controls.py` plans a task's negative controls from the layer's own tensors and renders each one
from a body. The neutral bodies (`scale`, `zero`, `drop_sink`, `roll_rows`, `flag_off`, norm / gate / top-k bodies)
touch only the layer's tensors at `PATH` and stay in the tool. Every body that reaches into a framework (its TP group
`all_reduce`, the fused all-reduce + RMSNorm gates, the KV dequant scale attributes, the forward-context / platform
probes) is a version-labelled example, one file per framework:

| file | WRITTEN FOR | names (`framework_controls`) |
|---|---|---|
| `layer/examples/vllm/control_bodies_vllm.py` | vLLM 0.32.1rc1+g5d35ce393, 0.34.1rc1+g5aea30579 | `CONTROL_BODIES` (`skip_all_reduce`, `kv_scale`), `PLAN_BODIES` (`skip_all_reduce` with the fused gates off, `kv_read_scale`), `V_SCALE_SUFFIXES`, `CACHE_DTYPES_FP8`, `LATENT_EVIDENCE` |
| `layer/examples/sglang/control_bodies_sglang.py` | SGLang 512127045d, ca4bedfffa, 5d9c956f8e | `CONTROL_BODIES` (`skip_all_reduce` over the tp / attn-tp / moe-tp groups, `kv_scale`), `PLAN_BODIES` (`skip_all_reduce_fused`, `kv_read_scale`), `V_SCALE_SUFFIXES`; `DRAFT_CONTROL_BODIES` (ca4 only: the `custom` drafter controls `swap_entry_norms`, `seed_row0`, `seed_count_by_position` of family `sglang_dsa_draft`, returned by a drafter task's `control_body`; never merged into the target plans) |

A framework with no such file is refused (`plan_controls: no control-bodies example ...`), and so is a kind with no
body: a control is never written empty. For a new framework version whose internals moved (a renamed parallel-state
module, another scale attribute): copy the nearest file, adapt the bodies to the installed source, change its
`WRITTEN FOR` header (version + commit) and run `MK_CONTROLS_FW_DIR=<dir of the copy> plan_controls.py --task T ...`
(`<dir>/control_bodies_<fw>*.py` wins over the shipped one). For a new framework: the same file under its own name
(`WRITTEN_FOR`, `V_SCALE_SUFFIXES`, `CONTROL_BODIES`, `PLAN_BODIES`); it gets the generic plan. Verify on the GPU that
each control is CAUGHT (verify's negative-control legs) before freezing; the judge never imports these files.

