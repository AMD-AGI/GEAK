# Framework internals: where to look, what to capture, how to verify (layer-contract §1)

The tools under `$CONTRACT_TOOLS` are framework-neutral: they key knowledge by the framework NAME the task recorded
(`meta.framework.name`; recipes' `frameworks`, `knowledge/backends/<fw>/`) and never import or name a vLLM / SGLang
internal. What a framework's internals look like to the draft lives in **examples labelled with the exact version
they were written for** (`WRITTEN_FOR`), loaded by `tools/fw_examples.py`:

| example (`skills/layer-contract/examples/`) | role | written for (MKE2E rows) |
|---|---|---|
| `vllm/draft_facts_vllm.py` | the vLLM half of the draft's facts: `compilation_config=` log line -> `golden`; KV-cache log lines, `--dtype` / `--max-model-len` / expert-parallel / `speculative_config` / DCP args; `VLLM_ROCM_USE_AITER*` (aiter MLA bmm) and QuickReduce env; linear / norm / all-reduce table names; recipes' symbolic backends | vLLM 0.32.1rc1 5d35ce393, 0.34.1rc1 5aea30579 (T13/T16/T19/T26, T03/T11) |
| `sglang/draft_facts_sglang.py` | the SGLang half of the draft's facts: server args -> backend tables, token pool, residual stream, eager capture, speculative args, DSA coverage note | SGLang 512127045d (T15), ca4bedfffa (T07), 5d9c956f8e (T05) |
| `sglang/dsv4_sglang_5d9c956f8e.py` | DeepSeek-V4 opt-in, its tables / MoE table / mHC boundaries / scope report | SGLang 5d9c956f8e (T05) |
| `sglang/ref_family_sglang_5d9c956f8e.py` | the SGLang sparse latent attention reference family (recipe `attn_sparse_latent_sgl`): caches, roundings, split rule as that build serves the layer | SGLang 5d9c956f8e (T05) |
| `vllm/backend_names_vllm.py` | model-source class names (`MODEL_CALLS`, `MOE_CALLS`, `MLA_CALLS`, `NORM_CALLS`, `ROPE_CALLS`, `PLAIN_RMSNORM`, `COMPILE_DECORATORS`), inspect's backend lines, identify's sparse alias probes; backend names / server-log lines (MoE, attention, all-reduce, sparse, prepare-finalize) -> `knowledge/backends/vllm` tables; the aiter env switch; the all-reduce table + env names fit-params compares | vLLM 0.32.1rc1 5d35ce393, 0.34.1rc1 5aea30579 (T13/T16/T19, T03/T11) |
| `sglang/backend_names_sglang.py` | sparse backends: server args dsa / nsa, MiniMax log line -> `knowledge/backends/sglang` tables; all-reduce table + env names | SGLang ca4bedfffa (T07) |
| `vllm/image_probes_vllm.py` | image probes (code run in the serving image: triton_kernels generation, aiter mHC fused op) | vLLM 0.32.1rc1 5d35ce393 (source f09d5e30c), aiter 0.1.26 |

The framework-interface code of the capture / replay side is kernel-ut's (`layer/examples/{shared,vllm,sglang}/hooks/
fw_*.py`, capability probes `CAPS`); `fw_vllm.py` / `fw_sglang.py` / `ut_contract.py` / `mt_cases.py` here execute
those copies.

## When the installed framework differs

Lookup (`fw_examples.reading`): the task framework's example first; a name it does not define falls back to the
default framework's (`frameworks.DEFAULT`, the vLLM examples), which is what every task got before the move (SGLang
overrides only what it records differently). A record an example cannot read is `UNKNOWN_INTERFACE <what>` (e.g. a
`compilation_config=` line without the compile / graph mode it knows), never a silent guess.

A draft problem `framework example ... (written for <fw> <version>) failed: ...` (or `no draft_facts example for
framework ...`) means the example does not fit the installed build; the draft still writes everything it can from the
neutral facts. Copy the example into `W/contract/_work/fw/`, adapt it by reading the installed source (search only
under `source_roots`, `contract_tool.py inspect`), set `WRITTEN_FOR` to the build you read, and run the draft with
`MK_CONTRACT_FW_DIR=$W/contract/_work/fw` (`<role>_<fw>*.py` there wins). Never edit the shipped example in a run;
never add an `if version >= ...` branch to a tool. Verify: the draft's facts (`draft_report.json` `backends`,
`resolve_notes`) against what `inspect` shows the capture recorded, then the judge (CPU check-refs, dry contract) and
the native check (SKILL §3) on the stages the facts select.

## Where to look (per concept)

- **Forward entry / layer class**: `inspect` prints the layer's `source_file`; the decoder layer's `forward` and the
  model's layer loop are there. SGLang DSv4: `hc_pre` / `hc_post` are layer methods, recorded under `hc_calls`.
- **Attention metadata**: vLLM: the forward context's `attn_metadata`, per KV-cache layer name; the backend's metadata
  builder class (`facts/kv.json` `metadata_cls`). SGLang: the forward batch (`req_to_token_pool`,
  `token_to_kv_pool`, the attention backend object).
- **KV layout**: never assume it: the capture records `kv_cache_shape` / `kv_block_dim` / block-table stride (vLLM
  paged blocks; per cache for several caches) or the token pool K / V buffer shapes, page size and `req_to_token`
  stride (SGLang); DSv4 keeps SWA ring, compressed KV and indexer K in one unified pool (`sgl_dsv4.py` registry).
- **Backend selection**: vLLM: the server log's `Using ... backend` lines (`inspect` `backend_lines`) and the
  `VLLM_ROCM_USE_AITER*` env of `meta.regime.env`; SGLang: server args `attention_backend` /
  `decode_attention_backend` / `moe_runner_backend`, `SGLANG_USE_AITER`, model overrides (DSv4 forces `dsv4`).
  The backend table of that choice holds the numerics (`knowledge/backends/<fw>/`, each op citing its source).
- **Rounding points**: the table's `ref` parameters (cited file:line); a provider the table does not cover: read
  its source, add a run-local alias (`identify`), confirm on random draws (SKILL §3).
- **Prefix + multi-token**: kernel-ut builds them (`prefix_live*`, `mt_cases.speculative_of`: Q per request from
  vLLM's `speculative_config` or SGLang's speculative server args).
- **Sparse attention** (names the readings relied on; resolve them in the installed build before trusting a
  table): vLLM `v1.attention.backends.mla.rocm_aiter_mla_sparse` (`ROCMAiterMLASparseBackend.get_name`,
  `ROCMAiterMLASparseImpl.forward_mqa`, `ROCMAiterMLASparseMetadata[Builder]`), `v1.attention.ops.
  rocm_aiter_mla_sparse` (`rocm_aiter_sparse_attn_indexer`, `rocm_fp8_paged_mqa_logits`),
  `model_executor.layers.sparse_attn_indexer.SparseAttnIndexer.forward_hip`, `models.deepseek_v32.amd.rocm`,
  `v1.attention.backends.mla.indexer.DeepseekV32IndexerBackend` (get_name `DEEPSEEK_V32_INDEXER`),
  `models.minimax_m3.{common.indexer, common.sparse_attention, common.ops.sparse_attn, amd.indexer_msa,
  amd.sparse_attention_msa}`; SGLang `srt.layers.attention.dsa_backend.DeepseekSparseAttnBackend.forward_decode`,
  `srt.layers.attention.dsa.dsa_indexer.Indexer` (`forward_cuda`, `_get_topk_paged`, `_store_index_k_cache`),
  `srt.layers.attention.minimax_sparse_backend`, `kernels.ops.attention.{dsa.triton_sparse_mla_decode,
  minimax_sparse.decode}`; env `SGLANG_DSA_FUSE_TOPK`, `SGLANG_MINIMAX_M3_INDEXER_CP`, `SGLANG_USE_AITER`.

## What moved where (MKSLIM WP-D2b)

| was (tools/) | now |
|---|---|
| `contract_sgl_dsv4.py` (DSv4 support) | `examples/sglang/dsv4_sglang_5d9c956f8e.py` (the tool name executes it) |
| `contract_draft._sglang_facts`, `_sglang_capture`, `SGLANG_TABLES`, `_aiter_bf16_tuned_libtypes`, `_gate_out_dtype`, `_hc_calls_capture`, `_sglang_speculative`, `_report_sglang_dsa_gap`, the DSv4 report block, SGLang symbolic backends | `examples/sglang/draft_facts_sglang.py` |
| `contract_draft._golden` body, `_GOLDEN_ROPE_PASSES`, the serve-flag / log readings of `_deploy_facts`, `_env_flag`, the speculative-config / DCP / aiter-bmm readings of `_mla_gdn_facts`, the QuickReduce env, `"vllm/..."` linear / norm / all-reduce table names, `_SYMBOLIC_BACKENDS`, `FACT_DEFAULTS` values (MKSLIM3 WP-T2) | `examples/vllm/draft_facts_vllm.py` (`GOLDEN_PASS_KEYS` stays neutral in the draft) |
| `model_source.CALLS` / `MLA_CALLS` / `COMPILE_DECORATORS`, the draft's `_MOE_CALLS`, `get_rope`, RMSNorm names; `contract_stage.BACKEND_LINE`; `contract_identify.SPARSE_ALIAS_PROBES` (WP-T2) | `examples/{vllm,sglang}/backend_names_*.py` (`MODEL_CALLS`, ..., `INSPECT_BACKEND_LINES`, `SPARSE_ALIAS_PROBES`) |
| `contract_ref_emit_attn` SGLang family (`attn_stage_sgl`, `derive_numerics_sgl`, `sgl_num_splits`, `CODE_SGL`, ...; WP-T2) | `examples/sglang/ref_family_sglang_5d9c956f8e.py` (role `ref_family`, loaded by `contract_ref_emit._load_families`) |
| the UT-lite SGLang capture-facts check (WP-T2) | `draft_facts_sglang.LITE_FACTS` |
| `contract_draft.IMAGE_PROBES` / `IMAGE_PROBE_PACKAGES` | `examples/vllm/image_probes_vllm.py` (same names in the draft, loaded) |
| `contract_aliases` backend -> table maps, log patterns (`MOE_BACKEND_TO_TABLE`, `ATTN_LOG_PATTERNS`, `AR_LOG_TO_NAME`, `SPARSE_*`, the MoE / all-reduce / prepare-finalize regexes, `VLLM_ROCM_USE_AITER`) | `examples/{vllm,sglang}/backend_names_*.py` (same names in contract_aliases, loaded; the parsers stay) |
| `contract_aliases.SPARSE_*_READS`, `SPARSE_VLLM_GET_NAMES`, `SPARSE_ATTN_METADATA_CLASSES`, `SPARSE_SGLANG_ENVS` | the sparse-attention list above |
| `frameworks.py` serve / eager flags, layer class, shim and vendor lists | kernel-ut `fw_vllm.py` / `fw_sglang.py` (they owned the bodies) |
| `contract_stage.py` calibrate / finish / budget / running-jobs | the judge (`judge/tol_rule.py`, `judge/contract_finish.py`) |

MKSLIM3 WP-T2: kernel-ut retired `sgl_dsv4.py` from its tree; the DSv4 example reads its proven bytes
(`vendor_hooks.py` `PROVEN_REV`) when no task copy is importable. MKE2E tool bugs fixed here: `sgl_dsv4` (DSv4 registry) is loaded from kernel-ut when no task copy is importable;
`shared_topk_guard` (OLD dev_r2 generations, not carried) is optional in the draft and fit-params;
`stage-io-cost` no longer needs the retired budget module. A crashing tool may still be copied into
`W/contract/_work/` and fixed there (SKILL); say so in `notes`.
