# linear_state_decoder -- vLLM hybrid layer with a recurrent state cache (OLD row T16)

OLD row T16: vLLM 0.32.1rc1 (`5d35ce393`), Qwen3.5-27B layer 1 (`linear_dense`), target
`vllm.model_executor.models.qwen3_5:Qwen3_5DecoderLayer`, prefix `language_model.model.layers.1`, frozen task
`w300_eval/dev_t0fix/p3/mk/la_qw_q35_27b_v032_linmt/eval/layers/la_qw_q35_27b_v032_linmt_linear_dense_tp2_task`.

## OLD method files the row used

The row vendored exactly the vLLM hooks/ package (`layer/tools/vendor_hooks.py --fw vllm`: `cases_vllm_mt` over `cases_vllm`, `mt_cases`,
`layer_capture`, `prefix_live[_mt]`, `fw_vllm[_verify]`, `ut_contract`) + `prune_checkpoint`. Its generated cases.py
was the T19 one (quant scheme guard + forward exception guard, no prefix top-k): start from
`../decoder_attn_indexer_2pool/vllm_mt/layer_hooks.py` with `PREFIX_TOPK = False` and the T16 SPEC
`{"target": "vllm.model_executor.models.qwen3_5:Qwen3_5DecoderLayer", "prefix": "language_model.model.layers.1",
"contexts": [1024, 8192], "widths": [1, 4]}`. Nothing else to port for vLLM: the state cache is handled inside the
ported harness (`layer_capture.is_state_cache_module`: a `MambaBase`-style module with `get_state_shape` +
`bind_kv_cache` whose `kv_cache` is a tuple of state tensors unpacked from one raw page per block; `cases_vllm`
binds and seeds the raw page view).

A MoE linear kind (Qwen3.5-122B `linear_moe`, T17) also needs the router state guard (family
`compare.router_state_guard: required_when_router`): OLDS `state_guard.py` (`apply`, rendered by
`freeze_layer.render_cases(state_guard=True)`): every near-tie alternative call starts from the pre-call state.

## Framework quirks (OLD docs/model_support.md section 3, layer_contract)

* State caches are not idempotent: a candidate that calls the layer more often than native advances the state and is
  judged against the wrong step.
* Deploy (and freeze) hybrid models without prefix caching (the runner copies states at block boundaries; the prefix
  model does not).
* VL wrapper: the text layers are registered as `language_model.model.layers.<i>` (SPEC prefix).
* vLLM target_verify on hybrid Mamba / GDN / KDA models is refused (vllm_tv); decode only.
* SGLang GDN (`RadixLinearAttention`) is refused by r1 (QW-I8); the opt-in r2lin generation is OLDS
  `cases_sglang_lin.py` + `fw_sglang_lin.py` (not ported; CPU-tested only in OLD).

## kv_rows

facts/kv.json of T16: one cache `language_model.model.layers.1.linear_attn` (path `linear_attn`, `bytes:int8`, page
`[1, 1, 1603584]`, `registered_by_prefix: true`). OLD `verify_freeze.multi_cache_task` treated a
`registered_by_prefix` cache as multi-cache, so skip_kv_write used `_KV_CACHES_MULTI` (whole-cache snapshot). The
2-pool shim's `kv_rows` snapshots the raw page view (`kv_cache._mk_raw`, kept by `cases_vllm.bind_cache`) ->
`{"language_model.model.layers.1.linear_attn": (raw page, 0, arange(rows))}`. MKUT8 T16n: in vLLM 0.32 the state
cache is a tuple of views (conv, ssm); `kv_cache[0]` alone is the conv state and restoring only it weakens
skip_kv_write, so the shim raises on a state tuple without `_mk_raw` (UNKNOWN_INTERFACE).

## facts/kv.json `state_layout` (family `facts_required`, MKUT8 T16)

The family requires `caches[0].state_layout` (the in-page layout of the state views; OLD wrote it with the opt-in
`guard_record.py`, grec1, not ported). The capture's facts writer copies it from a hook record: set `STATE_LAYOUT_PATH = "linear_attn"` in the 2-pool shim (its
`_record_state_layout` implements the following); in the shim's `setup`,
after `_C.setup(...)` and only in generation mode (`os.environ.get("MK_UT_LITE_GENERATE") == "1"`), bind a one-block
page view of the captured state cache (T16: `slot = next(c for c in _C.env.caches if str(c.path) == "linear_attn")`,
`keep = slot.module.kv_cache; _C.env._alloc(slot, 1); views = slot.module.kv_cache` then restore `keep`), and write
`{"states": [{"dtype", "shape" (per-block, dim 0 dropped), "offset" (bytes from views[0]), "bytes"}], "path":
"linear_attn", "raw": {...}}` to `<$MK_UT_LITE_CACHE_DIR or <task>/cache>/state_layout.rank0.json` (rank 0; never
into `facts/`: a replay leg writes nothing there). `hooks/facts_writer.write_capture_facts` then merges it into the
kv.json cache whose key / path ends with `path`. T16's values: `[{"dtype": "torch.bfloat16", "shape": [3, 5120],
"offset": 0, "bytes": 30720}, {"dtype": "torch.float32", "shape": [24, 128, 128], "offset": 30720, "bytes":
1572864}]`. Call the record before `write_capture_facts` (both in `setup`).
