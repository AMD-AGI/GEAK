# dsv4_hc_unfused_sglang -- DeepSeek-V4 decoder layer on SGLang 5d9c956f8e (OLD row T05)

OLD row T05: SGLang `0.0.0+g5d9c956f8e` (W3 DSv4 build), DeepSeek-V4-Flash layer 2 (`csa_hash`: compress ratio 4,
own indexer, hash routing), target `sglang.srt.models.deepseek_v4:DeepseekV4PlatformDecoderLayer`, prefix
`model.layers.2`, contexts `[1022, 8190]`, widths `[1, 4]`, phases decode + target_verify (EAGLE, Q 4), frozen task
`w300_eval/dev_t0fix/p3s/mk/la_ds_fl_s5d9_csa_hash/eval/layers/la_ds_fl_s5d9_csa_hash_csa_hash_tp2_task`.

## Ported (MKUT8 T05; `sglang_mt/layer_hooks.py` + `../sglang/hooks/`, vendored with `layer/tools/vendor_hooks.py --fw sglang --proven`: the DSv4 files and this shim are proven-only, not in the tree; `../README.md` §Proven-only)

The four OLD DSv4 files (`sgl_dsv4.FILES`: `cases_sglang_dsv4_mt.py` -- `Dsv4EnvMixin` / `Dsv4CasesMixin` over
`cases_sglang_mt`, `layer_capture_sglang_dsv4.py` -- `dsv4_cache_set`, `registry`, `prefix_live_sglang_dsv4.py` --
generator, env pin probe, `route_contract_stage`, `sgl_dsv4.py` -- paths, `paths_for_ratio`, `c128_coverage_problems`,
`relative_page_layout`, `install_c4_canonical`) are in `../sglang/hooks/` with the hooks/ plumbing; their sha is in
`cases_sglang_r1.KNOWN_SHA`. MKUT8 T05 ran exactly these bodies (cold verify PASS). Only a meta that declares the
harness (`meta.layer_harness` `cases_sglang_dsv4_mt`: `mkut.py scaffold` sets it for `model_type` deepseek_v4 on SGLang)
uses them; every other SGLang task carries them inert.

Steps (container; besides the generic ones of `references/layer-ut.md` §5-6):

1. `mkut.py scaffold ... --phases decode,target_verify --ctx-mix ... --verify-*` (the DSv4 harness needs MT phases).
2. Shim: `vendor_hooks.py --shim dsv4_hc_unfused_sglang/sglang_mt --task T --proven`, fill SPEC (`prefix` `model.layers.<L>`).
3. `layer/tools/deploy_meta.py --task T`: `meta.sgl_dsv4` (per-layer compress ratio, KV format, gfx; gfx95x refused),
   `pool_parallel` 2, `sgl_fix`; prints that the env pin is missing.
4. `checkpoint_fact.py` FIRST (it builds the pruned checkpoint the probe loads; from an empty prune cache the probe
   fails `PrefixError: no pruned checkpoint`, MKGEN T05). Then the env pin probe (GPU, TP lease): `bash $GPU_LOCK
   group:<ids> -- python3 -B <task>/hooks/prefix_live_sglang_r1.py resolve-env --task <task>` ->
   `facts/sgl_dsv4_env_pin.json`; then `deploy_meta.py` again: the pin goes into `meta.regime.env` and
   `meta.sgl_dsv4.env_pin` (a deploy env that contradicts it is refused); `checkpoint_fact.py --check` must say SAME.
   Re-probing: run `deploy_meta.py --no-env-pin` first (the probe refuses a pinned meta).
5. `write_cases.py` (stamps `generator.sgl_dsv4`; refuses no MT, top-k harness, ratio 0, a c128
   grid that hides the compressed write, `meta.sgl_c0` / `meta.sgl_mhc`), capture (`facts_writer` also completes
   `facts/verify.json` and checks the env pin against `facts/sgl_dsv4.json`; preflight skips DSv4).
6. Generate: `generate_meta.py` (carried form, `meta.io`), `plan_controls.py --ref ref.json` (DSv4 plan: hash-table
   `wrong_experts`, `wrong_index_topk` on c4, DSv4 `drop_attention_sink` body, no QW-I14 norm controls,
   `wrong_v_scale` dropped into `meta.controls_not_generated` with its evidence), `write_iface.py`.

Not ported: `probe_sequences` (OLD had no SGLang DSv4 probe path: Direct blocked), the ratio-0 c0 generation
(DS-I10), the fused-mHC mhc1 generation (DS-I12), gfx95x layouts, `stage_cases_sglang_dsv4.py` (contract stages).

## Framework quirks (OLD docs/model_support.md section 3 "SGLang DeepSeek-V4")

* Scope: gfx942, bf16 unified KV, c4 / c128 layers; refused: gfx95x layouts (fp8 unified KV, request_window, fp4
  indexer), fused mHC (`use_fused_mhc_post_pre`, DS-I12), attention DP > 1, ratio 0 (DS-I10; opt-in c0 generation
  not ported), `index_topk` other than 512 / 1024, a top-k task.
* The task must be multi-request (`--phases decode,target_verify` and / or `--ctx-mix`).
* c4: per phase a context with context // 4 > `index_topk` (>= 4 x (index_topk + 1) tokens); c4 top-k put in ONE
  canonical order (ascending logical entry, -1 last) on every leg (`install_c4_canonical`); a candidate must call
  `sglang.srt.layers.attention.dsv4.indexer.topk_transform_paged_v2` through the module attribute at call time.
* c128: a first case whose sequence run writes a 128-group end at step 1..n-2 (`--contexts 1022,8190`,
  `--verify-contexts 1010,8180` at Q 7).
* Env pin `facts/sgl_dsv4_env_pin.json` -> `meta.regime.env`; drop `TVM_FFI_DISABLE_TORCH_C_DLPACK` before importing
  SGLang; `pool_parallel` 2 (`MK_POOL_PARALLEL=2`). Layer-only pools (DS-I6, `meta.sgl_fix.layer_only_pools`) need
  `pool_label` (now accepts `rank_exec.py serve`).
* Called with keywords only: `layer(positions=, hidden_states=, forward_batch=, input_ids=, input_ids_global=,
  prev_residual=, prev_post=, prev_comb=)`; returns a 4-tuple `(streams [T, hc, H], None, None, None)`; compare form
  `carried` on `hidden_states` (increment).

## kv_rows (port of OLD verify_freeze.py `_KV_CACHES_DSV4` / `_SKIP_DSV4` ~4376-4440 and `dsv4_kv_caches:4542`; in `sglang_mt/layer_hooks.py`)

```python
def kv_rows(layer, args, kwargs):
    pool = get_token_to_kv_pool() if has_forward_context() else None      # no forward context: writes nothing
    if pool is None:
        return {}
    cs = _hook_module("layer_capture_sglang_dsv4").dsv4_cache_set(layer, pool)   # str = refusal: raise it
    D = _hook_module("layer_capture_sglang_dsv4").registry()
    u, sp = cs["unified"], int(cs["swa_pages"])
    by_path = {D.PATH_SWA: u[:sp], D.PATH_COMPRESSED: u[sp:]}               # two row ranges of ONE unified tensor
    by_path.update({p: st["kv"] for p, st in cs["states"].items()})       # compressor / indexer compressor state
    if cs.get("index_k") is not None:
        by_path[D.PATH_INDEX_K] = cs["index_k"][0]
    # check sorted(by_path) == sorted(D.paths_for_ratio(cs["ratio"])) (OLD refused otherwise)
    key = {path: key for key, path in facts_kv_caches}                    # facts/kv.json caches[].key -> .path
    return {key[p]: (t, 0, torch.arange(t.shape[0], device=t.device)) for p, t in by_path.items()}
```

c4: five entries (`model.layers.2.self_attn.attn_mqa.swa_cache`, `...attn_mqa`, `...compressor.state_cache`,
`...indexer.k_cache`, `...indexer.compressor.state_cache`); c128: the first three. Also define
`control_applies(layer)` = OLD `_target`: only the representative layer (`self_attn.attn_mqa.layer_id ==
meta.representative_index`) is perturbed. `split_out` / `join_out` are NOT needed (tuple output, form carried `own` /
increment handled by controls_rt).
