# dsv4_hc_vllm -- DeepSeek-V4 decoder layer on vLLM with fused hyper-connections (OLD row T03)

OLD row T03: vLLM nightly `0.34.1rc1.dev173+g5aea30579`, DeepSeek-V4-Flash layer 1 (`swa_hash`: compress ratio 0,
hash-routed MoE), target `vllm.models.deepseek_v4.amd.model:DeepseekV4DecoderLayer`, prefix `model.layers.1`,
contexts `[1024, 20480, 131072]`, widths `[1, 4]`, frozen task
`w300_eval/dev_t0fix/p3s/mk/la_ds_fl_vnta_swa_hash/eval/layers/la_ds_fl_vnta_swa_hash_swa_hash_tp2_task`.

## OLD method files the row used

Exactly the vLLM hooks/ package (`layer/tools/vendor_hooks.py --fw vllm`) (+ `prune_checkpoint`); its cases.py is the T19 one (quant scheme guard + forward exception
guard). What differs is meta, not hooks: `meta.compare.form = "carried"` with `outputs` `x` (own), `residual`
(increment over base `mhc_fused_post_pre` call 0 out 0), `post_mix` (own), `res_mix` (own) and `meta.io` (roles carried
/ context, draw policies `gauss` / `resample sigma 0.1` / `sum_dim -2`). `cases_vllm.DecoderCases.compare_call`
already returns the carried aux (`mk_ut/compare.py:carried_err`).

Interface: `forward(x [T,H], positions, input_ids, post_mix [T,hc,1] fp32, res_mix [T,hc,hc] fp32, residual
[T,hc,H])` returns the four carried tensors for layer L+1 (mHC post of L-1 fused into L's pre).

## Ported: what a fresh row runs (MKUT8 T03 froze + cold-verified with these, 0 / 50 diffs vs OLD)

1. `vendor_hooks.py --shim dsv4_hc_vllm/vllm_mt --task T --proven` (proven-only: = `../decoder_attn_indexer_2pool/vllm_mt` with
   the two flags below + `_record_kv_format`, 66 diff lines) -> `<task>/layer_hooks.py`; fill its SPEC block (target, prefix, contexts, widths;
   `PREFIX_TOPK = False`, `RECORD_KV_FORMAT = True`). It is the 2-pool shim plus `_record_kv_format`: the capture's
   rank 0 records the harness's own `kv_format()` (`<task>/cache/kv_format.rank0.json`) and
   `hooks/facts_writer.write_capture_facts` merges it into `facts/kv.json`. The SWA ring's capture record has no
   spec, so `value_format` would fall back to the regime's `fp8` -> `fp8_e4m3fnuz`; the harness reads the live spec,
   where `fp8` is the packed `fp8_ds_mla` record (fp8 nope codes + scales + bf16 rope per token): the fact becomes
   `bytes:fp8_ds_mla` (byte-exact KV-write compare, stricter; OLD's fact was mislabelled and D-17 refused it at the
   controls step, ~1 h of GPU in). Only a spec-less record is replaced and only by a `bytes:` format.
2. Before the capture: `mkut.py scaffold ... --steps 8 --ctx-mix 1024,2048,4096,8192` (meta.mt), `layer/tools/
   deploy_meta.py`, `layer/tools/checkpoint_fact.py`, `layer/tools/write_cases.py` (= OLD T03's ut_manifest apart
   from the hooks/ file shas, `tests/test_generate_meta_old.py`).
3. After the capture: `layer/examples/tools/generate_meta.py --task T` writes `meta.compare` (carried) + `meta.io`
   (= OLD T03 exactly) and rewrites `facts/act_stats.json` with the `pools` of `post_mix` / `res_mix` (the capture
   wrote facts before `meta.io` existed; OLD wrote them after generate; = OLD's pools). vLLM is usually importable in
   the container; on a CPU host the call names come from `<task>/baseline_ref/model.py.orig` (or `--call-names
   x,positions,input_ids,post_mix,res_mix,residual`). The hash router (`ffn.gate.tid2eid`) has no tie rule.
4. `layer/tools/act_qdq_fact.py --task T`: `facts/layer.json.act_qdq_inside_layer` = true (fp8 block-scaled linears
   + MXFP4 experts, config `activation_scheme: dynamic`), as T03 recorded by hand.
5. `layer/tools/ref_summary.py` + `layer/tools/plan_controls.py --ref` (T03: byte-identical to OLD's 7 adapters),
   `layer/tools/write_iface.py` (T03 had to set `layer.prefix` by hand: key `attn.swa_cache` vs path
   `attn.swa_cache_layer`; check it).

## Framework quirks

* Up to five per-layer caches: latent (`attn`), SWA ring (`attn.swa_cache_layer`), compressor state
  (`attn.compressor.state_cache`), indexer K (`attn.indexer.k_cache`), indexer compressor state (c4 only). Ratio 0
  (SWA only) on T03: one cache. `cases_vllm.refuse_multi_cache` refuses any cache the per-cache replay cannot
  rebuild; `layer_capture.kv_cache_layers` names caches by the vLLM registry (not `layer_name`).
* c4 layers: the indexer top-k is an index set (`c4_topk`, sorted_rows_negative_last, tie screen `redraw_exact`:
  `cases_vllm.TopkTieWatch`).
* fp8 KV (`kv_cache_dtype fp8` = the packed `fp8_ds_mla` record on this vLLM), AITER env pinned in `meta.regime.env` (OLD docs/model_support.md section 6).
* OLD issues DS-I1 / DS-I7 (references/layer-ut.md sections 6.1, 8.1).

## kv_rows

facts/kv.json of T03: `model.layers.1.attn.swa_cache` (path `attn.swa_cache_layer`, `bytes:fp8_ds_mla` (OLD:
`fp8_e4m3fnuz`, see above), page `[64, 584]` uint8, `registered_by_prefix: true`) -> multi-cache template (whole-cache snapshot): the 2-pool shim's `kv_rows`
unchanged, one entry per live cache keyed by registry name (c4 layers: five entries). `skip_kv_write@<key>` per cache
is rendered when facts/kv.json has more than one live cache.
