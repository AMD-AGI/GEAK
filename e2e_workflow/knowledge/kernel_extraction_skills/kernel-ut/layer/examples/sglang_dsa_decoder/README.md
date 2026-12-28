# sglang_dsa_decoder -- GLM-5.x / DSv3.2-style DSA layer on SGLang (OLD row T07)

OLD row T07: SGLang `ca4bedfffa` (GLM-5.3 source build), GLM-5.3 layer 2 (`dense_topk`: dense FFN, own indexer that
RETURNS its top-k), target `sglang.srt.models.deepseek_v2:DeepseekV2DecoderLayer`, prefix `model.layers.2`, contexts
`[1024, 8192]`, widths `[1, 4]`, frozen task
`w300_eval/dev_t0fix/p3/mk/la_glm_53ca4_d2m/eval/layers/la_glm_53ca4_d2m_dense_topk_tp2_task`.

## OLD method files the row used

Exactly the SGLang hooks/ package, `layer/tools/vendor_hooks.py --fw sglang` (it vendored `cases_sglang_topk.py` + `topk_out.py` besides the T15 set). Its cases.py was
byte-identical to T15's except the SPEC. The topk base is selected by meta, not by the shim:
`cases_sglang_mt.is_topk_task` -> `topk_out.files_for(meta, task)` returns the files when `meta.compare.topk_out` is
declared (or `layer_harness == "cases_sglang_topk"`), and `classes_for` then builds `MTTopkDecoderCases` over
`cases_sglang_topk.TopkDecoderCases`. The judge's verdict on the returned top-k is `mk_ut/compare.py:wrap_topk` (set
equality in sequence-position space, `1 + bad_rows / rows` on a bad row); `cases_sglang_topk.install` only wraps
`h.correct` when the judge did not (same `MARK`).

## Ported: what a fresh row runs (MKUT8 T07 froze + cold-verified with these, 1 / 52 diffs vs OLD, stricter)

1. `sglang_mt/layer_hooks.py` -> `<task>/layer_hooks.py` (the T15 shim + the two-pool code below); fill its SPEC
   block: `SPEC`, `KV_POOL_KEYS` (r1's `"kv"` / `"index_k"` -> the facts/kv.json keys), `TOPK_HARNESS`
   (`"cases_sglang_topk"` when the layer returns its own top-k; the shim refuses to load without `hooks/topk_out.py`
   + `hooks/cases_sglang_topk.py`). Keep the whole vendored SGLang package (no hook file of the T07 task still
   differs from it: the r1 stamp fix, the index-K facts and the reference_io drop are in).
2. Before the capture: `layer/examples/tools/generate_meta.py --task T --plan` (config only: T07 layer 2
   `returns_own_topk` true, consumers [3, 4, 5]); `mkut.py scaffold ... --steps 8 --ctx-mix 1024,2048,4096,8192`,
   `layer/tools/deploy_meta.py` (regime + engine, framework, gfx, `sgl_fix`), `layer/tools/checkpoint_fact.py`,
   `layer/tools/write_cases.py` (stamps `generator.sglang_topk` because the shim names `cases_sglang_topk`; = OLD
   T07's ut_manifest apart from the hooks/ file shas). The same mention is what makes the capture use the top-k
   harness (`hooks/topk_out.files_for` -> `shim_names_harness`; OLD: the files vendored in the task root): never
   pre-declare `meta.compare.topk_out` by hand (MKGEN T07 had to before this fix).
3. After the capture: `layer/examples/tools/generate_meta.py --task T`: `meta.compare` (decoder_residual +
   `topk_out` {width 2048, consumer layers [3, 4, 5]}), `meta.topk_io` {prev_topk_in false, topk_out own, consumers
   [3, 4, 5]} (= OLD T07 exactly) and `facts/topk_out.json` rewritten with the declaration (= OLD's; the capture
   wrote it before `meta.compare.topk_out` existed). A shim that loads neither `cases_sglang_topk` nor the MT harness
   with the top-k files is refused (OLD `unchecked_topk`).
4. `layer/tools/ref_summary.py --task T --out ref.json` + `layer/tools/plan_controls.py --task T --ref ref.json
   --topk-out`: OLD T07's 9 task controls (skip_all_reduce, 2 x scale_*_layernorm, wrong_kv_dequant_scale,
   2 x negate_self_attn_{kv,q}_a_layernorm, corrupt / drop / unsort_topk_out), adapters byte-identical, checks / bug
   equal, + `category` (`tests/test_generate_meta_old.py`).
5. `layer/tools/act_qdq_fact.py --task T` (GLM-5.3 Quark: fp8 attention linears + dynamic input quant -> true).

## Framework quirks (OLD docs/model_support.md section 3, references/layer-ut.md 6.3 / 8.2)

* Two caches per layer (family pools `attn_mqa` and `index_k`, bb9d3e76): the RadixAttention MLA latent
  (`self_attn.attn_mqa`, fp8 `fp8_e4m3fnuz`, page `[1, 1, 1088]`) and, on a layer with its own indexer, the NSA pool's
  index-K pages (`self_attn.attn_mqa.index_k`, `bytes:sglang_dsa_index_k_fp8_fp32scale`, `page_size * 132` uint8:
  fp8 keys then fp32 scales); refused when the pool cannot read the layer's index-K pages (`INDEX_K`).
* A layer CONSUMING the previous layer's top-k (`prev_topk_indices`, `moe_shared*`) gets the generic
  `corrupt_prev_topk` control; every layer with its own indexer needs a hand task control `skip_index_k_write`
  (checks `[sequence]`); on `moe_full` it changes nothing (UT does not compare the index-K write, GLM-I7): record it
  `below_tol`, never drop it silently. T07's own controls: `corrupt_topk_out`, `drop_topk_out`, `unsort_topk_out`,
  `wrong_kv_dequant_scale`, norm / all-reduce controls (OLD `topk_out.CONTROL_BODIES:437`).
* target_verify with a returned top-k needs r1 (GLM-I4: R x Q token rows each bounded by P_r + j + 1); no GPU freeze
  of that path in OLD.
* Native boundary ties of the top-k are redrawn (TOPK_TIE_REL 0).

## Two pools: facts, kv_format, kv_rows (MKUT8 T07)

Every name the judge sees must be a `facts/kv.json` cache key (D-17 `kv_format_problems`; `controls_rt` raises when
`kv_rows` lacks the key of a rendered `skip_kv_write@<key>`, one per cache when two are bound).

* **facts/kv.json**: `hooks/facts_writer.py` records the index-K cache next to the latent one from the capture's
  `extra["index_k"]` (`layer_capture_sglang` writes the live pool's `get_index_k_with_scale_buffer` geometry and every
  window's `index_k_pages`): key / path `self_attn.attn_mqa.index_k`, value format as above.
* **kv_format / kv_values**: r1's `fw_sglang_r1.patch_index_k_write` judges both caches under the names `"kv"` and
  `"index_k"`; rename them to the kv.json keys in the shim, right after `r1.install(_D, cv)`:
  `KEYS = {"kv": "self_attn.attn_mqa", "index_k": "self_attn.attn_mqa.index_k"}` and wrap
  `cv.DecoderCases.kv_format` / `kv_values` to return `{KEYS.get(k, k): v}` (wrap once; mark the wrapper).
* **kv_rows**: one entry per cache. `self_attn.attn_mqa`: the latent rows at `forward_batch.out_cache_loc`
  (`pool.get_key_buffer(lid).view(torch.uint8)`, dim 0; V is a view of the same latent: check
  `lcs._same_storage(K, V)` and raise otherwise). `self_attn.attn_mqa.index_k`: `buf, ips, _ =
  lcs.index_k_buffer(layer, pool)` (`lcs` = `r1._harness_cs(cv).lcs`; a str is the refusal: raise it) and
  `(buf.view(torch.uint8), 0, torch.unique(loc // ips))` -- whole index pages; this forward changes only its own
  token's bytes in them, so restoring the page restores exactly the write. No index-K buffer: latent entry only.
* `split_out` / `join_out` as in the T15 shim: `_main` strips the returned `(hidden, top-k)` pair so the output
  perturbations touch the hidden output only.
* Generic controls then include `skip_kv_write@self_attn.attn_mqa` and `skip_kv_write@self_attn.attn_mqa.index_k`
  (stricter than OLD, which judged the index-K write but had no per-cache control). `iface.own_indexer` is derived
  from a cache path containing `indexer` (`tools/port_old_task_iface.py`), so the record-only `index_k_write`
  category stays inactive for this path (no verdict effect).
