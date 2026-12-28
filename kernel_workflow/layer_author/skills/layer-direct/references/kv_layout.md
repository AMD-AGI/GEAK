# KV layout: `kernel_src/mk_kv_layout.json` (layer-direct §1, D-6)

Folded from OLD `docs/direct_layer.md` §6 (KV layout R5) and `docs/handback.md` §6 (LHBNC).

`prepare_direct.py` writes `kernel_src/mk_kv_layout.json` from the Contract's KV-write declaration and
`facts/kv.json`: `kv_strides` (and `v_strides` for split K / V), block size, value format, page shape. The candidate
legs of L1 / hollow / census / probe get a cache in that layout, while the native leg uses the task's replay layout
(the engine's core layout).

- vLLM ROCM_ATTN (e.g. Qwen3) selects the kernel by stride and its engine layout has K/V outermost
  (`[2, num_blocks, page, heads, dim]`, LHBNC): a kernel addressing by contract constants without this file reads the
  wrong data (error orders of magnitude off). Always address through `mk_kv_layout.json`.
- The Contract's strides are the contiguous strides of the captured pages (block outermost). When the server's KV
  layout is LHBNC the handback adds a refusal for it (the kernel would read the wrong KV once installed) unless the
  task records the actual layout (`meta.regime.kv_cache_layout`, `facts/kv.json` `caches[].kv_layout`).
- SGLang: K and V are two token-row pools (page size 1, `req_to_token`); `kv_strides` + `v_strides`, block size 1.
- Multi-cache layers (DSv4: SWA / compressed / indexer caches, packed fp8 records, state pages): one entry per cache
  in `mk_guard.json` `tensors`; a Mamba-style state page is passed as `[pages, 1, 1, SPAN]` int8 with the framework's
  page stride taken at run time (`guard.state_page_view`).
- Lite-prefix tasks have no `layer_weights/*.pt`: the hook builds weights live from the pinned checkpoint.
