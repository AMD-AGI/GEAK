# Layer families (`mk.layer_family/2`)

A family is the interface facts of a layer kind: call signature, inputs, KV pools, shared / deferred state, outputs,
compare form, required control categories and informativeness rules. It is data: no tolerance, no gate, no Python.
The closed schema `family.schema.json` and `judge/family.py:lint` (F-L1..F-L9) refuse anything that could loosen
the judge's floor. `mkut.py scaffold --family <id>` copies the file byte for byte to `<task>/run/family.json`. The
hook writes the resolved instance `run/layer_iface.json`, which the judge checks with `resolve_instance` and
J-F0 / J-F1 / J-F2 / J-F6 / J-F9 / J-F10. Changes vs the design drafts are listed in `CHANGES.md`.
A `required_categories[].when` on `iface.<field>` (`tp`, `norms`, `router`, `kv_fp8`, `attention_sink`, ...) reads
`layer_iface.json["iface"]` overlaid on its top level (`iface.outputs.<name>` still resolves); J-F5 fails a file without
that object or field (`ut_gates.jf5_iface_view`, OPEN-J5). Only J-F5 evaluates that view: name those fields nowhere else.

## How to pick

Start from the layer's served class, its `facts/kv.json` (how many caches, which paths), the model config at the
layer index (`layer_types[j]`, `compress_ratios[j]`, `indexer_types[j]`, `index_topk`) and the forward signature.
Then take the paragraph below whose interface matches exactly. `applies_to` (framework, model_type, `layer_role.when`,
`refuse_when`) is the machine form of this choice; J-F0 re-checks it. **If no family fits, stop.** A new family is a
reviewed JSON file added here (its sha goes into `judge/manifest.json`), never code, and never a near-fit family
with a field ignored.

**`decoder_residual_1pool`**: rows T13 T14 T15 T18 T20 T21 T22 T23 T24 (vLLM + SGLang). Interface:
`(positions, hidden_states, residual) -> (hidden_states, residual)` with exactly one paged attention cache (MHA /
GQA / MLA latent, bf16 or fp8), dense MLP or routed MoE (router near-tie rule); `residual` is None at layer 0.
Pick it when `facts/kv.json` has one non-recurrent cache and the layer is not a linear-attention layer, not a
top-k consumer and not a DeepSeek-V4 hc layer.

**`decoder_attn_indexer_2pool`**: rows T09 T10 T11 T19 T25 T26 (vLLM). Interface: same call and outputs as above,
but two caches are bound: the attention cache and the layer's own indexer key cache (`*.indexer.k_cache` /
`*.indexer.impl.index_cache`). Decode, plus vLLM chain target_verify through a tv hook. Pick it for GLM-5.x /
DeepSeek-V3.2 / MiniMax-M3 sparse-attention layers that run their own indexer. Shared-indexer (consumer) layers are
not this family.

**`sglang_dsa_decoder`**: rows T06 T07 T08 (T12 never froze) (SGLang). Interface:
`(positions, hidden_states, residual[, prev_topk_indices]) -> (hidden_states, residual[, topk_indices])`, plus
`forward_batch`, with one `attn_mqa` pool (fp8 latent). The layer may return its own top-k (set compare) or consume
the previous layer's. Decode and SGLang chain target_verify. Pick it for GLM-5.x / DeepSeek-V3.2 DSA layers on
SGLang.

**`sglang_dsa_draft`**: no frozen row yet (MKDRAFT-3, DRAFTER_DESIGN 3.2 / 6 / 11; SGLang ca4bedfffa). A DRAFTER task
(`meta.mt.schema` `mk.mt/2`, phases `draft_extend` / `draft_decode` only): the NextN / MTP entry
`eh_proj(cat(enorm(e), hnorm(h)))` plus the one draft decoder layer, call `(input_embeds, hidden_prev, positions[,
seed_topk]) -> (hidden_states, residual[, seed_out])` plus `forward_batch`, with the draft's own `attn_mqa` / `index_k`
pools. Needs `facts/draft.json` (`interface/schemas/facts.draft.schema.json`); `ut_gates.draft_fact_problems` checks it
against `meta.mt.draft` and `draft_informativeness_problems` evaluates this family's `informativeness` on the capture
(fail closed). The eight drafter control categories (`entry_norm`, `rope`, `hidden_align`, `seed_row`, `seed_count`,
`seed_fresh`, `seed_out`, `draft_kv_write`); the three `custom` bodies are
`examples/sglang/control_bodies_sglang.py` `DRAFT_CONTROL_BODIES`. Not in `judge/manifest.json` until the next pin.

**`linear_state_decoder`**: rows T16 T17 (vLLM). Interface: `(hidden_states, residual[, positions]) ->
(hidden_states, residual)` with one recurrent state cache (conv + ssm pages, compared as bytes) and the router state
guard on MoE kinds. Decode only. Pick it when `layer_types[j] == 'linear_attention'` (Qwen3.5 / Qwen3-Next GDN).
SGLang linear-attention layers are refused.

**`dsv4_hc_vllm`**: rows T01 T02 T03 T04 (vLLM). Interface: `(x, positions, input_ids, post_mix, res_mix, residual)
-> (x, residual, post_mix, res_mix)`, the fused mHC tensors carried between layers (compare form `carried`). Up to
five caches, selected by `compress_ratios[j]` (0: SWA only, 4: CSA with indexer, 128: HCA). Layer index >= 1.
Pick it for DeepSeek-V4 decoder layers on vLLM.

**`dsv4_hc_unfused_sglang`**: row T05 (SGLang 5d9c). Interface: `(positions, hidden_states [T,hc,H], input_ids,
prev_* = None) -> (hidden_states, None, None, None)`, the unfused hc stream carried on `hidden_states`. Five caches
(c4) or three (c128); decode and target_verify. Pick it for DeepSeek-V4 c4 / c128 layers on SGLang with
`use_fused_mhc_post_pre` false. Ratio-0 (SWA-only) layers are refused; freeze those on vLLM.

**`dsv4_hc_fused_sglang`**: no campaign row (S0b `mhc`). Interface: kwargs `(positions, hidden_states = L-1's raw
MoE output, input_ids, prev_residual, prev_post, prev_comb) -> (moe_out, residual, post, comb)`, deferred to L+1.
The judge materialises the stream with the native class `hc_post`. Pick it for DeepSeek-V4 layers on SGLang with
`use_fused_mhc_post_pre` true.

**`dsa_topk_consumer_vllm`**: no campaign row (S0b `stk`). Interface: `(positions, hidden_states, residual) ->
(hidden_states, residual)`, one MLA cache, plus a model-wide `[max_tokens, index_topk]` top-k buffer that a lower
layer writes and this layer only reads (declared shared state). Pick it for vLLM GLM-5.x shared-indexer layers
(`indexer_types[j] == 'shared'`).
