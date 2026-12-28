# Contract stage recipes

Pattern files for `contract_stage.py draft` (`docs/template_acceleration.md` §4.1).

Each recipe describes one **module block** of a decoder layer (attention, dense MLP, MoE), not a model.
`draft` reads Freeze's task, expands **role aliases** (`scripts/contract_aliases.py`: vLLM / SGLang /
HuggingFace-style names), picks every matching recipe, fills shapes / template `deploy` from the
deployment, and writes `stages.json` + `ref_stages.py` + `native_sources.json`.

Backends come only from Freeze `regime` / server.log → a known `knowledge/backends/` table. There is
**no** silent default to `aiter_w4a16_moe` or `TRITON_ATTN_DIFFKV`; unresolved backends omit the
template and are listed in `draft_report.json`.

| File | Block | Standard cut |
|---|---|---|
| `attn_qkv_paged.json` | fused QKV + RoPE + paged decode + o_proj(_ar) | `input_norm` → `qkv_proj` (one packed `qkv` output) → `qk_rope` (reads packed qkv, rope only) → `attn` (current-token KV write + decode) → `o_proj_ar`. `qk_rope` has four `when` variants (V6): a layer with q / k norm weights (`has_qk_norm_weights`: roles `self_attn.q_norm` / `self_attn.k_norm`) lists them in its `weights` and its rope_kv request resolves `pre_norm` 'rms_per_head' (the norm is cut into the rope stage, not a separate stage); a NoPE layer (`is_nope`: no rotary buffer in the weight index and the attention source can assign `rotary_emb = None`) has no `positions` input and no cos / sin table (rope_kv `rotary_dim` 0); layers with neither are drafted exactly as before |
| `attn_mla.json` | MLA low-rank q/kv + decode + o_proj(_ar) | `input_norm` → `mla_absorb` (q / kv low-rank projections + RoPE; hands off q_nope, q_pe, kv_latent and the rotated k_pe; no template) → `attn` (`mla_decode` on `$mla_backend_path`: latent cache write of the current token, W_UK_T absorb, decode, W_UV in the kernel; `kv: true`) → `o_proj_ar` |
| `linear_attn_gdn.json` | gated-delta-rule linear attention (recurrent state, no paged KV) | `input_norm` → `in_proj_qkvz` (linear, one packed output) → `in_proj_ba` (linear, one packed output) → `conv` (de-interleave + causal conv1d update, conv state; no template) → `delta_rule` (`delta_rule_decode` on `vllm/gdn_decode`, `kv: true` + `state_write`) → `out_proj_ar` (linear + all-reduce). Matched by the `linear_attn.*` weight roles |
| `dense_mlp.json` | post_norm → fused `gate_up` + act-and-mul → down(_ar) | `gate_up` outputs `act [w, inter]`: the MLP's act-and-mul (`mlp.act_fn`) is the linear template's epilogue (template field `"act": "mlp"`) |
| `dense_mlp_split.json` | post_norm → `gate_proj` + `up_proj` → silu_mul → down(_ar) | separate gate / up weights: the linear epilogue needs one merged gate \| up weight, so `silu_mul` stays its own stage without a template |
| `moe_routed.json` | post_norm → router → optional shared expert → experts(_ar) | router and experts are separate stages even when the backend runs them in one call. A layer with shared-expert weights (`has_shared_expert`) and a merged shared gate \| up weight (`has_shared_gate_up`) adds `shared_gate_up` (linear + the shared expert's act-and-mul epilogue, template field `"act": "mlp.shared_experts"`) → `shared_down` (linear, no all-reduce), and `experts_ar` takes `shared_out` as a 4th input with `"role": "addend"` (V9: the runner's `shared_output + fused_output`; deploy `shared_in_stage` reads the role). A shared expert with a sigmoid output gate (`mlp.shared_expert_gate`) keeps the gate inside `shared_down`, which then has no template; separate shared gate / up weights stay one `shared_experts` stage without a template. A layer without shared experts is drafted exactly as before. Not matched by a post-norm MoE block (`forbid` `mlp.post_expert_norm`, see below) |
| `hc_stream_attn.json` | stream-mixing residual before attention (T6c) | `hc_attn`: one fused call (previous sub-block's hc post + this one's hc pre + Sinkhorn + the folded attention-input RMSNorm); `x, residual, post_mix, res_mix` -> `residual1, post_mix1, res_mix1, ln1_out`; checked at the fused boundary's `call: 0`. Matched only when that boundary ran exactly twice per step (`require_boundary_calls`) and the `hc.attn_*` weights are loaded; native `aiter_mhc:hc_post_pre`; OT-A4: requests `hc_stream` (`vllm/aiter_mhc` op `hc_stream`, template fields `weight` = the mixing projection role `hc.attn_fn`, `norm` = the folded norm's role) |
| `attn_sparse_latent.json` | low-rank sparse latent attention + caches + o projection (T6c) | one `attn` stage (`positions, ln1_out` -> `attn_out`, `tp: $tp`), checked at the attention boundary; `kv: true` with a `kv_write_skip` that names every recorded cache; 3 `when` variants: window cache only (`!has_compressor`), + compressor, + compressor and indexer (whose top-k selection is an unordered index set in a parent-supplied buffer). `weights` = every loaded tensor of the attention module. Each variant requests the `sparse_latent_attn` template on `vllm/rocm_sparse_mla_dsv4` (op `sparse_latent_attn`) with deploy `select` = 'window' / 'all' / 'indexer'; every other input comes from `deploy_map.json` (config geometry, the layer's `compress_ratio`, `attn_module` as the weight / cache path prefix, the loaded GEMM weights' strides, `block_size`, the device CU count). Matched by roles `self_attn.q_lora_kv_proj` / `o_a_proj` / `o_b_proj`, forbidden with `qkv_proj` / `o_proj` |
| `attn_mla_indexed.json` | MLA with a token-granular lightning indexer (sparse MLA) + o_proj(_ar) (I4) | `input_norm` → `qkv_a` (fused q_a \| kv_a linear) and `index_kw` (index key \| head-weight linear) → `norm_rope` (q_a / kv_a RMSNorm, latent RoPE, index-key LayerNorm + RoPE; no template) → `q_b` and `index_q` (linears) → `q_rope_quant` (q RoPE, index-q ue8m0 fp8 quant, head-weight scaling; no template) → `indexer` (`sparse_indexer` on `$indexer_backend_path`, `kv: true` with the index-key cache write folded in, output `topk_indices` declared an index set) → `attn` (`mla_decode` on `$sparse_mla_backend_path`, `kv_select` index_list, latent cache write folded in) → `o_proj_ar`. Matched by roles `self_attn.kv_b_proj` + `self_attn.index_k_proj` (+ one of `fused_qkv_a_proj` / `index_q_proj` / `o_proj`), forbidden with `qkv_proj` / `q_lora_kv_proj`; `skip_report: partial` (other layers draft byte-identically) |
| `hc_stream_ffn.json` | stream-mixing residual before the MLP (T6c) | `hc_ffn`: `attn_out, residual1, post_mix1, res_mix1` -> `residual2, post_mix2, res_mix2, ln2_out`; checked at the fused boundary's `call: 1`; requests `hc_stream` like `hc_attn` (`hc.ffn_fn`, `post_attention_layernorm`) |
| `deploy_map.json` | (not a recipe) where each backend-table input comes from | see below |

Match fields use **roles** (`require_weight_roles`, `require_boundaries`, `forbid_*`,
`require_one_of_weight_roles`). Concrete module names are resolved through aliases.
T6c adds `require_boundary_calls` (`{role: n}`: the role's captured boundary ran exactly n times in the
first captured step, `reference_io/rank0.json` `first_step.boundaries`; counts not recorded = no match)
and `require_facts` / `forbid_facts` (recipe `when` expressions over `collect_facts`). A recipe with
`"skip_report": "partial"` lists its skip in `draft_report.json` only when the layer partly looks like its
block (a required weight role loaded, or a boundary-call role captured), so layers without the block
draft byte-identically to before the recipe shipped.

`frameworks` (recipe level, e.g. `["vllm"]`) limits a recipe to those frameworks; a recipe without it is
shared. A template backend written as a literal `<framework>/<table>` is resolved only under that
framework: under another one the template is omitted with a `resolve_notes` entry, and `lint-recipes
--framework` skips that stage. Stage-level `when` (all must hold) and `unless` (the stage is dropped when the
fact holds) pick variants. The SGLang variants of the shared recipes come from two facts of
`_sglang_facts`: `layer_input_owed` (the previous layer's FFN all-reduce is deferred into this layer:
`attn_qkv_paged` starts with an `input_ar` stage) and `ffn_output_owed` (this layer's FFN output stays a
partial sum: `moe_routed` drafts `experts` without the all-reduce instead of `experts_ar`). Both are False
under vLLM.

## Stream-mixing residual + multi-cache sparse attention (T6c)

A layer that carries several parallel residual streams (`hc_mult` of them) mixes them around each
sub-block with one fused call (boundary role `hc_post_pre`, captured twice per step); the attention / MLP
input norms are folded into that call, so their boundaries run 0 times and `collect_facts` sets
`has_input_layernorm` / `has_post_layernorm` False (`norms_folded`): no `input_norm` / `post_norm` stage.
The cut is `hc_attn` -> `attn` -> `hc_ffn` -> `router` -> shared expert -> `experts_ar`, every stage at a
captured boundary. Facts: `boundary_calls`, `hc_mult` / `hc_sinkhorn_iters` / `hc_eps`, `has_compressor` /
`has_indexer` / `has_hash_router`, `compress_ratio`, `index_topk`, `kv_caches` (every cache of the first
captured step, through `layer_capture.kv_entries`: both the several-cache and the legacy record) and
`kv_cache_list` (the line the `kv_write_skip` reason quotes), `attn_weights`, `moe_act_limit`
(`swiglu_limit`), `shared_gate_up_repacked` / `shared_gate_up_scale` (an fp8 shared gate | up weight whose
block scale moved to its module after load), `moe_knowledge_backend`, `experts_weights`.
MoE changes in `moe_routed` (MiMo / Qwen drafts unchanged): a hash-routed layer (role
`mlp.router_hash_table`) drafts the `router` with an `input_ids` port (`"draw": "keep"`) and (OT-A2) requests
`router_topk` on `$moe_backend_path` (op_params `selection: 'table'`); a repacked shared gate_up (OT-A1)
requests `linear` on the literal `vllm/fp8_bpreshuffle_linear` (its scale is the tensor the fact
`shared_gate_up_scale` names, its shuffle the loaded weight's `is_shuffled` flag when Freeze recorded it, else
the repack fact). Any template whose weight role lacks a tensor a non-optional shape / stride / `_weights` role
rule reads is still dropped ("weights not in the loaded format"; `name_fact` rules are not role reads).
`native_fallback` names the template-less knowledge op of the MoE backend's table
(`contract_aliases.MOE_BACKEND_TO_KNOWLEDGE_TABLE`, e.g. `TRITON_UNFUSED` -> `triton_unfused_mxfp4_moe`
ops `router` / `experts`, whose `ref` block the O2 ref draft reads) and stands in for `native` whenever it
resolves -- also now that `TRITON_UNFUSED` is in `MOE_BACKEND_TO_TABLE` (OT-A2 / A3: the table carries the
`router_topk` / `moe_experts` rule ops the templates resolve against); the `mlp` check covers the
shared-expert stages.
A stage's `native` may be a list (`[{backend, op}, ...]`: a stage running several backend ops), and
`ref_helpers` / `ref_note` feed the stub `ref_stages.py` the draft writes for cuts without a float64 seed
(no `qkv_proj` stage): every stage function raises NotImplementedError naming its native ops and the
`ref_stage_lib` helpers, CHECKS use `call=`, LAYER spans the captured output arity.

## Sparse attention with an indexer (I4)

An indexer stage selects positions (top-k) and the attention reads only those. Backends: `contract_aliases.
parse_backends` also returns `indexer_raw / indexer_impl / indexer_table` and `sparse_attn_raw / sparse_attn_impl /
sparse_attn_table` (additive keys) from the server log (`SPARSE_LOG_PATTERNS`: vLLM's paged-MQA logits line,
`indexer: selected <impl>`, `sparse attention selected <impl>`; SGLang's `[MiniMaxSparse] Backend initialized`) or
the regime (`indexer_backend`, `sparse_attn_backend`; SGLang `--attention-backend dsa|nsa`). A sparse MLA backend
that logs no selection line is read off the model source: the attention class's `attn_backend=<Class>` keyword
(`model_source.init_kw_name`, `contract_aliases.SPARSE_ATTN_BACKEND_CLASSES`). Facts (`collect_facts`, all
additive; None when not recorded): `indexer_backend(_path)`, `sparse_attn_backend`, `sparse_mla_backend(_path)`,
`index_n_heads`, `index_head_dim`, `index_q_fmt`, `q_lora_rank`, `dsa_*_out` / `dsa_*_backend(_path)` (the
projections by weight dtype), `dsa_softmax_scale`, the capture's per-cache geometry (`indexer_kv_*`: the cache
whose layer-relative key names an index; `sparse_attn_kv_*`: the other one; `_kv_geometry` of reference_io/rank0.pt,
block sizes also from rank0.json), `index_set_name / _rule / _width` (meta.index_sets), `mla_absorb_weights`,
`mla_w_uk_t_stride` / `mla_w_uv_stride`, `device_cu_count`. The indexer stage's output carries numerics
`{"index_set": {"rule", "buffer", "width"}, "tol": 1.0}` (judged as a set: `contract_stage.compare`). A stage flag
`drop_absent_scales` keeps a listed `*scale*` weight only when the loaded layer holds it. Tables:
`vllm/rocm_aiter_sparse_indexer`, `vllm/ROCM_AITER_MLA_SPARSE` (asm tile / numerator rounding are MEASURED inputs,
reported missing), `vllm/MINIMAX_M3_SPARSE_INDEXER`, `vllm/MINIMAX_M3_SPARSE`, `sglang/sgl_dsa`,
`sglang/sgl_minimax_sparse_hip` (no recipe uses the last four yet; their deploy_map rules are written).

## Template requests: `weight`, `deploy` and `deploy_map.json`

A stage's `template` is `{"op", "backend", "weight" | "experts", "deploy"}`:

- `weight` / `experts`: the **weight role** of the stage (e.g. `"self_attn.o_proj"`, `"mlp.router"`,
  `"mlp.experts"`). `deploy_map.json` rules that read a weight (`$weight` / `$experts`) resolve it
  through the aliases to the Freeze weight index: shapes, dtypes, presence (bias, scale, correction
  bias) and **strides** (`contract_draft.weight_stride`: the `[shape, dtype, stride]` index entry,
  else the `rank0.pt` payload read memory-mapped, else missing).
- `act` (linear only): the module whose act-and-mul the stage absorbs as its epilogue (`"mlp"`):
  `deploy_map` reads `epilogue_act` from the class of `<act>.act_fn` in the model source and
  `act_custom_op` from the golden capture's `custom_ops`.
- `deploy`: only keys that are **inputs of the backend table's op**, and only for what the stage's
  structure decides (e.g. `"residual": true` for the post-attention norm). Everything else comes from
  `deploy_map.json`.
- `deploy_map.json`: per `(table, op)`, one rule per table input: a `collect_facts` key, a
  `meta.regime.env` variable (absent → the table's default, which is vLLM's env default), a config
  field, the golden capture's compilation state (server.log `compilation_config`), a weight-role
  fact, a constructor keyword or submodule class read off the layer's model source
  (`scripts/model_source.py`, AST only), or an expression over those. `_weights` lists the tensors
  a backend op reads, in the template's order (the stage's `weights`).

A rule may carry a `note`: when the rule yields nothing, the note is reported as why (e.g. a fact
Freeze does not record yet, such as a recurrent state's dtype / strides, an import probe, or a value
that must be measured; `collect_facts` keeps those facts None). A `config` rule may give `absent`
(the model code's value for a missing field, cited in `absent_source`) or `null_ok` (a missing / null
field is the value None, for an input whose table says None means "the layer has none").

M4 additions to the rule forms (all additive):
- `stage` keys `input_roles` (each input port's op_spec `role`, '' when unmarked: e.g. `'addend' in
  roles`), `input_dtypes` / `output_dtypes`, `input_ranks` (dims of each input port's shape: a per-head
  `[w, heads, head_dim]` port has 3);
- `model_attr_kw`: a constructor keyword of the module the decoder layer assigns to the attribute of
  `role` (`self.<attr> = <Class>(..., kw=...)`), only when it is a literal or `config.<field>`;
- `model_sub_attr_class` with a dotted module (`"act": "mlp.shared_experts"`): the module path is the
  role's first alias the weight index has, walked from the decoder layer through `<Class>.<attr>`
  assignments (a decoder attribute assigned several classes is narrowed to the one with the next
  attribute);
- `golden.fuse_norm_quant`: `pass_config.fuse_norm_quant` of the capture's `compilation_config` line,
  False without Inductor (no compile pass runs); `ir_rms_norm.norm_quant_fused` and
  `fused_rms_norm_quant.fused_op` read it, and with the pass on report what only the compiled graph
  says (which fused op replaced the norm).

V6 / V11 additions (all additive):
- `stage` keys `weights` (the stage's weight tensors) and `weight_roles` (the role each one is,
  `contract_aliases.role_of`; '' when no role names it): rope_kv `qk_norm` is True only when the
  stage lists both q / k norm roles;
- an `expr` rule's `bind` entry may carry `null_ok`: a bound fact that is not recorded is passed to the
  expression as None (instead of making the whole rule "not recorded"), for expressions that decide
  without it (decode_attention `gate_compiled`: an eager golden is False whatever the compile scope);
- facts (`collect_facts`, read off the weight index and the model source AST): `has_qk_norm_weights`,
  `qk_norm_weights`, `qk_norm_weightless`, `qk_norm_class`, `qk_norm_eps` (the module's eps keyword: a
  literal, `config.<f>`, or a constructor argument the decoder layer passes as one), `qk_norm_weight_fmt`
  (recorded only for the plain vLLM `RMSNorm` built on head_dim and called before the rope; '' for a
  weightless one), `is_nope` (then `rotary_dim_or_none` is 0), `model_compile_scope`
  (`model_source.compile_scope`: the `@support_torch_compile` / `@ignore_torch_compile` decorators on the
  layer or on the module's classes that build it);
- `golden.qk_norm_rope_fusion` / `golden.fuse_qk_norm_rope_kvcache` / `golden.fuse_rope_kvcache`: the
  capture's `pass_config` fields (`enable_qk_norm_rope_fusion`, ...), False without Inductor;
- decode_attention `o_gate_in_stage` is '' when the stage has no gate port (input named `gate` / `o_gate`
  / `og` / `attn_gate` / `q_gate`); with one it is a **required** input the recipe / Contract states in
  the template's `deploy` ('sigmoid' or 'rms_sigmoid': which model-forward lines the stage covers),
  never read from a model name.

OT integration (A1 - A4) additions (all additive; `contract_draft.deploy_value`):
- `name_fact` (with `weight_shape` / `weight_stride` / `weight_dtype`, or `tensor_leaf` for the tensor's
  last name): the index entry of the tensor a `collect_facts` key names, instead of a suffix under a role
  (a block scale a post-load repack moved onto another module: `shared_gate_up_scale`);
- `weight_attr`: an attribute Freeze recorded on the loaded tensor (weight index `tensor_attrs`,
  `layer_capture.TENSOR_ATTRS`: aiter's `is_shuffled`; written only when some tensor carries it); None
  when the index has no entry for the attribute (older index, or no tensor flagged) -- rules fall back in an
  `expr` with `null_ok` binds (fp8_bpreshuffle_linear `w_shuffled`). Freeze also records the other names
  of a tensor it indexes once (index `aliases` when there are any, fact `weight_aliases`);
- the tensor suffix `""`: the role's own name, for a role naming a bare parameter (`hc.attn_fn`);
  any template field can be a role (`$norm` for `hc_stream`'s folded norm);
- `capture_arg`: an argument of the captured boundary calls (`boundary`, `names: "<table>:<op>"` whose ref
  `call_args` / `call_kwargs` name the positions, `arg` / `kwarg`, `test: "is_tensor"`); every captured
  call must agree unless `call` picks one;
- `image_probe`: a fact of the serving image (`contract_draft.IMAGE_PROBES`: `triton_kernels_version`,
  `aiter_mhc_fused_post_pre`, `aiter_mhc_fused_post_pre_norm`) read by the framework's own probe in a CPU
  child process, only when the drafting image IS the Freeze image: its framework version equals
  `meta.framework.version` AND its digest (env `IMAGE_DIGEST`, the same variable Freeze records through
  `freeze_plan --image-digest`) equals `meta.framework.image_digest` -- the probed packages (aiter,
  triton_kernels: `IMAGE_PROBE_PACKAGES`) are versioned apart from vllm and Freeze records no version of
  them (else not recorded: the input is missing). aiter_mhc `aiter_mhc_fused` is vLLM's own forward_hip
  decision: the fused op importable on CDNA >= 3 and, when the captured call folds the norm, the op taking
  norm_weight / norm_eps (HAS_AITER_MHC_FUSED_NORM);
- `model_sub_ctor_kw` (`module`: a template field naming a weight role, `kw`, optional `absent`): the
  keyword the constructor call of that module receives (`self.<attr> = <Class>(..., kw=<x>)` in the parent
  module's class): a literal, `config.<f>`, `getattr(config, '<f>', <literal>)`, or `self.<y>` assigned
  once from one of those; anything else (or a call with positional arguments and no such keyword) is not
  read -- never the config field by name (fp8_bpreshuffle_linear `act_limit` / `epilogue_act`: the shared
  expert's `swiglu_limit`);
- triton_unfused_mxfp4_moe `fused_shared_experts` / `fuse_shared_into_routed`: env
  `VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS` (meta.regime.env; unset = vLLM's default False, the table
  default) and config `n_shared_experts` > 0 -- an upper bound (the fse / heterogeneous compatibility
  checks are not read, so env set + a shared expert is out of scope); `apply_router_weight_on_input`: the
  MoE constructor keyword (absent: False);
- `model_sub_attr_class` with `all: true`: every class the attribute is assigned
  (`model_source` `attrs_all`, e.g. both arms of an `if swiglu_limit` choosing the activation);
- facts `moe_prepare_finalize` (the logged `...PrepareAndFinalize...` class), `weight_aliases`,
  `tensor_attrs`; `model_source.CALLS` records `SiluAndMulWithClamp(...)` (its alpha / beta).

Symbolic backends: `$attn_backend_path` (paged attention tables), `$mla_backend_path` (the attention
table when it is an MLA one: `contract_aliases.MLA_ATTN_TABLES`; empty otherwise, which omits the
template), `$qkv_ / $o_proj_ / $mlp_linear_backend_path`, `$gdn_qkvz_ / $gdn_ba_ / $gdn_out_backend_path`
(by the weight's dtype), `$shared_linear_backend_path` (the shared expert's projections, by the shared
gate_up weight's dtype), `$moe_backend_path` (from the regime / server.log, or from the layer's
structure: `contract_aliases.MOE_STRUCTURAL_BACKENDS`, which wins over a logged experts line). A recurrent-state stage declares `state_write` (`name`;
draft adds a numerics seed) instead of `kv_write`; an `mla_decode` stage's `kv_write.layout` stays null
(stage_cases has no latent-cache slot layout yet) with the facts' `layout_hint`.

An input that no rule yields and that has no table default is **missing**: `draft_report.json`
`resolve_notes[].missing_how` gives the table's `how` and why Freeze did not yield it; the Contract
agent fills it in `stages.json` `template.deploy` and says where it read it. Nothing is defaulted by
stage id or guessed.

`python3 scripts/contract_draft.py lint-recipes` checks every recipe's template requests: the op is in
the table, every explicit deploy key is a table input, `deploy_map.json` covers every input without a
default, and the roles the rules read are named on the template. `tests/test_contract_draft.py` runs it.

## Keeping the cut and the template requests (Contract finish)

The draft's cut and its template requests are the default. `contract_stage.py finish` / `check`
compare the final `stages.json` with the draft (`<contract>/draft_stages.json`, written by `draft`):

- a stage that had a `template` in the draft and has none in the final contract must carry
  `"template_skip": "<checkable reason>"` (e.g. `"derive rejects: <reason>"`,
  `"cut changed: <new stage ids>"`);
- when the final stage ids differ from the draft's, every new stage needs a `template` or a
  `template_skip`.

Without a draft (an older contract), the check is skipped.

## Post-norm MoE blocks and gated residual boundaries (no recipe: the Contract cuts them)

Structural pattern (no model is named here): a decoder layer whose residual stream is a separate
(often fp32) tensor blended by a **gated residual connection** (`new = alpha * stream + beta *
norm(branch)`, alpha / beta materialised buffers of the connection module) and whose MoE block is
`router (fp32 weight, reads the block input)` → `pooler` (linear to a smaller hidden) → `pre-expert
norm` → `routed experts` with a **post-expert norm** in a deferred finalize (each route row normalised,
then weighted and summed) → `unpooler` (linear back to hidden).

`collect_facts` identifies the MoE path by structure (`contract_aliases.MOE_STRUCTURAL_BACKENDS`): the
MoE constructor hands its runner `runner_args={'post_expert_norm': self.<norm>}` and passes a
`moe_config_cls` whose `should_defer_moe_finalize` returns True for a one-token call (both read off the
model source AST, imports followed). Then `moe_backend` = `post_norm_moe` whatever experts line the
log shows, `moe_backend_source` says so, and the facts carry the norm's constructor keywords
(`moe_post_expert_norm_kwargs`), its class constant `applies_weight_before_norm`, and the router
module's keywords (`moe_router_kwargs`). `moe_routed` does not match such a layer (it forbids the
`mlp.post_expert_norm` role): its cut would feed the experts the unpooled, un-normed rows.

Why there is no recipe: (1) the layer's first residual boundary blends the **previous layer's** FFN
branch with its post-FFN norm and connection (`norm_residual_then_norm` with the previous layer's
modules) before this layer's pre-attention norm, so it reads weights of two layers, which a recipe's
roles (one layer's weight index) cannot name; (2) the pooler / unpooler run a plain `F.linear` quant
method, not `unquantized_linear`'s dispatch, so no table describes them; (3) the norms' gain centre is a
float their constructor computes, which Freeze does not dump.

What the Contract does by hand (requests that resolve through `deploy_map.json`):
- **post-attention boundary** (one stage: branch + stream in, normed + new stream out): template
  `{"op": "rmsnorm", "backend": "vllm/muse_fused_rmsnorm", "weight": "<post-norm role>", "connection":
  "<connection role>", "next_weight": "<pre-FFN norm role>"}`; `call` follows from the ports ('norm' /
  'gated' / 'boundary'), `weights` = [post-norm weight if any, `<connection>.alpha` if any,
  `<connection>.beta`, pre-norm weight]. Reported missing: `gain_center` / `next_gain_center` (read the
  loaded modules' `gain_center`), `eps` / `zero_centered_gamma` when the decoder passes local variables,
  and `param_dtype` ('') for a weight-less post-norm.
- **router**: `{"op": "router_topk", "backend": "vllm/post_norm_moe", "weight": "mlp.router"}` on the
  block input (before the pooler); resolves from config, the router weight and `moe_router_kwargs`.
- **pooler / unpooler**: linear stages without a template (no table for their quant method).
- **pre-expert norm**: an rmsnorm stage on the pooled rows (`muse_fused_rmsnorm`, call 'norm'), or
  inside the experts stage with deploy `pre_norm_in_stage` and its `pre_norm_*` keys.
- **experts**: `{"op": "moe_experts", "backend": "vllm/post_norm_moe", "experts": "mlp.experts"}` with
  `weights` [w13, w2, (pre_expert_norm.weight,) post_expert_norm.weight]; reported missing:
  `post_norm_gain` (the loaded post-expert norm's `fused_gain_center`). `tp > 1` is out of scope
  (route rows are all-reduced before the norm).
- the **post-FFN boundary** is the next layer's first stage (see (1)); the layer's outputs are the
  stream and the unblended branch.

## Gated attention output (no recipe variant: the Contract cuts it)

`decode_attention` can hold the model's output gate (V11: `o_gate` 'sigmoid', optionally after a
weightless per-head rms norm, 'rms_sigmoid'), but `attn_qkv_paged` does not draft a gated cut, because
the drafted facts cannot express it safely:

- a per-head `[q | gate]` projection (the q block of qkv holds `2 * head_dim` per head, viewed
  `(T, heads, 2 * head_dim)` and chunked): a multi-output linear can hand off the whole `q_gate` block,
  which decode_attention reads as `q_gate`, but q itself is not a column range, and rope_kv reads q
  only from `q|k|v` / `kv_chunked` rows, so the rope stage has no template. The q / k norm of such
  layers may also be a gain-offset class rope_kv's `pre_norm` does not compute (`qk_norm_weight_fmt` is
  then not recorded);
- a trailing `[q, k, v, o_gate]` projection: its row count equals the per-head form's when
  `qk == v` head dims, so the rows alone do not identify it, and `collect_facts` derives the per-rank
  head counts from the fused qkv rows assuming `[q | k | v]` (the extra `heads * v` rows would be read
  as kv heads). Telling the two apart needs the projection's shard layout, which is not read.

What the Contract writes by hand (all inputs then resolve through `deploy_map.json`):

- trailing o-gate rows: `qkv_proj` is a linear with two outputs (V3 multi-output), `qkv [w, nh*hd +
  2*nkv*hd]` and `og [w, nh*vhd]`, and `qk_rope` is as in the recipe (packed `qkv`, with the q / k norm
  weights when the layer has them); fix `nh` / `nkv` / `qkv_out` from the config, not the fused rows;
- per-head `[q | gate]`: `qkv_proj` hands off `q_gate [w, nh*2*hd]`, `k`, `v`; the q / k norm + rope
  stage has no template (`template_skip`: rope_kv has no `q_gate` row layout);
- `attn`: inputs `q_rot, k_rot, v` plus the gate port (`gate` / `o_gate` / `og` / `attn_gate` as
  `[w, nh*vhd]` or `[w, nh, vhd]`, or `q_gate [w, nh, hd + vhd]` for the per-head form) and template
  `{"op": "decode_attention", "backend": "$attn_backend_path", "deploy": {"o_gate_in_stage":
  "sigmoid"}}` (or `"rms_sigmoid"` when the stage holds `rms_norm_gated`). Without that deploy key the
  gate port makes `o_gate_in_stage` **missing**. `gate_compiled` resolves from the golden's compile
  state and `model_compile_scope` (a compiled golden whose scope is not decidable stays out of scope),
  `o_norm_eps` from the config's `rms_norm_eps` for 'rms_sigmoid';
- `o_proj_ar`: reads the gated attention output.

## Pending variants

Stages whose template is not in the library yet keep `"template": null`, name the closest
`reference_templates` and say in `note` which variant they wait for (`pending V1` ...). When the
variant passes its gate, the recipe switches to requesting it.
