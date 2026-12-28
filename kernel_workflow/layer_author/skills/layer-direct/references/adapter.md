# The adapter `kernel_src/mk_adapter.py` (layer-direct §2)

Folded from OLD `roles/fusion_engineer.md` (layout / adapter / guard / descriptor / attention parts of PHASE=fuse,
which PHASE=direct shares) and `docs/desc.md`. The order of the checks is shown by the version-labelled example
`knowledge/handback_template/examples/sglang_dsv4_5d9c956f8e/kernel_src/mk_adapter.py` (WRITTEN FOR SGLang 5d9c956f8e /
ca4bedfffa DeepSeek-V4; its `support.json` next to it = the KF example values). The template itself
(`knowledge/handback_template/`: `support.json` keys = the judge's schema, `init.py`, `notes.md`) names no framework.

**After a framework bump** (or another model / framework): copy the example only as a pattern. Re-read at the
INSTALLED source the decoder-layer class `candidate_bind` names (forward signature, return tuple), how draft layers
are marked (`is_nextn` or not), the phase API (`forward_mode` predicates) and the batch fields the step view reads
([step_view.md](step_view.md)); a name the installed source lacks is a refusal (native), never a guess. The judge
(`handback_check`) and `mk_runtime` are never edited for a version.

## Shape

- `mk_<kind>.py`: one `@flyc.kernel` (or one per phase) plus a builder returning a `@flyc.jit` launcher. Each width /
  `(phase, T, Q)` is its own build (a compile-time constant); the launcher's `func.__name__` is unique per
  configuration (FlyDSL keys its compile cache on it) and carries `mk_runtime.step.tag(st)` (`""` decode,
  `_tv_q{Q}` verify) and, for a desc kernel, `__mk_desc_tag__`.
- `mk_adapter.py`: `class Mk<LayerClass>(<LayerClass>)`; `__init__` = the base's + the claims' identity (weights are
  the framework's own tensors, read in place); `forward` has the native signature.
- **Claims, first** (MKHAND1; supersedes MKTV-2's per-adapter `MK_LAYERS` gate): every `support.json` claim is
  enforced at run time by `mk_runtime/claims.py`, or the hand-back gate FAILs it. Six accepted hand-backs ran wrongly
  or not at all without it: T03 layer 2 (another attention kind, same class, every guarded weight) reached the kernel;
  T11 above `max_context` (the indexer clamps to 8256) gave silent wrong output; T15's declared rebind never reached
  the layers. Declare, as module-level literals / functions (the gate reads them by AST and drives them):
  - `MK_CLAIMS = {"schema": "mk.claims/1", "layers": [...], "max_context": N, "layer_prefix": "<target decoder-layer
    module path>.", "num_hidden_layers": <TARGET config>, "identity": {"ints": [attribute chains], "paths": [attribute
    chains]}}` -- `layers` / `max_context` == support.json; `layers` may be a SUBSET of the frozen kind group (the
    group's other indices are then refused in support.json: T03 [0, 1] -> [1], layer 0 never routed); identity =
    every index source the framework has on the instance (vLLM: `layer_idx` / `layer_id`, attention `layer_name` /
    cache `prefix`; the constructor's `prefix` kept as `_mk_prefix`); at least one module path, ALL anchored under
    `layer_prefix` and agreeing. That is what refuses a draft layer numbered 0 (T19 MTP `model.layers.0` vs targets
    `language_model.model.layers.N`), a draft numbered `num_hidden_layers` (T11 MTP 78) and an unclaimed layer (T03 2).
  - `mk_views(layer, *args, **kwargs) -> (mk.step_view/1, mk.context_view/1)`: the reader pair of
    `kernel_src/mk_step_view.py` (`view_of`, `context_of`: [step_view.md](step_view.md)). `ctx` comes from CPU-resident
    values only (vLLM `max_seq_len - max_query_len`; SGLang `seq_lens_cpu`); `ctx_bound` = the deployment's maximum
    context - 1. `mk_views` calls exactly `context_of(<batch>, layer._mk_deploy_max)`; no `"ctx"` value is made up
    anywhere in the adapter; the reader's context functions are the version-labelled reference's, AST for AST (gate).
  - `__init__(self, *args, **kwargs)` (exactly this signature): `super().__init__`, keep `_mk_prefix =
    claims.ctor_arg(_Base.__init__, args, kwargs, "prefix")` and `self._mk_deploy_max` = the server's maximum context
    (vLLM: `max_model_len_of(get_current_vllm_config())` -- the config is reachable only during construction; SGLang:
    `context_len_of(claims.ctor_arg(_Base.__init__, args, kwargs, "config"))`; the model build compares it with the
    server's), then `claims.bind_layer(self, _Base, MK_CLAIMS)`: an unclaimed / draft instance becomes the
    stock class for good (the built model has EXACTLY the claimed layers as the Mk class: the gate builds it).
  - `forward`: FIRST statement `ok, why, st = claims.admit(self, MK_CLAIMS, MK_CASES, lambda: mk_views(self, ...))`,
    `if not ok: return super().forward(...)` -- identity, draft step, `(phase, T, Q)`, then the context; nothing of the
    call is read before it (the gate passes poisoned arguments).
  - **torch.compile**: a Dynamo-traced decision is reused for later calls of any phase / width / context, so the
    claims refuse outright while tracing (native; no views, no I/O inside the trace; the loud line comes from the next
    eager call): a compiled model (vLLM `@support_torch_compile`, e.g. Qwen3.5) runs the kernel only on calls python
    actually executes. **Graphs**: a captured graph is replayed without python, and the
    kernel reads the context from device tensors: there the claims admit only when `ctx_bound <= max_context` (every
    replay within the claim), else the capture takes the NATIVE layer and one loud `[mk_claims] REFUSED graph capture
    ...` line names the bound and the fix (serve with a maximum model length <= max_context + 1);
    `MK_GUARD_STRICT=1` raises at start-up instead. So a deployment whose maximum context exceeds `max_context` runs
    the kernel only on eager decode steps -- correct, but not engaged in graphs; widen `max_context` only by freezing
    and gating a larger context.
- **The declared bind** (`kernel_src/mk_bind.json`, `mk.bind/1`, `mk_runtime/bind.py`): EVERY site that holds the
  stock class -- the module attribute (`candidate_bind.target`), a default argument bound at class definition
  (SGLang 512127045d `Qwen3MoeModel.__init__(decoder_layer_type=Qwen3MoeDecoderLayer)`), a class attribute -- each
  checked to hold the stock class before any is changed (fail closed: `BindError`, the overlay exits 70). Deploy it
  with `overlay_setup.py add-declared-bind --overlay <ov> --ks <kernel_src>` (a REQUIRED installer; never `add-rebind`
  alone: its rebinds are not fatal and reach no default argument); the gate's model build installs through the same
  installer text. Optional `MK_CLAIMS["max_context_by_phase"]` = support.json's per-phase "<phase> context > N". Find them
  with `python3 -B -m mk_runtime.bind refs <ks>` in the framework env (draft modules' own references are expected to
  stay stock). A draft module that captured the class before the bind keeps the stock class (vLLM 0.34 / 0.32 mtp.py
  globals); one imported after it gets the Mk class and `bind_layer` demotes it (vLLM 0.32 qwen3_5_mtp).
- **Step admission**: a draft layer (`is_nextn` on the layer / its `mlp` / `self_attn`) runs native on every
  call; the phase from `forward_mode` only when `MK_CASES` lists it; `view = view_of(<batch>)` (the step view
  reader `kernel_src/mk_step_view.py`, [step_view.md](step_view.md)); `mk_step.draft_step(view)` → native;
  `st = mk_step.step_of(view)`, `ok, why = mk_step.admit(MK_CASES, st)`; the kernel only when `ok`, otherwise
  `mk_step.skip_once(self, st, why)` + `super().forward(...)`. `MK_CASES` = a module-level literal of every frozen
  `(phase, T, Q)` — never drop a case. The decision is rank-identical (shape, dtype, config; never data). Key every
  per-step state by `mk_step.key(st)`.
- **No native compute in the adapter**: it calls nothing on `self` but its own methods and tensor metadata (no
  `self.mlp(...)`, `self.self_attn.o_proj(...)`); the static rule rejects it.
- **Locator (K2)**: keep the stub's header byte for byte —
  `_HERE = os.path.dirname(os.path.abspath(__file__))`,
  `_KS = (_HERE if os.path.isfile(os.path.join(_HERE, "mk_runtime", "__init__.py")) else os.path.join(os.environ.get("MK_TASK_DIR") or os.path.dirname(_HERE), "kernel_src"))`,
  `if _KS not in sys.path: sys.path.insert(0, _KS)`. No other module-level `sys.path` change in any file (the handback
  check fails on one). `_KS` is also the guard's data dir: a wrong one is a silent native fallback.

## Guard

`from mk_runtime import guard`; right after the eligibility decision and before any state is built:
`if plan is None or not guard.admit(self, _KS, lambda: self._mk_kv(...), init=lambda: self._mk_init(...), group=lambda: <TP cpu group>): return super().forward(...)`,
and the kernel path `return guard.call(self, _KS, lambda: self._mk_run(...), lambda: <native forward>)`.
- `init=` builds the lazy state (peer group, weight views, launchers) once after the checks pass; an exception there is
  a refusal (the layer stays native); never write a framework tensor in place in it. Prefer `init=` (local) +
  `connect=` (the PeerGroup exchange) so every fallible local step is agreed before any collective.
- `group=` is the TP group's CPU (gloo) group; the guard agrees the decision over it so one refusing rank makes every
  rank native. Collectives in init use exactly that group.
- `_mk_kv` returns exactly the KV caches / block tables whose pointers you hand the kernel, keyed as in
  `kernel_src/mk_guard.json` `tensors`; `admit` checks the installed framework build and those tensors' dtype, shape,
  strides, block size, K / V split and alignment against `mk_guard.json` / `mk_kv_layout.json`, and the weight paths in
  `mk_guard.json` `weights` (list paths read only in code in `MK_GUARD_WEIGHTS`). You may tighten `mk_guard.json`,
  never loosen it; never wrap the call in try/except; never set `MK_ALLOW_FRAMEWORK_MISMATCH`.
- A guard refusal on a gated case means the native path runs there: L1 / census then fail. A backend refusal recorded
  by the runtime guard is a gate problem. `mk_guard.json` `backends` is checked by the guard: do not re-check it in
  the adapter.
- `mk_guard.json` `moe_topk_order` (a task frozen with the native MoE top-k sorted by expert): a server whose router
  does not sort is refused (`backend`, a gate problem) unless `mk_adapter.py` declares
  `MK_TOPK_ORDER_INDEPENDENT = True` — set it only when your output does not depend on the native top-k order (your
  kernel runs its own router).
- The framework names the runtime guard reads are data (MKSLIM4-B), not guard.py edits: the router module(s) and the
  "sorts" flag(s) (`moe_topk_order.router_modules` / `sorted_flags`), where the version lives (`framework.version_attrs`),
  the backend probe set (`backends_probes`, recorded with the facts by `guard.backend_record(layer, probes)`). Freeze
  them in `meta.framework.{moe_topk_order,version_attrs}` (prepare_direct copies them) for a build whose names differ
  from the defaults (`guard.MOE_TOPK_ROUTER`, `MOE_TOPK_SORTED_FLAGS`, `VERSION_ATTRS`, `BACKEND_PROBES`: vLLM 0.32 /
  0.34). A name the live build lacks reads as missing: refused / unknown, never a crash.

## Attention / KV

- vLLM: the attention metadata from the forward context; KV cache, slot mapping, block table, seq lens handed to the
  kernel; the KV write happens in the kernel at the framework's slot and in its format. Layout: `kv_layout.md`.
- An op template launcher (`kernel_src/mk_stage_<id>.py`) you call with a KV handle you build reads it only through
  the handle's `mk_fields` declaration (`references/op_templates.md` "Roles"): declare every role it needs.
- SGLang: no packed cache, no block table: `forward_batch.req_pool_indices`, `.seq_lens`, `.out_cache_loc` (the
  current token's pool row), `.positions`; the table is `req_to_token` (`[requests, max_ctx]`, page size 1; 64-bit
  offsets past 2^31 bytes); K and V are two token-row buffers (`get_key_buffer` / `get_value_buffer`); a sliding-window
  layer goes through `full_to_swa_index_mapping`. A verify batch has R rows in `req_pool_indices` / `seq_lens` but
  T = R × Q rows in `out_cache_loc` / `positions` / hidden states; take positions from `positions`, never from
  `seq_lens` (`facts/verify.json` `seq_lens_semantics`).

## Descriptor launch (`mk_desc.json`, mk.desc/1)

No tool of this module writes `kernel_src/mk_desc.json`; without it (the normal case) the layout constants are the
Contract's and `mk_guard.json` pins them. Only when a `mk_desc.json` exists (a desc shim covers this framework version
and layer), the KV layout is a build parameter: keep every layout constant (`BT_STRIDE`, `KV_PAGE_STRIDE`, ...) a top-level literal assigned once;
build through `K = desc.variant(_KS, spec, d)` inside `init=`; `d = shim.describe(...)` memoised per tensor-layout
fingerprint; pass `desc=lambda: d` to `guard.admit`; route an unseen fingerprint through `guard.relayout(...)`. The
shipped shims are decode-only: decide a verify call with `mk_step` before `describe`. Numerics stay template
op_params, never descriptor fields. You may tighten `supports`, never loosen it or the shim; never add a framework
version to a shim's `VERSIONS` yourself.
