# Kernel-side neutral interface `mk.desc/1` (W1): descriptor, desc shims, per-layout builds

A V3 kernel bakes the KV layout of the Freeze into module constants (`BT_STRIDE = 140004`, `KV_PAGE_STRIDE`, ...) and the
guard pins them (`mk_guard.json` tensor strides): the same kernel on an engine that allocates differently (SGLang's
`req_to_token` row 140004 -> 140001 when the serve flags change) is refused. A **desc kernel** instead takes those
constants as build parameters read off the live tensors, and is rebuilt per layout. Old kernels (no `mk_desc.json`, no
`mk_guard.json` `desc` key) keep every V3 / U5 rule byte for byte.

## 1. Pieces

| piece | where | what |
|---|---|---|
| descriptor runtime | `runtime/mk_runtime/desc.py` (vendored into every kernel_src `mk_runtime/`) | `cache_desc` / `index_desc` / `make` (a JSON dict), `static_key` / `key_tag`, `load_spec` (`mk_desc.json`), `validate` (the framework-neutral layout check), `build_params`, `variant` (one module instance per layout), `load_shim` |
| desc shim | `layer/shims/<framework>/<family>.py`, vendored as `kernel_src/mk_shims/<framework>/<family>.py` | the only kernel-side code that reads framework objects: `FRAMEWORK`, `FAMILY`, `TARGET`, `KIND`, `VERSIONS`, `NATIVE`, `LAYOUT`, `DESC_READS`, `matches(installed)`, `describe(layer, ...)`, `tensors(layer)`; imports nothing at import time; capability probes only (no version-number branch: `tests/test_capability_probes.py` scans `shims/`) |
| registry / spec builder | `scripts/desc_shims.py` | `find` / `for_task` (framework + `candidate_bind.target` + kind), `vendor`, `desc_spec` (template parameter block -> `mk_desc.json`), `caches_spec` (a shim's cache table -> `mk_desc.json`, §7), `ar_sites` / `set_ar_round` / `ar_numerics`, `desc_guard`, `resolve_source` (DESC_READS in a source tree, AST only) |
| build spec | `kernel_src/mk_desc.json` | `{schema "mk.desc/1", shim {framework, family, file}, entry, build_params {module: {CONST: desc path}}, supports {desc path: [values] or {min, max, multiple_of}}, defaults, template_module}` |
| guard | `mk_guard.json` `desc` `{abi, spec, shim, build_param_dims}` + `numerics` `{ar_round}` | see `runtime/mk_runtime/guard.py` "Desc kernels" |

Shims today: `sglang/mimo_v2_full_moe.py` (MiMo-V2 full_moe; K / V token pools, `req_to_token`, `out_cache_loc`,
`seq_lens`, `req_pool_indices`; `NATIVE.ar` = trunc / self_first, aiter 285579b6 in both SGLang images) and
`vllm/deepseek_v4_csa_moe.py` (DSv4 csa_moe, second slice: five caches `fp8_ds_mla_584` / `idx_fp8_132` /
`fp32_state` with page byte strides and entries per page, slot / block-table / SWA index element sizes; `NATIVE.ar`
probed from the installed aiter's build config: 0.1.26 {trunc, self_first}, 0.1.29.post1 {rne, rank_asc},
`verified: false` until the W4 GPU probe). The DSv4 shim has no `LAYOUT` (its kernels do not use the decode_attention
template); it declares a cache table instead (`CACHES`: role -> module path, record format, block-size rule;
`TENSOR_KEYS`: role -> the guard's tensor key), from which `guard_retrofit --desc vllm/deepseek_v4.csa_moe` builds the
spec (§7). It locates the installed aiter by file on `sys.path` (no `importlib`: the gate's static rules forbid it in
kernel-side code, and a vendored shim gets the adapter's rules).

## 2. Build per layout

`desc.variant(ks, spec, d)` parses each user module of the kernel_src (`stage_*.py`, `mk_*.py` except `mk_adapter.py`),
replaces the VALUE of each build-param constant's one top-level literal assignment with the descriptor's field, compiles
it with the original file path and executes it under a temporary `sys.modules` overlay, so every derived constant
(`PAGE_BYTES`, `KVEC`, ...) is recomputed; the instance is cached per `(kernel_src, key_tag)` and the module globals of a
loaded instance are never edited (FlyDSL raises on a global that changed after the first compile). `__mk_desc_tag__` is
set in every instance module; the kernel's name / launcher name must carry it (FlyDSL's disk cache is keyed by the
launcher name and the source text, which is the same for every variant).

Retrofitted MiMo kernels (`$R/patches/sd_mimo_desc.diff`, `n1e1_mimo_desc.diff`): `kernel_name()` / `kname` append
`_<tag>` when the module has `__mk_desc_tag__`; the adapter's `_mk_desc(forward_batch, plan)` returns `(descriptor,
key_tag, problems)` memoised per fingerprint (pointers, strides, dtypes of the shim's tensors + index dtypes), passes the
descriptor to `guard.admit(..., desc=)`, builds `K = desc.variant(...)` per key tag inside `init=` (state key includes
the tag; `_MkState` has no `import mk_full_moe` fallback), and routes a fingerprint not seen yet through
`guard.relayout(...)` (describe + validate + build + variant check, agreed over the TP group; any failure -> native for
good on every rank; under capture native for that call).

## 3. Who writes what

- `fuse_gate prepare` (any route, not `--from-layer-task`): when `desc_shims.for_task(meta, kind)` finds a shim whose
  `VERSIONS` lists the task's `meta.framework.version` (`desc_shims.covers`; see "Adding a framework version" below --
  otherwise nothing is written, the kernel is a V3 kernel with the stamp guard, and `prepare.json` gets
  `desc: {shim, skipped: "version ... not in desc shim ... VERSIONS: add it after ...", versions}`) and the
  Contract has exactly one decode_attention stage whose filled `stage_<id>.py` is in kernel_src (the entry
  `mk_<kind>.py` need not exist yet: the fusion engineer writes it after prepare), it writes
  `mk_desc.json` (build params `BT_STRIDE <- index.kv.table_row_stride`, `KV_PAGE_STRIDE <- cache.k.page_stride`,
  `KV_HEAD_STRIDE <- cache.k.stride.1`, `KV_V_PAGE_STRIDE <- cache.v.page_stride`, `KV_V_HEAD_STRIDE <-
  cache.v.stride.1`; supports: the block's `KV_FMT`, block size 1, split K / V, K tail `[N_KV_HEADS, QK_DIM]`, V tail
  `[N_KV_HEADS, V_DIM]`, int32 table, int64 slot / seq_lens / rows, row stride >= 1, the build's width and TP), vendors
  the shim, and rewrites `mk_guard.json` with `desc`, `numerics` (`ar_round` from the Contract's `allreduce.round`) and
  `req_to_token.stride[0] = null`. `prepare.json` gets `desc`. Otherwise nothing more is written -- also when the
  build's all-reduce rounding is ambiguous (Contract vs a filled module's `rounding=`: `desc.problems`, the kernel stays
  a V3 kernel).
- `guard_retrofit.py --desc <framework>/<family> [--patch P]`: the same on a copy of an installed kernel_src, plus
  `mk_runtime/*.py` refreshed (overwritten) from the shared runtime; `numerics` from the old Contract and the kernel's
  `AR_ROUND` / `rounding=` literals (must agree).
- `fuse_gate check`: `gate.json guard.desc` (record only): shim, its versions / src commits, whether the vendored copy
  is the shared one, `mk_desc.json` problems / build params / defaults, and after the GPU legs `runtime` (per leg the
  descriptor verdicts `ok <key_tag>` or the problems, the key tags, `validate` ok / refused / no_decision). The static
  check gives a shared, unmodified vendored shim the adapter's import rules, and a desc kernel gets
  `desc_static_problems` (adapter calls `desc.variant` and passes `desc=` to admit, never launches the entry imported
  directly; entry reads `__mk_desc_tag__`; `WIDTHS` within `supports.width`; `numerics` the build's rounding). Old
  kernels: verdict semantics unchanged.
- `requalify.py seed` (layer_author mode=requalify): prepare --direct on the refrozen task may run in desc mode, but an
  old kernel_src without `mk_desc.json` is a V3 kernel (its adapter predates mk.desc/1): the kept `mk_guard.json` is
  put back to the form prepare writes without desc (regenerated `guard_doc`; `desc` / `numerics` dropped, the
  build-param dims pinned again), and `mk_desc.json` / `mk_shims/` leave the seed with the other files the old
  kernel lacks (`guard_desc_dropped` in the seed record). An old desc kernel keeps prepare's desc form.
- `handback.py`: `support.json.framework` is the shim range list (see handback.md §4.1); init.py picks the shim.
- `roles/fusion_engineer.md` "Descriptor (mk.desc/1)": the kernel author's rules.

### Adding a framework version (what a `VERSIONS` entry means)

A shim's `VERSIONS` entry for an installed build means: **the shim's `DESC_READS` were checked against that version's
source (CPU) and the kernel family was gated on it**. Nothing else makes a desc kernel run on a build: at admit the
guard's framework rule for a desc kernel is `matches(installed)` (membership in `VERSIONS`), not the build stamp, and
`prepare` turns desc mode on only for a task whose `meta.framework.version` is listed (a task frozen on any other build
gets the V3 stamp path: no `mk_desc.json`, no `mk_shims/`, no `desc` / `numerics` keys, `prepare.json desc.skipped`
says why, and the kernel is admitted on its own stamped build exactly as before W1). To add a build:

1. READS check (CPU): run `desc_shims.resolve_source` / `tests/test_desc_shims.py` with that image's source tree
   (`/sgl-workspace/sglang`, the vLLM package) available -- every `DESC_READS` name must resolve; also confirm
   `NATIVE` (the framework's all-reduce rounding / order) for that build's numerics library.
2. Add the installed version string, its `src_commits` and `images` entries to the shim's `VERSIONS` (a shim code edit,
   reviewed like any other).
3. Gate: re-run `fuse_gate prepare` for the task on that build (desc mode now on) and gate the kernel family there
   (direct gate PASS); that gate IS the version's gate. If the gate fails, remove the entry again.

So the order is never circular: a kernel authored on an untested build is a V3 kernel (stamp guard) and passes or fails
its gate as before W1; the build enters `VERSIONS` after the READS check, and the next prepare / retrofit makes desc
kernels for it. W1 acceptance 1 lists the new SGLang build (`0.5.23.dev20261126+g512127045d`, source `385262cabb`)
because the READS check passed on 385262cabb and the W1 gate on the new image (acceptance 1 / 3) is that version's gate.

A DSv4 csa_moe task: prepare writes nothing desc (the V3 / U5 path, `prepare.json` unchanged). Deliberately: the
desc spec of a cache-table kernel comes from the finished kernel (its all-reduce rounding constants become the
Contract's, `set_ar_round`) and the fusion engineer writes the whole attention stage by hand (no template parameter
block to turn into build parameters); turning desc mode on at prepare would change every DSv4 prepare / requalify
seed (old E3 kernels included) for no layout gain (§7: no build parameters). The route is `guard_retrofit --desc` on
the finished kernel_src, then the gate.

## 4. What the guard refuses (never loosened)

framework: installed version not covered by the shim (`matches`); numerics: `mk_guard.json numerics.ar_round` !=
shim `NATIVE.ar.round` (or no declaration) -- not skipped by `MK_ALLOW_FRAMEWORK_MISMATCH`; spec: `mk_desc.json` /
shim missing, unloadable or inconsistent, or `numerics.ar_round` missing while the shim declares `NATIVE.ar.round` and
`supports.tp_world` is not `[1]`; layout: the admitted layout not built through `desc.variant` (after `init=`), and
every `desc.validate` problem (unsupported fmt, dtype / element size, non-contiguous tail, page stride below one page,
K and V on one buffer (other roles may share a base pointer), non-int32/int64 index, table row stride below
its columns, a `supports` rule, a build-param path missing) next to the unchanged V3 tensor checks (`mk_guard.json` still
pins dtype / tail / inner strides; only `build_param_dims` are null; `mk_kv_layout.json` still pins the K / V page
strides as the R5 harness contract).

## 5. Acceptance artefacts (W1.3; GPU runs pending)

`$R/runs/w1/sd_desc/kernel_src` (old SD MiMo kernel, old task / Contract guard doc), `$R/runs/w1/n1e1_desc/kernel_src`
(new E1 kernel, U5 guard form), negative controls `$R/runs/w1/neg_fmt` (supports bf16 only) and `$R/runs/w1/neg_stride`
(row stride multiple_of 1024: 140004 and 140001 both fail). Commands: `$R/notes/impl_w1.md` "integration".

## 6. Refresh of existing kernel_src copies

`mk_runtime/*.py` is vendored and the gate's shape check wants it byte-equal to the shared runtime. W1 added
`mk_runtime/desc.py` and changed `mk_runtime/guard.py`, so EVERY kernel_src vendored before (the `$SD` / `$V` kernels,
any installed V3 kernel) fails `shape` ("mk_runtime/desc.py is not the shared runtime's") until its `mk_runtime/` is
refreshed: `guard_retrofit.py --desc` overwrites it (`refresh_runtime`); `stage_templates.vendor_runtime` and the
plain retrofit only ADD missing files (a stale `guard.py` stays), so a plain re-gate of an old copy needs its
`mk_runtime/` replaced by the shared one first. Runtime behaviour of an old kernel (no `desc` key) is unchanged by the
refresh.

## 7. Cache-table kernels (W1 second slice: DSv4 csa_moe)

The E1 DSv4 kernel (`mk_csa_moe`) addresses each of the five caches through a run-time page byte stride
(`stride(0) * element_size`, a launch argument) and the metadata through run-time pointers (block table int32 row 0,
slot mapping int64): **no layout value is a build constant**, so `mk_desc.json` has `build_params {}` and
`desc.variant` builds one instance per key tag of the unchanged source (the launcher name carries the tag; a new
page padding is a new key tag, the same code). What the kernel bakes is the model's record geometry -- 64 entries
per page (`stage_attn.ENT_PER_BLK`), 576 + 8 B records (`REC` / `REC_SC`), 128 + 4 B index keys (`IREC`), 4-row
state pages of 2048 / 512 fp32, compress ratio 4 --, which `supports` pins exactly instead of making them build
parameters (another value would be another model format the kernel was never gated on):

- `desc_shims.caches_spec`: per shim role, the build's mk_guard.json tensor spec under the shim's `TENSOR_KEYS`
  (task facts / Contract: what the kernel was frozen for) -> `cache.<role>.fmt` (the shim's), `tail_shape`,
  `entries_per_page` (tail dim 0), `block_size`, `elem_bytes`, `page_bytes {min: one page, multiple_of: align}`;
  `index.<role>.slot_es [8]` / `table_es [4]` (what the kernel loads); `width` (task widths), `tp_world`.
- Unsupported layouts are refusals (category `layout`, `desc: ...`) + native, never the adapter's RuntimeError:
  vLLM 0.34 `--kv-cache-dtype fp8_e4m3` plain fp8 rows (`float8_e4m3fn [pages, 64, 512]`: the shim describes them as
  `fp8_e4m3`) -> `desc: cache.swa.fmt 'fp8_e4m3' not supported by this build (['fp8_ds_mla_584'])`; an int32 slot
  mapping -> `desc: index.swa.slot_es 4 not supported by this build ([8])`.
- **Numerics as one build constant.** The kernel's all-reduce roundings (attention o_proj and experts + shared: both
  `ctx.allreduce` stores read `mk_csa_moe.AR_ROUND`; a stage template's `AR_ROUND` with `AR = True`; a
  `rounding=NAME` literal passed to an all-reduce call -- callee name holding `allreduce` / `all_reduce` -- or in a
  module whose `AR` is True; a non-AR store's `rounding=NAME` is never touched) are set to the Contract stages'
  `allreduce.round` by the retrofit (`set_ar_round`: one Contract value in `rne` / `trunc`, else refused before
  anything is written) and cross-checked by `ar_numerics` (unchanged: Contract + entry `AR_ROUND` + `rounding="..."`
  literals -- the gate's desc static rule is not widened by this slice); a rewrite is reported at the top level of
  `retrofit.json` as `source_changed_device` (like `runtime_refreshed_device`: device code differs from the gated
  build, re-gate the copy before use -- `ok: true` only means the copy was built). A rounding passed positionally
  outside the entry (`from_f32(acc, "bf16", R)` in a helper) is not found: the GPU gate is the check for it.
  `mk_guard.json numerics.ar_round` records it,
  `mk_desc.json numerics` lists the constants. The guard compares it with the shim's `NATIVE` (vLLM 0.32's aiter:
  trunc; 0.34's aiter 0.1.29: rne, source-read, `verified: false` until the W4 GPU probe). Consequence (the V4
  rule): the E1 kernel rebuilt from its Contract as frozen (`allreduce.round` trunc) is REFUSED on vLLM 0.34 (category
  `framework`, `numerics: built with ar_round 'trunc', the installed framework's native ar.round is 'rne'`; not
  skipped by `MK_ALLOW_FRAMEWORK_MISMATCH`); a rebuild from a Contract whose `allreduce.round` was fitted to rne (W4.3)
  matches and is admitted. (The frozen E1 build itself had `AR_ROUND = "rne"` against its trunc Contract: an
  ambiguous build that `ar_numerics` reports; it is not a desc kernel until one of the two is chosen.)
  **Only the rounding is compared, not the summation order**: the kernel sums the TP partials in rank order 0..N-1;
  the shim's `NATIVE.ar.order` (0.32: `self_first`, 0.34: `rank_asc`) is recorded but the guard's `DESC_NUMERICS`
  check compares `ar.round` only (pre-existing). A "numerics ok" on 0.32 therefore means "round matches; order not
  compared" -- an fp32 sum in another order can differ in the last bit; the direct gate's calibrated tol is the check.
- **A `fmt` label is an exact record / page arrangement.** `fp8_ds_mla_584` means: per page 64 x 576 B data records,
  then 64 x 8 B scales (the index key cache: 64 x 128 B + 64 x 4 B fp32), SWA elements FNUZ, compressed OCP. None of
  that is a descriptor field: the shim assigns the label from the cache dtype (uint8) and the role, and `validate`
  checks shape / strides / sizes only, so a same-shape cache with another intra-page arrangement (e.g. interleaved
  584 B records) would pass `validate`. What protects it is the shim's `VERSIONS` (a framework version is listed
  only after its cache layout code was read): for cache-table shims **`MK_ALLOW_FRAMEWORK_MISMATCH=1` must not be
  used to bypass `VERSIONS` outside the gate** (it is a gate-only switch). Other limits, all conservative or
  pre-existing: `page_bytes multiple_of` reuses the guard's 16 B tensor alignment (the kernel's `ld_i64` needs 8);
  `guard.relayout` re-runs `desc.validate`, not the V3 `check_tensor` data_ptr alignment; `stage_attn.MAX_ENTRIES`
  (scores scratch, >= max_model_len / 4) is a capacity bound that nothing checks (as before W1).
- **Adapter memo / state per key tag** (the patch): `_mk_fp` (data_ptr, shape, stride, dtype of each cache; dtype /
  stride of the metadata, and the presence of the optional SWA decode fields / `topk_indices_buffer`) keys the
  validated descriptor; the key tag also covers those optional fields (they are in the descriptor), so a batch that
  toggles their presence builds a second variant + PeerGroup + JIT for that tag and the old state is kept (one state
  per tag; decode-only batches give one tag in practice).
- Patch / artefacts: `$R/patches/n2e1_dsv4_desc.diff` (adapter: `shim.describe` from the forward context's
  `attn_metadata`, `guard.admit(..., init=, group=, desc=)` + `guard.relayout` + `guard.call`, state per (blocks, key
  tag) on the instance, launcher from `desc.variant`; `mk_csa_moe`: launcher name + `_<tag>`, the `AR_ROUND` comment),
  `$R/runs/w1/dsv4_e1_trunc/kernel_src`, `$R/runs/w1/dsv4_e1_rne/kernel_src` (from the stand-in Contract
  `$R/runs/w1/dsv4_contract_rne/csa_moe`); `$R/notes/impl_w1.md` "DSv4 slice".
