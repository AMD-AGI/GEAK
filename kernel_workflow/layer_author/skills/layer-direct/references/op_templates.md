# Op templates: library, interface, extending (layer-direct §1, layer-contract §2)

Adapted from OLD `kernel_workflow/layer/docs/op_templates.md` (route=stages, `fuse_gate.py prepare --direct`,
`stage_scaffold.py` and the dev-tree template gate are not part of this tree). An op template is a FlyDSL stage
device function with a host launcher, whose parameter block is derived from the stage's ports (`stages.json`) and
from deployment facts (`template.op_params`, resolved through the backend tables,
`skills/layer-contract/references/backend_tables.md`). It is method, never judged: the direct gate compares the
filled stage like any hand-written one; the fill is only the starting point (and the base of `template_drift`).

## 1. Library

Generated from `knowledge/op_templates/` (`python3 -B $LA/skills/layer-contract/tools/stage_templates.py list`) and
the `template` of every op in `knowledge/backends/`; `tests/test_op_templates_doc.py` fails when this table and the
library disagree (op, version, tables). Coverage: each `template.md` ("Does it fit this stage?") is authoritative.

| template | version | backend tables that map it | coverage |
|---|---|---|---|
| `decode_attention` | 9 | sglang/sgl_minimax_sparse_hip, sglang/sgl_triton_decode, vllm/MINIMAX_M3_SPARSE, vllm/ROCM_AITER_UNIFIED_ATTN, vllm/ROCM_ATTN, vllm/TRITON_ATTN_DIFFKV | single-token decode attention over paged KV: MHA / GQA, sliding window, sink, fp8 KV, folded-in KV write, split-K, output gate, block-list select; vLLM paged and SGLang token-addressed layouts |
| `delta_rule_decode` | 3 | vllm/gdn_decode | one decode token of the gated delta rule (GatedDeltaNet / KDA) on a recurrent state + gated RMSNorm |
| `hc_stream` | 3 | vllm/aiter_mhc | hyper-connection (mHC) stream mix: fused post + pre, optional folded RMSNorm |
| `linear` | 10 | sglang/sgl_fp8_block_linear, sglang/sgl_unquantized_linear, vllm/fp8_block_linear, vllm/fp8_bpreshuffle_linear, vllm/qkv_gate_linear, vllm/unquantized_linear | decode GEMV: bf16 / fp8 block (+ dynamic activation quant), B-preshuffled weights, several output ports / row map, gated-activation epilogue, TP all-reduce, perf variants |
| `mla_decode` | 4 | sglang/sgl_dsa, vllm/ROCM_AITER_MLA, vllm/ROCM_AITER_MLA_SPARSE, vllm/TRITON_MLA | absorbed MLA decode with the latent cache write; `kv_select` index list (sparse MLA) |
| `moe_experts` | 9 | sglang/sgl_aiter_fp8_moe, sglang/sgl_dsv4_mxfp4_moe, vllm/aiter_fp8_block_moe, vllm/aiter_fse_moe, vllm/aiter_w4a16_moe, vllm/post_norm_moe, vllm/triton_unfused_mxfp4_moe, vllm/unquantized_moe | routed experts after the router: bf16 / fp8 block / mxfp4 (w4a16, w4a4), shared experts / addend, pre / post norm, TP all-reduce |
| `rmsnorm` | 4 | sglang/sgl_aiter_rmsnorm, vllm/fused_rms_norm_quant, vllm/ir_rms_norm, vllm/muse_fused_rmsnorm | RMSNorm, fused residual add / gated residual, per head, fused dynamic fp8 group quant |
| `rope_kv` | 6 | sglang/sgl_triton_decode, vllm/ROCM_AITER_UNIFIED_ATTN, vllm/ROCM_ATTN, vllm/TRITON_ATTN_DIFFKV, vllm/muse_fused_qk_norm_rope_kv | rotary of q / k, optional qk-norm, optional paged K / V write (fp8 scale op + saturation) |
| `router_topk` | 9 | sglang/sgl_aiter_fp8_moe, sglang/sgl_dsv4_mxfp4_moe, vllm/aiter_fp8_block_moe, vllm/aiter_w4a16_moe, vllm/post_norm_moe, vllm/triton_unfused_mxfp4_moe, vllm/unquantized_moe | gate GEMV + softmax / sigmoid / sqrtsoftplus scoring, grouped selection, bias, top-k, hash / token-id lookup, renorm, tie orders |
| `sparse_indexer` | 2 | sglang/sgl_dsa, sglang/sgl_minimax_sparse_hip, vllm/MINIMAX_M3_SPARSE_INDEXER, vllm/rocm_aiter_sparse_indexer | decode indexer of sparse attention: score cached candidates, top-k index set, optional index-key cache write |
| `sparse_latent_attn` | 1 | vllm/rocm_sparse_mla_dsv4 | one stage of DeepSeek-V4-style latent sparse attention (projections, norms, rope, packed fp8 window cache, compressor, indexer, sink, grouped o_a / o_b); widths of R requests x Q tokens |

`version` is `provenance.json` `version`, a record only: no code branches on it; a fill records version + sha256
(`template_fills.json`).

## 2. Directory and interface

`skills/layer-contract/tools/stage_templates.py` drives a template only through these files (a directory missing
one is not in the library: `available()`):

| file | purpose |
|---|---|
| `stage_<op>.py` | exactly one; the device function is named like the file; the `# --- parameters ...` / `# --- end of parameters ---` block holds neutral placeholders only |
| `mk_stage.py` | host launcher `run(layer, **inputs) -> tuple` (no host arithmetic, no `.item()`, graph-capturable); puts `kernel_src/` on `sys.path` with the K2 locator before `import stage_<op>` (its own dir when it holds `mk_runtime/`, else `MK_TASK_DIR/kernel_src`, else `../kernel_src`; byte-identical in every template); reads non-port arguments by role (below) |
| `params.py` | `REQUIRED` / `OPTIONAL` / `CONDITIONAL_REQUIRED` / `OFF_VALUES`, `CANDIDATES` (what fit-params may vary), `derive`, `render`, `fill`, `template_source`, `skeleton_ports` |
| `op_model.py` | synthetic bench: `SHAPES` (each with `from_test_model`), inputs, float64 `ref64`, `native` (the backend's algorithm) |
| `template.md` | fit / no-fit table, parameter sources, numeric switches, structure, resources, verify notes, limits |
| `provenance.json` | `upstream` (`took` / `did_not_take`), `verified_on` (+ `caveat`), `known_limits`, `version` + per-version `changes`, `runtime` (FlyDSL version, `recheck_on_upgrade`) |
| `tests/` | CPU unit tests of `params.py` (see §5) |

    derive(op_spec, op_params, *, gfx="gfx942", width=None[, q_per_req=None])
        -> {"ok", "params" (at least WIDTH, THREADS), "reasons", "estimate" {"vgpr", "lds_bytes", ...}}
    render(params) -> str;  fill(src, params, *, device_fn=None) -> str;  template_source() -> str

**Roles: `mk_fields` is mandatory.** A launcher reads what is not a port (block table, lengths, slot mapping, KV
scales, sinks, recurrent state, ...) by role, only as the step's KV handle declares it: `kv.mk_fields = {role: dotted
path | [paths] | None}` (kernel-ut `layer/interface/README.md` §6; the launcher's `ROLES` and comment say which roles
are optional). An undeclared role the launch needs is refused, naming it; nothing is guessed. Where to declare: the
task hooks' handles already do (the example `DecodeKV` / `MultiKV` / `VerifyKV`); a handle YOUR adapter builds from
the framework's metadata (like the step view, your code reads the framework) sets `mk_fields` itself; a handle-less
call passes `kv=SimpleNamespace(mk_fields={...})` for layer roles (`cos_sin_cache`, ...); a hooks class without the
attribute (the proven package) is declared by class name in `kernel_src/mk_fields.json` `classes`, which
`tools/prepare_direct.py` copies from the task's `hooks/mk_fields.json`. A verify handle must declare `q_per_req` (and
`verify_seq_lens` when its lengths are the prefix). Another framework version: change the declared paths (method
code), never the launcher; `tests/test_op_templates_launchers.py` pins declared == c3832199 arguments.
**Deprecated shim** (frozen tasks only): a task frozen before its hooks declared `mk_fields` is prepared with
`prepare_direct.py --legacy-fields` (or `MK_LEGACY_FIELDS=1`; layer_author arg `legacy_fields`): prepare writes the
old names (`knowledge/op_templates/legacy_fields.json`) into `kernel_src/mk_fields.json` `legacy` and records
`fields.legacy` in prepare.json; the launchers never read the env. Removed once no task in use predates `mk_fields`:
the checkable trigger is `tools/legacy_fields_report.py` exiting 0 over `legacy_fields.json` `retire_when.roots`
(it names every frozen task whose hooks' KV handles declare no `mk_fields` and every workspace prepared with the
legacy names; DECISIONS MKSLIM4-C).

`op_spec` is the stage entry of `stages.json` (ports, widths, dtypes). A template whose rows read a sequence takes
`q_per_req` and either runs target_verify rows exactly or refuses with a reason; the others compute each row alone.

## 3. How it is consumed

1. **Contract** (`contract_draft.py`): a recipe stage requests `template: {op, backend, deploy}`; `backend_table.py
   resolve` turns `deploy` into `op_params`; fit-params varies `CANDIDATES` only where check-refs fails.
2. **Match** (`stage_templates.match`): table resolution + explicit `op_params`, then `derive` at every width (and
   every verify `(T, Q)`); all must accept with the same parameters apart from `WIDTH` (one filled copy).
3. **Direct** (`tools/prepare_direct.py` `fill_templates`): per stage with a `template`, `match` then
   `write_kernel_src` -> `kernel_src/stage_<id>.py` (device function renamed to the stage) +
   `kernel_src/mk_stage_<id>.py`; a copy under `W/direct/template_fills/` and a row in `template_fills.json`
   (`ok`, `version`, `fill_sha`, or `why` it was not filled). A failure is a note, never a problem; you then write the
   stage by hand. The direct gate reports `template_drift` (your stage vs the fill) for information only.

## 4. Extending a template, or adding one (in the GEAK tree, not in a run)

In a run you do not edit `knowledge/`: start from the closest fill / template source, change the stage in
`kernel_src/`, and name the missing variant as a FINDING (template, switch, the source line that needs it).

- **Variant** (preferred): new `REQUIRED` / optional keys + a device-code branch + foreign shapes covering it +
  the backend-table rules that produce the keys; no new directory. A **new template** only when the computation
  structure (MLA absorption, a recurrence) or the port / state form differs.
- Shapes come only from `op_spec` ports. Backend facts (formats, layouts as strides, rounding points, tiles,
  split counts) have no defaults: missing -> `ok: False` with a reason; every `REQUIRED` key is produced by a table
  (`backend_table.py check` checks coverage, incl. `CONDITIONAL_REQUIRED`). Outside the fit range refuse; never
  approximate.
- No model names, shapes, layer indices or measured numbers in `stage_*.py`, `mk_stage.py`, `params.py` (only in
  `op_model.SHAPES` and `provenance.json`); no framework version branches; no framework attribute name in
  `mk_stage.py` at all: a new argument is a new role in `ROLES`, declared by the handles (hooks / adapter).
- Generalisation: at least two foreign shapes (`from_test_model: False`) differing along a hidden axis (format,
  layout, fusion, quant scheme), not only in size.
- Per variant: `derive` of existing shapes unchanged (new keys at their off values); every new numeric switch has a
  counter-check (flipped, native vs `ref64` exceeds tol); update `template.md` tables; bump `provenance.json`
  `version` by one with `took` / `verified_on` / `known_limits`; this file's §1 row (the doc test fails otherwise).

## 5. Checks

- `python3 -B $LA/skills/layer-contract/tools/backend_table.py check` and `contract_draft.py lint-recipes
  --framework {vllm,sglang}`; the layer_author suite (`tests/`, incl. this file's library test).
- Template-local `tests/` (CPU: `params.py`, `op_model.py` benches against `ref_stage_lib`, the backend tables;
  `cd knowledge/op_templates/<op> && python3 -B -m pytest -q -p no:cacheprovider tests`). They load the
  layer-contract tools by path (`skills/layer-contract/tools/{ref_stage_lib,backend_table,stage_templates}.py`) and
  run in the layer_author suite, one subprocess per template (`tests/test_op_templates_cpu.py`); FlyDSL compile
  tests skip without `flydsl`. A new template's tests directory is picked up by that test automatically.
- GPU acceptance (stage unittest, resources, hollow must FAIL) is not run by any tool of this tree; a variant is
  accepted on GPU before it is relied on.

## 6. Pitfalls met

| symptom | cause | fix |
|---|---|---|
| both legs resolve to the same code | the template directory was on `sys.path` | load `params` / `ref_stage_lib` with `spec_from_file_location`; never put a template dir on `sys.path` |
| `No module named 'mk_runtime'` | an overlay copied `mk_stage.py` alone | the K2 locator header, byte-identical in every template |
| graph capture fails on a rank | host sync on the call path (`.tolist()`, `.item()`) | host mirrors of lengths etc. at construction |
| a `linear` fill called at another width gives garbage with split-K | split partial stride / counter base taken at the fill's `WIDTH` | layout at the call's width; one `ws` region per build |
| a whole-layer kernel spills at wide widths | `linear`'s K loop keeps `width x unroll` activation vectors live | fewer K steps in flight at wide widths |
| a FlyDSL API does not exist | the installed FlyDSL differs from the source read | import every copied API in the container first (`provenance.json` `runtime`) |
| error doubles on windowed layers | the reference re-chunks the truncated window from 0 | chunk by the kernel's absolute positions; the window only masks |
