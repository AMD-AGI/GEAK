# Op templates: library, interface, and development rules

An op template is a FlyDSL stage implementation validated by the template gate in the dev tree; its parameters are derived from deployment facts and it is filled into a stage (the starting point
for StageAuthor under route=stages, and the pre-fill of `fuse_gate.py prepare --direct` under route=direct). For how the Contract requests templates (recipe,
`deploy_map.json`, backend tables), see `knowledge/contract_recipes/README.md`.

## 1. Existing templates

| Template | Version | shape (foreign / total) | Coverage |
|---|---|---|---|
| `decode_attention` | 9 | 15 / 18 | Single-token decode attention over paged KV: MHA / GQA, sliding window, sink, fp8 KV, folded-in KV write of the current token, split-K; vLLM and SGLang (separate K/V, `req_to_token`) layouts |
| `delta_rule_decode` | 3 | 4 / 4 | Single-token recurrence of the gated delta rule (GatedDeltaNet) |
| `hc_stream` | 3 | 3 / 4 | Hyper-connection (mHC) stream mixing |
| `linear` | 10 | 25 / 27 | Decode GEMV: bf16 / fp8 block / quantized weights, multiple outputs, epilogue (silu_mul etc.), TP all-reduce, performance variants |
| `mla_decode` | 4 | 5 / 6 | Absorbed MLA decode |
| `moe_experts` | 9 | 13 / 16 | Routed experts after the router: bf16 / fp8 / MXFP4 (W4A16, W4A4), shared addend, pre / post norm, TP all-reduce |
| `rmsnorm` | 4 | 14 / 15 | RMSNorm, optionally fused with residual add or quantization |
| `rope_kv` | 6 | 13 / 16 | Rotary for q / k, with optional qk-norm and KV write of the current token (fp8 `mul_recip` + saturation; fp32 cos/sin table read as bf16) |
| `router_topk` | 9 | 10 / 14 | Gate GEMV + scoring (softmax / sigmoid / sqrtsoftplus) + group selection / top-k / token-id lookup + renorm; tie order of SGLang aiter lane-rank |
| `sparse_indexer` | 2 | 4 / 5 | Decode indexer for sparse attention |
| `sparse_latent_attn` | 1 | 3 / 4 | Single-stage sparse latent attention (DSv4 style): q-lora / kv projection + norms, latent K=V window cache with packed fp8 records, optional compressor and top-k indexer, per-head sink, inverse rope, grouped o_a / o_b; window / all / indexer variants (shape counts from the local synthetic check; dev-tree template gate pending) |

The numbers follow the dev tree's template gate (`shapes`); for each template's variants, fit / no-fit tables, and numeric switches, see
`knowledge/op_templates/<op>/template.md`; for version history, see `provenance.json` in the same directory.

## 2. Directory and interface

`stage_templates.py` (`derive` / `fill`) drives templates only through the interfaces below; `decode_attention/` is the reference implementation for the structure.

| File | Purpose |
|---|---|
| `stage_<op>.py` | Exactly one. The device function has the same name as the file; the `# --- parameters ...` / `# --- end of parameters ---` parameter block contains only neutral placeholder values |
| `mk_stage.py` | Host-side launcher: `run(layer, **inputs) -> tuple`; before `import stage_<op>`, puts `kernel_src/` on `sys.path` with the canonical locator (`fuse_gate.KS_LOCATE`, K2; `_kernel_src = _KS`): its own dir when that holds `mk_runtime/`, else `MK_TASK_DIR/kernel_src`, else `../kernel_src` |
| `params.py` | Derives parameters from `op_spec` / `op_params` and renders the parameter block |
| `op_model.py` | Synthetic test bench: shape table, inputs, float64 reference, native |
| `template.md` | Fit / no-fit, parameter sources, numeric switches, code structure, resources, known limitations |
| `provenance.json` | Upstream sources (`took` / `did_not_take`), `verified_on` (with `caveat`), `known_limits`, `version` and per-version records |
| `tests/test_params.py` | CPU unit tests (stdlib + unittest) |

`params.py`:

```python
REQUIRED = (...)        # backend facts that must be present in op_params; refuse if any one is missing
OPTIONAL = (...)        # optional switches; OFF_VALUES gives the "off" values
def derive(op_spec, op_params, *, gfx="gfx942", width=None) -> dict
    # {"ok", "params" (at least WIDTH, THREADS), "reasons", "estimate" {"vgpr", "lds_bytes", "scratch_bytes", ...}}
def render(params) -> str; def fill(src, params, *, device_fn=None) -> str; def template_source() -> str
```

`op_model.py`: `STAGE_ID`, `SHAPES = {name: {"why", "from_test_model", "widths", "contexts", "op_params", ...}}`,
`shape_names`, `tol`, `op_spec`, `stage_spec`, `op_params`, `widths`, `contexts`, `Layer` (a real `nn.Module` tree),
`make_kv`, `make_inputs`, `ref64` (float64, assembled with `ref_stage_lib`), `native` (an fp32 implementation of the backend's algorithm, also the speed denominator).

## 3. Rules

**Derivation**

- Shapes are read only from the inputs / outputs of `op_spec`.
- Backend facts (formats, layouts, rounding points, tiles, number of split segments, ...) get no defaults; if one is missing, return `ok: False` with a reason. Every `REQUIRED`
  key must be an observable backend fact, computed from deployment facts by the backend tables (`knowledge/backends/<framework>/*.json`, `backend_table.py resolve`);
  `backend_table.py check` checks that every template's `REQUIRED` keys (including conditionally required keys) are covered by some table.
- Layouts are described by strides, not by backend names (`kv_strides` for KV; transpose / interleave / preshuffle / scale arrangement for weights).
- Outside the fit range, refuse; do not approximate.

**No specialization**: no model names, model shapes, layer indices, or measured numbers in `stage_*.py`, `mk_stage.py`, or `params.py`; these may only appear in
`op_model.SHAPES` and `provenance.json`.

**Generalization**: at least 2 foreign shapes with `from_test_model: False`, differing along a hidden axis (format, layout, fused or not, quantization scheme);
changing only sizes is not enough.

**Variant or new template**: variant = new parameters (`REQUIRED` or optional keys) + device code branch + foreign shapes covering the new branch + backend table rules,
with no new directory. Create a new template only when the computation structure differs (MLA absorption, delta rule recurrence) or the port / state form differs. For each variant:

- `derive` results for existing shapes are unchanged (only new keys are allowed, set to their off values);
- each new numeric switch needs a counter-check: flipped to its other value, the error between native and ref64 must exceed tol; otherwise change the shape;
- update the fit table and numeric switch table in `template.md`, bump `version` in `provenance.json` by 1, and add `took` / `verified_on` /
  `known_limits`.

**Version numbers are only records**: code never branches on version numbers. Tasks record the template's `version` plus `sha256` (`op_spec.template`,
`from_template` in `draft.json`) for traceability; route=direct's `template_drift` compares the author-modified stage code against the source
pre-filled by `prepare`, without looking at the template directory. When two development lines add variants in parallel, after the merge the one that landed first keeps its number and the later one is bumped (e.g. `rope_kv`
v5 and `router_topk` v8 were both bumped at merge).

## 4. Development and acceptance

New templates and variants are developed in the dev tree (monokernel_workflow_ut-lite) and accepted by the template gate there (derivation: foreign shapes ≥ 2;
GPU legs run, blocks, resources pass, hollow must FAIL); this directory only carries the template files used at runtime. What can run here is the CPU part:

```bash
WF=<GEAK>/kernel_workflow/layer; OP=<op>
cd $WF/knowledge/op_templates/$OP && python3 -m unittest tests/test_params.py            # CPU
```

Done criteria:

1. `tests/test_params.py` passes fully: missing any `REQUIRED` key is refused, every refusal rule has at least one test, the parameter block round-trips through rendering,
   and the output of `fill` passes `ast.parse` and is fully renamed.
2. The dev tree's template gate passes (see above).
3. `provenance.json` records all sources (including outputs of this workflow on any model), and `verified_on.caveat` states: both the baseline and the reference are
   the test bench's model of the backend, so PASS does not mean agreement with the real backend.
4. `backend_table.py check` and `contract_draft.py lint-recipes --framework {vllm,sglang}` pass.

## 5. Pitfalls encountered

| Symptom | Cause | Fix |
|---|---|---|
| `both legs resolve ... to the SAME code` | The template directory was on `sys.path`, so the rebind's `import mk_stage` hit the template's own file | Never put the template directory on `sys.path`; `op_model` loads `params` / `ref_stage_lib` with `spec_from_file_location` |
| rebind reports `No module named 'mk_runtime'` | The overlay only copies `mk_stage.py` | `mk_stage.py` inserts `kernel_src/` into `sys.path` at the top: `MK_TASK_DIR/kernel_src` when its own dir has no `mk_runtime/` (the overlay) |
| A delivered kernel_src installed flat does not import `mk_runtime` / `stage_*` | The old header always used `MK_TASK_DIR` or `../kernel_src` | The K2 header (its own dir when it holds `mk_runtime/`); keep it byte-for-byte in every template, `test_k2_locate.py` checks it |
| `graph_replay: capture failed on at least one rank` | native / ref does a host sync on the call path (`.tolist()`, `.item()`) | Keep host mirrors of metadata such as lengths at construction time |
| The static leg rejects `mk_stage.py` | Used `.to()`, `.float()`, `.clone()`, `.contiguous()`, or torch ops | torch is only allowed for allocation and views; assert if the dtype is wrong |
| `register_buffer ... already exists` | `Layer` is not an `nn.Module`, or an attribute of the same name was assigned first | Use a real `nn.Module`; for optional buffers, `register_buffer(name, None)` |
| graph replay mismatches | A new cache is created for every seed | One state per context; each seed only redraws the inputs |
| Absurdly large tolerance | Rounding of inputs that are identical on both sides was also counted in the tolerance | Only count rounding of inputs that differ between the two sides |
| Error doubles on windowed layers | The reference re-chunks the truncated window starting from 0 | Chunk by the kernel's absolute positions; the window only applies a mask |
| A filled `linear` stage called at a width other than its fill's (a direct kernel serving decode width 1 and MTP verify widths 4 / 8 / 16 from one fill) gives garbage with `SPLIT_K > 1` | The split-K partial stride / arrival-counter base were module constants at the fill's `WIDTH`, while `ws_words(width)` and the K loop used the call's width: rows overlapped other tiles and the counters | `_split_finish` takes the layout at the call's width (D2, 2026-12-08); give every build its own `ws` region (the counters are left zero at width-dependent offsets) |
| A whole-layer kernel at 16 rows spills (VGPR 512 + scratch) | `linear`'s K loop keeps `width x unroll` activation vectors live | fewer K steps in flight at wide widths (the GLM kda_moe kernel: unroll 4 up to 8 rows, 1 at 16) |
| FlyDSL API does not exist | The FlyDSL installed in the container differs in version from `third_party/FlyDSL` | `import` any copied API in the container first to confirm it exists |
