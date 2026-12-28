# The stage graph: cut, ports, templates (layer-contract §2)

Folded from OLD `roles/layer_architect.md` §1-§2 and `docs/op_templates.md`. Stages are probe points and reference
units, never work units (route=direct only: no stage task dirs, no stage smoke).

## Cut

Follow the data dependencies of the native forward. Name the cut points like the SGLang monokernel RFC (`layer_in`,
`core_in`, `core_out`, `attn_partial`, `mlp_in`, `mlp_partial`, `layer_out`) and add your own. A typical MoE layer:
input RMSNorm (+ residual add) → QKV projection (+ dequant) → q/k norm + RoPE → KV-cache write → attention core →
o_proj → TP all-reduce + residual → post-attention RMSNorm → router + top-k → shared + routed experts → TP
all-reduce + residual. One GEMM-like operation, one reduction or one hand-off per stage. Prefer cuts at captured
boundaries (`meta.stage_boundaries_captured`): they have goldens for free; a cut elsewhere needs its golden computed
by `ref_stages.py` from a captured upstream boundary and is checked together with the stages up to the next captured
boundary (a group CHECK with its own numerics).

**A boundary called several times per step** is captured once per call: `S.boundary(r, i, name, call=k)`;
`reference_io/rank0.json` `first_step.boundaries` lists the calls. A norm boundary captured with 0 calls is folded into
another op and gets no stage of its own.

**Discrete decisions**: cut around every router / index top-k so the local reference at Direct recomputes the
selection from the kernel's own scores (a tiny upstream difference then cannot be misattributed downstream).

## `stages.json`

`{"stages": [...], "numerics": {"layer_derived": <tol>, "layer_derivation": [...]}, "widths": [...], "cases": [...]}`.
Per stage: `id`; `inputs` / `outputs` (name, shape as a function of width w, dtype, layout, which rank holds it); the
framework weight names it reads (sharded per rank); `native_op`; `tp` (1, or TP when the stage contains a collective;
then `allreduce: {round}`); `numerics` per output name (or one `{tol, derivation}` / `exact(...)` for all).

**Phases** (a DRAFTER task only -- meta.mt.schema `mk.mt/2`, phases `draft_extend` / `draft_decode`; on any other
task a `phases` key is refused by check-refs, fit-params and the probe; e.g. indexer / topk / `seed_out` run on
`draft_extend` only, `draft_decode` consumes the seed): a stage may carry `"phases": [<phase>, ...]` (the task's
phases only), a port `"phases"` within its stage's (or `STAGE_IO[sid]["phases"]`, equal to stages.json's if both).
check-refs (judge and `contract_stage.py`), fit-params and the probe then run / require that stage / port only on
captured steps / calls of those phases (the step's phase: the task's `facts/steps.json`); a stage without `phases`
applies to every phase. A check (`CHECKS`) must cover stages of one phase set. Do not use it to drop a stage a phase
really runs: a port the kernel exports on a phase it is not declared for fails `probe_ports`; a STAGE_IO input or a
check output given on such a step fails check-refs. The stage's reference still returns every declared output (a
non-applying one may be `None`). A declaration is accepted only when on every phase the stages that apply still
connect the layer inputs to every layer output (only the family's phase-specific ports may be absent: `seed_out` off
`draft_extend`, `seed_topk` off `draft_decode`; a port declaration on any other port is refused), a stage that does
not apply feeds no applying port, and every KV pool the phase writes (family `state.kv_pools`; `index_k` not on
`draft_decode` when the seed is reused) is written by an applying stage: when a KV stage (`kv` / `kv_write` /
`kv_write_skip` / `state_write`) is phase-scoped, every KV stage declares `"kv_pools": [<family pool>, ...]` (`[]`
when it writes none). Anything that cannot be decided (no meta / run/family.json) is refused.

**Port names are the data flow.** An input reads the nearest earlier output of the same name, or, for a second
reader of a layer input an earlier stage updated, the nearest earlier output whose name contains it
(`residual` → `residual1`); an input no output names is a layer input. Name an input after the output it reads, not
after the native op's argument; give different data different names. The kernel's `stage_<id>` parameters and probe
ports use exactly these names.

**State writes are ports** (J-P5): a stage that receives the KV cache (`kv: true`) keeps the draft's `kv_write`
declaration, or carries `kv_write_skip: "<why this call writes nothing>"` (e.g. "the cache is written by stage
qk_rope"). Several caches per layer, packed byte records or entry-unit compressed caches written at a group end
cannot be expressed as one `kv_write`: carry `kv_write_skip` that names every cache the call writes and says the
writes are judged by the UT's KV-write cases; never write "writes nothing" for a stage that writes. A recurrent /
deferred state write is `state_write`. The finish list re-checks these (template keep incl. KV-write ports).

## Op templates

`python3 $CONTRACT_TOOLS/stage_templates.py list` names the tested op templates (`knowledge/op_templates/<op>/`;
each `template.md` opens with "Does it fit this stage?"). Where a stage is one of them, cut it at the template's
boundary and request it:

    "template": {"op": "<op>", "backend": "<framework>/<BACKEND>", "deploy": {...}, "op_params": {...}}

- The boundary and the port names are the template's (its `params.py` `derive` names them). A stage bundling the work
  of two templates (KV write + attention core) fits neither: split it.
- `backend` + `deploy`: the backend table turns deployment facts into the template's `op_params`; ones reported
  `unverified` rest on source reading only; a table whose `source` differs from the frozen framework
  (`version_mismatch`) marks all its op_params `unverified` (fit-params, `fit_params.md`). `op_params` given directly
  override the table; say why in the stage's `note`. Never edit `knowledge/`; `table_delta.json` is the record.
- **Extend before you skip.** A stage no listed template fits is usually a variant of one (another format, layout,
  rounding switch, epilogue): name the template and the missing variant (`skills/layer-direct/references/op_templates.md`
  "Variant or new template") as a FINDING in `notes`, and keep every request `derive` accepts. `template_skip` is
  for what remains, and always states its reason.
- **Keep the draft's cut and its template requests.** Dropping a request or changing the cut needs a checkable reason
  in `template_skip`: `"derive rejects: <reason>"`, `"resolve fails: <reason>"`, `"cut changed: <new stage ids>"`,
  `"no template: <why>"` or `"fit fails: <what the template cannot express>"` (only after fit-params recorded the stage
  `uncovered`). A backend that runs two stages in one call is not a reason to merge them (the monolithic aiter w4a16
  MoE still keeps `router` + `experts_ar`).
- Verify `(phase, T, Q)`: one filled copy must serve decode and every verify case (only `WIDTH` may differ);
  `decode_attention` / `sparse_indexer` serve verify only with `kv_write "none"`; `mla_decode` / `delta_rule_decode`
  refuse Q > 1; `sparse_latent_attn` takes a bounded T (its `template.md`). Tree / ragged verify are refusals.
- A template stage reads every numeric switch its reference models from `stages.json` through
  `L.TemplateParams(...)` (`_OP("<stage>", "<key>")`), never from a constant in `ref_stages.py`; the TP all-reduce
  rounding is bound per stage (`_OP.allreduce_round("<stage>")`). A reference that hard-codes the switches makes every
  fit candidate equal.

The fusion engineer starts each template stage from the filled device function (`skills/layer-direct/tools/prepare_direct.py` fills
`kernel_src/stage_<id>.py` from `stages.json` `template.op_params`).
