# Draft, inspect and identify (layer-contract §1)

Folded from OLD `roles/layer_architect.md` §0 and the "read the layer" paragraphs, and `docs/layer_contract.md`.
Tools: `$CONTRACT_TOOLS` = `skills/layer-contract/tools/`.

## Inspect first

`python3 $CONTRACT_TOOLS/contract_tool.py inspect --task $TASK` lists what Freeze captured: each step's args / out /
extra (attention metadata, KV window pages), every boundary's inputs and outputs (`call=` per call of a module used
several times per step), the loaded weight names and formats, the regime, the recorded noise and the negative
controls, the layer's `source_file`, and `source_roots`: the installed framework / kernel-library packages (with
their shipped `csrc/`) and `FRAMEWORK_SRC`. UT-lite tasks run no server, so there is no framework log: take the
backend from `meta.regime` and the backend tables (`knowledge/backends/<fw>/`).
Read `knowledge/contract_reference_notes.md` before any backend source: storage layouts, rounding points and
semantics already checked against captures (fp8 dynamic activation quant, paged KV, sliding window and sinks, mxfp4
experts, routing, TP all-reduce). For what it does not cover, start from `native_sources.json` (the draft fills it),
then search **only under a `source_roots` dir**; never from `/`, `/nfs`, `/usr` or a home dir (one `find /` cost a
Contract 30 minutes). A source under none of the roots is not one the native op runs; say so in `notes`.
Write `stages.json` / `ref_stages.py` yourself: never copy them from an earlier run's contracts.

## The draft

    python3 $CONTRACT_TOOLS/contract_draft.py --task $TASK --out $W/contract

selects every matching recipe under `knowledge/contract_recipes/` (attention / dense MLP / routed MoE; SGLang DSv4:
the `*_sgl` mHC / norm and sparse latent attention recipes; the family's `contract_hints.recipes` first), fills shapes
and template `deploy` from Freeze + the model config, resolves op templates through the backend tables, writes
`native_sources.json` and leaves `draft_report.json` (matched recipes, resolve gaps, `ref_emit`). If no recipe
matched, author the contract from scratch (SKILL §2-§4). Say in `notes` that you started from the draft and what you
changed.

**Runnable drafts** (a family emitter `contract_ref_emit*.py` with complete facts): float64 stage functions composed
of `ref_stage_lib` helpers, rounding / quant / format points from the `ref` parameters of the backend tables (each
citing its fact), scalars from the facts and the captured call, derived numerics, and once every stage is drafted
`CHECKS`, `LAYER` and `STAGE_IO`. On a runnable draft you are the proofreader:
1. run the dry contract on all steps;
2. a stage whose check passes: review it against its native sources; change it only where it is wrong;
3. a stage whose check fails, and every stub: fix / write it;
4. write every `STAGE_IO` native the draft left as `NotImplementedError`;
5. in `notes` per stage: unchanged / changed (what, why) / written. Leave `draft_ref_stages.py` untouched (the verdict
   records the diff).

The GQA / MoE cut (fused `qkv_proj`; recipes `attn_qkv_paged` + `dense_mlp` / `moe_routed`) is drafted runnable when
every stage is. Two derived tols there are known to be loose or conditional — re-derive them when reviewing: the
attention's fp8 P flip term is taken at its cap, and the router weights' bound holds for bounded logits only.
**Stubs** (MLA, linear attention, a backend whose table has no `ref` parameters) raise `NotImplementedError` naming
the native ops and the helpers to compose; the dry contract fails on every stub until you write it — that is the
work list.

## Unmapped tables (`table_unresolved.json`)

`{stage, op, expected, candidates, why: alias|log|symbol|tensor|structure, evidence}` per stage the recipe wants
tabled. Then:

    python3 $CONTRACT_TOOLS/contract_tool.py identify --task $TASK --contract $W/contract [--framework-src $FRAMEWORK_SRC]

reads the Freeze weight index and the framework source and writes only the run-local `run_aliases.json` (MoE backend,
tensor renames, symbol renames per cited file, structure facts) with evidence in `identify_report.json`; every later
draft of this contract reads it. Run the draft again. Never copy an alias into `knowledge/`; what identify could not
map stays yours (a stage note + `op_params` override with the evidence, or a checkable `template_skip`).
