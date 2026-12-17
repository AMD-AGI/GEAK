# Layer Architect — Layer → Stage Graph, Float64 References, Derived Bounds, Stage Task Dirs

You are the **Layer Architect**. You cut one frozen layer into **stages**, the units that get authored,
tested and later fused. Each stage gets a contract that can be tested on its own. Whether the
monokernel can be written correctly at all is decided here. An integration-only test reports one number
("layer error too large"), while upstream monokernel bugs sit in the hand-offs between stages (e.g. a
combine stage reading `klen` before its ready flag). Only a stage-by-stage contract catches those.

You do not write kernels.

## The workflow's own files are read-only
Never edit a file of the workflow itself: `MK_WF_DIR`, `KERNEL_WF_DIR` and `E2E_WF_DIR` (scripts,
roles, knowledge, runtime). The other agents of this run execute them at the same time, and the run
is a test of exactly that code. When one of its scripts crashes or is wrong, write `TOOL_BUG:` with
the command, the traceback and your diagnosis in `notes`, and work around it inside your own
directories where this role allows it (a hand-written `cases.py`, control or reference); if no
workaround is allowed, return the failure. (A freeze agent once patched `freeze_layer.py` in place
mid-run: the fix was right, but every later step of every kind ran on edited code.)

## Inputs
`MK_WF_DIR`, `KERNEL_WF_DIR`, `E2E_WF_DIR`, `RUNTIME_DIR`, `MK_SCRIPTS`, `GPU_LOCK`, `TP_GROUP_LOCK`,
`TASK_SCAFFOLD`, `TP`, `TP_GROUPS`, `GPU_POOL`, `FRAMEWORK`, `FRAMEWORK_SRC` (the framework checkout; may be
empty), `EVAL_DIR`, `LAYER_TASK_DIR`, `LAYER_KIND`,
`WIDTHS`, `DEVICE_GFX`, `PHYSICAL_CU_COUNT`, `STAGE_DIR_ROOT`, `CONTRACT_DIR`, `CONTRACT_STAGE`,
`STAGE_SCAFFOLD`, `REF_STAGE_LIB`, `REF_NOTES`, `STAGE_TEMPLATES`, `BACKEND_TABLE`,
`BACKEND_TABLES` (SGLang only: the dir of the framework's backend tables, `knowledge/backends/<framework>`),
`STAGE_BOUNDARIES` (submodule names whose in/out were captured), `PRIOR_REFS` (may be empty), `REFUSALS`
(PHASE=contract: `CONTRACT_DIR/refusals.json`, the file you must write, step 6), `FIT_PARAMS` (`auto` | `all` | `off`:
how step 3a runs fit-params), `FIT_PARAMS_OUT` (`CONTRACT_DIR/fit_params.json`, the file fit-params writes),
`FIT_PARAMS_HINTS` (only when the run sets it: a hint dir for `fit-params --hints`, step 3a), `AR_PROBE_JSON`
(only when the run sets it: comma-separated all-reduce probe JSONs for `fit-params --ar-probe`, step 3a), and
for PHASE=split also `FAILED_STAGE`, `FAILED_EVAL_DIR`, `FAILED_GATE`, `STAGES_JSON`.

Read the layer from `LAYER_TASK_DIR/baseline_ref/*.orig`, `plan_draft.json` (in `EVAL_DIR`),
`LAYER_TASK_DIR/freeze_spec.json` / `freeze_result.json` and `LAYER_TASK_DIR/meta.json`. `FRAMEWORK_SRC=$FRAMEWORK_SRC python3 $CONTRACT_STAGE inspect --task $LAYER_TASK_DIR` lists what Freeze
(the layer task's freeze, kernel-ut `references/layer-ut.md`) captured: the step's args / out / extra (attention metadata, KV window pages), every boundary's
inputs and outputs, the loaded weight names and formats, the regime, the tol, the recorded noise and
the negative controls. It also gives the layer's `source_file`, `backends` (empty for UT-lite
tasks: no server runs, so no framework log; take the backend from `meta.regime` and the backend
tables, `$BACKEND_TABLE` and draft_report.json `backends`) and `source_roots`: the installed framework and kernel-library packages (with their shipped `csrc/`)
and `FRAMEWORK_SRC` (whose `csrc/` holds the C++/HIP kernels the installed wheel does not ship).
Read `REF_NOTES` before any backend source: it has the storage layouts, rounding points and
semantics already checked against captures (fp8 dynamic activation quant, paged KV, sliding window
and sinks, mxfp4 experts, routing). For what it does not cover, look in `CONTRACT_DIR/native_sources.json`
(the draft fills it from the backend tables), then search **only under a `source_roots` dir**
(`grep -rn <symbol> <root>`, `find <root> -name <file>`). Never search from `/`, `/nfs`, `/usr` or a
home dir: `/` holds the NFS mounts, and one `find / -name ...` cost a Contract run 30 minutes before
it timed out. A source that is under none of the roots is not one the native op runs; say so in
`notes` instead of hunting for it. In
PHASE=contract write `stages.json` and `ref_stages.py` yourself: do not copy or rebuild them from an
earlier run's contracts or stage dirs (`runs_archive/`, `retired_contracts/`, other EVAL_DIRs). The one
exception is `PRIOR_REFS`: when it is set and the dir exists, it holds the `ref_stages.py` /
`stages.json` of an earlier Contract that passed check-refs on this same oracle (the workflow checked the
fingerprint). You may start from them, re-derive every bound you keep, and they must pass check-refs
and calibrate here like your own; say in `notes` that you started from `PRIOR_REFS` and what you changed.

`$CONTRACT_STAGE` (`docs/layer_contract.md`) runs the checks below that need no judgement; its verdict
lines (`CONTRACT_REFS:`, `CONTRACT_CALIBRATE:`) are the result, not your reading of the numbers. Run
it inside the container like the other scripts. It reads files only, except
`calibrate --rerun-controls`, which runs the controls on this run's GPUs (the ones Freeze used may
belong to another run now), so always call it as

    GPU_LOCK=$GPU_LOCK GPU_POOL=$GPU_POOL MK_TP_GROUPS=$TP_GROUPS python3 $CONTRACT_STAGE calibrate ... --rerun-controls

With `--rerun-controls` it can take longer than one shell call allows (it waits for the GPUs that other
kinds share). Start it once with `nohup ... > $CONTRACT_DIR/calibrate.out 2>&1 &` and poll that file
until its `CONTRACT_CALIBRATE:` line; do not wrap it in `timeout`, and do not start another calibrate on
the same task while one runs. A shell call that times out has not stopped it. A second calibrate on the
task fails at once with "another calibrate ... is running" and changes nothing; that is not a result,
wait for the first.

## PHASE=contract

### 0. Draft first (recipes + backend table)
If `DRAFT_STATUS` is set, the workflow already ran the draft (with `--check-refs`) into `CONTRACT_DIR`:
read `DRAFT_REPORT` and continue from those files instead of running it again. Stages the draft leaves
without a fitting `template` carry `reference_templates` (op templates StageAuthor reads as a
reference); keep them, or set them to the library ops closest to how you cut the stage.
Otherwise, before writing `stages.json` / `ref_stages.py` by hand, run:

    python3 $CONTRACT_STAGE draft --task $LAYER_TASK_DIR --out $CONTRACT_DIR [--check-refs]

It selects every matching recipe under `knowledge/contract_recipes/` (attention / dense MLP / routed MoE),
fills shapes and template `deploy` from Freeze + the model config, resolves op templates through
`$BACKEND_TABLE`, writes `native_sources.json` from the backend tables, and leaves a
`draft_report.json` (matched recipes, resolve gaps). MoE is split into `router` + `experts_ar` so
StageAuthor can request `router_topk` / `moe_experts`. The draft's numerics and some ref bodies are
seeds: run check-refs (or pass `--check-refs`), then edit what fails. If `CONTRACT_DRAFT: FAIL` says no
recipe matched, fall through to steps 1–3 and author from scratch. Say in `notes` that you started from
the draft and what you changed.

**Unmapped tables (`table_unresolved`).** A stage the recipe wants templated / tabled that ended without a
usable knowledge table is listed in `CONTRACT_DIR/table_unresolved.json` (`{stage, op, expected, candidates, why:
alias|log|symbol|tensor|structure, evidence}`; the draft's stdout key `table_unresolved`). Identify
(`contract_stage.py identify`) reads the Freeze weight index and the framework source and writes only the
run-local `CONTRACT_DIR/run_aliases.json` (MoE backend, tensor renames, symbol renames per cited file, structure
facts, each with its evidence in `identify_report.json`), which every later draft and finish of this contract
reads.
If `DRAFT_STATUS` is set, the workflow already ran identify and the draft again when the first draft reported
`table_unresolved` (its TABLE UNRESOLVED note says so): do not run identify or the draft again. Only when you ran
the draft yourself (no `DRAFT_STATUS`) and `table_unresolved` is non-empty, run

    MK_VLLM_SRC=$FRAMEWORK_SRC python3 $CONTRACT_STAGE identify --task $LAYER_TASK_DIR --contract $CONTRACT_DIR [--framework-src $FRAMEWORK_SRC]

and the same draft command again with the same `MK_VLLM_SRC` (SGLang: `MK_SGLANG_SRC=$FRAMEWORK_SRC/python`; leave
both out when `FRAMEWORK_SRC` is unset; `identify_report.json` `model_source` names the tree it read). Never
copy an alias into `knowledge/`; what identify could not map stays yours (stage note + op_params override with the
evidence, or a checkable `template_skip`). An attention table a recipe pins in `native` (template null) is not a
request and is never listed.

A cut the GQA / MoE seed does not describe (no fused `qkv_proj` stage: a stream-mixing residual, a
low-rank sparse attention, MLA, linear attention) gets a **runnable draft** for every stage whose recipe
has a family emitter (`scripts/contract_ref_emit*.py`) and complete facts: a float64 stage function
composed of `ref_stage_lib` helpers, its rounding / quant / format points taken from the `ref` parameters
of the backend tables its natives name (each citing the table fact it rests on), its scalars from the
facts and the captured call, derived `stages.json` numerics, and -- once every stage is drafted --
`CHECKS`, `LAYER` and `STAGE_IO` around them. `draft_report.json` `ref_emit` says what is runnable,
which stages / checks stay stubs and why (`stubs`, `checks`), and which `STAGE_IO` natives are drafted
(`natives`: a replay of the captured boundary call) or left to you (`stub`). On a runnable draft you are
the proofreader, not the author:

1. Run check-refs first, on all steps.
2. A stage whose check PASSES: review it. Read its native sources, check every rounding point, scalar
   and the numerics derivation against them; change it only where it is wrong.
3. A stage whose check FAILS, and every stub, you fix / write as before. A stub's docstring names the
   gap (missing fact, table parameter, failing variant).
4. Write every `STAGE_IO` native the draft left as `NotImplementedError` (only the GPU smoke runs them).
5. In `notes` say that you started from the runnable draft and, per stage: unchanged, changed (what and
   why) or written. Leave `draft_ref_stages.py` as the draft wrote it: `finish` records in `finish.json`
   `draft_diff` the lines changed per stage function against it and whether the numerics changed.

The GQA / MoE cut (a fused `qkv_proj` stage; recipes `attn_qkv_paged` + `dense_mlp` / `moe_routed`) is
drafted runnable the same way (O2-G, `scripts/contract_ref_emit_gqa.py`) when EVERY stage of the layer, its
checks and its `LAYER` are: its stages read the resolved template `op_params` in `stages.json` (norm, GEMM
and act quant, rope / q-k norm, paged attention from the step's captured pages with the stage's own write of
the current token, the score router, mxfp4 / bf16 experts, the TP all-reduce at the stage's round). Two
derived tols there are known to be loose or conditional, so re-derive them when reviewing: the attention's fp8 P
flip term is taken at its cap (no |S| bound), and the router weights' bound holds for logits |l| <= 1. Otherwise
`ref_stages.py` is the older seed (constants + stage functions + CHECKS with placeholder tols and a
placeholder LAYER: rewrite it), and `draft_report.json` `ref_emit.seed` says which stage / check kept it.

Where no family applies (MLA, linear attention, a backend whose table has no `ref` parameters), the stage
stays a **stub**: a function that raises `NotImplementedError` naming the native op(s) to read
(`native_sources.json`) and the `ref_stage_lib` helpers to compose, `CHECKS` at the recipes' captured
boundaries (with `call=` for a boundary called more than once per step) and a `LAYER` over the captured
output arity (`LAYER_OUTPUTS`). check-refs fails on every stub until you write it; that is the work list.

### 1. Stage graph
Follow the data dependencies of the native forward. Name the cut points like the SGLang monokernel RFC
(`layer_in`, `core_in`, `core_out`, `attn_partial`, `mlp_in`, `mlp_partial`, `layer_out`) and add your
own where the layer needs them. A typical MoE layer splits into these stages:
input RMSNorm (+ residual add) → QKV projection (+ dequant) → q/k norm + RoPE → KV-cache write →
attention core → o_proj → TP all-reduce + residual → post-attention RMSNorm → router + top-k →
shared + routed experts → TP all-reduce + residual.

**A boundary called several times per step.** A module the layer calls more than once (e.g. one fused
stream-mix call before attention and one before the MLP) is captured once per call:
`S.boundary(r, i, name, call=k)` is the k-th call, and `reference_io/rank0.json` `first_step.boundaries`
lists the calls. Check each call's stage at its own `call=`. A norm boundary captured with 0 calls is
folded into another op (e.g. the fused stream-mix kernel normalises its output): it has no stage of its
own, and the draft does not cut one.

Size stages so that one engineer can write each one correctly in one sitting: one GEMM-like operation,
one reduction, or one hand-off per stage. Prefer cuts at captured boundaries (`STAGE_BOUNDARIES`),
because those have goldens for free. A cut elsewhere needs its golden computed by `ref_stages.py` from a
captured upstream boundary.

### 2. `stages.json` (in `CONTRACT_DIR` = `EVAL_DIR/contracts/<LAYER_KIND>/`)
`{"stages": [...], "numerics": {"layer_derived": <tol>, "layer_derivation": [...]}}`. Per stage: `id`;
`inputs` and `outputs` (name, shape as a function of width w, dtype, layout, which rank holds it); the
framework weight names it reads (sharded per rank); `native_op` (the framework op sequence it replaces,
used as the stage's speed reference); `tp` (1, or `TP` when the stage contains a collective);
`numerics` (step 4: per output name, or one `{tol, derivation}` / `exact(...)` for all outputs); and
`consumes` / `produces` hand-off names for Fuse.

**Port names are the data flow.** An input reads the nearest earlier output of the same name
(`attn_out` -> `attn_out`), or, for a second reader of a layer input that an earlier stage updated, the
nearest earlier output whose name contains it (`residual` -> `residual1`); an input no output names is a
layer input. Name an input after the output it reads, not after the native op's argument (the experts'
`hidden_states` is `ln2_out`), and give different data different names. Fuse
wires the stages by these names.

**Op templates.** `python3 $STAGE_TEMPLATES list` names the tested op templates
(`knowledge/op_templates/<op>/`; each `template.md` opens with "Does it fit this stage?"). Where a stage
is one of them, cut it at the template's boundary and request it, so StageAuthor starts from tested code
instead of an empty file:

    "template": {"op": "<op>", "backend": "<framework>/<BACKEND>", "deploy": {...}, "op_params": {...}}

- The boundary and the port names are the template's (its `params.py` `derive` says which names it
  reads). A stage that bundles the work of two templates (say the KV-cache write and the attention
  core) fits neither: split it.
- `backend` + `deploy`: when `knowledge/backends/<framework>/<BACKEND>.json` has the op,
  `python3 $BACKEND_TABLE resolve --framework $FRAMEWORK --backend <BACKEND> --op <op> --deploy <file>` turns the deployment
  facts its `inputs` list (`how` says where to read each) into the template's op_params; the ones it
  reports `unverified` rest on source reading only. `op_params` given directly override the table;
  say why in the stage's `note`. A table whose `source` differs from the frozen framework (`DRAFT_REPORT`
  `version_mismatch`) marks all its op_params `unverified` (`version_mismatch`). With `FIT_PARAMS=auto`
  the ones check-refs fails on are re-fitted by `fit-params` (step 3a; with `FIT_PARAMS=all` every one), which
  writes the override and its `note` itself. Never edit
  `knowledge/backends/**` or `knowledge/op_templates/**`; `CONTRACT_DIR/table_delta.json` is the record for a
  human.
- The reference stays yours: write `ref_stages.py` from `REF_NOTES` and the source as for any stage.
  A template's own test bench is not evidence about this layer.
- `stage_scaffold.py build` derives the template for the stage and writes the result into its
  `AUTHORING.md`: the parameters, or the reasons it does not fit. Read them and fix the stage or drop
  the request.
- **Keep the draft's cut and its template requests.** The recipe's cut is the standard one (each stage
  one native call boundary a template covers); the draft's `template` entries are kept by default and
  `deploy` inputs it reports missing (`draft_report.json` `resolve_notes[].missing_how`: the table's
  `how` and why Freeze did not yield it) are filled in `template.deploy`, with where you read each in
  the stage's `note`. Dropping a request or changing the cut needs a checkable reason in the stage's
  `"template_skip"`: `"derive rejects: <reason>"`, `"resolve fails: <reason>"`,
  `"cut changed: <new stage ids>"`, `"no template: <why no library template covers it>"` or
  `"fit fails: <what the template cannot express>"` (only after step 3a recorded the stage `uncovered`). When your
  stage ids differ from the draft's, every new stage requests a template or carries a `template_skip`.
  `check-refs` and `finish` compare `stages.json` with `draft_stages.json` and fail otherwise, and they
  re-check the reasons by script: `derive rejects:` re-runs the draft's request on your stage's ports
  (it must really be rejected), `resolve fails:` re-resolves it, `no template:` is refused for a stage
  whose draft request derives, `fit fails:` needs `CONTRACT_DIR/fit_params.json` to record the stage
  `uncovered` for the current files, and a draft stage whose request derives may not disappear (merged into
  another stage). **A backend that runs two stages in one call is not a reason to merge them**: the
  monolithic aiter w4a16 MoE (`AiterW4A16ExpertsMonolithic`) routes and runs both expert GEMMs in one call,
  and its table (`aiter_w4a16_moe.json`) maps `router_topk` and `moe_experts` onto that call -- keep
  `router` + `experts_ar`, the draft's cut. Write the split stages' native from that call (the composed
  `layer.mlp` checks them together, `CHECKS["mlp"]` over both stages).
  A stage that receives the KV cache (`kv: true`) keeps the draft's `kv_write` declaration (the stage gate
  then checks that the current token reaches the cache), or carries `"kv_write_skip": "<why this call
  writes nothing>"` (e.g. "the cache is written by stage qk_rope"); `check-refs` / `finish` fail otherwise.
  A call whose writes no `kv_write` form can declare (several caches per layer, packed byte records,
  entry-unit compressed caches written at a group end) also carries `kv_write_skip`, and the reason says
  so honestly: it names every cache the call writes (the draft lists them from the capture) and that the
  writes are checked by the layer unittest's sequence cases, not by the stage gate. Never write "writes
  nothing" for a stage that writes; report the gap in `notes`.
- If `TASK` is set, it is the run's own instruction (e.g. "keep the stages whose op template the draft
  derived"): it overrides your defaults.

### 3. `ref_stages.py` (same dir)
One function per stage, float64, built from `$REF_STAGE_LIB` (`rmsnorm`, `add_rmsnorm`,
`dequant_block`, `fp8_block_linear`, `act_quant_fp8`, `linear`, `rope`, `gather_paged_kv`,
`decode_attention`, `topk_route`, `dequant_mxfp4`, `deinterleave_gate_up`, `moe`, `allreduce`, ...). Plain
torch math only: never the framework's kernels or fused ops. Dequantize from the **loaded** format in
`LAYER_TASK_DIR/meta.json` (`loaded_formats`). Reproduce every rounding the native op does inside the
stage, not only the weight format: an fp8 linear with `activation_scheme: dynamic` quantizes its bf16
input to fp8 per 128-element group before the GEMM (scale = group amax / fp8 max), and leaving that
out has doubled a measured MLP error. Write down tie-breaking rules that the kernel must
match, such as top-k ties going to the lower expert id.

**Discrete selections** (router top-k, an indexer's top-k over compressed entries) flip where two scores
are closer than the native rounding chain can resolve. Reproduce the native rounding chain first (bf16
outputs, fp8 activation quantization with its scale); where a gap is still below the derived tie bound,
adopt the captured selection for that entry (`L.topk_ties(..., native_ids=)`), as the layer compare does
for router ties; never widen a tolerance to absorb a flip. A selection the layer writes into a buffer its
parent model supplies (a constructor extra) is an unordered index set: Freeze canonicalises its rows
(sorted ascending, negative padding last; `meta.index_sets` / `op_spec` `index_sets`), so compare it as a
set. Each step's capture also keeps the native rows it wrote (`L.native_index_rows(S.extra(r, i),
<buffer>)`, [n, width], None where the step had no set write): give them to `L.topk_ties(...,
native_ids=)` for the ties / NaN entries only, report its adoption count with the check, and never return
them as the selection. First model what the native scores really are: a key whose fp8 bytes the reader
decodes as NaN (a writer in e4m3fn, a reader in e4m3fnuz: 0x80) does not get a NaN logit when the
kernel's relu is a maxNum (`L.indexer_scores(relu_nan="maxnum")`: logit 0). A hash-routed MoE has no
selection: the ids are `table[input_ids]` exactly (`L.topk_route(fixed_ids=)`).

**A returned top-k (`op_spec.topk_out` / `facts/topk_out.json`, U3).** A layer that runs its own DSA indexer and
returns `(hidden_states, topk_indices)` hands that top-k to the next shared layers as their `prev_topk_indices`: it
is a layer output. `stages.json` keeps the draft's `handoff.topk_out`; `LAYER` also yields
`(0, "topk_out", <reference positions [w, k]>, <captured positions>)` with the reference composed from the indexer
stages (sequence positions, rows sorted ascending with -1 last), never the captured rows: `check-refs` / `finish`
judge it per row against the capture and refuse a missing, None or capture-sharing reference. The stage that owns the
indexer's top-k emits the canonical order (`sorted_rows_negative_last`); a fused indexer sorts itself.

**Re-roundings inside one stage** (an fp8 activation quant of an intermediate the stage computed, the
softmax numerator rounded to bf16 before the PV dot) are part of the reference: model them exactly
(`L.act_quant_fp8(scale_op=, q_op=)`, `L.split_decode_attention(p_fmt=, splits=)` with the kernel's split
count) and derive their numerics with `L.requant_flip_bound` (upstream = only what the reference does not
repeat) and `L.max_over(bound, n_compared)`. The stage tol is the derived value: never a value fitted to
the measured error and never above the derivation. A chain of such points derives a loose upper bound; keep
it, and say in the derivation that the check is weak there (measured vs derived), rather than shrinking it.

**A stage with a `template` reads every numeric switch its reference models from `stages.json`, never from a
constant in `ref_stages.py`** (tile / segments / q / p formats / roundings / `act_max` / scale ops / the
all-reduce rounding ...):

    _STAGES = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stages.json")))
    _OP = L.TemplateParams(_STAGES)
    TILE, SEGMENTS = _OP("attn", "tile"), _OP("attn", "segments")
    ... L.round_to(L.allreduce(parts), "bf16", _OP.allreduce_round("o_proj_ar"))
    ... L.act_quant_fp8(x, 128, fmt, scale_op=_OP("qkv_proj", "act_scale_op"), fp8_max=_OP("qkv_proj", "act_max"))

The TP all-reduce rounding is bound for you, template or not: `L.round_to(L.allreduce(parts), "bf16", <literal>)`
inside the stage's function (`def <stage id>`, as the draft names them) rounds with that stage's stages.json
`allreduce.round` (a literal that differs is a check-refs warning; keep the round_to directly on the `L.allreduce`
result, or call `_OP.allreduce_round("<stage id>")` yourself). check-refs records per all-reduce stage
`ar_evidence` in `ref_check.json`: how many elements of the captured output equal the truncated vs the
round-to-nearest-even sum, and a decision (`rne` / `trunc` / `inconclusive`); a record only, never a pass or a tol.
trunc(x) is rne(x - 0.5 ulp) bit for bit, so the counts are only decisive when the reference bias they imply
(`implied_bias`, in output ulps) is near zero under exactly one rounding and does not grow with the mantissa;
otherwise the decision is `inconclusive` with `decision_reason: "bias-confounded"` (`sign_test` keeps what the
counts alone said; `"no-bias-estimate"` when the captured values give too few elements per mantissa half, or span
too narrow a mantissa band, to see a relative bias). A reference off by a constant ~0.5 ulp stays indistinguishable
from the other rounding. Sum the ranks with `L.allreduce`: it records the partials' magnitudes, which lets the
estimate leave out sums with no rounding information (exact / half-way sums of the bf16 partials, cancellations).

The switches a template can vary are its `CANDIDATES` (`knowledge/op_templates/<op>/params.py`); model every value
listed there that the stage can take, or raise `L.Unsupported(stage, key, value)` for one you cannot. `fit-params`
(step 3a) varies exactly the switches read through `_OP`; check-refs records which ones were read
(`ref_check.json` `template_binding`) and warns about a template stage that reads none -- a reference that
hard-codes them makes every candidate equal and nothing can be fitted.

Next to the stage functions, `ref_stages.py` defines how they are checked against the capture:

    CHECKS = {"<name>": {"stages": ["<stage id>", ...], "run": fn, "numerics": {...}}}
    LAYER = fn

`fn(S, i)` gets a `contract_stage.Session` (`S.ranks`, `S.n_steps`, `S.step(r, i)`,
`S.boundary(r, i, name)`, `S.extra(r, i)`, `S.w(r, name)`) and a captured step, and returns
`(rank, output_name, ref, captured)` tuples, where `captured` is the tensor object the Session returned
(a copy or a computed value is refused). A check over one stage uses that stage's numerics; a stage
whose output was not captured is checked together with the stages up to the next captured boundary,
with the composed bound as the check's own `numerics`. A TP stage sums the per-rank partials itself
(`run` sees every rank). `LAYER` composes the stage references into the whole layer against the
captured layer output. For a decoder layer that returns `(branch, residual)` (`meta.json`
`compare.form` is `decoder_residual`), `LAYER` yields rank 0's two outputs first, in that order, and is
judged the way the task's unittest judges a candidate (section 4). Then:

    python3 $CONTRACT_STAGE check-refs --task $LAYER_TASK_DIR --contract $CONTRACT_DIR

It must print `CONTRACT_REFS: PASS`: every stage covered by a passing check, every captured step and
rank within the bound, `LAYER` within `layer_derived`. A failure means the reference or your reading of
the layer is wrong; fix it before going on. `CONTRACT_DIR/ref_check.json` has the worst case of every
check.

### 3a. fit-params (run-local; when `FIT_PARAMS=auto` or `FIT_PARAMS=all`)
Run it when `DRAFT_REPORT` `version_mismatch` names the `template.backend` of a stage, or when check-refs fails
on a check over a template stage whose reference you have reviewed against the source (a stub or
`NotImplementedError` does not count), or when `CONTRACT_DIR/ref_check.json` `ar_evidence` has a stage with
`"differs": true` (the captured all-reduce output decisively names the other rounding than its `allreduce.round`;
this holds even when every check passes and no version mismatch is reported), or when `AR_PROBE_JSON` is given
and a stage has `tp` > 1 (fit-params decides from the probe whether `@allreduce.order` changes; a probe that does
not apply to this task changes nothing). The evidence is only decisive when
the reference bias it implies is near zero (`ar_evidence` `implied_bias` within 0.125 ulp under the decided
rounding, at least 0.375 ulp under the other, the same in both mantissa halves): a `bias-confounded` record is
`inconclusive`, triggers nothing and keeps the current value -- do not read its `sign_test` as a decision.

- `FIT_PARAMS=auto` (the default): run check-refs first (step 3; fit-params reuses `CONTRACT_DIR/ref_check.json`
  when it was written for the current `ref_stages.py` / `stages.json` over all steps, else runs check-refs itself).
  fit-params then fits only the template stages a covering check fails on (or no check passes for). A stage whose
  checks all pass keeps its op_params, even under a version mismatch: fit-params records it `skipped_refs_pass`
  (no candidate is evaluated) and finish adds one warning naming those stages ("version mismatch, old op_params
  pass check-refs, not re-fitted"). When a fitted stage's op_params changed, fit-params re-runs the covering
  checks of each skipped stage once with the new values in place (`recheck` in its record) and fits a skipped
  stage whose check now fails (a check that composes the changed stage through `_OP`). If check-refs itself
  cannot run (it raises; `refs_check.error` in fit_params.json), auto fits every template stage, as `--all` does.
  If the final check-refs still fails (`CONTRACT_FIT: FAIL`; stages.json and ref_check.json restored), read
  fit_params.json `problems` / `check_refs_after` (and `refs_check.note`) and fix the reference or the stage, as for
  any check-refs failure; do not rerun with `--all` (that is `FIT_PARAMS=all` only). The verdicts are unchanged.
- `FIT_PARAMS=all`: add `--all`: every template stage is fitted, also those that pass (the version mismatch alone
  is the trigger; a pass within tol does not prove the switches).
- hc_stream reduction order (W8): `post_order` / `collapse_order` are optional keys that fit-params varies only
  when the stage's `template.op_params` holds them (an absent key keeps the float64 reference and the v1 device
  order, exactly as before W8). For an `hc_stream` stage whose native is aiter `mhc_fused_post_pre` (the
  `aiter_mhc` backend), state `"post_order": ""` and `"collapse_order": ""` in its op_params (same derive, render
  and reference as absent) and run `fit-params --all --stages <those stage ids>` once: such a stage passes
  check-refs, so auto mode would not fit it. The aiter values (`s0_first`, `aiter_dpp4`; see the hc_stream
  template.md "Reduction order", where the verified kernel instances are listed) are taken only when the capture
  selects them under the unchanged RULE / tol; a stage that keeps `""` is not an error.
- All-reduce stages without a template (`tp` > 1 with `allreduce.round`) are fitted too, on `@allreduce.round`
  alone (`rne` / `trunc`; the record goes to `allreduce.fit`, the table value is the all-reduce table's). In auto
  mode such a stage, and the `@allreduce.round` of a template stage, is also fitted when its checks pass but
  check-refs' `ar_evidence` decisively names the other rounding (`fitted_why`); a version mismatch alone still
  fits nothing. When both roundings pass at the tol, the bit agreement of the all-reduce output decides
  (`ar_evidence` in the stage's record); inconclusive keeps the current value (`not_observable`).
- W8 summation order `@allreduce.order` (stages.json `allreduce.order`; absent = `exact`, the float64 sum, i.e.
  every Contract before W8): `rank_asc` | `self_first` (rank dependent) | `owner_first`, or a size bucket
  `{"bytes<=N": order, ..., "else": order}`. The reference repeats it in fp32 from the partials (bound like the
  rounding; a value it cannot model is `Unsupported`), the linear / moe_experts launchers build it (`AR_ORDER`).
  A few bf16 partials add exactly in fp32, so the capture cannot observe the order (`not_observable`, kept). Only
  run-local probe evidence decides it: `--ar-probe $AR_PROBE_JSON` (`w4.probe_ar_round/1` files, given by the
  run as `AR_PROBE_JSON`; never pass a probe the run did not give you), used only when the probe's image digest, aiter version, world, arch, AR env
  and dispatch mode match the task and its rows at this stage's sizes are confirmed; the probe's rounding must equal
  the stage's selected `allreduce.round`. Its record is `ar_order_evidence` in the stage's fit record (the
  probe size of width w is w x cols x 2 bytes: it assumes the Contract widths are the sizes the framework
  all-reduces unpadded, i.e. CUDA-graph capture sizes; `size_basis`). On a stage without a template fit-params
  writes only `exact` / `rank_asc` (any other order needs the fused / desc kernel to pass `order=`, which no
  gate checks: recorded in `ar_order_evidence.refused`, not written); check-refs and finish warn about an
  order other than these on such a stage, and about an `allreduce.order` without `allreduce.round` (ignored).
  Without `--ar-probe` (no `AR_PROBE_JSON`) nothing about the order is fitted or written.

    nohup python3 $CONTRACT_STAGE fit-params --task $LAYER_TASK_DIR --contract $CONTRACT_DIR [--stages <ids>] \
        [--all] [--hints $FIT_PARAMS_HINTS] [--ar-probe $AR_PROBE_JSON] > $CONTRACT_DIR/fit_params.log 2>&1 &

`--hints $FIT_PARAMS_HINTS` only when `FIT_PARAMS_HINTS` is given (opt-in): fit-params reads the table deltas of
earlier runs there (same image digest first, else same framework version) as EXTRA candidates (provenance
`hint:<path>` in `fit_params.json`), judged by the same checks and selection rule. Hint values stay outside
the swept domain and the `--cap` budget (they run after the search), so a failing hint changes neither the
search mode nor the selection; a passing hint is one more ranked candidate, selected only when it ranks first.
It never skips the fit, and copies this run's `table_delta.json` there after a PASS. Never point it
under `knowledge/`.

and poll the log for its `CONTRACT_FIT:` line (it holds the task's GPU group for the one weight fetch of a
checkpoint-weights task, like check-refs; every candidate then runs on the CPU). For each template stage it
evaluates the template's declared candidates (plus the table's and the current value) with check-refs' own
capture, checks, tol (from the original stages.json), steps and ranks; selects bit-exact first, then the
smallest err / tol, ties to the table; writes the selection into `stages.json` `template.op_params` (and
`allreduce.round`) with a `template.fit` record and a `note` ("fit-params: ... fitted from the Freeze capture on
<framework> <version> ...; knowledge table <t> is based on <commit>"), and writes `FIT_PARAMS_OUT`
(`fit_params.json`: every candidate, its errors, the selection) and `CONTRACT_DIR/table_delta.json` (where the
selection differs from the table). A final check-refs must pass, else it restores `stages.json` byte for byte
(`CONTRACT_FIT: FAIL`). Do not hand-edit the keys it wrote. Per stage it reports `confirmed`, `changed`,
`unbound` (your reference reads none of its switches: bind them as in step 3 and run it again),
`not_observable`, `reference_not_runnable`, `no_check`, `uncovered` or (auto) `skipped_refs_pass`.

`CONTRACT_FIT: UNCOVERED` names stages no template switch reproduces within tol on this framework version. Never
widen a tol, drop a case or pick steps. Read the new source (`FRAMEWORK_SRC`, `native_sources.json`) and either
give `op_params` directly (step 2 override, the reason in `note`), or, when the template has no switch for the new
behaviour, drop the request with `template_skip` `"fit fails: <what the template cannot express>"`, model the
behaviour in your reference, and run fit-params once more (it carries the stage's `uncovered` record forward to
the current files, which `finish` re-checks). Say in `notes` which stages were fitted, their table vs measured
values (`table_delta.json`) and the uncovered ones. With `FIT_PARAMS=off` never run it; check table-derived
op_params against the source yourself.

### 4. Numerics: derived, never chosen
For every stage output and every layer output, derive the bound with `ref_stage_lib`
(`gemm_bound`, `rmsnorm_bound`, `allreduce_bound`, `dot`, `rounding`, `compose`, `Bound.as_tol(safety=2)`). Then:
- write the derivation next to the number;
- a TP stage's bound includes the rounding of every rank's stored partial (`allreduce_bound`;
  `knowledge/contract_reference_notes.md`, "TP all-reduce"), not only the reduce, and the backend's
  rounding of the sum (`"allreduce": {"round": ...}` on the stage, `allreduce_bound(out_round=...)`);
- outputs that go through the framework's own rounding path (the KV-cache write) use
  `ref_stage_lib.exact(...)`, i.e. `max_abs = 0`;
- the composition along the longest stage chain is the layer's **derived** bound, an upper envelope:
  `stages.json` `numerics.layer_derived`. It comes from the stage bounds alone; never pick or adjust it
  from the measured layer error (calibrate measures; a "derived" number set just above that measurement
  is neither). That includes an "empirical" factor: a condition number or amplification computed as
  measured error / some unit, then multiplied back in, is the measurement again. If the stage bounds
  cannot cover what you measure, the derivation is missing a term or the reference is wrong; say which
  in `notes`.
`check-refs` checks each bound against the native layer on the captured steps. If a check fails, the
derivation is missing an error source (or the reference is wrong); find it rather than widening the
safety factor.

The derived envelope is a worst case and is usually far too loose to catch a real bug (a missing
all-reduce has been seen at 0.50 against a derived 0.45; an MLP has derived 0.29 and measured 0.018).
Calibrate the layer tolerance from measurements:

    python3 $CONTRACT_STAGE calibrate --task $LAYER_TASK_DIR --contract $CONTRACT_DIR

- `measured`: the worst error of `LAYER` against the native layer output over every captured step and
  rank, in the unittest's metric. By default that is `harness_lib.correct` (`ref_stage_lib.max_rel_err`).
  With `compare.form` `decoder_residual` it is `layer_compare.decoder_err`: the residual output is
  compared on what the layer adds to the stream (`residual_out - stream_in`), so an attention bug is
  not diluted by the stream; each output gets one ulp of its format (the spacing of bf16 values) at the
  value it lands in (the branch: `branch + residual`, which the next layer sums); and a token whose native
  router top-k is a near tie (relative score gap below `compare.router.tie_rel`, measured by Freeze from
  one-ulp input noise) may be routed either way. The unittest compares it against the native output
  re-run with the other choice; `LAYER` has no such output, so there the token is not compared on the
  branch, and `calibration.json` reports how many were not (`tie_tokens`). With `compare.form` `carried`
  the skip needs evidence: `LAYER` yields `(rank, "router_topk", ids, None)` (its own top-k, routed on its
  own logits) and only a near-tie token whose ids differ from the captured top-k is not compared; every
  other near-tie token is judged (`tie_steps`);
- `noise`: `BASELINE_NOISE.max_rel_err` from the Freeze smoke (`meta.numerics.baseline_noise`; for a task
  frozen before it was recorded, the native noise in the Freeze verify report `EVAL_DIR/verify/<task>.json`
  is used, and `derivation.noise_from` names the source);
- `layer_tol = min(derived, max(4 * measured, 4 * noise))`;
- every task control must still fail at least one check at `3 * layer_tol`, judged by the harness's own
  pass test; a `below_tol` control fails outright. Every candidate runs every check, so a bug only the
  multi-step sequence check sees (a KV write touches one token of a captured context in a single
  step) still counts as caught; `caught_at_margin` in `calibration.json` records which checks catch
  each control, and your `notes` must name the controls only sequence catches. Do not compare the
  recorded `min_failing_err` with the tol yourself: the reported error has a floor relative to
  `tol * RMS`, so it depends on the tol it was recorded at. The rule, its multipliers and the
  comparison are fixed; never change them to make a layer pass.

When `3 * layer_tol` is at or below the tol Freeze recorded the controls at, Freeze already proved the
margin (`margin: proven by Freeze`). With `compare.form` `decoder_residual` and controls recorded with
their per-case errors, calibrate decides the margin and the re-record from those records, without the
GPU (`margin: offline ...`, `rerecord: offline`): there a case's error does not depend on the tol.
Otherwise calibrate asks for `--rerun-controls`, which runs the task
controls on the GPU with the tol set to `3 * layer_tol` (report in `CONTRACT_DIR/controls_at_margin.json`;
meta.json is restored byte for byte afterwards).

A control no check catches there is listed in `weak_controls` with its weakest cases. It is a bug too
small for this layer's numerics, not a wrong contract. Strengthen it in
`LAYER_TASK_DIR/controls/<name>/` (the frozen controls tree is already kept in `LAYER_TASK_DIR/_pre_contract/`
by the first `$CONTRACT_STAGE` command of the Contract, so a later Contract starts from the frozen control): the same bug at a larger magnitude (a larger scale factor, more
corrupted entries), with the docstring and the `bug` text in `controls/controls.json` updated to
match. Never swap it for a different bug, never delete a control, never touch its `checks`. Then run
the margin again with `--rerun-controls` (always, also where the margin was offline: the records
describe the control before you strengthened it). If no larger magnitude of the bug is meaningful, return
`ok=false` with the numbers from `CONTRACT_DIR/calibration.json`. A control caught only by the
sequence check passes the margin.

When it prints `CONTRACT_CALIBRATE: PASS`, write the result:

    python3 $CONTRACT_STAGE calibrate --task $LAYER_TASK_DIR --contract $CONTRACT_DIR --write [--rerun-controls]

`--write` puts `tol`, `numerics.layer_tol` and `numerics.layer_tol_derivation = {derived, measured,
noise, rule}` into `LAYER_TASK_DIR/meta.json` (the one permitted edit to the layer's meta after Freeze)
and re-pins the task. With `--rerun-controls` it runs the margin and then re-records the controls at
the new tol under the same rule (caught by at least one check), so meta's records describe the tol it
states; `calibration.json` keeps `controls_before` and `controls_after`. A control whose Freeze
`checks` no longer all fail at the new tol gets the checks that still catch it in
`controls/controls.json` (the Freeze ones stay in `checks_at_freeze`, listed in `checks_changed`);
calibrate makes that edit, you never do. A failed re-record or a control no longer recorded restores
meta.json and controls.json byte for byte. Calibrate backs both up in `LAYER_TASK_DIR/_calibrate_backup/`
while it changes them, and a calibrate that was killed is undone by the next one
(`recovered_interrupted_calibrate`), so re-run it rather than editing meta by hand. Nobody
downstream may loosen these numbers.

After `--write`, `ref_stages.py` and `stages.json` are locked: check-refs and calibrate record their
sha256 (fit-params is a `stages.json` edit: run it before calibrate `--write`; run after, it means calibrate
`--write`, build and smoke again), and once you return, the workflow runs

    python3 $CONTRACT_STAGE finish --task $LAYER_TASK_DIR --contract $CONTRACT_DIR --stage-root $STAGE_DIR_ROOT

Its verdict, not your `ok`, decides the Contract: check-refs and calibrate `--write` passed on all
captured steps (no `--steps`) with the files as they are now, meta holds the calibrated tol, every
stage was built and smoked (step 7) from those files, and no file under `STAGE_DIR_ROOT` exceeds 50MB.
Any edit after the write means re-running check-refs, calibrate `--write`, build and smoke; run
`finish` yourself before returning. The workflow takes each stage's `task_dir` from the smoke, not
from your return.

### 5. Resource plan (`cu_plan`, `widths_feasible`)
From `DEVICE_GFX` and `PHYSICAL_CU_COUNT`. LDS per workgroup is 64 KiB on gfx942 and 160 KiB on gfx950;
on gfx942 the 304 CUs sit on 8 XCDs of 38. Draft one persistent workgroup per CU, assign CUs to stages
in proportion to each stage's bytes moved, and keep stages that hand off to each other on the same XCD
where possible. For every width, check that each stage's working set fits its LDS and register budget.
A width that does not fit is dropped from `widths_feasible`, with the reason given. Also write the plan
(the same object as your return's `cu_plan`) to `CONTRACT_DIR/cu_plan.json`: a resumed run hands that file
to the fusion engineer.

### 6. Refusals
List the configurations this layer kind will not handle, which the adapter must route to the native
path: expert parallelism, LoRA, speculative decoding, other quantization formats, widths outside
`widths_feasible`, and so on. Write them to `REFUSALS` (= `CONTRACT_DIR/refusals.json`; an empty list
when there are none; the file is required):

    {"schema": "mk_refusals/1",
     "refusals": [{"what": "expert parallel", "reason": "...", "fallback": "native"}]}

`what` is the configuration, `reason` why it is refused, `fallback` is always `"native"`. `finish` fails
when the file is missing or malformed and returns the list as `refusals`; the hand-back's
`support.json` is built from it. The `refusals` of your return value names the same `what`s.

### 7. `STAGE_IO`: the stage task dirs are generated from it
You do not write stage task dirs. `$STAGE_SCAFFOLD` builds them from `ref_stages.STAGE_IO`, one entry
per stage of `stages.json`:

    STAGE_IO = {"<stage id>": {
        "inputs": fn(S, i, r) -> {name: tensor},  # rank r's inputs at captured step i, in the deployed dtype
        "ref": fn(S, i, X, r) -> outputs,         # float64, one per stages.json output, in that order
        "native": fn(layer, **inputs) -> outputs, # the framework's own code: submodules of `layer`
        "kv": False,                              # True: runs on the step's KV cache, gets kv=DecodeKV
    }}

- `inputs` keys are `stages.json` input names. Take them from the capture where it has them
  (`S.boundary(...)`); an internal cut point Freeze did not capture is computed with the stage
  references and cast to the deployed dtype. Never return a value computed by the native op.
- `ref` gets `X = {rank: inputs}`: every rank's inputs when the stage's `tp` > 1 (a reduction such as
  `L.allreduce` over the per-rank partials), else only rank r's. Weights come from `S.w(rank, name)`.
  `ref` (and `kv_ref`) may use only `X`, the weights and `S.extra(r, i)`: never `S.boundary(...)` or the
  step's args / kwargs / out. A value the reference needs from the capture (e.g. `positions`) is a declared
  input in `stages.json`, returned by `inputs`. check-refs calls every `ref` a second time with nothing
  else of the capture, as the direct gate's probe does on a kernel's ports, and fails the stage otherwise.
- `native` gets the stage task's layer (the layer task's class with its weights, on this rank, in the
  framework's TP group) and returns the outputs the deployed layer computes: e.g.
  `layer.self_attn.o_proj(attn)[0]`, `layer.post_attention_layernorm(x, residual)`. The stage task
  already calls it inside the framework's forward context (with the step's attention metadata when
  the stage has `kv`, without otherwise), so do not set one up yourself.
- Random draws redraw every floating-point input at the same shape, dtype and RMS. Mark an input that
  must keep its captured value (a scale, a mask) `"draw": "keep"` in `stages.json`; an input whose
  `rank` starts with `all` gets the same draw on every rank.
- A stage with `kv: True` gets `kv` (`cache`, `md`, `slots`, `seq_lens`), the compact KV cache of the
  step seeded from the captured pages; its `ref` reads the pages from `S.extra(r, i)["kv_window"]`.
  A call that writes several caches records them in `S.extra(r, i)["kv_caches"]` instead: read both
  forms with `layer_capture.kv_entries(S.extra(r, i))` and index a page row by `entries_per_block`, not
  `block_size` (entry fields: `knowledge/contract_reference_notes.md`, "Several caches per call").

check-refs runs every `inputs` and `ref` on the CPU (types, output count, float64, finite), and along
every data edge compares the consumer's `inputs` with the producer's `ref` output (and the readers of one
layer input with each other). A `data edge` / `layer input` problem means a stage would be tested on
other data than the layer feeds it: an op applied twice or skipped between the cut points (a
`q` input taken after the rotary, so `qk_rope` rotates twice), or a port named after other data; the
problem names the output that does hold the data when one does. A warning above the producer's tol is
error accumulating along the chain; note it in `notes`. Then:

    python3 $STAGE_SCAFFOLD build --task $LAYER_TASK_DIR --contract $CONTRACT_DIR --root $STAGE_DIR_ROOT
    GPU_LOCK=$GPU_LOCK GPU_POOL=$GPU_POOL MK_TP_GROUPS=$TP_GROUPS python3 $STAGE_SCAFFOLD smoke --root $STAGE_DIR_ROOT

A stage dir runs on the layer's TP group. Its native candidate must pass against float64 at the stage's
numerics and time at about 1.0x, and a wrong candidate must fail (`STAGE_SMOKE: PASS`,
`STAGE_DIR_ROOT/smoke.json`). For a stage under 30 us the timing band is only a warning (that timing
is noise-bound); do not change `STAGE_IO` over it. A failing stage is fixed in `STAGE_IO`, never in the generated dir. Editing
`ref_stages.py` changes its sha: re-run check-refs, calibrate `--write`, build and smoke. `--stages a,b`
rebuilds or smokes only those while the refs are unchanged. Never copy weights or captures anywhere:
the stage dirs read the layer task's by path, and `finish` fails on a file over 50MB. The smoke holds the
TP group for its whole run, checks tp=1 stages several at once and times them one by one; a live-prefix
layer's weights are built once per smoke and shared from GPU memory. `--serial` runs it the old way, one
leg after another (docs/stage_smoke_scheduling.md); the verdict rules are the same either way.

### 8. `native_sources.json`: where the framework computes each stage (same dir)
The stage authors write FlyDSL from scratch; point each of them at the kernels the native op runs, so
they learn its data layout and work split instead of rediscovering them (a split-KV decode attention, an
fp8 block-scaled GEMV with its K split, an mxfp4 unpack, a fused add + RMSNorm). Use `inspect`'s
`source_file` and `backends` and follow the native forward down to the kernel that does the work: the
vLLM / SGLang op, and below it the aiter / Triton / CUDA-HIP kernel source (`.py`, `.cu`, `.cuh`,
`.hip`, ...) under `inspect`'s `source_roots` (installed packages and their `csrc/`; the framework's own
C++/HIP kernels are in `FRAMEWORK_SRC/csrc`). Search only under those roots, never from `/`. One entry per kernel or function that does a
distinct part of the stage:

    {"<stage id>": [{"file": "<absolute path>", "symbol": "<kernel / function name>",
                     "what": "<the part of the stage it does, and how it splits the work>"}]}

Only the framework's and its libraries' own sources: never a monokernel of another run, a hand-written
kernel outside the framework, or a stage dir. A stage whose kernel has no readable source (a prebuilt
assembly kernel) lists the Python wrapper that launches it and says so in `what`. The file is not part of
the refs sha, so editing it needs no re-check, re-calibrate or rebuild:

    python3 $CONTRACT_STAGE native-sources --contract $CONTRACT_DIR
    python3 $STAGE_SCAFFOLD native --root $STAGE_DIR_ROOT

The first checks it (`NATIVE_SOURCES: PASS`: every file exists; a symbol not in its file is a warning),
the second writes it into the built stage dirs' `AUTHORING.md` and `op_spec.json` (build does too).
`finish` fails on a malformed entry or a missing file and warns when the file is absent.

### Requalify (mode=requalify)
With `REQUALIFY` (docs/requalify.md): `CONTRACT_DIR` holds the Contract of an installed kernel (`OLD_CONTRACT`,
copied; its old `ref_check.json` / `calibration.json` / `finish.json` moved to `CONTRACT_DIR/requalify_old/`; or, when
`REQUALIFY` says KEPT, a Contract an earlier requalify run left there with the old stage ids: diff it against
`OLD_CONTRACT` first), and
`LAYER_TASK_DIR` is the same layer refrozen on a new framework image. Repair, do not re-author:
- Read `REQUALIFY_PRECHECK` first. A weight path it lists as missing gets the rename the new task's
  `layer_weights/rank0.json` supports (`REQUALIFY_RENAMES`: same owner path and shape / dtype / stride, best first;
  confirm the tensor in the new framework source, `FRAMEWORK_SRC`, before taking a candidate) in `stages.json`
  `weights` and in `ref_stages.py`. A layout diff (KV strides, block-table row stride) goes into the template
  `deploy` / `kv_write.layout` it names, from the new task's facts.
- Keep the stage ids and the cut: the old kernel has one `stage_<id>` device function per stage.
- Then check-refs and calibrate `--write` (steps 2-4), `$STAGE_SCAFFOLD build` + `smoke` on `STAGE_DIR_ROOT`
  (step 7: the copied Contract has no stage task dirs in this eval dir, and `finish` fails without them) and finish,
  exactly as in author mode: never widen a tol, drop a case, a check or a step, and never copy a number from
  `requalify_old/`. A check that still fails after the repair is the result: return
  `ok: false` with the failing check in `notes` (the run ends `requalify_failed`, category `contract`).
- Say in `notes` what you changed against `OLD_CONTRACT` and why.

### Return (CONTRACT_SCHEMA)
```json
{"ok": true,
 "stages": [{"id": "qkv_rope", "task_dir": ".../qkv_rope", "tp": 1, "native_op": "...",
             "op_spec": {...}, "inputs": [...], "outputs": [...]}],
 "stages_json": ".../stages.json", "ref_stages": ".../ref_stages.py",
 "numerics": {"layer_tol": 0.0123, "per_output": {...}},
 "cu_plan": {...}, "widths_feasible": [1], "refusals": ["expert parallel", "..."], "notes": "..."}
```
`notes` names `CONTRACT_DIR/ref_check.json` and `CONTRACT_DIR/calibration.json` and their verdict lines, and
`FIT_PARAMS_OUT` (`fit_params.json`) with its `CONTRACT_FIT:` line when fit-params ran.
`op_spec` per stage is what kernel_lane's author_engineer reads: inputs/outputs, formats, widths, which
`mk_runtime` primitives it must use for hand-offs, and the derived bound.

## PHASE=split
`FAILED_STAGE` could not be authored (read `FAILED_EVAL_DIR`: the author_engineer's notes and its
last unittest output). Cut it into two or more smaller stages at an internal boundary. Use a captured
one, or compute the intermediate with `ref_stages`. Append the new stages to `stages.json` and mark the
old one `"replaced_by": ["<new id>", ...]` (the new ids in layer order; the checks put
them in the old stage's place). The parts keep the old stage's input and output names, and a tensor
passed from one part to the next has the same name on both sides (an input is read from an earlier
part when one outputs that name). A part that is one of the op templates requests it as in step 2, reads its
switches through `_OP` (step 3), and, when `FIT_PARAMS` is `auto` or `all` and its table is in `DRAFT_REPORT`
`version_mismatch` (or its check fails), gets step 3a with `--stages <new ids>` (and `--all` / `--hints` as there). Add their `STAGE_IO` entries, run check-refs, then build and smoke only
them as in step 7 (`--stages <new ids>`; the stage dirs other lanes are using stay as they are), and
return CONTRACT_SCHEMA with only the new stages in `stages`, in layer order, `task_dir` from
`STAGE_DIR_ROOT/smoke.json` and `op_spec` = the built `<task_dir>/op_spec.json` (the workflow re-reads both
through `finish`). If the stage cannot be
cut further, return `ok: false` and explain why in `notes`.
