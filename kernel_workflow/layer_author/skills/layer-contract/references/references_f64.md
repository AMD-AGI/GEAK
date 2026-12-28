# Float64 references: `ref_stages.py` (layer-contract §3)

Folded from OLD `roles/layer_architect.md` §3 and `knowledge/contract_reference_notes.md` (copied in `knowledge/`).
Library: `$CONTRACT_TOOLS/ref_stage_lib.py` (method copy; the judge carries its own extract of the bound algebra and
compare functions, kept byte-equal by a drift test). Import it from your `ref_stages.py`; never import the judge.

## Shape of the file

    import ref_stage_lib as L
    def <stage id>(...)            # one float64 function per stage (names = stages.json ids)
    CHECKS = {"<name>": {"stages": ["<stage id>", ...], "run": fn, "numerics": {...}}}
    LAYER = fn
    STAGE_IO = {"<stage id>": {"inputs": [...], "ref": fn, "native": fn}}

`fn(S, i)` gets a Session over the task's `reference_io/` (`S.ranks`, `S.n_steps`, `S.step(r, i)`,
`S.boundary(r, i, name, call=k)`, `S.extra(r, i)`, `S.w(r, name)`) and a captured step, and returns
`(rank, output_name, ref, captured)` tuples where `captured` is the tensor object the Session returned (a copy or a
computed value is refused: captured identity, the anti self-check). A CHECK over one stage uses that stage's numerics;
a group CHECK (stages up to the next captured boundary) carries its own composed `numerics`. A TP stage sums the
per-rank partials itself (`run` sees every rank).

**`LAYER`** composes the stage references from the captured layer inputs into the whole layer against the captured
layer output, over the captured output arity; it never reads a captured intermediate boundary (N-4). For a decoder
layer returning `(branch, residual)` (`meta.compare.form == "decoder_residual"`) it yields rank 0's two outputs first,
in that order, and is judged the way the task's unittest judges a candidate (`numerics.md`). A layer that returns its
own top-k (`meta.compare.topk_out`) also yields `(0, "topk_out", <reference positions [w, k]>, <captured positions>)`
composed from the indexer stages (rows sorted ascending, -1 last), never the captured rows.

**`STAGE_IO[sid]`**: `inputs` = the stage's input port names; `ref(inputs)` returns exactly its output ports, finite
float64, from those inputs + weights only (J-P1; never a captured value of its own output); `native` runs the stage's
native op through the layer's own module (its quant method / dispatch; never a raw kernel the deployment does not
call), graph-capturable (integer index writes, no host sync). The judge runs `STAGE_IO` on the first captured steps
and checks edges: a consumer's input is exactly the producer's reference output.

## Rules

- Plain torch float64; never the framework's kernels or fused ops. Dequantise from the **loaded** formats
  (`meta.json` `loaded_formats`).
- Reproduce every rounding the native op does inside the stage, not only the weight format: an fp8 linear with
  `activation_scheme: dynamic` quantises its bf16 input to fp8 per group before the GEMM (leaving it out has doubled a
  measured MLP error); bf16 outputs; the all-reduce's rounding of every rank's stored partial and of the sum.
- Re-roundings inside one stage (an fp8 quant of an intermediate, a softmax numerator rounded before the PV dot) are
  modelled exactly (`L.act_quant_fp8(scale_op=, q_op=)`, `L.split_decode_attention(p_fmt=, splits=)`) and bounded
  with `L.requant_flip_bound` (upstream = only what the reference does not repeat) and `L.max_over`.
- **Quantiser / selection parameters are facts**: from the deployed provider's source (the backend table's branch;
  otherwise the source + a run-local alias), confirmed on random inputs over the whole combination grid (every
  `(scale_op, q_op)` pair) against the native op.
- **Native stage on judge-drawn inputs (mandatory, N-5)**: for each stage with a discrete numeric step (quantise /
  select), a script of yours in `CONTRACT_DIR/_work/` (e.g. `native_vs_ref.py`) draws inputs with the captured
  inputs' shapes, dtypes and scale (several seeds), runs `STAGE_IO[sid]['native']` and, inside
  `with L.drawn_inputs(seed):`, `STAGE_IO[sid]['ref']`, on the GPU under `bash $GPU_LOCK group:$GPU_IDS -- ...`, and
  measures the error the way the stage is judged (index sets as sets). Record per stage
  `python3 -B $CONTRACT_TOOLS/native_check.py record --contract $W/contract --stage <id> --draws <n> --max-err <e>
  --tol <stage tol> [--residual "<why accepted>"]`, then `native_check.py check --contract $W/contract`. The finish
  validates `native_check.json` (missing: a warning; recorded for another `ref_stages.py`, a non-stage id,
  inconsistent, or over tol without a residual: a problem). Re-record after every `ref_stages.py` change.
- **Discrete selections** flip where two scores are closer than the native rounding chain resolves. Reproduce the
  native chain first (score dtype, bias order, tie rule: lower id); where a gap is still below the derived tie bound,
  adopt the captured selection for that entry only, on its own step (`L.topk_ties(..., native_ids=)`), and report the
  adoption count. A key whose fp8 bytes the reader decodes as NaN with a maxNum relu gives logit 0
  (`L.indexer_scores(relu_nan="maxnum")`). A hash-routed MoE has no selection (`L.topk_route(fixed_ids=)`).
- Index sets a layer writes into a parent-supplied buffer are unordered: compare as sets; the native rows of each
  step (`L.native_index_rows(...)`) feed `topk_ties` for ties / NaN entries only, never as the selection.
- Constants state their dtype.
- A template stage reads its switches through `_OP` (`stage_graph.md`); a value of the template's `CANDIDATES` the
  reference cannot model raises `L.Unsupported(stage, key, value)`.
