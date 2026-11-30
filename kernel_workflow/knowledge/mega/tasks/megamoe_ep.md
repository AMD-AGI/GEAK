# Task notes — MegaMoE EP (multi-rank MoE: dispatch → GEMM1 → GEMM2 → combine)

You get this file as `TASK_NOTES` when the task is the MegaMoE EP operator. It holds the conventions of
this operator and its harness that the generic mode=mega roles leave to the task. Each section names
the role it is for; everything else in your role applies unchanged.

## Engineer (candidate lane)

Read the current recipe, MegaMoEV2 source and UT before editing. For a Mega candidate, treat the
six-stage recipe and the current MegaMoEV2/UT behavior as the source-authoring context.

Dependency order for a full candidate: Host/ABI → G1 cache/publication → shared Stage2+P2P →
unified G1/G2 scheduler → Combine+generation → full contract. Each lease commits at least one new
body stage from this list once the host shell exists.

For source-shape contracts, wave geometry and transport format must reach every dependent
load/store/decode calculation, the unified scheduler must be passed to and invoked by the shared
Stage2 emitter, and Stage1-completion, G2-claim and Stage2-close counters must remain in their
declared address domains.

## Benchmark engineer

- A guard id `<tokens>_<route>_mtpr<M>` is measured with the operator built for `max_tok_per_rank=M`
  (bench `--tokens <tokens> --route <route> --mtpr <M>`); without the suffix the harness default
  applies. Baseline and candidate use the same M, and a result line that does not report `mtpr=M`
  is void.
- Positive control: `knowledge/mega/jit_arm_isolation.md` carries the confirmed, reproduce-it recipe
  for this operator (a factory-local `GEAK_S2_SPIN` → nested-kernel `rocdl.s_sleep` spin, N≈640 for
  ~+5.5%, and copy the tree WITH `csrc` so the build does not die on `aiter_enum.h`). An earlier
  MegaMoE control was sunk by both failure modes that file guards (one interpreter for every dose,
  and no two-process cache-key dump).

## Verify engineer and director (graph contract)

Pass these flags to `GRAPH_CONTRACT_TOOL` in addition to the generic ones:

- `--mtpr-cases <distinct tokens of every _mtpr<M> guard in TARGET_GUARDS and REGRESSION_GUARDS,
  comma-separated; omit when none>`
- `--mtpr-fallback-max <largest M among _mtpr<M> guards in REGRESSION_FLOORS, else 0>`
- `--shared-fallback`, only when the validator's `--help` lists it, the target is an `_mtpr<M>` guard
  and the candidate declares the shared capacity a FALLBACK bucket; the resource JSON then carries
  `target_mtpr<M>`.

The known MORI post-result teardown may make torchrun exit nonzero after the result JSON is complete;
no other nonzero/fatal is admissible.
