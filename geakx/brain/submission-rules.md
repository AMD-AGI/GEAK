# Submission rules

A result counts only if it can be shipped where the user intends to publish it.
When `BRIEF.md` names a publication target, its rules are adoption criteria, not
review notes: a candidate that breaks one is not admitted, however it measures.
Read the target's current rules at campaign start and record the revision in `BRIEF.md`.
The owner documents below decide; this page only says where a workload campaign most
often goes wrong. When they disagree, the owner wins.

## InferenceX (SemiAnalysis)

Owners, on `SemiAnalysisAI/InferenceX` `main`: `CONTRIBUTING.md` (Draft-model precision),
`inferencex-e2e/docs/PR_REVIEW_CHECKLIST.md`, `inferencex-e2e/docs/MODELS.md`,
`.github/codeowner-signoff-verify-prompt.md` (the reviewer bot's checks),
`inferencex-e2e/infx/evals/EVALS.md` and `inferencex-e2e/infx/golden_al_distribution/`.

Not admissible, whatever the evals say:

- **Draft cheaper than shipped.** The draft (MTP/NextN/EAGLE head or model), and any
  weight it shares with the target such as the vocabulary head, runs at the checkpoint's
  stored precision through the pinned image's default handling. No quantization, dtype
  override, substituted checkpoint, pruning or patch that changes draft precision in
  either direction. Passing evals or unchanged acceptance is not an exemption.
- **Fewer model FLOPs.** No skipped layers, experts, heads or indexer work, and no
  architecture overrides the model does not natively support. The same computation
  running faster is allowed.
- **Acceptance other than the golden value.** AgentX throughput forces acceptance through
  the engine's simulated-acceptance setting, so it cannot see a weak draft. The value
  must be the golden curve's entry for the model, thinking mode and the candidate's draft
  length. Changing draft length means changing that value in the same candidate.
- **A patched engine.** The pinned upstream image runs as shipped: no patch files,
  source overlays, sitecustomize or other monkey-patching, shadowed container files or
  rebuilt engine wheels. A waiver filed with the PR is the only exception and is not
  granted by default. Every engine change must therefore become an upstream PR, and its
  production switches must reach the upstream cookbook before the InferenceX PR merges.
- **Other settings outside policy**: non-upstream images, stream interval, CPU-DRAM-only
  KV offload sized by the GPU share, integer all-reduce for new models, raw completions
  for speculative configs. Check the current limits in the owners above.

Admissible only with evidence:

- Lower target or verifier precision, or state kept at lower precision, needs evals whose
  traffic actually executes that path, and accuracy no worse than the peer cohort as the
  reviewer check defines it. A short-prompt eval does not exercise host-cache restore or
  long-context state.
- A draft change must show real acceptance near the golden value on the target's
  acceptance-gate prompts, in addition to model-quality evals.

Before admitting a candidate, list each change against these rules with its evidence in
the decision record. Keep a candidate that only passes by breaking a rule out of the
verified floor; it may still be reported as an exploration result, labelled as such.
