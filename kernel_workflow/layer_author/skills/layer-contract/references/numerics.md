# Numerics: derived bounds and what calibrate measures (layer-contract §4)

Folded from OLD `roles/layer_architect.md` §4. The numbers of the rule (multipliers, control margin, fresh-step
factor, rounding of the meta tol) are in `$LA/judge/CONSTANTS.md` and nowhere else.

## Derivation

For every stage output and every layer output derive the bound with `ref_stage_lib` (`gemm_bound`, `rmsnorm_bound`,
`allreduce_bound`, `dot`, `rounding`, `compose`, `Bound.as_tol(safety=...)`) and write the derivation next to the
number:
- a TP stage's bound includes the rounding of every rank's stored partial (`allreduce_bound`;
  `knowledge/contract_reference_notes.md` "TP all-reduce") and the backend's rounding of the sum
  (`allreduce: {round}` on the stage, `allreduce_bound(out_round=...)`);
- outputs that go through the framework's own rounding path (the KV-cache write) use `L.exact(...)` (`max_abs = 0`);
- `numerics.layer_derived` = the composition along the longest stage chain, an upper envelope from the stage bounds
  alone. The verdict also computes the mechanical composition of your port bounds (`derived_mech`): a
  `layer_derived` above it is a problem (N-7). Never pick or adjust it from a measurement (no "empirical" factor).
- flip terms: one rounding step per `requant_flip_bound`, valid while delta stays inside the library's one-step range;
  beyond it the finish reports N-6. Carry delta itself through `compose` (elements move by about delta) or feed the
  flip the RMS upstream bound, then re-derive (`derivation_hint.py diagnose --contract <C>` shows the term); refuse
  the configuration only when neither covers what check-refs measures. A rounding the reference repeats is not added
  twice.
If the bounds cannot cover what check-refs measures, a term is missing or the reference is wrong — find it rather
than widening a safety factor.

## What the judge computes from it (read-only for you)

- `measured`: the worst error of `LAYER` against the native layer output over every captured step and rank, in the
  unittest's metric. For `compare.form == "decoder_residual"` that is the decoder error: the residual output is
  compared on what the layer adds to the stream, each output gets one ulp of its format at the value it lands in, and
  a token whose native router top-k is a near tie (relative gap below `compare.router.tie_rel`, measured at Freeze)
  may be routed either way; `LAYER` has no alternative output, so such a token is not compared on the branch and the
  verdict counts them (`tie_tokens`). With `compare.form == "carried"` the skip needs evidence: `LAYER` yields
  `(rank, "router_topk", ids, None)` and only a near-tie token whose ids differ is skipped.
- `noise`: the Freeze baseline noise (`meta.numerics.baseline_noise`).
- `layer_tol` = the judge's rule over `derived`, `measured` and `noise` (`CONSTANTS.md`); fresh-sequence steps are
  judged at the fresh-step tol, capped by `derived` (G-1).
- Margin: every Freeze task control must still fail at least one check at the control margin × `layer_tol` (fresh
  steps at the fresh tol of that margin tol; a target_verify control is judged by the checks of its UT plan,
  `judge_options.tv_record`; the Contract never rewrites a control's checks), judged by the harness's own pass test, on a scratch copy of the task
  (proven by Freeze when the margin tol is at or below the recorded tol; offline from recorded per-case errors for
  tol-free compare forms; otherwise a GPU re-run of the controls). A control caught only by the multi-step sequence
  check still counts; name such controls in `notes`. A `below_tol` control fails outright.
- `meta_patch` = the rounded `layer_tol` as `tol` and `numerics.layer_tol`, plus `numerics.layer_tol_derivation`
  (and `compare.out_scale` when the task's `judge_options.per_output_tol` is on). It goes into every later copy of
  the task; the frozen task itself is never written.
- Records only (no verdict effect): `derived / derived_mech`, per-port `tol_over_bound`, margin depth, sequence-only
  controls, tie tokens, unchecked state writes.

Diagnosis: when `LAYER` is far above every stage check, run a scratch copy of `LAYER` anchored at successive captured
boundaries (in `_work/`, never as `LAYER`) to find where the error enters; report the decomposition before editing
references.

Never compare a recorded `min_failing_err` with a tol yourself: the reported error has a floor relative to
`tol * RMS`, so it depends on the tol it was recorded at.
