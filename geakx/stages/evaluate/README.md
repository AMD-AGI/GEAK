# Evaluate

Compare the declared reference and candidate systems using their native serving receipts.
[Native E2E](native-e2e/SKILL.md) is the initial implementation; another implementation
must satisfy the same workload, quality and comparison contract.

Declare the decision this comparison supports. A scoped native screen may return matched
selection evidence under the [direct-call contract](../CONTRACT.md#direct-module-calls);
its restricted protocol and coverage are not full task acceptance. Complete comparisons
still use the finalizer below; a screen cannot replace required adoption evidence.
Choose its scope for a decision, not to complete an inherited list of tests. Keep workload,
conditioning and active instrumentation comparable even for a screen; extra repetitions
cannot repair a systematic mismatch.

Model correctness follows the InferenceX agentic eval (owner: `inferencex-e2e/infx/evals/EVALS.md`,
`gsm8k.yaml`, `gpqa_diamond.yaml`, `thresholds.yaml` and the reviewer's Check 2(b)), unless
the task names another publication target. Grade both arms outside timed traffic, on the
server at the evaluated concurrency with real speculative acceptance (no simulated
acceptance), through chat completions with the chat template:
GSM8K on the full test set (5-shot, greedy, both strict-match and flexible-extract), plus
GPQA Diamond at the settings the owner prescribes for that model and concurrency. Prefer the
owner's own eval command; the [GSM8K client](native-e2e/gsm8k_eval.py) mirrors its GSM8K
task for hosts without it, and `--limit` subsets are screens, not adoption evidence.
A candidate passes when every exact-match filter of each task (GSM8K: strict-match and
flexible-extract) meets the owner's floor, and its strict-match score is not materially weaker
than the reference graded the same way:
`reference − candidate > 2·sqrt(se_candidate² + se_reference²)`, binomial SE when none is
reported (`gsm8k_eval.py --reference` computes this for GSM8K). Report both filters,
the sample counts, the SEs and the verdict.

Resolve each arm's repeats, required quality and deployment reuse from its native owner.
The finalizer's `repeats` applies to the candidate; a fresh stock control has its own
admission requirements. Do not mirror one arm's count onto another. Reuse compatible
quality evidence under its declared scope; a new client result identity alone requires no
new quality run or server restart. Retain valid slow repeats in the declared statistic;
keep invalid receipts and their native reasons. Cancellation, request errors and normal
drain retain the harness's verdict rather than new admission rules after the fact.
Each measured repeat keeps its own native run identity and raw receipt; reusing a measurement
does not count as an independent repeat.

`finalize.py` owns the shared A/B calculation and receipt admission. It consumes the
existing `e2e/bench_summary.json` convention, including an admissible fresh `stock_control`
(the unchanged reference for this comparison), and the configured `native_validation`.
`reference_baseline`, when supplied in `PARAMS`, names the historical reference receipt;
otherwise the standard recipe's `RUN_ROOT/baseline/out/baseline.json` is used. Relative
configured paths resolve from the repository root.

The E2E decision threshold is `PARAMS.noise_band`, then the historical receipt's
`noise_band`, then `stages.baseline.params.noise_band` in `config/default.json`.
Explicit scenario values remain overrides. This is a policy threshold, separate from
kernel `keep_threshold` and measured repeat variability. When changing policy for an
existing comparison, retain its receipts and old verdict and re-evaluate in a new `OUT`.

The call writes `ab.json`, `REPORT.md` and `result.json`. Set `OUT`, `PARAMS`, `STAGE=evaluate`
and `STAGE_SKILL=native-e2e` for a direct call. The standard applyback finalizer first
checks kernel integration, then calls this same evaluator with that verified metadata;
it keeps its existing output envelope and does not calculate a second verdict.

`ok` means the comparison is admissible, not that the candidate won or met the task's
performance floor. The controller reads all required objectives and the uncertainty
policy before adoption. Preserve the reference when the candidate is worse or inconclusive.
