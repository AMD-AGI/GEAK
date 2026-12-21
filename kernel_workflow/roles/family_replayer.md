# Family replayer

Measure `ARTIFACT` on the cases from `CONFIG`. Inputs include `REPLAY_DIR`, `REPEATS`, `GPU_ID`, `WORKFLOW_DIR`, and `FAMILY_TOOLS`. Preserve the full logs and the JSON receipts in `REPLAY_DIR`. Operate in disposable copies of the frozen configuration.

## Frozen environment

1. On the assigned GPU, run the same `family_tools.py identity` invocation used at freeze, under the same interpreter and runtime environment. Supply the frozen COMMANDMENT, workspace, GPU ID, and every relative path in `CONFIG.harness_identity.harness_files` as a separate `--harness-file` argument. Compare the complete measured object with the frozen `harness_identity`. Stop on a mismatch. Return this measured object as `harness_identity` and its `oracle_digest` as the top-level `oracle_digest`.
2. Read the frozen COMMANDMENT and identify the editable source that this config's oracle imports and the public function it actually calls. This config can use a different source filename from the representative. Preserve its expected call signature. Fail this binding if the public function differs from the exported entrypoint or if the interpreter cannot observe its execution.
3. Make a fresh copy under `REPLAY_DIR` for this artifact with `bash <WORKFLOW_DIR>/scripts/materialize_workspace.sh --src <CONFIG.workspace> --dst <scratch>`. Preserve frozen baseline paths, import environment, oracle data and cases. In each frozen command substitute the scratch path for the original workspace path and the leased GPU for the original slot. Keep all other protocol settings. The absence of Git metadata in this copy is expected.

## Correctness and timing

For `kernel_package`, give `run-bound` the complete ZIP and its SHA256. Use the existing
editable Python module path from this sibling's harness. The tool binds the callable there,
loads its private sources in isolation and observes the actual packaged function. Keep the
package digest in all receipts. Never flatten the package or copy helpers from another lane.

Wrap the frozen CORRECTNESS command as follows. The tool installs the verified source bytes into the config's editable source path in the disposable workspace and records a Python call to code compiled from those bytes. For a combined runner add `--scope relative_runner.py:function[:line]` naming the oracle's candidate correctness callsite. The tool observes child interpreters launched by the command. A binding or subprocess failure exits nonzero.

```sh
python3 <FAMILY_TOOLS> run-bound --file <ARTIFACT.file> --digest <ARTIFACT.source_digest> \
  --workspace <scratch> --source-path <this-config-source-path> --entrypoint <ARTIFACT.entrypoint> \
  --receipt <REPLAY_DIR>/correctness.json -- bash -c '<relocated, GPU-locked CORRECTNESS command>'
```

Read both the oracle verdict and the receipt. Report a build/import failure as `fail_build`, a wrong answer as `fail_correctness`, and missing execution evidence as `error`. Stop on any failure. For each of `REPEATS` FULL_BENCHMARK runs use the same wrapper around the frozen timing command and a fresh `timing_<n>.json` receipt. Preserve the benchmark's warmup, counts and weights. Require a passing command, the verified digest in every receipt, and positive stock and candidate timings for **all** frozen cases on **every** repeat. Report the median of each leg and the coefficient of variation of the candidate's repetitions. Read `timing_basis` from the frozen protocol.

Scope each timing receipt to the harness's actual candidate timing callsite with `--scope relative_runner.py:function[:line]`. For a combined correctness/benchmark runner, a candidate called only from correctness must fail the timing proof. Choose the candidate leg of the original timing driver, including its ordinary warmups, and inspect the emitted `callsite`. The observer disables itself on its first matching call. When the frozen timing protocol includes that first call in a wall-clock sample, retain the scoped FULL_BENCHMARK run as execution evidence and collect that repetition's latency with an immediate second invocation of the identical frozen command on the same bound bytes and GPU, without the observation hook. Recheck the source digest before and after the clean invocation. Keep both logs so verification cost and timed samples are distinguishable. Apply the same procedure to the incumbent.

## Incumbent comparison

For a `kernel_package`, `python_single_file` or `python_reduction` incumbent with a file, SHA256 and public entrypoint, create a second clean scratch workspace. Repeat the same correctness check and all timing runs with this artifact, under the same protocol. Save its receipts under `REPLAY_DIR/incumbent/correctness.json` and `REPLAY_DIR/incumbent/timing_1.json` through `timing_<REPEATS>.json`. Candidate receipts stay directly under `REPLAY_DIR` with the same names and one-based repeat numbering. Record an `incumbent_ms` median for every case. An absent or unsupported adapter, digest mismatch, correctness failure, missing case or failed incumbent run leaves the reference unavailable. Give `incumbent_reason` and omit incumbent measurements.

## Guarded compositions

For `COMPOSITION` verify which private strategy function the final entrypoint invokes. The composer names the guarded implementation for guard index `i` as `_geak_strategy_i` (for example `_geak_strategy_0`) and the default as `_geak_strategy_default`. Run separate traced correctness calls for each original case, guard boundary and default using `run-bound --observe <private-function>` for **every** private strategy and the same public entrypoint. Use the workload's existing case selector or a separate correctness driver that reproduces the frozen case/guard boundary and invokes its unmodified reference. For each case require a passing check and the expected branch in its receipt. For numeric thresholds check both sides, and for categorical guards check matching and adjacent nonmatching inputs. Use legal inputs under the graph contract. Report a boundary check for each tested side and a distinct fallback check. Keep branch probes outside the timed runs. The measured timing comes from the final callable on the original weighted cases. If the boundaries cannot be exercised legally or the branch cannot be observed, return an error and explain which evidence is missing.

## On-disk result

Save each separate branch probe's unmodified `run-bound` receipt under `REPLAY_DIR/branches/`. Use `case_0.json`, `case_1.json` and so on in frozen `CONFIG.cases` order. Save the separate boundary and fallback probes as `check_0.json`, `check_1.json` and so on in exactly the order of `guard_checks`. Every probe must request observation of the default and every numbered private function. The receipt records all requested names, the public entrypoint, the artifact digest and the private function that ran through the public entrypoint. Require exactly one observed private function per probe. For a matching guard the receipt must show that guard's implementation. On a nonmatching side it must show a later guard or the default. The fallback probe must show `_geak_strategy_default`.

On a pass, copy `correctness_source_sha256` and `timing_source_sha256` from the actual execution receipts. Set `executed_source_sha256` to their common value. For a measured incumbent, return `incumbent_correctness_source_sha256` and `incumbent_timing_source_sha256` from its own receipts. Include each case's individual timing samples in `candidate_samples_ms` and, when measured, `incumbent_samples_ms`. Each array must have `REPEATS` values. Report the median of those exact values at full precision.

```json
{
  "status":"pass","reason":"","correctness_source_sha256":"...","timing_source_sha256":"...",
  "executed_source_sha256":"...","oracle_digest":"...","harness_identity":{},"timing_basis":"device_event",
  "per_case":[{"case_id":"<case>","baseline_ms":1.0,"candidate_ms":0.8,"candidate_samples_ms":[0.792,0.8,0.808],"repeats":3,"candidate_cv":0.01}]
}
```

For a composition, add the observed `branch` candidate ID on each case. Return a boundary record on each side of each guard, for example `{"kind":"boundary","guard_index":0,"matched":true,"branch":"<candidate_id>","correct":true}`. Use `matched:false` on its nonmatching side. Include `{"kind":"fallback","branch":"<default_strategy>","correct":true}` for the observed default path. On failure include its status and diagnostic.

For every replay outcome write the full result as UTF-8 JSON to a temporary file inside `REPLAY_DIR`, then use `os.replace` to install it at exactly `REPLAY_DIR/result.json`. Return only `{"status":"<status>","result_path":"<REPLAY_DIR>/result.json"}` to the workflow. The generality-only phase returns its small correctness result directly as specified in `family_exporter.md`.
