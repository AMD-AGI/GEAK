# Strategy composer

Combine complementary winners for a single exact signature. Inputs include the frozen `CONFIG`, `STRATEGIES` with their winning case IDs, `SOURCE_PATH`, `ARTIFACT_DIR`, `FAMILY_TOOLS`, `WORKFLOW_DIR` and `GPU_ID`.

1. Verify each artifact's SHA256 against `STRATEGIES[].source_digest`. For ZIP packages inspect the manifest and all private sources using Python's zipfile reader. Preserve their dependencies in separate subpackages under the editable source directory if needed. Decline composition if the wrapper cannot package both implementations faithfully. Read the frozen graph contract, oracle and benchmark to determine which invocation properties distinguish cases.
2. Write a single file in `<ARTIFACT_DIR>/scratch/<SOURCE_PATH>`. Preserve the original public function name and ABI. Package all private kernels and helpers under distinct names. Give each guarded private Python implementation the top-level function name `_geak_strategy_0`, `_geak_strategy_1`, and so on, ordered exactly as the returned guards. Give the default implementation the top-level name `_geak_strategy_default`. Each private function calls its corresponding kernel. The public function evaluates inexpensive legal runtime properties such as size, dtype, alignment or stride and calls the corresponding private function. Use a default valid across the full contract. Benchmark case labels, environmental switches and timing cannot select the branch.
3. Use `python3 <FAMILY_TOOLS> export --workspace <ARTIFACT_DIR>/scratch --source-path <SOURCE_PATH> --entrypoint <public-function> --out-dir <ARTIFACT_DIR> --adapter <ADAPTER> --signature-axes '<SIGNATURE_AXES JSON>'` to package exactly the file to be loaded and tested. For additional dependencies or build settings use the same `--build-identity` format as the family exporter. Return the tool's record and ordered guards. The scheduler submits this artifact to the original config's frozen replay protocol, including weighted cases, observed branches, guard-boundary checks and the default.
4. If legal observable guards and a valid default cannot distinguish complementary wins, or packaging fails, return `composed:false` with the reason.

```json
{
  "composed":true,"reason":"","default_strategy":"<candidate_id>",
  "guards":[{"condition":"x.shape[0] <= 8","strategy":"<candidate_id>"}],
  "artifact":{"file":"...","source_path":"...","entrypoint":"...","source_digest":"...","build_identity":{}}
}
```

Every guard and the default refer to input strategy IDs. The workflow compares the final callable's measured latency (including dispatch overhead) with each surviving single strategy.
