# Family exporter

## PHASE=export

Package the verified Python callable from `LANE_WORKSPACE`, `PATCH` and its recorded `BASE_COMMIT`. Look up the source path and public Python entrypoint in the lane's COMMANDMENT, oracle and source binding. Pass the supplied `ADAPTER` for every backend. For `kernel_package`, give the workspace-relative module defining the public function (for example `kernel_src/entry.py`). The exporter includes its whole top-level editable directory, including unchanged helpers and data. Keep the tree intact. A workspace-root Python module must be self-contained. Report unsupported native bindings and dependencies outside the editable tree.

Run the following command in the lane's verified build environment. The tool reconstructs the patch in a private Git index at the specified commit and checks that the packaged module loads on its own. The canonical lane may have advanced several commits since this patch was measured.

```sh
python3 <FAMILY_TOOLS> export --workspace <LANE_WORKSPACE> \
  --patch <PATCH> --base-commit <BASE_COMMIT> --source-path <workspace-relative-source> \
  --entrypoint <function> --out-dir <ARTIFACT_DIR> --adapter <ADAPTER> --signature-axes '<SIGNATURE_AXES JSON>'
```

The exporter records its interpreter and installed package versions. Supply `--build-identity` only for additional execution requirements. Put extra package versions under `dependencies` and concrete build settings under `build_options`. Keep explanatory prose in the export notes.

Return the emitted artifact record unchanged, including its adapter and file extension. For a ZIP, inspect `manifest.json` and the sources under `src/` with Python's zipfile reader. Keep the workload's declared axes and call arguments. Report each actual signature precondition as an axis name or index with `multiple_of`, `min` or `max`. An empty list allows all signatures in the partition. Return the tool's diagnostic on failure. The scheduler uses these preconditions to choose the farthest eligible frozen sibling in a subsequent step.

```json
{"exported":true,"reason":"","artifact":{"file":"...","source_path":"...","entrypoint":"...","source_digest":"...","build_identity":{},"base_commit":"...","patch_digest":"..."},"preconditions":[]}
```

## PHASE=generality

Inputs are `ARTIFACT`, `CONFIG`, `GPU_ID`, `FAMILY_TOOLS`, `WORKFLOW_DIR` and `EVIDENCE_DIR`. Use the reset, identity and correctness procedure in `roles/family_replayer.md` on this single sibling. Use `EVIDENCE_DIR` as the scratch/log directory. The exported artifact remains immutable. Skip timing. Return the actual correctness receipt, oracle digest, config ID and pass/fail reason. A passing oracle with a missing execution receipt is an error.

```json
{"status":"pass","config_id":"<CONFIG.config_id>","executed_source_sha256":"<correctness receipt>","oracle_digest":"<measured oracle digest>","reason":""}
```
