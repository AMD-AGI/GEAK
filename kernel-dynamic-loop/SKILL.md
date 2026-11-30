---
name: kernel-dynamic-loop
description: Optimize one extracted GPU kernel in a single coding-agent conversation using the task's native tests.
---

# Standalone kernel optimization

From the assigned work directory, give this skill and the task brief to one tool-using agent. For a configured runner executable that reads a prompt on stdin:

```sh
cat "$SKILL_DIR/SKILL.md" "$TASK_BRIEF" | "$RUNNER"
```

The brief supplies the frozen task, writable work directory, editable source paths, full native test command, metric, assigned device/runtime and budget. The caller chooses the model, grants tools, enforces the time limit and owns conversation resumption. Run each independent search in a fresh work directory. The caller can also include the [gfx950 data-movement guide](gfx950-dataflow/SKILL.md) when investigating that architecture.

1. Qualify the original with the supplied full test. Keep the original task read-only. For each trial, use a fresh task copy or the task's own materialization procedure. Overlay only the declared computation files, start with an empty receipt location and use the same native invocation and device assignment. Archive the exact tested source, process exit status, native receipt, device and start/end times together.
2. Work directly on a candidate in the same conversation. Read the cases and the latest full-test results, edit the kernel, then measure. Use a targeted timing probe when it helps choose the next edit. A candidate earns a place in the ranking after it passes the full native test. For a transformed weight cache, exercise the caller's actual weight lifetime, including in-place replacement and graph replay when supported.
3. Keep the fastest qualified source under the supplied metric. For the fixed weighted-time comparison below, use the first passing full measurement of each source on each device. Compare against an original measured on that same device and runtime. Keep the incumbent, receipts and consumed budget across interruptions, and qualify the original again on a replacement device.
4. Continue improving after a target is reached while budget remains. Allow time for a final full test based on observed test cost. For an effective search budget, record the original qualification separately and charge candidate measurements to the search. Deliver the archived source of the best passing trial completed inside the budget, or the qualified original if it still leads. Record the tested source identity, comparison baseline, device, effective time and receipt paths.

## Comparing frozen case costs

`score.py` is optional. Use it when the task brief supplies a fixed-weight policy with `coefficients` by case signature and `required_gates`. For a task scored by its native aggregate, read that aggregate directly. Keep the trial directories immutable. Before scoring, check the native source binding against the archived source, the original against any supplied `original_source_hashes`, and the device and deadline against the caller's records.

```sh
python3 "$SKILL_DIR/score.py" --policy "$POLICY" --original "$S1" --candidate "$C1"
```

For independent delivery testing, freeze the elected source and run four fresh full tests on the same device in original, candidate, candidate, original order. Set the variables below to their respective `ut_result.json` paths. Each cost is the sum of case times multiplied by their frozen coefficients. Divide the sum of original costs by the sum of candidate costs. Returning the original earns 1×. Across kernels, report the geometric mean of their speedups.

```sh
python3 "$SKILL_DIR/score.py" --policy "$POLICY" --original "$S1" "$S2" --candidate "$C1" "$C2"
```
