# Run a workload campaign

1. Give your agent `geakx/SKILL.md`, the benchmark or CI job and a separate run directory. State the reference deployment, workload, permitted changes, resources, quality checks and time budget.
2. Let Brain select and revisit modules. For a fused kernel, a passing UT supplies a working implementation. Brain compares its absolute time with the deployment and permitted alternatives before assigning a long search. To request a specific kernel method, name it in the task or set `stages.optimize.skill` in the scenario. Choices are `oob` (default), `kernel-dynamic-loop` and `geak-kernel-workflow`.
3. Read the campaign's `REPORT.md` and timeline for the decisions, measured outcomes and evidence. A verified kernel candidate still needs a matched serving comparison to establish a workload gain.

For a configured sequential run, inspect the resolved plan first and then run the selected stages.

```bash
python3 geakx/run.py --config "$CFG" --dry-run
python3 geakx/run.py --config "$CFG" all
```

The agent entry point uses the dynamic loop. The Python driver follows the explicit stage order in the config.

## Select an independent skill

A standalone expert task can start at `omni/<skill>/SKILL.md`. Selecting Kernel Workflow in a GEAK V5 plan uses the same Omni instructions, including the upstream version and checkout setup. [Kernel Workflow](https://github.com/AMD-AGI/GEAK/blob/geak-x-preview/omni/kernel-workflow/SKILL.md) · [Runner contract](https://github.com/AMD-AGI/GEAK/blob/geak-x-preview/geakx/runners/CONTRACT.md)
