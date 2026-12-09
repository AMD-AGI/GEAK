---
name: kernel-workflow
description: Optimize a kernel task with the upstream GEAK V4 Kernel Workflow when that method is selected.
---

# GEAK V4 Kernel Workflow

Use a checkout of [GEAK v4.3.0](https://github.com/AMD-AGI/GEAK/tree/v4.3.0) by default. Honor an explicitly requested revision and record its resolved commit. Prepare the full checkout once, with a separate writable task and output directory.

```sh
git clone --depth 1 --branch v4.3.0 https://github.com/AMD-AGI/GEAK.git "$V4_ROOT"
git -C "$V4_ROOT" rev-parse HEAD
```

Pass the absolute task directory as `args.kernel_path` and `$V4_ROOT/kernel_workflow` as `args.workflow_dir`. Invoke `kernel_workflow.js` in that directory with the Workflow tool, or use the checkout's `interface/runtime/engine/run_workflow.mjs` for the Codex CLI. Supply the caller's GPU set, optimization budget and output paths. [Supported arguments and outputs](https://github.com/AMD-AGI/GEAK/blob/v4.3.0/kernel_workflow/README.md#invocation) · [CLI invocation](https://github.com/AMD-AGI/GEAK/tree/v4.3.0#running-geak-on-the-codex-cli)

Return the candidate source, measured result, validation status and evidence paths to the caller. The upstream `budget` counts optimization directions. A GEAK-X campaign accounts for elapsed search time in its own worker.
