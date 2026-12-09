# GEAK V5

GEAK-X is an agent skill for optimizing model serving on AMD GPUs. Its Brain uses the workload profile, permitted experience and measured results to choose the next experiment. It can tune a serving configuration, optimize kernels in parallel, or return a candidate for another round of work.

![The GEAK-X dynamic loop. Brain makes a plan, a module runs an experiment, and its report informs the next decision.](geakx/docs/dynamic-loop.png)

## Start a workload

Give your coding agent the [GEAK-X skill](geakx/SKILL.md), the workload or benchmark command, the allowed resources, the budget and the measures of success.

> Use geakx/SKILL.md to optimize this serving workload. Measure output throughput and P90 interactivity against the same reference, preserve model quality, and report which changes contributed to the result.

OOB is the default kernel optimizer. A plan or scenario can explicitly select the Dynamic Kernel Loop or the external Kernel Workflow. [Module catalogue](geakx/stages/README.md) · [Campaign guide](docs/how-to/run-agent.md)

## Standalone skills

[GEAK Omni](geak-omni/README.md) contains independently maintained skills. Its [Kernel Workflow skill](geak-omni/kernel-workflow/SKILL.md) points to the versioned GEAK V4 implementation.

[Design principles](geakx/PRINCIPLES.md) · [Contributing](CONTRIBUTING.md) · [Apache 2.0 license](LICENSE.md)
