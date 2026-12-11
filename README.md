<h1 align="center" id="geak-v5">
  <img src="examples/images/logo.png" alt="GEAK V5" width="380">
</h1>

GEAK V5 optimizes model serving on AMD GPUs, from request scheduling to the kernels on the critical path. Given a benchmark or CI job, a coding agent can reproduce the baseline, profile the service, and tune serving policy and kernel code together. It measures throughput, interactivity, and model quality on the original workload.

**Brain**, the persistent planner in GEAK V5, directs the search from baseline to validation. It uses profiles, measured results, and any experience the task allows to choose the next experiment. Its **Plan** gives a module a question, a budget, and acceptance checks. The module returns a **Report** with findings, costs, and open questions.

![Brain sends a Plan to a selected module. The module returns a Report to Brain, which can revise the plan while other experiments continue.](examples/images/dynamic-loop.png)

## How V5 builds on V4

V5 gives Brain control over decisions that V4 coordinated through its JavaScript workflows for model serving and kernel tuning.

- **Replan as results arrive.** When an attention kernel passes its local test, Brain can start a serving comparison while other workers keep searching.
- **Move budget to promising work.** If a fresh profile shows that expert computation now dominates decode time, Brain can shift GPU time to the expert kernels.
- **Reuse proven methods.** Modules offer interchangeable implementations as Markdown skills. A kernel task can use [OOB](geakx/stages/optimize/oob/SKILL.md), [Dynamic Kernel Loop](geakx/stages/optimize/kernel-dynamic-loop/SKILL.md), or V4’s [Kernel Workflow](geakx/stages/optimize/geak-kernel-workflow/SKILL.md) with the same acceptance criteria.

## Try an InferenceX workload

[InferenceX](https://inferencex.semianalysis.com/) is SemiAnalysis’s public benchmark suite for comparing LLM inference across hardware and serving frameworks. Two key measures in its AgentX results are output throughput (tokens per second across all requests) and interactivity (tokens per second per user).

Open the [GEAK V5 skill](geakx/SKILL.md) in your coding agent and give it the CI job you want to optimize.

> Optimize this [Muse Spark AgentX workload](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/39179279826/job/117828661501) on eight MI355X GPUs. You have 48 hours to improve P90 interactivity and output throughput.

## GEAK Omni

GEAK Omni brings together the [Kernel Wiki](omni/kernelwiki/) for kernel optimization references and [custom skills](omni/README.md) for tuning specific workloads or backends. Teams maintain each skill independently and can use it directly or as part of a GEAK V5 plan.

---

[Design principles](geakx/PRINCIPLES.md) · [Contributing](CONTRIBUTING.md) · [Apache 2.0 license](LICENSE.md)
