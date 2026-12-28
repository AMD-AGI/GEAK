<h1 align="center" id="geak-v5">
  <img src="examples/images/logo.png" alt="GEAK V5" width="450">
</h1>

GEAK V5 optimizes LLM serving on AMD Instinct™ GPUs, from request scheduling to the kernels on the critical path. Give a coding agent a benchmark or CI job; GEAK reproduces the baseline, profiles the service, and tunes serving policy and kernel code together, measuring throughput, interactivity and model quality on the original workload.

> [!NOTE]
> GEAK V4 is used and maintained on the [`GEAK_v4`](https://github.com/AMD-AGI/GEAK/tree/GEAK_v4) branch. Open V4 pull requests against that branch.

## Why V5

Agentic inference is judged on a curve, not a point. Benchmarks such as InferenceX AgentX replay multi-turn agent sessions across many concurrency levels and plot P90 interactivity against throughput per GPU. Each region of that Pareto frontier has different bottlenecks: one request's decode step at low concurrency, MoE and attention mix in the middle, cache capacity and large GEMMs at the high end. A fixed optimization pipeline cannot cover that space, so GEAK V5 plans its own route.

## How it works

**Brain** is the persistent planner. It drives a **dynamic loop**: Brain → Plan → Module → Report → Brain. A **Plan** gives a module a question, a budget and acceptance checks; the module returns a **Report** with measured results, costs and open questions. Brain replans as each report arrives while other experiments keep running.

![Brain sends a Plan to a selected module. The module returns a Report to Brain, which can revise the plan while other experiments continue.](examples/images/dynamic-loop.png)

- **Decide the route at runtime.** Brain moves GPU time to whatever the latest profile shows is limiting, and branches from a better parent when a candidate regresses.
- **Separate what from how.** Each [module](geakx/stages/CONTRACT.md) (Setup, Baseline, Profile, UT, Roofline, Optimize, Apply back, Evaluate, Report) is a contract with its own acceptance criterion. The method behind it is a Markdown skill, so methods can be improved or swapped without changing the verdict.
- **One loop at every scale.** The same loop optimizes a serving deployment against its end-to-end benchmark and a single kernel against its native tests. A kernel task can use [Dynamic Kernel Loop](geakx/stages/optimize/kernel-dynamic-loop/SKILL.md), V4's [Kernel Workflow](geakx/stages/optimize/geak-kernel-workflow/SKILL.md), or a direct coding agent ([OOB](geakx/stages/optimize/oob/SKILL.md)) under the same checks.
- **Asynchronous by default.** Kernel searches run on every available GPU; costly serving evaluations are reserved for candidates worth a full run.
- **Evolved through recursive self-improvement.** Starting from a minimal seed, the loop was refined from historical campaigns. A revision is kept only if it wins at equal budget on held-out workloads and kernels, and it must express transferable logic rather than a rule tied to one model or shape.

## Quick start

[InferenceX](https://inferencex.semianalysis.com/) is SemiAnalysis's public benchmark suite for comparing LLM inference across hardware and serving frameworks. Its AgentX results report P90 interactivity (tokens per second per user) and throughput.

Open the [GEAK V5 skill](geakx/SKILL.md) in your coding agent and describe the target.

**Optimize one operating point**

> Optimize this [Muse Spark AgentX workload](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/39179279826/job/117828661501) on eight MI355X GPUs. You have 48 hours to improve P90 interactivity and output throughput.

**Optimize a whole curve**

> Optimize the [Amazon Ergo AgentX curve](https://inferencex.semianalysis.com/infx/inference/amazon-ergo). Aim to beat the published B300 results at every point on the curve. Use two 8-GPU nodes and reuse existing results. You have 96 hours; deliver the optimized curve.

## Running inside another host

Arbor and Hyperloom can run GEAK as one component of a larger campaign. The [interface](interface/geak_usage.md) describes the config, the snapshots it returns and the two bindings.

## GEAK Omni

GEAK Omni brings together the [Kernel Wiki](omni/kernelwiki/) for kernel optimization references and [custom skills](omni/README.md) for tuning specific workloads or backends. Teams maintain each skill independently and can use it directly or as part of a GEAK V5 plan.

---

[Design principles](geakx/PRINCIPLES.md) · [Contributing](CONTRIBUTING.md) · [Apache 2.0 license](LICENSE.md) · [GEAK V4: From Faster Kernels to Faster Workloads](https://www.amd.com/en/developer/resources/technical-articles/2026/geak-v4.html)
