# Kernel dynamic loop

The [entry skill](SKILL.md) gives the current agent a kernel task. [Brain](brain/SKILL.md)
edits candidates directly and uses native measurements to choose the next change.
The workload worker passes the attempt context through `prompt.sh` and runs its
shared native measurement through `measure.sh`. The [Optimize contract](../README.md)
owns acceptance, accounting and cold verification.

## Modules

Use these capabilities when requested by the plan or when they answer a specific
question. Each module's `README.md` owns its input, output and acceptance contract.

| Module | Responsibility | Implementations |
| --- | --- | --- |
| [Setup / Benchmark](stages/setup/README.md) | Establish usable task and measurement inputs | [Task inspection](stages/setup/task-inspect/SKILL.md) |
| [Task](stages/task/README.md) | Derive cheaper probes from a supplied task | [Native UT slice](stages/task/native-slice/SKILL.md) |
| [Profile](stages/profile/README.md) | Resolve a bottleneck question | [Native inspection and profiling](stages/profile/native-profile/SKILL.md) |
| [Research](stages/research/README.md) | Find applicable prior evidence or approaches | [Evidence search](stages/research/evidence-search/SKILL.md), [KernelWiki lookup](stages/research/kernelwiki-lookup/SKILL.md) |
| [Optimize](stages/optimize/README.md) | Produce an isolated candidate | [Native coding](stages/optimize/native-coding/SKILL.md) |
| [Verify](stages/verify/README.md) | Establish candidate validity and measured performance | [Frozen native UT](stages/verify/frozen-ut/SKILL.md) |
| [Integrate](stages/integrate/README.md) | Test a combination of candidate changes | [Source merge](stages/integrate/source-merge/SKILL.md) |
| [Learn](stages/learn/README.md) | Retain a useful, evidence-linked lesson | [Local note](stages/learn/local-note/SKILL.md), [KernelWiki update](stages/learn/kernelwiki-update/SKILL.md) |
| [Deliver](stages/deliver/README.md) | Hand source and evidence back to the parent | [Source handoff](stages/deliver/source-handoff/SKILL.md) |

Lookup and Update share the lean Wiki on `agent/kernel-level-lean`. Brain can choose either implementation independently. A new lookup reads the shared branch tip. For a controlled campaign, supply the read commit and the permitted write destination in the call context (or the scheduler's existing `EXTRA_STEER`). Use a separate write branch when concurrent experiments need isolation. The worker needs read access for Lookup and push access to that branch for Update.

Select an implementation by path under the [module call contract](stages/CONTRACT.md).
See the [design principles](PRINCIPLES.md) when changing this method.
