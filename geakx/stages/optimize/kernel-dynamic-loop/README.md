# Kernel dynamic loop

The [entry skill](SKILL.md) gives the current agent a kernel task. [Brain](brain/SKILL.md)
edits candidates directly and uses native measurements to choose the next change.
The workload worker passes the attempt context through `prompt.sh` and runs its
shared native measurement through `measure.sh`. The [Optimize contract](../README.md)
owns acceptance, accounting and cold verification.

## Optional caller inputs

The prompt gives a UTC deadline based on `ATTEMPT_CAP` and, when available, the
time left in `TARGET` after credited work. Set `--attempt-cap` to `--target`: one
session works the task, a new one resumes from the handoff only if it ends early,
and the worker ends the task when a session writes `RUN_DIR/STOP`.

For parallel lanes (for example one per agent runner), start one scheduler per
lane with its own task copy, work root and GPUs, and name the other lanes'
`<work root>/runs/<task>` directories in `EXTRA_STEER`; sessions can then start
from or merge their snapshots and rejected candidates. Cold-verify each lane's
best source and deliver the highest.

`KERNEL_FEEDBACK_COMMAND` names an executable that prints feedback for the
selected source at dispatch. A caller can instead provide text in
`KERNEL_FEEDBACK_FILE`. `KERNEL_NATIVE_MEASUREMENT` can supply an executable
implementing the [native measurement contract](../README.md#the-promptsh-interface).
`KERNEL_NATIVE_SCORE_ADAPTER` reads a passing native summary on stdin and
prints the same fields with the caller's score. Native failures pass through.

## Modules

Use these capabilities when requested by the plan or when they answer a specific
question. Each module's `README.md` owns its input, output and acceptance contract.

| Module | Responsibility | Initial implementation |
| --- | --- | --- |
| [Setup / Benchmark](stages/setup/README.md) | Establish usable task and measurement inputs | [Task inspection](stages/setup/task-inspect/SKILL.md) |
| [Task](stages/task/README.md) | Derive cheaper probes from a supplied task | [Native UT slice](stages/task/native-slice/SKILL.md) |
| [Profile](stages/profile/README.md) | Resolve a bottleneck question | [Native inspection and profiling](stages/profile/native-profile/SKILL.md) |
| [Research](stages/research/README.md) | Find applicable prior evidence or approaches | [Evidence search](stages/research/evidence-search/SKILL.md) |
| [Optimize](stages/optimize/README.md) | Produce an isolated candidate | [Native coding](stages/optimize/native-coding/SKILL.md) |
| [Verify](stages/verify/README.md) | Establish candidate validity and measured performance | [Frozen native UT](stages/verify/frozen-ut/SKILL.md) |
| [Integrate](stages/integrate/README.md) | Test a combination of candidate changes | [Source merge](stages/integrate/source-merge/SKILL.md) |
| [Learn](stages/learn/README.md) | Retain a useful, evidence-linked lesson | [Local note](stages/learn/local-note/SKILL.md) |
| [Deliver](stages/deliver/README.md) | Hand source and evidence back to the parent | [Source handoff](stages/deliver/source-handoff/SKILL.md) |

Select an implementation by path under the [module call contract](stages/CONTRACT.md).
See the [design principles](PRINCIPLES.md) when changing this method.
