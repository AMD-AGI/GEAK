# Kernel optimization through modular experiments

Start with [SKILL.md](SKILL.md), then follow [Brain](brain/SKILL.md). As in workload,
the persistent controller chooses a question, a module and then an implementation;
each report can change the next plan while independent work continues.
Read [PRINCIPLES.md](PRINCIPLES.md) before changing this tree.

## Modules

This is a discovery table, not an execution order. Each module's `README.md` owns its
input/output and acceptance contract. Implementation skills describe how to perform it.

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

Add another method at `stages/<module>/<implementation>/SKILL.md`, following the module
contract and [shared call contract](stages/CONTRACT.md). Select its path in the plan;
the controller needs no code change or registry. Changing a method does not change
what counts as passing.

`SKILL.md` is the entry, `brain/` owns planning and `stages/` owns capabilities and
their implementations. The [starting route](brain/SKILL.md#starting-route-and-continuation)
remains available; it is not a mandatory pass through every module.
The root `prompt.sh` and `measure.sh` adapt this method to workload's existing worker.
The parent [Optimize contract](../README.md) still owns dispatch, KEEP and cold
verification. Tests under `tests/` exercise these adapters without GPUs or agent calls.

## Measurement traps and ledger

Workers read these before choosing a direction. They are advice; the native score decides.
- Under CUDA/HIP graph replay, host-side savings are worth nothing. Judge host work by the
  replay timing, and check the task's declared decode regime against the deployed one before
  accepting a launch-overhead win.
- A win that the native task does not show usually means a different regime (warm vs flushed
  cache, eager vs graph, autotune keyed without the shape). Two candidates scoring exactly
  equal usually mean the edited code is not the code that runs (second copy of a module, stale
  build). Check before calling either a result or a dead end.
- A score inside the task's A/A noise band is a tie: record it, do not ship it alone, and
  consider stacking it with another change. A numerics change (lower precision inputs) needs a
  quality check beyond the task's replay tolerance before it is delivered.
- Keep a ledger of every experiment, failures included: id, parent, score, status and the
  reason. Read it before a new attempt so an exhausted direction is not re-proved; a task whose
  remaining lever the frozen contract forbids (for example the tile or split-K the identity gate
  freezes) is reported to Brain as needing requalification instead of consuming attempts.
- For each edit, state which served shapes and weights reach it (a branch gated on a batch size,
  dtype or layer type the workload never produces is dead code), and report each served branch's
  speedup, not only the weighted aggregate: a branch can regress while the aggregate improves.
