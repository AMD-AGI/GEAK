---
name: kernel-dynamic-loop
description: Optimize a qualified kernel directly in the assigned agent session using the task's native measurements.
---

# Kernel dynamic loop

Follow [Brain](brain/SKILL.md) to edit, measure and hand back a candidate.
Use the caller's editable scope, metric, resources, guidance and stopping rule.

Select `stages.optimize.skill=kernel-dynamic-loop` in the workload scenario, with
`attempt_cap_sec` equal to `time_budget_sec` so one session works the whole task.
For a direct call, supply the same task context, native test command and handoff location.
