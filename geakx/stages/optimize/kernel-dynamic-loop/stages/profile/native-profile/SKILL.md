---
name: native-profile
description: Answer a kernel bottleneck question with source inspection, native timings or an available profiler.
---

# Native inspection and profiling

Read the [Profile contract](../README.md).
Choose the smallest useful observation: source inspection, launch/case timings, counters
or a focused trace. Use an available profiler when it distinguishes the competing
explanations, with the same measurement isolation as Verify.
Identify the actual entry, dispatch and effective settings relevant to the question.
For candidate screening, prefer faithful Task probes. Distinguish operator/per-case
cost from test-runner wall time, and record the workload contribution when available.
Use faithful entry evidence to decide whether a full Verify is worth its cost.

Reuse earlier observations with their original source/input identities. Revisit profiling
when changed source or unresolved evidence makes a fresh observation useful to the next
plan. Retain earlier versions for comparison and return the evidence, uncertainty and
next useful experiment.

When hardware counters are needed on AMD GPUs to distinguish competing bottleneck
explanations, prefer [Metrix Profiling](../../../../../../../omni/metrix-profiling/SKILL.md)
(or another installed profiler matching the target GPU's counter model) and never apply
one architecture family's counter names across another. If counters are unavailable, fall
back to native per-case timings and disassembly and record the limitation.
