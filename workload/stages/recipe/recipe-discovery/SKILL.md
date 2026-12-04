---
name: recipe-discovery
description: List the environment switches and launch options the serving image's installed code already offers, against the effective recipe, and propose configuration candidates for comparison.
---

# Recipe discovery

Read the [Recipe contract](../README.md). An installed stack often ships faster paths
behind opt-in switches that a published recipe leaves off; trying them costs no kernel work.
Perform discovery directly through source searches and code reading with the available
tools, and write the findings into the invocation's output directory.

1. Resolve the effective recipe: the launch arguments and environment the server actually
   received, not only the template. Keep different server roles' settings separate. Record
   the recipe evidence and installed source roots inside the serving image (framework,
   kernel libraries, model plugins), with their image/version identities. An unavailable
   runtime value is unknown, not unset.
2. Use `rg` to search those roots for environment registries and reads (`EnvBool`, `getenv`,
   `environ` or the framework's equivalents), argument definitions (`add_argument`,
   dataclasses or CLI generators), and their consumers. Narrow the search using the model
   family, backend, architecture and hot operators Profile reported. When options are
   generated, inspect the generator and save the server launcher's `--help` from the same
   image. Include native sources where relevant; keyword matches and help text locate
   leads but do not establish what path a switch selects.
3. Read each relevant switch's definition and consumers: its installed default, what path
   it selects, for which shapes, phases or devices, and whether it changes numerics, memory
   or scheduling. Compare the effective value with that default, including unset switches
   whose defaults may already enable the path. Check the stack's release notes
   and the model's open upstream changes when the plan permits; a recipe from another
   deployment of the same model is evidence, not a result.
4. Write `candidates.json` with the inventory and its evidence as described below. Propose
   a short list in `REPORT.md`. For each proposed candidate give the exact argv/environment
   change, the operators or phases it should affect, the expected direction, and whether it
   changes numerics (quality must then be compared, not assumed) or capacity (state the
   resource change so the comparison can disclose it). Group switches that only work together.
5. Return the candidates for [system-runtime](../../applyback/system-runtime/SKILL.md) to
   apply and prove the changed path ran, then for [Evaluate](../../evaluate/README.md).
   Discovery itself claims no gain. Report a gain from configuration separately from a gain
   from changed kernels, and keep the published recipe as the reference unless the brief
   allows changing it.

In `candidates.json`, record the inspected `sources` and their identities, `recipe` evidence,
workload `hints` and a `candidates` list. Each entry records:

- `kind` (`env` or `arg`), `name` and the affected server role when applicable;
- `recipe_state` (`set`, `unset` or `unknown`), `recipe_value` and the evidence for that
  state; preserve explicit empty, zero and false values;
- the installed `default` when resolved, and `defined` / `read` source locations with
  file paths and line numbers, including the generator/consumer for generated options;
- the proposed change, applicability, expected effect, related switches and any numerical
  or capacity implications for shortlisted candidates.

State search coverage and unresolved evidence in `REPORT.md`, including recipe settings
whose consumers were not found. A switch may be read by compiled code or a dynamic name;
search the relevant native sources or record that gap before concluding it is absent.
Keep unresolved leads distinct from proposals whose source and current recipe are verified.
