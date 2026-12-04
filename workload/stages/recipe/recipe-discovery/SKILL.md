---
name: recipe-discovery
description: List the environment switches and launch options the serving image's installed code already offers, against the effective recipe, and propose configuration candidates for comparison.
---

# Recipe discovery

Read the [Recipe contract](../README.md). An installed stack often ships faster paths
behind opt-in switches that a published recipe leaves off; trying them costs no kernel work.

1. Resolve the effective recipe: the launch arguments and environment the server actually
   received, not only the template. Resolve the installed source roots inside the serving
   image (framework, kernel libraries, model plugins), at the versions that run. Save the
   server launcher's `--help` from that image: frameworks that generate options from
   dataclasses declare none that a source scan can see.
2. Scan them with [discover.py](discover.py) (stdlib, CPU only, static):
   `python3 -I discover.py --source ROOT [--source ROOT ...] --help-text HELP --recipe RECIPE --hint KEYWORD ... -o OUT`.
   Use hints from the workload: model family, backend and architecture names, and the hot
   operators Profile reported. The scan finds names only; it does not know what a switch does.
3. Read the code around each high-ranked unset switch and each recipe value that differs
   from the installed default: what path it selects, for which shapes, phases or devices,
   and whether it changes numerics, memory or scheduling. Check the stack's release notes
   and the model's open upstream changes when the plan permits; a recipe from another
   deployment of the same model is evidence, not a result.
4. Propose a short list in `REPORT.md`. For each candidate give the exact argv/environment
   change, the operators or phases it should affect, the expected direction, and whether it
   changes numerics (quality must then be compared, not assumed) or capacity (state the
   resource change so the comparison can disclose it). Group switches that only work together.
5. Hand candidates to [system-runtime](../../applyback/system-runtime/SKILL.md) to apply and
   prove the changed path ran, then to [Evaluate](../../evaluate/README.md). Report a gain
   from configuration separately from a gain from changed kernels, and keep the published
   recipe as the reference unless the brief allows changing it.

A switch the scan cannot find may be read by compiled code or a dynamic name; search the
native sources or ask the owner before concluding it is absent. Switches set in the recipe
but not read by the scanned sources are listed for the same reason.
