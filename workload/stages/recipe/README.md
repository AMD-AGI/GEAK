# Recipe

Find configuration candidates already available in the deployed stack under the
[invocation contract](../CONTRACT.md#direct-module-calls).

**Input:** the effective serving recipe (launch arguments and environment), the installed
framework/library source roots of the serving image, and the workload's hot operators or
model/backend hints when known.
**Output:** `candidates.json` -- environment switches and launch options the installed code
reads, where each is defined and referenced, and the recipe's current value -- plus
`REPORT.md` naming the candidates proposed for comparison and why.
**Acceptance:** every proposed candidate is traced to installed source and to the recipe's
actual value; unset and set switches stay distinct. Discovery claims no effect and no gain:
a candidate is a configuration for [Apply back](../applyback/system-runtime/SKILL.md) and
[Evaluate](../evaluate/README.md), compared under the brief's quality criteria.

Implementation: [recipe-discovery](recipe-discovery/SKILL.md).
