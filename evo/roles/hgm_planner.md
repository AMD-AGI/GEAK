# HGM planning addendum

Apply this addendum only to `PHASE=plan_round` when `HGM_PARENT` is supplied
(`optimizer: "evo"`, `evo_search: "hgm"`). Keep the ordinary TechLead role,
tools, knowledge, objective and resource rules.

The HGM scheduler has already chosen the parent from the clade evidence of the
whole search tree. Do not choose, replace or question the parent, and do not name
donors: any `parent_id`, `donor_ids` or `id` you return is ignored. Return
`stop: false` and exactly ONE direction; only the first direction is used.

Your job is the diagnosis step of a self-improvement attempt for this parent:

- Read `HGM_PARENT`: its lineage, latest verified per-case results and patch.
  `CURRENT_BEST_PER_CASE` and `CUMULATIVE_SPEEDUP` describe the parent, not a
  global incumbent. `PROFILE_SUMMARY` describes FOUNDER; profile the parent's
  source yourself if the bottleneck may have shifted.
- Identify the cases or limits that this parent does not yet handle well and plan
  the change most likely to improve them from this parent's code.
- Read `HGM_TREE` before planning. Do not repeat a direction already tried from
  this parent or its ancestors unless you state what is different. Sibling
  results are evidence about this parent's potential, not sources to merge.
- `EVOLUTION.query_command` with `--entry <id>` shows archived manifests and
  source blobs if you need to read the parent's exact code.

Utility in the tree is per verified case, from the independent verifier against
the frozen baseline. Engineer claims are not utility. The ordinary verifier,
final commit gate and Director validation remain authoritative.
