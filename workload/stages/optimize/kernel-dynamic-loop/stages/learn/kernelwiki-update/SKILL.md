---
name: kernelwiki-update
description: Record a transferable measured finding, limitation or negative result on the configured lean KernelWiki branch and return its published revision.
---

# KernelWiki update

Use this [Learn implementation](../README.md) when another task could act on a finding. Keep attempt-specific continuation state in [local-note](../local-note/SKILL.md). A useful negative result can qualify for the Wiki even when the worker rejects the candidate.

1. Start from the evidence. Identify the tested source and reference, hardware, shapes/dtypes, correctness gate, timing protocol and result. State what the comparison establishes, where it applies and a decisive follow-up test. Preserve a shareable receipt or measurement summary that another agent can inspect. An interrupted run supports a note about the interruption.
2. Open a fresh checkout of the **authorized write branch** with the [lookup helper](../../research/kernelwiki-lookup/lookup.sh) and a relevant search term. Omit the read pin for this checkout (`unset KERNELWIKI_REVISION` in the write shell). The branch must exist on the configured Git remote. Use the worker’s Git credentials. In a pinned experiment, the lookup stays on the original commit even after a successful publication.
3. Look up the prior card ID or page. Extend its scope or add a counterexample when it answers the same question. For a new card, choose a unique stable ID and follow a neighboring card's schema. Edit the owning `corpus/decisions.yaml`, run `python3 tools/agent/build_cards.py` from the Wiki root and include the generated page changes. The canonical corpus lives on Wiki main; carry source YAML changes upstream before re-deriving lean. A measured case or cross-operator method can instead live on its own English Markdown page, linked from the operator overview or router. Preserve the Wiki's distinction between source observations, reported outcomes and independent measurements.
4. Inspect the diff and commit the intended Wiki files in that checkout using the configured author identity. The lean validator requires Python and PyYAML. Set `UPDATE` to this implementation’s directory and publish the commit.

```bash
bash "$UPDATE/publish.sh" "$CALL_DIR/wiki"
```

The helper validates the committed tree with KernelWiki's own checks and fast-forwards the checkout's tracked branch on `origin`. On a competing update, fetch the new tip, reconcile the source, regenerate cards and retry. If publication is unavailable, retain the local commit and report its pending status. Retrying an already-published revision is safe.

Return the branch, published revision, page and stable card ID or heading, with the supporting receipt. The worker's native verification and KEEP decision remain authoritative for the kernel candidate.
