---
name: kernelwiki-lookup
description: Look up a kernel question in the lean KernelWiki and return a revision-pinned card or page with a falsifiable experiment.
---

# KernelWiki lookup

Use this [Research implementation](../README.md) for a concrete decision about a kernel. Open a private checkout in this module call's output directory, outside the qualified task. Set `LOOKUP` to this implementation's directory and `CALL_DIR` to the module call's output directory.

```bash
bash "$LOOKUP/lookup.sh" "$CALL_DIR/wiki" "split-k"
```

The [source defaults](source.conf) select the current `agent/kernel-level-lean` branch of `yueliu14/KernelWiki`, including the persistent-monokernel guide added in `8fbbbde`. Each new lookup sees published lessons. To reproduce a fixed experiment, pass `KERNELWIKI_REVISION=<commit>` to the helper. Pass `KERNELWIKI_REPO` and `KERNELWIKI_BRANCH` on the invocation for a configured mirror or topic branch. A local mirror must be visible to the worker. The lookup needs Git and read access to that source.

The helper prints the resolved revision, router and pages containing the optional literal query. Follow `AGENTS.md` to the operator or method page. For whole-layer persistent kernels with peer communication, follow its monokernel route. Read the relevant card's applicability, limits and evidence. If the search misses, use the router or `git grep` in this checkout for another term.

In the attempt report, cite the revision and `page#card-id` (or page heading), the matching hardware/shape/backend, the hypothesis and the measurement that could refute it. Distinguish upstream reports from results on this task. An empty match is a research finding; an inaccessible source is a lookup failure. [Evidence search](../evidence-search/SKILL.md) remains available for unresolved questions.
