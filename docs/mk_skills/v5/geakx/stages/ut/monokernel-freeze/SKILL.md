---
name: monokernel-freeze
description: Freeze one decoder layer kind of a served model into a qualified whole-layer UT task with the GEAK V4 kernel-ut layer path.
---

# Monokernel freeze

Follow [monokernel in GEAK Omni](../../../../omni/monokernel/SKILL.md). Call `layer_author.js` with
`args.freeze_spec` (a JSON file naming at least `task_dir`), `args.gpu_ids` (one TP group) and `stop_after=ut`, or
follow `kernel-ut/SKILL.md` §5 and `kernel-ut/references/layer-ut.md` in one session and run the judge yourself:

```sh
MKUT="python3 -B $MK_ROOT/e2e_workflow/knowledge/kernel_extraction_skills/kernel-ut/layer/mkut.py"
$MKUT lock ut   --task <task> --gpu-ids <ids>
$MKUT verify ut --task <task> --gpu-ids <ids>
```

Return the task dir and `verdict/ut.json`; a task without an ok verdict is not qualified. `meta.required_gpus` is
the TP group width the Optimize slot must assign, and the group used for `verify ut` (`verdict/ut.inputs.json`
`env.gpu_ids`) is the group every later speed verdict runs on. The task declares one editable leaf
(`meta.candidate_bind.file = kernel_src/mk_adapter.py`); the Optimize worker accepts edits to declared leaves only,
and a monokernel adds files to `kernel_src/` — decide the declaration before Optimize (integration README,
OPEN-V5-2). The layer task's runtime CLI accepts `--validation-mode correctness|performance` (or no flag), not
`--reuse`.
