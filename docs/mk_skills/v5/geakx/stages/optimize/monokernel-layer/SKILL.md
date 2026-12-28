---
name: monokernel-layer
description: Hand a qualified whole-layer task to the external GEAK V4 monokernel skill and return its judged kernel for native verification.
---

# Monokernel adapter

Follow [monokernel in GEAK Omni](../../../../omni/monokernel/SKILL.md) for the implementation, version and
invocation. Before launching the [Optimize scheduler](../README.md#dispatch-and-recovery), set
`MK_ROOT="$WORK_ROOT/tools/geak-mk"`, create its parent directory and prepare the checkout as described there; an
existing checkout can be linked at that location. Make its real directory visible at the same absolute path to
container workers.

Use this directory as the scheduler's skill root. `prompt.sh` passes the qualified layer task, its TP group
(`GPU_IDS`, as wide as `meta.required_gpus`), the attempt budget and the prior handoff. The layer author's work dir
is `$RUN_DIR/mk/<layer_kind>/` (`eval_dir = $RUN_DIR`, the kernel's run root), so verdicts persist across attempts
and a cut attempt resumes from them. While `W/verdict/final.json` is missing or not ok the run resumes from verdict
files (no `start_from`); once it is ok, the next attempt runs a new Optimize round (`start_from=optimize`).

Dispatch constraints of the layer task:

- **GPU group.** Speed verdicts are judged only on the task's frozen group (`verdict/ut.inputs.json` `env.gpu_ids`,
  rule G-9). `prompt.sh` refuses (exit 2, the task becomes `blocked`) when `GPU_IDS` differs; give the task a slot
  whose logical ids equal its frozen group.
- **Attempt cap.** One layer stage takes hours (Direct agent turns default to 120 min, agent timeout 4 h). Set
  `--attempt-cap` to cover at least one full stage and `--measure-timeout` from a measured full `unittest.py` run
  (correctness on every rank, then timing).

Apply a candidate to the task working copy only after

```sh
python3 -B "$MK_ROOT/kernel_workflow/layer_author/judge/cold_verify.py" verify final --work "$RUN_DIR/mk/<kind>" --check-only
```

exits 0, and only the judged tree `W/<accepted_from>/installed/kernel_src/` (from `final.json`), replacing
`$TASK_DIR/kernel_src/` with `"$GEAK_ROOT/geakx/engine/campaign/source_tree.py" copy`. The shared `measure.sh` reads
correctness and speed only; it does not check one launch per layer, resources or the probe — the final verdict does.
The shared worker and native task reader own measurement, KEEP/revert, recovery and credit.
