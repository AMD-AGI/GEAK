---
name: monokernel
description: Turn one decoder layer of a served vLLM or SGLang model into a single persistent FlyDSL kernel launch per layer call with the GEAK V4 monokernel skills (route=direct), when a whole-layer monokernel is the selected method.
---

# GEAK V4 monokernel (scratch-to-monokernel, direct route)

Use a checkout of GEAK branch `feat/mk_skills` at the pinned commit `feat/mk_skills@<MK_SHA>` (never a moving
branch). Honor an explicitly requested revision and record its resolved commit. Prepare the checkout once, with a
separate writable eval directory outside it.

```sh
git -C "$MK_ROOT" rev-parse HEAD                                  # must equal <MK_SHA>
KUT="$MK_ROOT/e2e_workflow/knowledge/kernel_extraction_skills/kernel-ut"
LA="$MK_ROOT/kernel_workflow/layer_author"
python3 -B "$KUT/layer/mkut.py" selfcheck                         # UT judge files == signed UT manifest
python3 -B "$LA/judge/cold_verify.py" selfcheck                   # author judge == signed manifest, UT manifest accepted
python3 -B "$LA/judge/cold_verify.py" verify ut-upstream --task "$TASK"   # the frozen task is accepted (0) or not (5)
```

A failing `selfcheck` (exit 4) means the checkout is not the signed one: stop; do not repair it. `verify ut-upstream`
exit 5 means the task's `verdict/ut.json` is missing, not ok, unsigned, or made under another UT manifest: the task
must be re-verified (or re-frozen) with this checkout's kernel-ut before anything else.

## Inputs

- Either a **freeze spec** (a JSON file with at least `task_dir`, plus model path, serve flags and image, layer kind,
  TP, widths, context buckets, phases) or a **frozen layer task** whose `verdict/ut.json` is accepted by
  `verify ut-upstream`.
- One complete TP group of GPUs: `meta.required_gpus` distinct logical GPU ids. Speed stages (direct, optimize,
  final) are only judged on the task's **frozen** group (`verdict/ut.inputs.json` `env.gpu_ids`); another group is
  refused (exit 5, rule G-9).
- An optimization budget (kernel_lane directions, `budget`, default 8) and the eval dir. All output goes to
  `W = <eval_dir>/mk/<layer_kind>[_<run_tag>]/`; a work dir is bound to one task path (`W/verdict/task.json`).

## Invocation

Invoke `$LA/layer_author.js` with the Workflow tool at **top level** (it nests the unchanged V4
`kernel_workflow/kernel_lane.js` for Optimize): `args.workflow_dir=$LA`, `args.task_dir` or `args.freeze_spec`
(exactly one), `args.gpu_ids` (one TP group, `"0,1"`), optional `args.eval_dir` (default: two levels above the
task), `args.budget`, `args.start_from` / `args.stop_after` (`ut | contract | direct | optimize | handback`;
default stop `handback`), `args.exp_root`, `args.task` (free-text steer), `args.exec_prefix` (a container wrapper
prepended to every command). Without `start_from` the run resumes at the first stage whose verdict is missing, not
ok or changed; `start_from=<stage>` supersedes (moves, never deletes) that stage's and later verdicts and re-runs
them. The full argument list is `meta.whenToUse` of `layer_author.js`; `route`, `probe_*`, `stage_*`,
`kernel_path` and `mode` are refused. With the Codex CLI use `$MK_ROOT/interface/runtime/engine/run_workflow.mjs`
on the same script and arguments. Alternatively follow `$LA/SKILL.md` in one agent session.
`kernel_workflow.js mode=layer` exists for callers already inside a workflow; it runs Contract + Direct only
(`stop_after` <= `direct`, no Optimize).

Every stage ends with `$LA/judge/cold_verify.py lock <stage>` + `verify <stage>` (fresh interpreter, locked inputs).
Exit codes: `0` ok, `1` judged fail, `2` usage, `3` no_verdict (environment; re-run the same lock), `4` judge
tampered (stop), `5` inputs / upstream / environment changed (re-lock).

## Return

The workflow returns `mk.layer_author_result/1`: `label` (`ok | failed | blocked`), `stage`, `reason`, `task_dir`,
`work_dir` (= W), `verdicts`, `layer_tol`, `kernel_src_sha`, `handback` (`W/handback/`), `final_report`
(`W/final_report.md`), `judge_bugs`, `costs`. Acceptance evidence is only the verdict files
`<task>/verdict/ut.json` and `W/verdict/{contract,direct,optimize,final}.json`. A caller accepting the result checks
it itself, without recomputing a passed lock:

```sh
python3 -B "$LA/judge/cold_verify.py" verify final --work "$W" --check-only   # 0 = final.json ok and still bound to its lock
```

`final.json` `accepted_from` (`optimize` or `direct`) names the judged kernel tree:
`W/<accepted_from>/installed/kernel_src/`. `W/handback/` is the serving delivery (kernel_src with the delivery
locator rewrite, `support.json`, `init.py`). Report the run's cost (agent time, GPU minutes per stage).

Status words (do not merge them): `ok` (verdict ok), `failed` (a verdict ok=false after the allowed fix rounds),
`blocked` (a precondition missing, e.g. the task's hook implements no probe sequences for a declared phase, or the
layer could not be frozen). A judge defect is reported as `JUDGE_BUG: <file>:<line> <what>`; it is never patched by
the caller or the agent.
