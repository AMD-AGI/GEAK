# GEAK V5 integration drafts for the skills-based monokernel (final)

These files are **drafts for the GEAK V5 repository** (`geak-x`). V5 maintainers copy them to the same relative
paths in the V5 repo; nothing here is used by this branch at run time. They pin this branch as
`feat/mk_skills@<MK_SHA>` (placeholder left on purpose; the e2e session fills in the commit at the end).

Checked against: this branch's implemented module (`kernel_workflow/layer_author/`, kernel-ut `layer/`) and V5
`upstream/geak-x-preview` @ `780f5752`. Source drafts: `$S/design/S1d_detailed/30_integration/`.

| file (this dir) | V5 path | what |
|---|---|---|
| `omni/monokernel/SKILL.md` | `omni/monokernel/SKILL.md` | Omni method page: pinned checkout, selfchecks, `layer_author.js` invocation, exit codes, return object, acceptance check |
| `geakx/stages/optimize/monokernel-layer/SKILL.md` | same | Optimize adapter skill (skill root of the scheduler) |
| `geakx/stages/optimize/monokernel-layer/prompt.sh` | same | worker `prompt.sh` hook (V5 `stages/optimize/README.md` §"The `prompt.sh` interface") |
| `geakx/stages/optimize/monokernel-layer/measure.sh` | same | delegates to the shared reader `stages/optimize/measure.sh` |
| `geakx/stages/ut/monokernel-freeze/SKILL.md` | same (optional) | UT-slot skill: freeze one layer kind with the kernel-ut layer path |
| `tests/test_measure_line_contract.py` | — (stays here) | CPU test: layer-task output lines vs V5's reader regexes, V5 `measure.sh` end to end, `prompt.sh` smoke |

Also add `- [Monokernel](monokernel/SKILL.md) builds a whole-layer persistent monokernel with the GEAK V4 monokernel
skills.` to V5 `omni/README.md`, and a row `| [monokernel-layer](monokernel-layer/SKILL.md) | ... |` to the
Implementations table of V5 `stages/optimize/README.md`.

Run the test: `PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest -q -p no:cacheprovider docs/mk_skills/v5/tests`
(needs pytest; the V5 parts skip when the `upstream/geak-x-preview` ref is absent).

## Measure-line contract (checked)

| side | where | text |
|---|---|---|
| V5 reader, speed | `upstream/geak-x-preview:geakx/stages/optimize/measure.sh:46` | `sp="$(grep -oE 'GEAK_GEOMEAN_SPEEDUP [^[:space:]]+' "$RUN/.measure.log" \| tail -1 \| awk '{print $2}')"` |
| V5 reader, correctness | `upstream/geak-x-preview:geakx/stages/optimize/measure.sh:47` | `ok=0; grep -q '^CORRECTNESS: PASS' "$RUN/.measure.log" && ok=1` |
| V5 reader, gates | same file `:34`, `:41-44`, `:211-223` | runs `run_task_entry.py "$TASK_DIR" unittest.py` with **no flags**; native rc != 0 → `STATUS=0`; speedup must be a finite positive float |
| branch, correctness | `e2e_workflow/knowledge/kernel_extraction_skills/kernel-ut/layer/judge/rank_exec.py:2268` | `print(f"CORRECTNESS: {'PASS' if ok else 'FAIL'}")` (FAIL → exit 1 at :2270) |
| branch, speed | same file `:2291` | `print(f"GEAK_GEOMEAN_SPEEDUP {gm}")` (space form; `GEAK_WEIGHTED_SPEEDUP <x>` follows when `meta.workload`) |
| branch, path to it | `kernel-ut/layer/mkut.py:328,330`; `layer/task_template/unittest.py:12-17` | mkut vendors `judge/rank_exec.py` as `<task>/mk_ut/rank_exec.py` and installs the launcher, which calls `rank_exec.main(task, argv)`; a bare run = correctness + timing (`rank_exec.py:2164-2187`) |

Result: **the formats match.** `test_measure_line_contract.py` runs `rank_exec.main()` unchanged (GPU legs stubbed as
in `kernel-ut/layer/tests/test_rank_exec.py::_wire`), applies V5's two patterns (verbatim with the real `grep`, and
in Python), and runs V5's own `measure.sh` + `run_task_entry.py` (from the git ref) on the fake task, directly and
through `monokernel-layer/measure.sh`: `STATUS=1 SPEEDUP=1.25 CLEAN= SINGLE=0` on PASS,
`STATUS=0 SPEEDUP= CLEAN= SINGLE=0` on FAIL (native rc 1). No print change is needed.

## Changes relative to the design drafts

| file | change | evidence |
|---|---|---|
| omni SKILL | pin written as `feat/mk_skills@<MK_SHA>` | task statement (placeholder kept) |
| omni SKILL | + `cold_verify.py verify ut-upstream --task` in the preparation block; exit 5 meaning | `kernel_workflow/layer_author/judge/cold_verify.py:1005-1013`, `:284-321` |
| omni SKILL | freeze spec = a JSON file that must name `task_dir`; exactly one of task_dir / freeze_spec | `kernel_workflow/layer_author/layer_author.js:97`, `:262-265` |
| omni SKILL | GPU group must be the task's frozen group (G-9) — speed stages refused otherwise (exit 5) | `cold_verify.py:331-333`, `:512-514` |
| omni SKILL | work dir `W = <eval_dir>/mk/<kind>[_<run_tag>]`, eval_dir default two levels above the task, W bound to one task path | `layer_author.js:244`, `:267`; `cold_verify.py:507-510` |
| omni SKILL | arg list completed: `exp_root`, `task`, `exec_prefix`, default `budget` 8, default stop `handback`; refused args named; resume vs `start_from` (supersede) | `layer_author.js:8-14`, `:30-36`, `:70-72`, `:268-285`; DESIGN_DELTAS M2-L1, M2-L4 |
| omni SKILL | `mode=layer` = Contract + Direct, `stop_after <= direct` (design's "handback from the direct seed" not offered) | `layer_author.js:71`; `kernel_workflow/kernel_workflow.js:109-110`; DESIGN_DELTAS M2-L2 |
| omni SKILL | + cold_verify exit codes 0/1/2/3/4/5 | `cold_verify.py:6-7`, `:40` |
| omni SKILL | return = `mk.layer_author_result/1` fields; acceptance check is `verify final --work W --check-only` (a plain `verify final` on a judged lock does not recompute: `ALREADY_PASSED` / `ALREADY_JUDGED`) | `layer_author.js:513-518`; `cold_verify.py:631-637`, `:699-716`, `:962` |
| omni SKILL | judged tree = `W/<accepted_from>/installed/kernel_src`; `W/handback/` is the delivery-rewritten copy | `layer-optimize/tools/pack_handback.py:193-204`, `:261-268`; `judge/handback_check.py:2077` |
| adapter SKILL | eval_dir = `$RUN_DIR` (kernel run root), so `W = $RUN_DIR/mk/<kind>` (design: `<eval>/mk/<kind>` from `TASK_DIR/../..`, which in V5 is shared by all tasks and moves with the working copy) | V5 `geakx/stages/optimize/README.md:168`, `geakx/engine/campaign/worker.sh:59`, `:356`; `cold_verify.py:507-510` |
| adapter SKILL | start rule: resume (no `start_from`) until `final.json` ok, then `start_from=optimize` (design: `contract` when direct not ok — that would supersede a passed contract every attempt) | `layer_author.js:268-285` |
| adapter SKILL | + dispatch constraints: frozen GPU group (G-9), attempt cap / measure timeout for hour-long stages | `cold_verify.py:512-514`; `layer_author.js:77`, `:86`; V5 `worker.sh:35` (default cap 1500 s), `:57` |
| adapter SKILL | apply rule: `--check-only` exit 0, then `source_tree.py copy` of the judged tree into `$TASK_DIR/kernel_src` | V5 `geakx/engine/campaign/source_tree.py:106-124`; `pack_handback.py:193-204` |
| prompt.sh | `RUN_DIR` required; `KERNEL_SRC_ALL` read; `WORKLOAD_SCRIPTS` default as in geak-kernel-workflow | V5 `stages/optimize/README.md:158-171`; `geak-kernel-workflow/prompt.sh:185` |
| prompt.sh | task facts check reads `verdict/ut.json` ok and `ut.inputs.json` `env.gpu_ids`; refuses (exit 2) a GPU set of the wrong width or not the frozen group | `cold_verify.py:331-336`, `:512-514`; `layer_author.js:247-249`; V5 `stages/optimize/README.md:189-191` (hook failure → blocked) |
| prompt.sh | `kind` slugged like `layer_author.js` (`[^A-Za-z0-9_.-]` → `_`) | `layer_author.js:111`, `:244` |
| prompt.sh | `eval_dir = $RUN_DIR`, `exp_root = $EVAL_DIR` (attempt dir; lane output under `<exp_root>/optimize/<kind>`) | `layer_author.js:493`; V5 `stages/optimize/README.md:168` |
| prompt.sh | `start_from` omitted unless `final.json` ok | `layer_author.js:268-285` |
| prompt.sh | ledger shows optimize `status` and final `accepted_from` | `cold_verify.py:676-677`; `handback_check.py:2077` |
| prompt.sh | rule 2: `verify final --work W --check-only` (was plain `verify final`) | `cold_verify.py:631-637`, `:1014-1017` |
| prompt.sh | + "Applying the result": judged tree, editable-leaf condition, `source_tree.py copy`, one `run_task_entry.py` self-check, tol note | V5 `worker.sh:208-213`, `:467-468`; `source_tree.py:56-103`, `:216-222`; `rank_exec.py:2262` |
| prompt.sh | rule 1: "outside kernel_src/" (the judge excludes `kernel_src/`; the worker freezes `meta.json`/`unittest.py`) | `cold_verify.py:4-5`, `:308-309`; V5 `source_tree.py:134-150` |
| measure.sh | comment: printer is `mk_ut/rank_exec.py` (U-R1 space form), not the OLD `mp_harness.py` | `rank_exec.py:2291` |
| monokernel-freeze SKILL | `mkut.py lock ut` + `verify ut` with `--gpu-ids`; freeze group = speed group; editable-leaf and `--reuse` notes | `kernel-ut/layer/mkut.py:11`, `:381-382`; `rank_exec.py:2164-2187`; V5 `stages/ut/README.md:32` |
| README (design 30_integration/README.md finding I-1) | confirmed and covered by a test, now against `rank_exec.py` instead of the planned name | this file §Measure-line contract |

## OPEN (for V5 maintainers / the e2e session)

| id | item | evidence |
|---|---|---|
| OPEN-V5-1 | **Correctness tol differs.** V5's reader judges the frozen task with its own `meta.tol` (= `FREEZE_TOL` 0.02); the layer author's verdicts run with the Contract's `meta_patch` `tol = layer_tol` (T11: 0.394707). A monokernel accepted by `final.json` can print `CORRECTNESS: FAIL` in the V5 measurement → `STATUS=0` → revert. Needs a decision: a V5 task copy whose `meta.json` carries the Contract's `meta_patch` (requalified through UT), or an adapter-specific measure. | `mkut.py:384`; `contract_finish.py:799-801`; `rank_exec.py:2262`; V5 `measure.sh:41-47` |
| OPEN-V5-2 | **Editable leaves.** The frozen task declares only `kernel_src/mk_adapter.py` (`meta.candidate_bind.file`); the V5 worker rejects edits to any undeclared file and requires every declared leaf to exist at dispatch. A monokernel adds files (`mk_<kind>.py`, `stage_*.py`, `mk_guard.json`, `mk_kv_layout.json`, ...), so the worker will restore the snapshot. Also: `source_tree.py` refuses symlinks in `kernel_src/`. (= design OPEN-I3, now with the exact V5 rule.) | `mkut.py:381-382`; V5 `source_tree.py:29-47`, `:56-103`, `:216-222`; V5 `worker.sh:208-213`, `:467-473`, `:536-546` |
| OPEN-V5-3 | `--reuse`: V5 UT qualification and the optimize README use `unittest.py --validation-mode ... --reuse`; the layer runtime CLI has no `--reuse` (argparse exit 2). The shared reader itself passes no flags, so measurement is unaffected. | V5 `stages/ut/README.md:32`, `stages/optimize/README.md:12`; `rank_exec.py:2164-2181` |
| OPEN-V5-4 | Each new Optimize round seeds from the Direct kernel (`W/direct/installed`), not from the last kept one; the worker's KEEP keeps the better task-level result. | `layer_author.js:400-402` (optimize_task `--seed`) |
| OPEN-V5-5 | The reader takes `GEAK_GEOMEAN_SPEEDUP`; V5 cold verification asks for the serving-weighted aggregate, which the layer task prints as `GEAK_WEIGHTED_SPEEDUP` only when `meta.workload` is set. | V5 `stages/optimize/README.md:100-102`; `rank_exec.py:2292-2296` |
| OPEN-V5-6 | GPU ids in containers: the scheduler sets `GPU_IDS`/`HIP_VISIBLE_DEVICES` to logical ids; G-9 compares those with the ids recorded at freeze. Freeze and optimize must see the same logical numbering. | V5 `geakx/engine/campaign/scheduler.py:364-366`; `cold_verify.py:331-336` |
| — | Design OPEN-I1 / I2 (e2e mode=layer pass-through, nested run report) unchanged. | `design/S1d_detailed/30_integration/kernel_workflow_hook.md` §5 |
