# layer/ — the layer UT module (L4, one decoder layer)

The method is prose: [references/layer-ut.md](../references/layer-ut.md) and the §5 contract of
[SKILL.md](../SKILL.md). This directory holds the pinned judge and the unpinned helpers it is used with.

| path | pinned? | what |
|---|---|---|
| `judge/` | **pinned** (sha in `judge/manifest.json`) | the criterion. Run-time half (`harness_lib.py`, `leg_runner.py`, `overlay_setup.py`, `rank_exec.py`, `compare.py`, `synth_ref.py`, `controls_rt.py`, `family.py`, `integrity.py`, `CONSTANTS.json`) is vendored byte-for-byte into every task as `<task>/mk_ut/`; judge-process half (`controls.py`, `ut_gates.py`, `cold_verify.py`) is not. Every criterion number is a key of `judge/CONSTANTS.json` (sources in `judge/CONSTANTS.md`) |
| `mkut.py` | pinned | thin CLI: `selfcheck`, `lock ut`, `verify ut`, `margin`; `scaffold`, `lint` / `run`, `explain` and `prune-cache` are dispatched to `tools/scaffold.py` / `tools/run_ut.py` / `tools/explain_ut.py` / `tools/prune_cache.py` (same arguments); no rule of its own |
| `families/` | pinned (`manifest.json.families`) | one reviewed JSON per layer interface shape + `family.schema.json`; `families/README.md` says which to pick |
| `task_template/` | `unittest.py` pinned | what `scaffold` copies: the fixed launcher, the `layer_hooks.py` skeleton, the `cases.json` skeleton |
| `tools/` | **unpinned** | method helpers (task skeleton: `scaffold.py`; `run_ut.py` (`lint`, `run` steps); `explain_ut.py`; pre-capture: `vendor_hooks.py` (writes a task's `hooks/` from `examples/`), `prune_select.py`, `deploy_meta.py`, `checkpoint_fact.py`, `write_cases.py`, `preflight.py`; `prune_cache.py`, `prune_checkpoint.py` (+ `prune_v2/`), `build_manifest.py`, control-plan rendering, `write_iface.py`, `revendor.py` (re-copy a task's `mk_ut/` + family after a judge change), ...). A defect here is `TOOL_BUG:`, fixed freely |
| `examples/` | unpinned | examples, not dependencies: ported OLD harness method code per family / framework, each labelled with the framework build it was written for (one source per file; `tools/vendor_hooks.py` writes a task's `hooks/`, `--proven` adds the variant harnesses kept only in git). Framework touch points + how to adapt: `references/layer-framework.md` |
| `pitfalls.md` | unpinned | the U-table (symptom → rule → evidence) |
| `tests/` | — | CPU tests (pytest) |

## Import rules

- `judge/` never imports `tools/`, `examples/`, `mkut.py` or anything outside `judge/` + the standard library /
  torch / numpy. The run-time half imports only itself (it runs from `<task>/mk_ut/`).
- `mkut.py` dispatches to `judge/` (verdict commands) and `tools/` (method commands).
- A task's `layer_hooks.py` and `hooks/` may import `mk_ut` run-time helpers (e.g. `mk_ut.synth_ref`) and the
  framework; never `mk_ut.cold_verify`, `ut_gates`, `mkut`, nor anything under this repo (hook rules U-L2 / U-L3).
- `tools/` and `examples/` may import anything; nothing pinned may depend on them.

## Tests

```bash
cd <repo>/e2e_workflow/knowledge/kernel_extraction_skills/kernel-ut
PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest -q -p no:cacheprovider layer/tests
```
CPU only (pytest, jsonschema, numpy, torch-cpu). Tests that compare against the OLD tree skip without
`MK_OLD_TREE`. Never leave `__pycache__` behind: the manifest and every lock hash trees.

## Manifest and signing

`judge/manifest.json` pins every `judge/*` file, `mkut.py`, `task_template/unittest.py` and `families/*.json`.
After a reviewed change, rebuild it with `python3 -B layer/tools/build_manifest.py` (`--check` exits 1 when stale).
The tool writes `signed: {"status": "UNSIGNED_DEV"}`; verdicts made under it carry `judge_signed: false` and the
layer author refuses them. Signing is a human act (S1.7): a person reviews the per-entry change table (entry,
old / new sha, category, can it change a verdict, evidence) and writes the `signed` block. No agent signs, and no
agent edits `judge/` to get a task through: write `JUDGE_BUG:` and stop.

A judge change ships as a new manifest; frozen tasks stay valid under the manifest they were locked with (their
`mk_ut/` is a byte copy), so a fix never requires editing bytes an old task vendors. Re-judging an unlocked task under
the new manifest: `tools/revendor.py --task T --apply` (copies the manifest's `mk_ut/` + family bytes, refuses anything
else), then `mkut.py run --from generate`, lock, verify; a static `vendored mk_ut/<f> differs` says it was skipped.
