# layer_author — Module B (Contract → Direct → Optimize → Handback)

Turns a layer UT task frozen by [kernel-ut §5](../../e2e_workflow/knowledge/kernel_extraction_skills/kernel-ut/SKILL.md)
into one persistent FlyDSL monokernel per layer call (route=direct only). Method: [SKILL.md](SKILL.md), roles/,
skills/. Every stage ends with `judge/cold_verify.py` (fresh interpreter, locked inputs); only verdict files decide.

| path | what | pinned |
|---|---|---|
| `layer_author.js` | thin Workflow driver (≤ 716 lines incl. the inline exec primitive): resume from verdict files, exit policy 3 rerun / 4 stop / 5 relock | — |
| `judge/` | `cold_verify.py` + stage judges `ref_lib` / `tol_rule` / `contract_finish` (Contract), `direct_gate` / `probe` (Direct), `walkback` (Optimize), `handback_check` / `handback_lib` (Handback), `prod_timing` (report-only production-regime speed of the direct / optimize verdicts, MKPROD); `CONSTANTS.{json,md}` | yes (`judge/manifest.json`, accepts the kernel-ut layer manifest) |
| `skills/layer-*/tools/` | method tools (contract draft / fit / references library; prepare_direct; optimize_task, pack_handback, final_report) | no |
| `knowledge/`, `runtime/mk_runtime/` | byte copies from OLD @044c6464 (`knowledge/PROVENANCE.md`) | `mk_runtime/{probe,sites,guard}.py` |
| `tools/build_manifest.py` | (re)build / pin the judge manifest | no |
| `tools/mk_exec.py` | deterministic exec for every driver command (MKRUN-1): once per id, signed receipt (exit + JSON) that the driver re-checks; spawned natively, or by an LLM runner whose answer counts only with a valid digest | no |
| `tests/` | CPU tests (pytest) + `test_layer_author_js.mjs` | — |

Input contract: the task's `verdict/ut.json` is ok, signed, made under the branch's kernel-ut manifest
(`cold_verify.py verify ut-upstream --task T`). Module B never writes the task; its work dir is
`$EVAL_DIR/mk/<kind>/` (`contract/ direct/ optimize/ handback/ verdict/`). A phase without hook `probe_sequences`
is `blocked` at Direct. Entry points: `layer_author.js` (top level, incl. Optimize via the unchanged `kernel_lane.js`)
or `kernel_workflow.js mode=layer` (nested: Contract + Direct). CLI: `python3 -B judge/cold_verify.py --help`.
