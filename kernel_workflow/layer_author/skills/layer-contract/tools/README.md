# layer-contract/tools — the architect's method tools (unpinned)

Never the verdict: the Contract verdict is `LA/judge/` (`cold_verify.py dry|verify contract`). Entry point:
`contract_tool.py` (inspect, draft, identify, native-sources, fit-params, stage-io-cost, check-refs, dry;
`contract_tool.py dry --work W --task T --gpu-ids I` = `cold_verify.py dry contract`, `--gpu-ids` required).
`contract_fit.py` has no command line: fit through `contract_tool.py fit-params`. `native_check.py record|check`
records the native stage on judge-drawn inputs (N-5, `native_check.json`, validated by the judge's finish).

Provenance (OLD = feat/geak_monokernel_pr @044c6464, `kernel_workflow/layer/scripts/`), copied by MKDEV2 2026-12-22:

| file | action |
|---|---|
| `ref_stage_lib.py` | byte copy (the references' building blocks; the judge's comparison half is `LA/judge/ref_lib.py`, drift-tested) |
| `contract_ref_emit*.py` (MKSLIM3 WP-T2: the SGLang family of `_attn` is `../examples/sglang/ref_family_sglang_5d9c956f8e.py`, loaded by `_load_families`), `contract_identify.py`, `contract_aliases.py`, `model_source.py`, `aiter_tables.py`, `aiter_env.py` | copy; `knowledge/` paths -> `layer_author/knowledge/` (MKSLIM WP-D2b: dead defs and the unused sparse READS tables removed; MKSLIM3-T4: aiter_env's uncalled deterministic-combo table -> kernel-ut `layer/examples/tools/aiter_repro_combos.json`) |
| `frameworks.py` | neutral name registry + installed package versions only (MKSLIM WP-D2b: the serve / eager / shim delegations went to the kernel-ut fw_* owners) |
| `contract_sgl_dsv4.py` | one copy (MKSLIM WP-D2b): executes the labelled example `../examples/sglang/dsv4_sglang_5d9c956f8e.py` |
| `fw_examples.py` | new (MKSLIM WP-D2b): loads `../examples/<fw>/<role>_<fw>*.py` (labelled `WRITTEN_FOR`; `MK_CONTRACT_FW_DIR` overrides); see `../references/framework_internals.md` |
| `mt_cases.py`, `ut_contract.py`, `fw_vllm.py`, `fw_sglang.py` | one method copy (MKSLIM WP-A): each executes the kernel-ut example (`layer/examples/shared/hooks/{mt_cases,ut_contract,fw_vllm}.py`, `layer/examples/sglang/hooks/fw_sglang.py`) in its own namespace (`__file__` stays here); `mt_cases.identity_problems` reads `<task>/hooks/` (no caller here), `fw_sglang.cap_eager_flags` is re-bound to OLD's `--model-path /nonexistent` |
| `backend_table.py` | copy; `WF` = `layer_author/`; `recheck` added (WP-D2a: tables against a framework checkout, `references/backend_tables.md`) |
| `knowledge_recheck.py` | new (MKSLIM3-T3): `deploy-map` / `recipes` / `reference-sources` recheck of the knowledge derived with the backend tables against a framework checkout (read only; `evidence --write` = maintenance re-citation at the table's own commit), `references/backend_tables.md` |
| `contract_draft.py` | copy; knowledge paths; `t0fix_profile` optional (option1 default on); MKSLIM WP-D2b: the SGLang facts / DSv4 / image probes are framework examples (`fw_examples.py`), `shared_topk_guard` optional; MKSLIM3 WP-T2: the vLLM readings (compile log, serve flags, speculative / DCP args, aiter / QuickReduce env, table names) are `../examples/vllm/draft_facts_vllm.py`, model-source class names `../examples/*/backend_names_*.py`; no framework name in code (`frameworks.DEFAULT` / `fw_examples.reading`) |
| `contract_fit.py`, `stage_templates.py` | copy; knowledge / runtime paths |
| `contract_stage.py` | copy (method half used by fit-params / inspect / check-refs self-check; MKSLIM WP-D2b: calibrate / finish / budget / running-jobs bodies removed, refused); task modules from `<task>/mk_ut/` / `hooks/`, `cases.json`, compare forms from the task's `mk_ut/compare.py`, not-carried siblings optional |
| `contract_tool.py` | new: thin CLI (delegates to `contract_stage.py`; `dry` = the judge's `cold_verify.py dry contract`) |
| `native_check.py` | new (MKREV-5): `record --contract C --stage <id> --draws <n> --max-err <e> --tol <t> [--residual <why>]`, `check --contract C` (the judge's validation, CPU) |

- derivation_hint.py — byte copy of OLD scripts/derivation_hint.py @044c6464 (diagnoses N-6 flip-bound refusals; method tool, unpinned)
