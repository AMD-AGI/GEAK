# Handback (layer-optimize §4)

Folded from OLD `docs/handback.md` (§1-§6). Produced by `tools/pack_handback.py`, judged by `CV verify final`.

## Directory `W/handback/`

| file | content |
|---|---|
| `kernel_src/` | the accepted bytes: `W/optimize/installed/kernel_src` when the walkback accepted a winner, else `W/direct/installed/kernel_src`; includes `mk_adapter.py` (`meta.candidate_bind.file`), `mk_<kind>.py`, `mk_runtime/`, `mk_guard.json`, `mk_kv_layout.json` |
| `support.json` | `phases`, `widths`, `max_context`, `tp`, `ep`, `required_gpu_count`, `dtypes`, `layers`, `refusals`, + `framework`, `kv_layout`, + `cases` for a task with verify cases — recomputed from the freeze parameters + the judged Contract snapshot's (`W/verdict/contract.snapshot/contract/`) `refusals.json` + `stages.json` widths / `cases` |
| `init.py` | `prepare(ctx)`: `mk_runtime.guard.prepare` (framework / spec checks), import of the fused module, its own `prepare` if defined (not a warm-up) |
| `ut_result.json` | bound to the accepting verdict: its file sha, `kernel_src_sha256`, phase, L1 correctness, speedup vs native (run regime), `speedup_vs_native_prod` + `prod_timing` (production regime, report-only), launches per layer, `required_gpu_count`, and the frozen task's identity |
| `notes.md` | which kernels were fused, key design, accuracy, unsupported cases, regime note, both speed numbers |
| `handback.json` | sha256 of every file, sources, refusal records, LHBNC verdict, `freeze_regime` / `deploy_regime` / `deploy_regime_check` |

The template `knowledge/handback_template/` is framework-neutral (`support.json` = the key set `verify final` checks,
typed placeholders; `init.py`; `notes.md` headings). The DeepSeek-V4 adapter + KF support values are the
version-labelled example `knowledge/handback_template/examples/sglang_dsv4_5d9c956f8e/` (WRITTEN FOR SGLang 5d9c956f8e /
ca4bedfffa); after a framework bump re-derive the adapter from the installed source
(`skills/layer-direct/references/adapter.md` "After a framework bump"), never by editing the judge.

## Regimes

The UT, every gate and the speedup run the **freeze regime** (`meta.regime`, deterministic so the native layer can be
the oracle). When the production regime differs (`meta.native_envs`, `meta.freeze_overrides`), `handback.json`
records both and `deploy_regime_check: {"status": "not_run", "required": true, "by": "land / serving A/B"}`; the
consumer's A/B must run the deployment regime on both legs and check output agreement statistically. Two
disagreeing regime sources → pack refuses.

**Speed under the deployment regime (MKPROD).** Every direct / optimize verdict times native and the kernel once more
under `deploy_regime`'s env (serve flags are not applied: the harness builds the engine from the frozen regime;
`measured.applied` says so) (`prod_timing`: `speedup_vs_native_prod`, `native_prod_s` / `candidate_prod_s` per bucket,
`status`); `ut_result.json` and `notes.md` carry it next to the run-regime `speedup`. It is timing only: no output is
compared there, so `deploy_regime_check` stays `not_run` / `required` and the A/B is still the first correctness check
under the deployment regime (DECISIONS MKPROD-2). `same_as_run_regime` = the gates already ran the deployment regime.

## What `verify final` checks

CPU: every file present and matching `handback.json`; `support.json` keys / types and equal to the recomputed one
(every Contract refusal present; `framework` = `meta.framework`; `kv_layout` = the kernel's layout; `required_gpu_count`
= the TP world = `run/requested_kernel.json`); the adapter's class is a subclass of the target class imported from the
target's module; `ut_result.json` names a passing accepting verdict whose `kernel_src_sha` equals the delivered tree;
locator rules (every module-level `sys.path` change binds the canonical `_KS`); flat import (the kernel_src copied
flat under another name imports without `MK_TASK_DIR`); LHBNC refusal when the server's KV layout is K/V outermost and
not recorded otherwise.

**Claims enforced (MKHAND1):** a support claim nothing enforces at run time is a FAIL (`handback_check` claims
section; [adapter.md](../../layer-direct/references/adapter.md) "Claims, first"): (1) static -- `MK_CLAIMS` == support.json
`layers` / `max_context`, `num_hidden_layers` == the target config's, `mk_views`, `__init__` calls `bind_layer`,
`kernel_src/mk_runtime/{claims,bind}.py` == the judge's copies, `kernel_src/mk_bind.json` names the meta's
`candidate_bind`; (2) the CPU drive -- the adapter's own forward with poisoned arguments on an unclaimed layer, a
layer outside `layer_prefix`, a draft-indexed layer, a draft step, a context above `max_context` and a capture whose
deployment bound exceeds it: native, nothing read, the guard never reached; a claimed in-range step admitted;
construction demotes the unclaimed; (3) the model build -- the framework's real model class on the meta device on the
CPU in the framework env through the declared bind (`knowledge/framework_views/<fw>_<ver>/model_build.py`, chosen by
the frozen framework version; none = FAIL): EXACTLY the claimed layers are the Mk class, each admitted by its own
identity, one module per index, no draft-model layer the Mk class. support.json `layers` = the frozen kind group
narrowed by `MK_CLAIMS` (never wider; a hand-edited support.json is still refused).

**target_verify (M2-H3, closed by MKMTP):** a `support.json` with target_verify cases adds one fallback and one
boundary variant per verify Q (`handback_check.gpu_verify_cases` / `build_variant(verify=)`): verify-only copies of the
task (meta.mt, cases.json, facts/verify.json rewritten for the variant's grid, re-pinned). Every variant must pass the
admission (`variant_admission_problems`: the KUT mt / verify-facts rules, vLLM tv1 rules) before any GPU leg runs; a
variant that cannot be built or admitted is a problem, never skipped (`layer-contract/references/resource_plan.md`).

GPU (on the task's TP group): **fallback** — a width (and, with verify cases, a Q / T) outside `support.json` runs the
task's unittest with `meta.tol` = the fallback tol (`judge/CONSTANTS.md` `FALLBACK_TOL`): the adapter must run native
there; **boundary** — the smallest and largest supported widths / contexts pass the quick optimize gate (hollow +
census, one launch per layer); flat import again with the real stack.
