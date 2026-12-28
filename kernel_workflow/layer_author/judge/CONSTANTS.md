# layer_author judge constants (Module B) — the criterion's numbers, written once

Values live in `CONSTANTS.json` (read by the judge); this table gives each one's OLD source (`OLDS` =
`kernel_workflow/layer/scripts` @044c6464, `LAJS` = OLD `kernel_workflow/layer/layer_author.js`). Skills and roles
point here and never restate a number (PRINCIPLES R6). `tests/test_constants.py` checks this table == the JSON.

| name | value | OLD source | used by |
|---|---|---|---|
| `MEASURED_X` | 4.0 | `OLDS/contract_stage.py:144` | tol_rule |
| `NOISE_X` | 4.0 | `OLDS/contract_stage.py:144` | tol_rule |
| `CONTROL_MARGIN` | 3.0 | `OLDS/contract_stage.py:144` | tol_rule (`margin_tol = CONTROL_MARGIN * layer_tol`) |
| `FRESH_TOL_X` | 4.0 | `OLDS/cases_vllm.py:1371` (`fresh_tol`; calibrate `fresh_tol_at`:3017) | tol_rule (G-1) |
| `META_TOL_ROUND` | 6 | `OLDS/contract_stage.py:_apply`:3800 (`round(layer_tol, 6)`) | contract_finish (`meta_patch`) |
| `F9_TOL` | 1e-09 | finish F9 (`OLDS/contract_stage.py:cmd_finish`:4480-4483) | contract_finish |
| `STAGE_IO_STEPS` | 2 | `OLDS/contract_stage.py:2064` | ref_lib (J-P1) |
| `DIRECT_LIMITS` | {"lds_bytes": 65536, "vgpr": 512} | `OLDS/fuse_gate.py:161` | direct_gate (DG-6) |
| `SCRATCH_BYTES_MAX` | 0 | `OLDS/fuse_gate.py:isa_problems`:3329 | direct_gate (DG-6) |
| `CENSUS_REPLAYS` | 5 | `OLDS/fuse_gate.py:178` | direct_gate (DG-8) |
| `CENSUS_WARMUP` | 3 | `OLDS/fuse_gate.py:179` | direct_gate (DG-8) |
| `SLOW_SPEEDUP` | 0.05 | `OLDS/stage_gate.py:58` (warning only) | direct_gate (DG-11) |
| `PROBE_STEPS` | 4 | `OLDS/stage_probe.py:103` (`DEFAULT_STEPS`) | probe (S-15: not an arg) |
| `PROBE_REPEATS` | 3 | `OLDS/stage_probe.py:103` (`DEFAULT_REPEATS`) | probe (S-15) |
| `PROBE_BLOCKS` | "1,7,all" | `OLDS/stage_probe.py:103` (`DEFAULT_BLOCKS`); `OLDS/fuse_gate.py:check`:3547 | probe (S-15) |
| `PROBE_CASES` | 2 | `OLDS/stage_probe.py:103` (`DEFAULT_CASES`) | probe (single-sequence cases per phase) |
| `PROBE_TIMEOUT_S` | 3600 | `OLDS/stage_probe.py:104` (`DEFAULT_TIMEOUT`) | probe |
| `FRESH_STRIDE` | 17 | `OLDS/stage_probe.py:147` | probe |
| `ACCUM_GROWTH` | 1.25 | `OLDS/stage_probe.py:148` | probe (error_accumulation) |
| `PROBE_SEQUENCES` | ["single", "cached", "fresh"] | `OLDS/stage_probe.py:125` (`SEQS`) | probe (J-P6) |
| `PROBE_SEQUENCES_TV` | ["tv_single", "tv_cached", "tv_fresh"] | `OLDS/stage_probe.py:128` (`VERIFY_SEQS`) | probe (J-P6) |
| `FALLBACK_TOL` | 1e-12 | `OLDS/handback.py:154` | handback_check |
| `WEAK_DERIVED_OVER_MECH` | 1.5 | `OLDS/contract_gate_report.py:45` | contract_finish (S-11 record label) |
| `RUNTIME_OPTIONAL` | ["step.py", "step_draft.py"] | `OLDS/fuse_gate.py:2002`; `step_draft.py` MKDRAFT2 (the drafter step module, absent from every kernel_src vendored before it) | direct_gate (DG-3) |
| `OPTIMIZE_WALKBACK_MAX` | 4 | `LAJS:350` (`optimize_walkback`), `OLDS/fuse_gate.py:walkback`:3805 (`max_n`) | walkback, cold_verify |
| `GATE_LOCK_RETRIES` | 2 | `LAJS:206` (orchestration: no_verdict reruns of one lock, not a criterion) | cold_verify, layer_author.js |

### Drafter acceptance-length judge (`judge/draft_accept.py`, MKDRAFT2)

Not from the OLD tree: rule P1 of `$T/scratch/mkmtp/DRAFTER_DESIGN.md` §8 (`D8`), fixed by the user with m = 1.0%
(`$T/USER_DECISIONS.md` 2026-12-23 23:21, `UD`). Never relaxed; no CLI option or input field changes any of them.

| name | value | source | used by |
|---|---|---|---|
| `DRAFT_ACCEPT_MARGIN_REL` | 0.01 | `UD` 1; `D8` §8.2 (m): PASS needs the one-sided upper bound of D = 1 - A_DRF / A_REF < m | draft_accept |
| `DRAFT_ACCEPT_ALPHA` | 0.05 | `D8` §8.2: one-sided 95% bounds; per-position bounds at alpha / K (Bonferroni) | draft_accept |
| `DRAFT_ACCEPT_N` | 800 | `D8` §8.2: prompts per concurrency per arm (first run) | draft_accept |
| `DRAFT_ACCEPT_N_ESCALATE` | 3200 | `D8` §8.2: N after a failed A/A power gate, once only; a second failure stops (report to the user) | draft_accept |
| `DRAFT_ACCEPT_POS_MARGIN_ABS` | 0.02 | `D8` §8.2: upper bound of the per-position drop p_k(REF) - p_k(DRF) < 2 points | draft_accept |
| `DRAFT_ACCEPT_BOOT_B` | 10000 | `D8` §8.2: paired bootstrap replicates over prompts | draft_accept |
| `DRAFT_ACCEPT_BOOT_SEED` | 0 | `D8` §8.2: bootstrap seed | draft_accept |
| `DRAFT_ACCEPT_AA_FRACTION` | 0.5 | `D8` §8.2: A/A power gate at m * this (judge reads it two-sided: both bounds of D_AA within, stricter) | draft_accept |
| `DRAFT_ACCEPT_ENGAGED_MIN` | 0.95 | `D8` §8.1: census precondition, kernel share of frozen-shape draft steps on every TP rank (DRF) | draft_accept |
| `DRAFT_ACCEPT_CONCURRENCY` | [1, 4] | `D8` §8.1/§8.2: every one of these concurrencies must PASS | draft_accept |
| `DRAFT_ACCEPT_MAX_NEW_TOKENS` | 256 | `D8` §8.1: greedy, ignore_eos, every request generates exactly this many tokens | draft_accept |
| `DRAFT_ACCEPT_PROMPTS_SHA256` | "c1db05341dcf2f023f6c001f22e47e931c3bcfec615fa8ae54265e1c10acdee6" | `D8` §8.1: the prompt file's sha256, pinned BEFORE the first run (null: the judge refuses every records file). MKDRAFT3-6: `$S/runs/draft/prompts/gsm8k_train_3200.jsonl` = the first 3200 GSM8K TRAIN questions in file order (openai/grade-school-math train.jsonl sha256 17f347dc…3465, master 3101c7d5), one user message each, the model's chat template; N 800 = first 800 lines | draft_accept |
