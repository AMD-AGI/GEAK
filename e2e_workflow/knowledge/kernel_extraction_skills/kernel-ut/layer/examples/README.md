# layer/examples -- ported OLD method code (reading material + starting kit)

**Rule: examples are method. The judge never imports them.** Nothing here is pinned in `judge/manifest.json`; a task
that copies a file owns it (it is pinned per task through `meta.integrity` and locked with the task, U-L6 / U-L7).
The judge (`<task>/mk_ut/`) only calls the hook module `<task>/layer_hooks.py` under the OLD `cases.py` protocol
(INTERFACE.md section 3, DESIGN_DELTAS D-1) and re-judges everything it produces.

OLD = `feat/geak_monokernel_pr @044c6464`, `kernel_workflow/layer/scripts/` (OLDS). Every ported file starts with
`# ported from: <OLD path> @044c6464; changes: <list>`; apart from the listed plumbing the bodies are byte-identical to
the proven OLD method code (the files the frozen OLD tasks vendored, byte-identical to OLDS at 044c6464).

## Tree (in-tree examples; WRITTEN FOR = the framework builds they were frozen + cold-verified on)

| path | what | WRITTEN FOR (rows) |
|---|---|---|
| `shared/hooks/facts_writer.py` | OLD `facts.migrate` (+ its `contract_draft` readings) and the capture's writer `write_capture_facts`, called by every shim's `setup`: `facts/{capture_summary,layer,framework,kv,index_sets,act_stats,steps,workload}.json` (+ `sglang_capture`, `topk_out`, the DSA index-K cache, `prefix_topk.json`, a hook's `state_layout` record) | both frameworks (every row) |
| `shared/hooks/` | the generic OLD harness files both frameworks load, one source each: `cases_vllm` (LayerEnv / DecoderCases), `mt_cases`, `layer_capture`, `prefix_live` (the live reference through the pruned prefix), `fw_vllm` (vLLM interface shim), `ut_contract`, `facts_writer`. `fw_vllm` / `ut_contract` / `mt_cases` are also the bodies of the layer-author layer-contract tools (they exec these files) | vLLM 0.32.1rc1+g5d35ce393, 0.34.1rc1+g5aea30579; SGLang below |
| `vllm/hooks/` | OLD vLLM layer harness: `cases_vllm_mt` (MT decode) over `cases_vllm`, `prefix_live_mt`, `fw_vllm_verify`; a task's hooks/ = this + `shared/hooks/` + `probe_sequences/probe_seq.py` (`layer/tools/vendor_hooks.py --fw vllm`) | vLLM 0.32 (T13, T16, T19), 0.34 (T11, T03) |
| `sglang/hooks/` | OLD SGLang harness: `cases_sglang_mt` over `cases_sglang` (or `cases_sglang_topk` + `topk_out` for a layer that returns its top-k), the sgl_fix r1 repairs (`cases_sglang_r1`, `fw_sglang_r1`, `prefix_live_sglang_r1`), `layer_capture_sglang[_mt]`, `prefix_live_sglang[_mt]`, `fw_sglang[_verify]` (`fw_sglang` is also the layer-contract tool's body); plus `shared/hooks/` + `probe_seq` (`vendor_hooks.py --fw sglang`) | SGLang 0.5.23+g512127045d (T15), ca4bedfffa (T07) |
| `decoder_residual_1pool/vllm_mt/layer_hooks.py` | hook module of OLD row T13 + `kv_rows` (single cache) / `locate` / `probe_sequences` | vLLM 0.32 (T13) |
| `decoder_residual_1pool/sglang_mt/layer_hooks.py` | hook module of OLD row T15 (+ r1 prelude) + `kv_rows` (K / V rows, kv.json keys) / `split_out` / `join_out` / `locate` / `probe_sequences` | SGLang 0.5.23 (T15) |
| `decoder_attn_indexer_2pool/vllm_mt/layer_hooks.py` | hook module of OLD rows T11 / T19 (quant scheme guard, prefix top-k guard, forward exception guard verbatim) + `kv_rows` (every cache) / `locate` / `probe_sequences`; with `PREFIX_TOPK = False` the T16 linear-state shim, + `RECORD_KV_FORMAT = True` the T03 DeepSeek-V4 shim | vLLM 0.32 (T19, T16), 0.34 (T11, T03) |
| `sglang_dsa_decoder/sglang_mt/layer_hooks.py` | hook module of OLD row T07 (= the T15 shim) + two KV pools by kv.json key (`KV_POOL_KEYS`), `kv_rows` per pool (MLA latent rows + index-K pages), `TOPK_HARNESS` (the returned-top-k harness) | SGLang ca4bedfffa (T07) |
| `linear_state_decoder/README.md`, `dsv4_hc_vllm/README.md`, `dsv4_hc_unfused_sglang/README.md`, `sglang_dsa_decoder/README.md` | one page each: OLD files the row used, what to port, framework quirks, the `kv_rows` shape | T16, T03, T05, T07 |
| `vllm/control_bodies_vllm.py`, `sglang/control_bodies_sglang.py` | the framework half of `layer/tools/plan_controls.py`'s task controls (TP all-reduce skip, fused AR + RMSNorm gates, KV dequant scale, forward-context / platform probes), moved verbatim (MKSLIM4-A); loaded by `plan_controls.framework_controls`, `MK_CONTROLS_FW_DIR` for an adapted copy (`references/layer-framework.md` §7) | vLLM 0.32 / 0.34; SGLang 512127045d, ca4bedfffa, 5d9c956f8e |
| `tools/README.md`, `tools/generate_meta.py` | the OLD `freeze_layer` capture / generate functions the agent now owns (D-6) and what each wrote; `generate_meta.py` = the generate step's meta for every OLD compare form (reads only the task: framework-neutral) | T13, T15, T03, T05, T07, T26 |

## Proven-only (retired from the tree, MKSLIM2 WP-D1)

The variant harnesses below ran on GPU (MKUT8 T05, MKGEN T05 / T26, MKE2E T05) and are kept byte-exact in git, not
in the tree: `python3 -B layer/tools/vendor_hooks.py --fw <fw> --task T --proven` writes the whole proven package
(the in-tree files + these, every byte = `tests/fixtures/vendored_hooks_ac592ea6.json`) and
`vendor_hooks.py --shim <family>/<fw>_<x> --task T --proven` the shim (rev `vendor_hooks.PROVEN_REV`; needs this
checkout's git history: run it on the host, or copy the hooks/ of a frozen task of the same generation). What each
file does, the framework internals it reads and how to port it: `references/layer-framework.md` §5.

| files (`hooks/`) | shim | WRITTEN FOR (rows) |
|---|---|---|
| vLLM target_verify tv1: `cases_vllm_tv` (registry: `meta_block`, `identity`, `problems`, control plan, `install`), `vllm_tv_guard` (every verdict-bearing check + both tv controls), `fw_vllm_tv` (replay shim), `prefix_live_vllm_tv` (generator wrapper: extra.verify, facts/verify.json, reference stamp) | `decoder_attn_indexer_2pool/vllm_tv` (= the vllm_mt shim + `vt.install(_D, cv)` after the quant guard, before SPEC + capture-time facts/verify.json clear / finalize) | vLLM 0.32.1rc1+g5d35ce393 (T26) |
| SGLang DeepSeek-V4: `cases_sglang_dsv4_mt`, `layer_capture_sglang_dsv4`, `prefix_live_sglang_dsv4`, `sgl_dsv4` (used only when `meta.layer_harness` is `cases_sglang_dsv4_mt`) | `dsv4_hc_unfused_sglang/sglang_mt` (T05: + r1 prelude, `kv_rows` of every DSv4 cache, `control_applies`) | SGLang 0.0.0+g5d9c956f8e, gfx942 (T05) |
| -- | `dsv4_hc_vllm/vllm_mt` (= the 2-pool vllm_mt shim with `PREFIX_TOPK = False`, `RECORD_KV_FORMAT = True`; 66 diff lines) | vLLM 0.34.1rc1+g5aea30579 (T03) |

## Adopting an example

1. `python3 -B layer/tools/vendor_hooks.py --fw <fw> --task T [--proven]` writes `<task>/hooks/` = `<fw>/hooks/` +
   `shared/hooks/` + `probe_sequences/probe_seq.py` (byte-exact, `tests/test_vendor_hooks.py`; `--check` compares a
   task's hooks/; `--proven` for a tv1 / DSv4 task). A bare `cp -r <fw>/hooks` lacks the shared files: `write_cases.py` refuses.
   Then `python3 -B layer/tools/prune_select.py --task T --vendor` (the prefix generators load `prune_checkpoint` next
   to themselves; it copies OLD's v1 cut, or the v2 cut `layer/tools/prune_v2/` when v2 cuts this layer differently:
   MiniMax-M3 nested per-layer lists MM-I11, DeepSeek-V4-Pro layer 0 DS-I4; v2 records `freeze_spec.prune`).
2. `vendor_hooks.py --shim <family>/<fw>_mt --task T` (= `cp layer/examples/<family>/<fw>_mt/layer_hooks.py`); fill its `SPEC` block (target, prefix,
   contexts, widths; `PREFIX_TOPK` in the 2-pool shim) and keep / drop the guard blocks the row needed.
3. Adjust the framework-interface helpers for the INSTALLED version (steps: `references/layer-framework.md` §3) (`hooks/fw_vllm*.py`, `hooks/fw_sglang*.py`,
   `hooks/layer_capture*.py`): they detect capabilities (`ut_contract.variant`) and stop with `UnknownInterface`
   on an interface they do not know -- that is where a new framework version needs work. Do not edit the judge.
4. SGLang r1: `cases_sglang_r1.install` refuses harness modules whose sha256 is not in its `KNOWN_SHA` (the table
   holds the shas of the ported files). After editing `cases_sglang.py`, `fw_sglang.py`, `prefix_live_sglang.py`,
   `layer_capture_sglang.py`, `cases_sglang_topk.py`, `cases_sglang_mt.py` or `cases_sglang_dsv4_mt.py`, re-check r1's patch points against it
   and put the new sha256 in `KNOWN_SHA`.
5. Pin every `hooks/*.py` you keep in `meta.integrity` (U-L6); remove the files you do not use. Each adopted
   example passes `judge/family.py:lint_hooks` as shipped (`tests/test_examples.py`).

## Plumbing changes (the only edits to the OLD bodies)

* Layout: OLD tasks vendored every file flat in `<task>/`. Now the method files are in `<task>/hooks/` and the judge
  runtime in `<task>/mk_ut/`. Loaders that took `<task_dir>/<name>.py` go through `_mk_path(d, name)` (added to
  `cases_vllm.py`, `prefix_live.py`, `cases_sglang.py`, `prefix_live_sglang.py`): `synth_ref` ->
  `mk_ut/synth_ref.py`, `layer_compare` -> `mk_ut/compare.py`, `mp_harness` -> `mk_ut/rank_exec.py`, every other
  name -> `hooks/`. Loaders that used the file's own dir (`HERE` / `_D`) are unchanged.
* `ut_manifest.json` -> `cases.json` (D-4): `cases_vllm_mt.manifest`, `cases_sglang_mt.task_manifest`,
  `cases_sglang_r1.manifest_cases`.
* vLLM tv1 (`cases_vllm_tv.py`): `KNOWN_SHA` = the ported hooks/ shas (`install` refuses other bytes of cases_vllm /
  cases_vllm_mt / fw_vllm / fw_vllm_verify / prefix_live / prefix_live_mt / layer_capture / mt_cases: after editing one
  put its new sha256 there, `tests/test_tools_vllm_tv.py` checks it); `_mk_code_dir(d)` = `<d>/hooks` for a task root,
  used by `files_for` / `identity` / `problems` / `install` (code dir hooks/, task dir the root: meta, facts, the
  reference); `problems` reads `<task>/layer_hooks.py`; `fw_vllm_tv.patch_harness` loads `prefix_live_vllm_tv` from the
  harness's dir. `meta.integrity` pins `hooks` as a tree, so `_integrity_problems`' per-file check finds no key (inert;
  the tree pin covers it). `available()` / `install_stage` need `stage_cases_vllm_tv.py` / `stage_cases_mt.py` (not
  ported: the stage route is OLD's).
* `tp_group_lock.widen(task, tp)` -> `rank_exec.lease_group(meta)` (D-9; same `(lease, ids)` shape, lease None) in
  `prefix_live.spawn_ranks` / `fetch_weights`, `prefix_live_sglang.fetch_weights`.
* Task-root reads that now live elsewhere: `cases_sglang_mt` module-level `meta.json` (parent of hooks/);
  `mt_cases.identity_problems`, `prefix_live_sglang.identity_problems`, `prefix_live_sglang_r1` DSv4 module ->
  `<task>/hooks/`; `cases_sglang_r1.problems` checks `<task>/layer_hooks.py` (was `cases.py`); `pool_label` accepts
  `mk_ut/rank_exec.py serve` (was `mp_harness.py serve`); `KNOWN_SHA` = ported shas (`cases_sglang_dsv4_mt.py`
  included); DSv4: `cases_sglang_dsv4_mt` module-level `meta.json` (parent of hooks/), `sgl_dsv4.identity_problems`,
  `prefix_live_sglang_dsv4.task_declares_dsv4` / `route_contract_stage` -> `<task>/hooks/`,
  `prefix_live_sglang_dsv4._worker_env` lease -> `rank_exec.lease_group(meta)`.
* `fw_sglang.cap_eager_flags`: the parse-only dummy `--model-path /nonexistent` -> `mk_nonexistent_model` (the hook
  lint U-L3 refuses absolute path literals; only `parse_known_args` sees it). `KNOWN_SHA` includes it.
* `topk_out.py` is a method copy in `sglang/hooks/` (its helpers `files_for`, `positions_lut`, `to_positions`,
  `own_record`, ... are not in `compare.py`); the judge's top-k verdict is `mk_ut/compare.py:wrap_topk` (same `MARK`,
  so `cases_sglang_topk.install` sees it as installed and does not wrap again).

## PORT-NOTEs (decisions not verifiable without a GPU)

* The capture (OLD `freeze_layer capture` -> `lite_convert` -> `facts.migrate`) is the shims' `setup` in generation
  mode: `facts_writer.capture_writes_facts(task)` sets `MK_PREFIX_FACTS=1` (`prefix_live[_sglang].generate_for` then
  writes `layer_weights/rank<r>.json`, `ctor.json`, `facts/prefix_rank<r>.json`), and rank 0's
  `write_capture_facts` writes `facts/` once every rank saved its reference, keeping
  `capture_summary.json["preflight"]`. Both do nothing in the cold verify (`MK_COLD_VERIFY`), the judge's repro and
  the preflight copy (`MK_UT_LITE_CACHE_DIR`), on a locked task, with `MK_FACTS_WRITE=0`, or -- after `generate`
  pinned `facts/` -- in a generation whose `layer_hooks.py` / `hooks/` / `cases.json` still match their pins (a lazy
  cache rebuild in smoke / controls; `MK_FACTS_WRITE=1` forces a re-capture; MKE2E T05, U49). `generate_for` no longer
  writes `reference_io/rank<r>.json` (U-L4); `cases_sglang_r1.KNOWN_SHA` holds the new `prefix_live_sglang.py`.
* A hook that must record a fact only the rebuilt layer shows (T16: a GDN state page's in-page layout, family
  `linear_state_decoder` `facts_required kv.json caches[0].state_layout`) writes `<cache dir>/state_layout.rank0.json`
  (`{"states": [...], "path": "<cache path>"}`, cache dir = `$MK_UT_LITE_CACHE_DIR` or `<task>/cache`) in generation
  mode; `write_capture_facts` merges it (`linear_state_decoder/README.md`).
* Same mechanism for the KV value format (MKUT8 T03): a shim that sets `RECORD_KV_FORMAT` writes the harness's own
  `kv_format()` to `<cache dir>/kv_format.rank0.json`; `write_capture_facts` merges it (`merge_kv_format`: only a
  spec-less capture record, only to a packed `bytes:` format; any other disagreement raises).
* Facts that depend on the generate-time meta (`act_stats.json` pools of `meta.io`, `topk_out.json` declaration of
  `meta.compare.topk_out`) are rewritten by `facts_writer.generate_facts`, which `tools/generate_meta.py` calls after
  it wrote the meta (OLD `lite_convert` ran `facts.migrate` after generate).
* `mt_cases.files_for`, `topk_out.files_for`, `sgl_dsv4.files_for`, `cases_sglang_r1.files_for` / `problems` "task holds the files" branches
  still look in the task root (inert now): every task carries the whole hooks/ package, so a hooks/ lookup would
  mark every SGLang task top-k / r1. The declaration in meta (`layer_harness`, `compare.topk_out`, `sgl_fix`) decides.
* `kv_rows` keys are the facts/kv.json `caches[].key` (vLLM registry names; SGLang the attention module path, e.g.
  `self_attn.attn`) -- what `controls.default_controls` renders as `skip_kv_write@<key>` when more than one cache is
  bound (`controls_rt` raises on a key `kv_rows` does not return; MKUT8 T07). SGLang K / V buffers: K under the
  kv.json key, V under `<key>:v` (the whole-layer `skip_kv_write` restores both, `@<key>` restores K). A two-pool
  SGLang DSA layer: `sglang_dsa_decoder/README.md`.
* `fw_sglang.cap_eager_flags` dummy model path (above): verify the installed SGLang parser has no path-checking
  `type=` on `--model-path`.
* Not run on a GPU after the port: the paths compile and the loaders resolve; every behaviour is OLD's.

## Not ported (OLD source to port from)

| row / variant | OLD files (OLDS) | page |
|---|---|---|
| vLLM DeepSeek-V4 (T03) shim | runs `vllm/hooks/` as is; shim = the 2-pool one with form `carried` | `dsv4_hc_vllm/README.md` |
| linear state (T16 vLLM; SGLang GDN r2lin) | vLLM: `vllm/hooks/` as is; SGLang: `cases_sglang_lin.py`, `fw_sglang_lin.py`; MoE state guard `state_guard.py` | `linear_state_decoder/README.md` |
| SGLang DSA (T07 dense_topk) shim | runs `sglang/hooks/` with the topk base | `sglang_dsa_decoder/README.md` |
| vLLM target_verify add-on tv2 (`meta.vllm_tv2`; no frozen OLD row) | `cases_vllm_tv2.py`, `vllm_tv2_guard.py`, `moe_topk_stable.py`, `stage_cases_vllm_tv2.py`; freeze_layer `vllm_tv2_apply` / step_generate:3482 graph refresh | refused by `tools/write_cases.py` |
| vLLM consumer top-k stk1 (`meta.consumer_topk`, GLM-I15; no frozen OLD row) | `cases_vllm_stk.py`, `prefix_live_stk.py`; freeze_layer `vllm_stk_apply`, `consumer_topk_refusal` / `_lift`, the smoke probe (`meta.numerics.consumer_topk_probe`) | refused by `tools/write_cases.py` |
| SGLang mHC / ratio-0 (mhc1 / c0) | `cases_sglang_mhc.py`, `fw_sglang_mhc.py`, `cases_sglang_c0.py`, `fw_sglang_c0.py` | -- |
| render_cases guards | `forward_exc_guard.py`, `quant_scheme_guard.py`, `prefix_topk_guard.py` (verbatim in the shims), `state_guard.py`, `timing_align.py` | -- |

## probe_sequences (Module B's direct probe)

The direct gate of Module B (`kernel_workflow/layer_author/judge/probe.py`, DG-9 / J-P3 / J-P6) runs the sequences
the frozen task's hook returns: `layer_hooks.probe_sequences(env, kind, phase, steps)`, `kind` in single / cached /
fresh, `phase` a declared phase (target_verify sequences are stored as `tv_<kind>`). Without the entry, or when it
raises `NotImplementedError` for a declared phase, Direct is **blocked** for the task (re-freeze with it).

* `probe_sequences/probe_seq.py` = OLD `stage_probe.py` `build_sequences:1381`, `_build_sglang:1505`,
  `_build_sglang_verify:1590`, `_build_multi:1669`, `fresh_offsets:1239` ... (bodies unchanged) +
  `probe_sequences_for(cases, env, kind, phase, steps)`, the adapter to the hook entry (the one source;
  `vendor_hooks.py` copies it into every hooks/); the three family shims call it (`_ProbeCases` wraps the module's `_C`).
* Covered: vLLM decode (single cache and per-cache / two-pool), SGLang MT decode and chain verify (`cases_sglang_mt`).
  Not covered by `probe_seq.py` (raises NotImplementedError -> blocked): vLLM target_verify (tv1 / tv2), SGLang DSv4
  (five caches), any harness without a DecoderCases `_C` -- port a builder from the OLD file into the task's hooks/.
* `probe_sequences/probe_seq_vllm_tv.py` (MKTV-1, LABEL vLLM 0.32 5d35ce393 + the proven tv1 shim): the vLLM
  target_verify builder OLD never had (OLD refused vLLM verify: route=stages). `tv_single` / `tv_cached` / `tv_fresh`
  on the tv1 env (`verify_kv`, `verify_run_kv` + `advance`, `run_verify_kv`, `fresh_verify_kv` /
  `fresh_verify_multi_kv`), single cache and per-cache; the method of `_build_sglang_verify` (Q per request per step,
  `fresh_offsets(q=Q)`, one state for the whole sequence) and `_build_multi`; decode sequences through `probe_seq.py`
  unchanged over the decode cases only. Every step is checked (prefix_plus_q seq_lens, positions, R x Q slots, +Q per
  step, same buffers). NOT vendored by `vendor_hooks.py`: copy it next to `probe_seq.py` into a `meta.vllm_tv` task's
  hooks/ and call its `probe_sequences_for` from `layer_hooks.probe_sequences`. State (hybrid) caches: refused.
  Tests: `tests/test_probe_seq_vllm_tv.py` (real proven shim classes, vLLM-free bases; the judge's probe_call /
  _extra on the produced cases). The judge gaps MKTV-4 J1 / J2 are fixed in the LA judge (MKDRAFT2, re-pin pending):
  a verify call's reference `extra.verify` is the call's own batch, and a single-cache verify record carries
  `slot_seq` / `slot_pos` (chain_seq attributes rows to their request).
* `probe_sequences/probe_seq_draft.py` (MKDRAFT-3, framework-free METHOD code): the DRAFTER sequences
  (`meta.mt.schema` mk.mt/2) `de_single` / `dd_after_de` / `cycle_cached` / `cycle_fresh` (DRAFTER_DESIGN 1.5) planned on
  `mt_cases.draft_step_layout` and built by a drafter env (`draft_kv`, `draft_args`, `positions_of`, `seq_lens_of`,
  `kv_of`); each step carries `draft` {cycle, phase, runs candidate / native, accept, seed_from, kv}. Checked before
  return: positions / seq_lens / rows per sub-step, the prefix advance by the accept count, the seed refreshed each
  cycle, one KV buffer, every declared accept pattern used. Vendored into drafter (mk.mt/2) tasks by `vendor_hooks`
  (MKDRAFT3-G3). LA probe.py (MKDRAFT3-G2) runs `runs native` sub-steps through the hook's `call_native` and hands the
  `seed_from` extend's seed (row r*Q + a_r - 1, checked against facts/draft.json) to each draft decode step; a hook
  without the drafter calls, or a probe of only a SUBSET of a two-phase drafter's phases, stays blocked with the
  reason. Tests: `tests/test_probe_seq_draft.py`, LA `tests/test_probe_draft.py`.
  MKDRAFT3 G3: `vendor_hooks.py --fw sglang --task <drafter task>` now vendors it (+ `control_bodies_sglang.py` and
  `mt_cases_draft.py` = the judge's `mt_cases.py`, the drafter case model) into a drafter task's hooks/; the shim
  `sglang_dsa_draft/sglang_draft/layer_hooks.py` calls its `build` with that case model (`probe_sequences_for` alone
  finds no drafter `mt_cases.py` in a task: `mk_ut/` holds the run-time half only, `hooks/mt_cases.py` is the proven
  copy). Its API and checks are unchanged.
* `sglang/hooks/draft_capture_sglang.py` + shim `sglang_dsa_draft/sglang_draft` (MKDRAFT3 G3, WRITTEN FOR SGLang
  ca4bedfffa): the drafter CAPTURE harness -- the live draft worker checked against meta.mt.draft before anything runs,
  a recorder on the live entry owner (every draft step's positions / seq_lens / h / consumed seed / accept counts /
  seed capture / outputs), `facts/draft.json` (+ `observed`) and the steps evidence from the observed tensors,
  `control_body` (DRAFT_CONTROL_BODIES), the vehicle map (prune_checkpoint draft=True `draft_layer`). Pre-capture chain
  of a drafter task (as a target's): scaffold -> `vendor_hooks.py --fw sglang --task T` -> `vendor_hooks.py --shim
  sglang_dsa_draft/sglang_draft --task T --force` -> `write_cases.py --task T` -> `mkut.py lint`. The drafter generator /
  replay harness (`HARNESS` = `sglang/hooks/draft_harness_sglang.py`, drafter-only extra) is written up to what a GPU run must
  settle (its `Unverified` pieces): `mkut run` stops at the capture before any GPU work. Tests:
  `tests/test_draft_capture_sglang.py`, `tests/test_draft_shim.py`, `tests/test_draft_harness_sglang.py`.
* ProbeStep (one list element) = OLD's case dict: `{"args": <what call() takes; for a KV layer a tuple whose third
  element is the KV object>, "src": <captured step index | None>, "window": [{seq_len, first_block, base, n}] | None,
  "mwin": {cache: [...]} (per-cache), "sig"?}`. Rules: build new caches on every call (the judge asks each
  (phase, kind) once per repeat and twice for `fresh` in its J-P6 run), never re-seed state between steps of a
  sequence, never poison slots (the judge does). Full contract: `/scratch/mkdev2/probe_contract.md`.
* J-P6 checks the `fresh` sequence on the NATIVE layer: step 0's state writes are replaced by poison before step
  1; step 1's output must change. A fresh sequence that re-seeds the state from the capture each step is refused.
