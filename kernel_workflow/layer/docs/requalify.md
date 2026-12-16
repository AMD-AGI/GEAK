# requalify: an installed layer kernel on a new framework image

`layer_author.js` `mode: 'requalify'` (fw_port D; design `_scratch/fw_port/DESIGN.md` §4). A delivered kernel was built
and gated on a task frozen on framework image A. The same layer is refrozen on image B (Freeze + `verify_freeze` PASS,
outside layer_author, as for any run; on a harness break first `framework_port`). Requalify answers: does the OLD
kernel pass the gate on B, and if not, can it be repaired from where it is (not re-authored from scratch)?

It only records, refuses or routes: the gate, `verify_freeze`, the Contract rules (check-refs / calibrate / finish),
tolerances, cases and negative controls are the author mode's, unchanged.

## Arguments

| arg | default | meaning |
|---|---|---|
| `mode` | `author` | `requalify` selects this flow |
| `task_dir` | required | the task refrozen on the new image (`<eval>/layers/<task>`) |
| `old_kernel_src` | required | the installed `kernel_src/` to requalify (absolute; never written; not inside `task_dir`) |
| `old_task_dir` | required | the frozen task it was built and gated on (absolute; read only) |
| `old_contract` | `<old eval>/contracts/<kind>` | the Contract it was built against (absolute; read only) |
| `direct_fixes` | 2 | repair turns after a failing seed gate (no_verdict does not count) |
| `fresh_contract` | `false` here | `true` retires an existing `contracts/<kind>` of the new eval dir (then the old one is copied in) |

Refused: `route` other than `direct`, `start_from` other than `contract`, `direct_fallback` other than `none`,
`stage_ids`, `direct_resume`, `stop_after=optimize` (no Optimize here), the `old_*` args in author mode, relative paths
or `..`, `old_task_dir == task_dir`, an `old_contract` (given or defaulted) that is, contains or lies inside this eval
dir's `contracts/<kind>` (the old Contract is read only; requalify repairs a copy).
Missing paths are found by the precheck (`requalify_failed`, category `precheck`).

## Flow

1. **Load** as in author mode (task_info, collect).
2. **precheck** (`requalify.py precheck`, CPU, seconds; label `requalify_precheck:<kind>`), written to
   `<eval>/layer_author/requalify/precheck.json` (schema `mk.requalify_precheck/1`):
   - `framework`: OT vs NT `meta.framework` (name, version, commit, src_commit, image_digest, packages).
   - `layout`: `fuse_gate.guard_doc` of both tasks, from `facts/kv.json` and with the old Contract: per tensor role /
     dtype / tail_shape / stride / min_stride0 / block_size / kv_split; SGLang's `req_to_token` row stride
     (`facts/sglang_capture.json` `extra.req_to_token_stride`) old vs new, and the old Contract's
     `template.deploy.block_table_stride` vs the new engine's. Without fuse_gate: `facts/kv.json` structural
     comparison (`method: facts_kv`, said in `notes`).
   - `weights`: every string literal of the old kernel's python files (mk_runtime/ excluded) that is a key of the OLD
     task's `layer_weights/rank0.json` (params, buffers, attrs, deep, aliases, tensor_attrs) plus every path in the old
     Contract's `stages.json` `weights`, checked against the NEW task's keys. A missing path gets rename candidates:
     new-only keys with the same owner path (`mod|...` for deep paths, the parent module for dotted ones) and the same
     `[shape, dtype, stride]`, best first by same form + suffix, then name similarity (`rename_details`).
   - `bind`: `candidate_bind`, `target_callable`, layer class (unknown, not changed, when a rank0.json is missing),
     layer_kind, tp; `bind.adapter`: the new `candidate_bind.file` exists in the old kernel_src and defines class
     `impl_attr` (else `repair_needed`; no bind in the new meta: `refuse`); `probe`: `NT/probe/probe.json` verdict.
   - `verdict`: `refuse` (framework name / bind / layer / tp changed, or the probe blocks: route to framework_port),
     `repair_needed` (weights or layout moved, the bind target is missing in the old kernel, or the weight paths could
     not be checked because either task's `layer_weights/rank0.json` is missing), `requalify` (only the stamp moved). `refuse` and `ok: false` end the
     run `requalify_failed` (category `precheck`) before any agent.
3. **Contract**: `requalify.py contract-copy` (label `requalify_contract:<kind>`) copies the old Contract into
   `contracts/<kind>`, moving its old `ref_check.json` / `calibration.json` / `finish.json` to `requalify_old/`. It
   refuses overlapping dirs (checked before anything else). When `contracts/<kind>/stages.json` already exists it is
   kept only if its stage ids equal the old Contract's (a resumed requalify; `kept: true`, and the architect is told it
   is a KEPT Contract, not the copy); another Contract there is refused (`fresh_contract=true` retires it). Then the normal Contract path: the draft is skipped (stages.json exists), `layer_architect`
   PHASE=contract gets `REQUALIFY`, `REQUALIFY_PRECHECK`, `REQUALIFY_RENAMES`, `OLD_CONTRACT`, `OLD_KERNEL_SRC`,
   `OLD_TASK_DIR` and repairs (roles/layer_architect.md "Requalify": weight renames, layout facts; never widen a tol or
   drop a case), check-refs / calibrate --write, stage_scaffold build + smoke (the stage task dirs of this eval dir)
   and finish under their rules. Failure: `requalify_failed`, category `contract`.
4. **Direct**: `fuse_gate prepare --direct` as in author mode (new `mk_guard.json` stamped with the NEW task's
   framework, refreshed `mk_runtime/`, `mk_kv_layout.json` from the repaired Contract), then `requalify.py seed` (label
   `requalify_seed:<kind>`): WS/kernel_src becomes the old kernel's files except `mk_guard.json`, `mk_runtime/` and
   `mk_kv_layout.json` (prepare's are kept: the guard refuses every call when `mk_kv_layout.json` differs from
   `mk_guard.json` `kv_layout_record`; files prepare added that the old kernel lacks are removed), committed as
   `requalify seed from <old tree sha>`. The old kernel's `mk_kv_layout.json` is compared with prepare's
   (`seed.kv_layout`, a `warnings` entry when the layout moved; passed to repair turns as `REQUALIFY.kv_layout_diffs`:
   the kernel's addressing follows the Contract, never the other way round). Then the existing direct gate runs on
   the seed BEFORE any author turn. A failing prepare ends the run `requalify_failed`, category `prepare`.
   - PASS -> install, status `requalified`.
   - FAIL -> `fusion_engineer` PHASE=direct fix turns (`GATE_FEEDBACK`, `PREVIOUS_GATE`, `REQUALIFY` = old paths, seed
     commit, precheck path, weight renames, layout diffs; roles/fusion_engineer.md "Requalify": repair from the seed,
     no rewrite unless the category says the design cannot pass), each gated; PASS -> install, status `repaired`;
     none passes within `direct_fixes` -> `requalify_failed` with the last gate category. A repair turn that returns
     nothing or `fused: false` ends it `requalify_failed`, category `agent` (`last_gate_category` keeps the gate's).
   - Engagement proof: a gate PASS whose `guard.runtime` has any `admitted: false` is refused (category
     `guard_refused`, fed to the next fix turn like any failure).
   - Framework numerics (W6, user rule): see "Framework numerics" below. A turn that returns `fused: false` with
     `failure_class: numerics` is the one exception to "a repair turn that returns fused: false ends the run": while
     repair turns remain, the next turn gets the classification and the evidence and repairs the kernel.
   - No speed refines.
5. **Handback** of the installed kernel (no Optimize: a later author run with `start_from=optimize` can optimize it).
   A delivered handback keeps the status `requalified` / `repaired`. A failed one: top-level `handback_failed`,
   `out.requalify.status` `requalify_failed` with category `handback` (`gated_status` keeps `requalified` / `repaired`:
   the kernel passed the gate and is installed, but nothing was delivered).

`MK_ALLOW_FRAMEWORK_MISMATCH` is never set; every gate command of this mode runs under `env -u
MK_ALLOW_FRAMEWORK_MISMATCH`, so an operator's shell cannot leak it in. The re-stamped `mk_guard.json` is the requalify
claim; the gate decides.

## Framework numerics (W6)

User rule: in requalify, when the failure left is a framework NUMERICS change (not layout / weights / harness), the
repair turns change the KERNEL to follow the new native order / rounding; PASS only through the unchanged gate; if
no turn matches it, `requalify_failed` with the recommendation **"regenerate from scratch"** plus the evidence. No
budget (`direct_fixes`), tolerance, band, case or check changes.

- **Classification** (`requalify.py classify --gate G [--evidence E] [--agent-class C]`, CPU, label
  `requalify_classify:<kind>:r<round>`; output `FUSE_DIR/requalify_numerics/classify_r<round>.json`). Run only after
  a failing gate of a value-mismatch category (`handoff_race`, `state_write`, `stage_numerics`, `error_accumulation`)
  and after a turn that returns `fused: false` with `failure_class: numerics` (label suffix `:agent`); every other
  failure (compile, weights, guard_refused, hang, census, hollow, no_verdict ...) runs the flow above unchanged, with
  no extra step. Gate class: `weights` / `layout` / `guard` (guard refusals and compile errors naming a weight path),
  the structural categories, `numerics` (`error_accumulation`), `numerics_suspect` (the value-mismatch categories).
  A gate JSON with `ok: true` where any rank's guard refused (`guard.runtime` `admitted: false`) is not a pass here
  either: its class is `guard` / `layout` / `weights` (the same rule as the workflow's `guard_refused`).
  `failure_class`:

  | gate class | turn's `failure_class` | evidence | `failure_class` |
  |---|---|---|---|
  | structural (weights, layout, guard, compile, ...) | any | any | the gate class (a claim never overrides it) |
  | `numerics` (error_accumulation) | any | any | `numerics` |
  | `numerics_suspect` | `numerics` | valid | `numerics` |
  | `numerics_suspect` | `numerics` | missing / invalid | `numerics_unproven` |
  | `numerics_suspect` | none | valid | `numerics` (the evidence is the claim, e.g. a `fused: true` turn) |
  | `numerics_suspect` | another class (harness, kernel, layout ...) | - | that class |
  | `numerics_suspect` | none | missing / invalid | `numerics_suspect` |

  Without a classifier answer the workflow uses the gate category alone (`error_accumulation` -> numerics,
  `source: fallback`). `error_accumulation` gives `numerics` (and on a failed end the recommendation) without
  evidence: the gate itself says every stage is within its tol and the chain differs from the deployed numerics; the
  evidence of the rounds is listed when written.
- **Evidence** (`FUSE_DIR/requalify_numerics/round<i>.json`, the turn's `NUMERICS_EVIDENCE`; schema
  `mk.requalify_numerics/1`, roles/fusion_engineer.md "Framework numerics changed"): `native_source` (the new
  framework / library code read: file, lines, what), `captured` (the native outputs compared: path, what),
  `hypotheses` (`old_kernel` required, at least one `candidate`; integer `bit_exact` / `total` each), `verdict`
  `matched` (then `chosen` is a candidate bit-exact on every element and `kernel_change` {commit, files}) or
  `not_matched`. W4-style: a bit-exact comparison of the kernel's candidate reduction / rounding against captured
  native outputs, never an error-size argument. No minimum element count is imposed (the failing check may be small,
  e.g. 64 rope entries); `classify` reports every hypothesis as `bit_exact/total` and the smallest comparison
  (`evidence.min_total`) in its reasons, and the reporter quotes those counts, so thin evidence shows as thin.
- **Turns**: a failing gate classified `numerics` / `numerics_unproven` puts a `REQUALIFY numerics` note first in the
  next turn's `GATE_FEEDBACK` (`numerics_suspect`: after the gate's own feedback, so its category stays first) and `REQUALIFY_FAILURE_CLASS` in its inputs (also `NUMERICS_EVIDENCE`, `PREVIOUS_NUMERICS_EVIDENCE`,
  `REQUALIFY.framework_src`). A turn's `fused: false` + `failure_class: numerics` classified `numerics*` goes to the
  next turn while `i < direct_fixes`; otherwise the run ends (category `agent`, `last_gate_category` kept).
- **End**: `requalify_failed` keeps its category (`agent` or the last gate category); new fields
  `failure_class`, `classification`, `numerics_evidence`, and `recommendation: "regenerate from scratch"` when
  `failure_class` is `numerics` (the reason says so). A gate PASS after a numerics round is `repaired` with
  `numerics_repair: true` and the evidence list. The reporter quotes the recommendation and the evidence.

## Result

`out.requalify = {status, category, reason, old_kernel_src, old_task_dir, old_contract, precheck_path, precheck
{ok, verdict, reasons, framework_same, layout_same, layout_diffs, weights_missing, renames, bind_same, probe},
contract_copy, seed {seed_commit, old_tree_sha, kept, overlaid, removed, kv_layout, warnings, guard_warnings}, gates
[{path, ok, category, first_failure, no_verdict, kernel_src_sha, guard_refused, guard_decisions, failure_class?}],
fix_rounds, last_gate_category, gated_status, kernel_src_sha_old, kernel_src_sha_new, numerics_rounds [{round,
gate_class, agent_class, failure_class, evidence, evidence_ok, verdict, classify}], failure_class?, classification?,
numerics_evidence?, recommendation?, numerics_repair?}` (the `?` keys: W6, present when a classification ran). `category` (on `requalify_failed`):
`precheck` | `contract` | `prepare` | `seed` | `agent` | `no_verdict` | `handback` | a gate category (incl.
`guard_refused`). Top-level `status`: `requalified` | `repaired` | `requalify_failed` | `handback_failed` |
`stopped_after_contract`; with `stop_after=fuse`, `requalified` / `repaired` (and `stopped_after: fuse`).

## CLI

    requalify.py precheck --old-kernel-src K --old-task OT --new-task NT [--old-contract C] [--out J]
    requalify.py contract-copy --old-contract C --contract D
    requalify.py seed --new-task NT --old-kernel-src K --workspace WS [--force]
    requalify.py classify --gate G [--evidence E] [--agent-class C] [--out J]

`seed` needs WS to be a `fuse_gate prepare --direct` workspace of NT (its `prepare.json`); without WS it prints the
prepare command. A WS with commits or edits after prepare is refused unless `--force`.

## R1 (ver_robust) under this flow

- DSv4 csa_moe, vLLM 0.32.1rc1 -> 0.34.1rc1: precheck `repair_needed`; weights missing
  `ffn.experts.routed_experts|w13_weight.storage.data` and `|w2_weight.storage.data` (kernel `stage_experts_ar.py:130,132`
  and Contract `experts_ar.weights`), first rename candidates `...|w13_weight_triton.storage.data` /
  `...|w2_weight_triton.storage.data` (same shape / dtype / stride; the plain params `ffn.experts.routed_experts.w13_weight`
  / `.w2_weight` rank second); layout unchanged; framework stamp moved. ver_robust's hand diagnostic (paths renamed)
  then failed the gate `error_accumulation` (KV-write numerics changed): expected result `requalify_failed`
  (error_accumulation) unless a repair turn closes it.
- fw_port D-R1 (`_scratch/fw_port/runs/d_r1`, before W6): weights repaired, guard admitted 4/4, one deterministic L1
  `kv_write swa_cache[96]:fresh97` case left (gate category `handoff_race`; rope 21/64 bf16 entries); the turn
  diagnosed changed numerics and returned `fused: false` -> `requalify_failed (agent)` after 1 of 2 turns. Under W6
  that gate classifies `numerics_suspect`; the turn must try the kernel repair with evidence (the next turn gets it
  while turns remain), and the end is `repaired` through the gate or `requalify_failed` + "regenerate from scratch".
- MiMo full_moe, SGLang 20261115 -> 20261126: precheck `repair_needed`; layout `req_to_token` row stride
  140004 -> 140001, the old Contract bakes 140004 (`template.deploy.block_table_stride`): the architect re-derives it from
  the new facts, the kernel's baked constant (`stage_attn.py` BT_STRIDE) is a repair turn.

## Limits

- The weight scan sees string literals only; a path built at run time (f-string, concatenation) is not found
  (the Contract's `weights` list usually covers it).
- Rename candidates are a hint: same shape / dtype / stride does not prove same content (R1's plain `w13_weight` param has
  the `_triton` tensor's spec). The architect / engineer confirm in the framework source.
- An old adapter without `guard.admit` gives an empty `guard.runtime` (the seed reports the guard warning); such a PASS
  carries no engagement proof either way (`guard_decisions: 0` in `gates`); the gate's hollow / census checks still apply.
- In-page format changes (e.g. a KV record layout with the same byte shape) are invisible to the precheck; only the gate
  (L1, probe, controls) can see them.

**Classification on the repaired kernel's gate (fix after the first d_r1-copy GPU run).** A repair turn that returns
`fused:false` naming numerics is first gated (the official `fuse_gate check` of its last commit, `gate_r<i>.json`, as
for a `fused:true` turn): a PASS is a repair; a failure is classified on THAT gate with the round's evidence and the
turn's class (`classify_r<i>_agent.json`). The gate before the turn saw the unrepaired kernel (on d_r1 the seed's
`compile`), so its structural class would hide the numerics failure the turn reports. The evidence's `captured.path`
may list several files (`, `-separated, a JSON list, globs, `{a..b}` / `{x,y}` braces); every entry must match an
existing file.

Final review fixes: a turn that gives up (null / fused:false without a numerics claim) after a numerics-classified gate
ends `requalify_failed` (agent) and still carries that classification and, for class `numerics`, the recommendation; a
claimed numerics turn whose official gate fails ends with that gate's category (e.g. `handoff_race`), not `agent`; any
`numerics ...` wording of the turn's class is passed to `classify` as `numerics`. `captured.path` entries are split at
commas outside braces / parentheses, brace expansion is capped (4096 patterns), and every entry must match a regular
file.
