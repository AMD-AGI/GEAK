# layer-contract pitfalls (symptom → cause → do → incidents)

Seeds C1-C15 from the S0 skills outline (incident numbers of the OLD campaign notes) and S0b; C16-C22 and the
extensions of C4 / C5 / C7 from the lessons harvest (`Lnn` = `$S/design/lessons/lessons.jsonl`). C12 (stage smoke cut
by a deadline) is dropped with the smoke (signed). Numbers in "incidents" are row data, not criteria; the criteria are
in `judge/CONSTANTS.md`.

| id | symptom | cause | do | incidents |
|---|---|---|---|---|
| C1 | `weak_controls` on a layer with a high noise floor | the control's bug is below the control margin × layer_tol | propose a stronger control for re-freeze (kernel-ut); never loosen | #1 (T25, T09, T26) |
| C2 | (moved) control magnitude | — | control strength is a kernel-ut matter now (`$KUT/references/layer-ut.md` "Control strength"); here only "propose for re-freeze" | #2, L20, L21 |
| C3 | controls caught only by the multi-step sequence check; layer_tol far above the frozen tol | measured inflated by a sloppy LAYER reference | fix the LAYER reference's rounding points before accepting the tol; name sequence-only controls in notes | #4 |
| C4 | fp8 act-quant stage off by one ulp on some groups; native-vs-reference disagreement on many random draws while captured steps pass | `x / scale` vs `x * (1/scale)`; quantiser parameters fitted on one captured input, mixed combination never tried | take them from the provider's source; confirm on random inputs over the full grid (SKILL §3) | #6 (T23), L31 |
| C5 | a whole selection reshuffles (e.g. 35 index top-k swaps in one row) from a single input element one code apart | exact-midpoint tie resolved by an approximate hardware reciprocal | a real numerics difference: derivation flip term, or a probe point after the scores; it stays a FAIL if neither covers it; never widen | #7 (T02), L32 |
| C6 | discrete flips between runs / authors disagree on the bound | flips not in the derivation | put the flip term in the derivation (beyond one step: carry delta, N-6 / C18); refuse only when no bound covers it | #8 |
| C7 | router / top-k ties on an fp32 grid; selection reference fails only on replay / random draws | float64 grid and tie rule instead of the native's | native score dtype, bias order and tie rule; adopt captured ids only below the derived tie bound and only on their own step, count them | #9 (T10), L33 |
| C8 | MXFP4 layer: measured ≈ noise, controls weak | QDQ noise floor | derive the QDQ term; do not tune | #10 |
| C9 | stage check passes, LAYER fails | harness-in vs harness-out value differ (copy / layout before the boundary) | anchor at the value the layer actually consumes | #14 (T07) |
| C10 | quant scheme silently fell back | weights shared / aliased under another scheme | read `loaded_formats`, not the config | #15 |
| C11 | `table_unresolved` | knowledge table coverage gap | identify (run-local), or author the stage; never edit `knowledge/` | #26 |
| C13 | the direct gate reports category `contract` | a reference needs a value no port carries | move the cut; never read the captured boundary inside `ref` (J-P1) | OLD docs/direct_layer.md:465 |
| C14 | single step within tol, the multi-step fresh sequence above its tol (the fresh tol, `judge/CONSTANTS.md`) | empty-cache multi-step accumulation; numerics not at the deployed rounding points | follow the deployed rounding points, or L1 fails after the probe passes | OLD docs/direct_layer.md:86-90 (task C) |
| C15 | the probe passes a stage the layer then fails on | per-port tol too loose (yours; the probe gates on it) | derive port tols as tightly as the layer's; a loose port tol buys nothing (L1 still decides) | S0b R-2 |
| C16 | float64 reference silently loses precision in one stage | dtype-less constant tensor (float32) | dtype on every constant; lint: `MK_CONTRACT_STRICT_LINT=1 python3 -B $CONTRACT_TOOLS/contract_tool.py check-refs ... --steps 1` (a dtype-less constant becomes a problem; off by default) | L35 |
| C17 | native side of a stage aborts in graph capture or differs from the deployed dispatch | raw kernel call / boolean-mask cache write / host sync in `STAGE_IO` native | call the module's own path; integer index writes | L36 |
| C18 | same references, different verdict between two authors; the passing derivation is below measured before the safety factor | flip terms used outside their one-step range; repeated roundings double counted; terms chosen against measured | SKILL §4 rules (N-6: a `requant_flip_bound` term beyond one step is a problem: carry delta through `compose` or feed the flip an RMS upstream bound and re-derive; `derivation_hint.py diagnose` shows the term); replay the derivation; an envelope below measured is wrong, not lucky | L39 |
| C19 | the whole session spent lowering measured, calibrate still fails | the miss was at the fresh-sequence tol (capped by derived) | read which threshold and which term bound the miss (SKILL §8) | L40 |
| C20 | half of the GPU check time spent on references later changed | cut / references edited after full-cost checks | order of work (SKILL §8): iterate with `contract_tool.py check-refs --steps <few>` (CPU), one full dry run at the end | L44 |
| C21 | LAYER much larger than every stage check | an upstream error amplified by a discontinuous stage (activation QDQ inside the layer) | locate the entry point with stage checks anchored at successive captured boundaries; report the decomposition before editing; LAYER itself still starts from the layer inputs (N-4) | L37, L38 |
| C22 | a weak control that shows on one output only (branch vs residual) | single tol = max over outputs | the per-output tol is the stricter remedy but is decided at freeze (`meta.judge_options.per_output_tol`); propose it for re-freeze in `notes` | L41 |
| C23 | `layer_derived above derived_mech` problem | the layer envelope was set by hand above the composition of the port bounds | add the missing term to the port bound that lacks it; never raise the envelope alone (N-7) | L39 |
| C24 | the dry run refuses `LAYER` for reading a captured boundary | `LAYER` started from a captured intermediate (anti self-check hole) | chain every stage reference from the layer inputs; write the missing stage reference (N-4) | L38 (T07) |
| C25 | finish problem `N-5: native_check.json was recorded for another ref_stages.py` (or the N-5 warning: not recorded) | `ref_stages.py` changed after the native check, or the check was never run | re-run your native-vs-ref script on random draws and `native_check.py record` every discrete stage again after each `ref_stages.py` change; `native_check.py check` before the dry run; a stage over its tol needs a fix of the reference or a stated `--residual` | L47, MKREV-5 |

## Examples (not part of the rules)

- C4: SGLang Triton fp8 linear on gfx942 with `SGLANG_USE_AITER=0` is `y_s = absmax / fmax` (divide) and
  `q = x * (1 / y_s)` (multiply by reciprocal); the agent picked `div/div` because it gave zero error on one captured
  input; random draws then failed by several tol; `mul_recip` gave 0 differing fp8 elements (T23).
- C5: DeepSeek-V4-Flash vLLM, q-lora fp8 quant in `fused_qk_rmsnorm_group_quant`: quotient exactly 84.0 (midpoint of
  80 / 88); reference RNE → 80, native `v_rcp_f32` → 88; one element explained all 35 index top-k swaps (T02).
  Standard kept: T02 stays failed.
- C7: vLLM `topk_sigmoid` with a large correction bias selects on the fp32 grid, lower-id ties; a float64 reference
  failed on graph replay by orders of magnitude (T10).
- C18: T26: a derivation with bf16 truncation at every store and flips beyond one step was below measured before the
  safety factor; another author's derivation with identical check-refs was twice as large (open semantics resolved by
  N-6: a flip term beyond one step is a problem; the fix is to carry delta, MKDEV2-6).
- C19: T26 t2: fresh peak just below the fresh tol (= derived) while the agent chased measured.
- C21 / C24: T25: LAYER error entirely via the chained attention partial and MXFP4 activation QDQ; T07: LAYER started
  from a captured attention partial (now refused).
| C25 | Direct passes, the final verdict refuses "attention backend ROCM_ATTN (LHBNC KV layout)" | vLLM ROCM_ATTN keeps the per-layer KV cache K/V-outermost (LHBNC: K and V pools num_blocks pages apart; the engine log prints the layout); the capture copies pages contiguously, so facts and the contract's kv_strides read block-outermost and the direct gate hands the candidate a block-outermost copy: nothing before handback sees the real layout | when `draft_report.json` names a backend whose server layout is LHBNC (or the native rank log says so), record it in `refusals.json` and REPORT.md as a Direct blocker for this regime (the handback check refuses it: design v3 §7.3 #2) instead of letting Direct author a kernel that cannot be handed back; never change the serving layout to pass | MKE2E T13; OLD diag_t13_handback |
