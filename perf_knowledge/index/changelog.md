# Changelog — perf_knowledge build progress

## P0 (2026-06-08) — scaffold
- Directory skeleton (index, 10–99).
- index: README, conventions, sourcing_rules, taxonomy, sota_matrix (seed), sota_registry.yaml
  (schema + seed), decision_trees, glossary, this changelog.
- Templates: _templates/sota_card_template.md, operator_overview_template.md.
- Sample operators (style references): dense_gemm (overview + backends: flydsl, triton, hipblaslt, aiter),
  attention_prefill_fmha (overview + backends: ck_tile).

## Planned
- P1: hardware (CDNA1–4) + languages (top-10) + backends (top-10).
- P2: operators Cartesian SOTA cards (the bulk, ~50 operators × ~10 backends).
- P3: optimization + quantization + profiling + workflows.
- P4: case_studies + generate/validate sota_registry.yaml from cards + wire into e2e_workflow.

## P1 (2026-06-08) — foundations done (~104 files)
- hardware/ (27): shared matrix-core/memory/numerics + CDNA1/2/3/4 deep (incl. CDNA4 block-scaled MFMA, MXFP, FP6@FP4 rate).
- languages/ (42): triton_amd, flydsl (on-box source), hip_cpp, composable_kernel(ck_tile), asm_mfma, tilelang, rocwmma, hipkittens, mojo, cutlass_port(na).
- backends/ (35): aiter(on-box pin a6bb4993), hipblaslt, composable_kernel_lib, rocblas_tunableop, flash_attention_rocm, mori_rccl, miopen, pytorch_inductor, sglang_kernels, vllm_kernels.
- reference/repo_index.md seeded; old-base links repointed (perf_knowledge self-contained); all files have frontmatter + ## Sources.

## P2 quant operators (2026-06-08) — quantization op family done (33 files)
- operators/quant_dequant_fp8 (9): overview/tuning/numerics/fusion + backends triton, hip, asm, aiter, vllm_kernels.
  e4m3/e5m2, per-tensor/per-token/per-block dynamic+static quant+dequant; FNUZ(CDNA3)↔OCP(CDNA4) split; 224 ROCm cap.
- operators/quant_int8 (8): overview/tuning/numerics/fusion + backends triton, hip, aiter, vllm_kernels.
  SmoothQuant W8A8 per-token×per-channel, symmetric+azp, INT32 accumulate; CDNA1/2 fallback.
- operators/quant_fp4_mxfp (8): overview/tuning/numerics/fusion + backends triton, hip, ck, aiter.
  MXFP4/MXFP6 32-elem E8M0 block scale; CDNA4-only HW (FP6@FP4 rate, scaled MFMA); gfx942 simulation/FP4BMM crash noted.
- operators/kv_cache_quant (8): overview/tuning/numerics/fusion + backends triton, hip, aiter, vllm_kernels.
  fp8/int8 paged KV store/load quant (slot_mapping), fused QK-norm+RoPE+write+quant; per-tensor/block scales.
- numerics.md is the depth focus per op; all grounded on on-box ROCm/aiter@a6bb49937 + vllm-project/vllm csrc + OCP MX spec.
- Cross-linked [[...]] to scaled_quant_gemm, fused_norm_quant, attention_decode_paged, paged_kv_copy, rope/mrope, hardware/cdna4_mi350.

## P2 (2026-06-08) — operator Cartesian cards (~420 files)
- 54 operators × {overview,tuning,numerics,fusion} + 204 backend SOTA cards.
- Families: GEMM(7), attention core(5)+advanced(5), norm/act/pos(9), MoE(4)+collectives(4), quant(4), embedding/sampling(3), elementwise/reduction(5), conv(3), data-movement(5).
- Every card sourced; heavy on-box corroboration (aiter@a6bb4993 MLA/paged-attn/gated-delta/sampling/quant/shuffle, vLLM csrc, mori).
- Normalized backend card filenames to canonical taxonomy ids (ck/fa_rocm/mori/rccl); 0 id↔filename mismatches.

## P3 (2026-06-08) — cross-cutting sections (41 files)
- optimization/ (12): occupancy, LDS/bank-conflicts, MFMA scheduling, pipelining, vectorization, XCD/L2, grid sizing, autotuning, roofline, fusion, numerics.
- quantization/ (10): formats, FNUZ-vs-OCP, MXFP block-scaling, scaling strategies, Quark calibration, accuracy gates, HW support matrix, KV quant, deployment recipes.
- profiling/ (10): rocprofv3/rocprof-compute/rocprof-sys, counters, bottleneck flow, roofline, traces, benchmarking methodology, engagement verification, pitfalls.
- kernel_workflow/ (9): single-kernel ladder, e2e model flow, GEMM tuning recipe, attention backend selection, kernel integration, GEAK authoring, backend choice, bring-up checklist.

## P4 (2026-06-08) — index + case studies + audit
- index/sota_matrix.md + sota_registry.yaml AUTO-GENERATED from card frontmatter (index/_gen_registry.py): 54 ops, 204 entries, YAML-valid.
- case_studies/ (by_model + by_kernel) from validated wins.
- Full-tree link audit: 0 broken relative links (excl. templates' placeholders).

## Landscape survey (2026-06-09)
- landscape/ (7 docs, ~2.1k lines, ~200 sources): 6 parallel research sweeps + synthesis README.
- multi_backend_libraries, authoring_dsls, ai_kernel_agents, autotuning_frameworks, amd_sota_2026, serving_stack_registries.
- Headline borrows: registry v3 (ranked list keyed by (op,gen,dtype,regime) + variant-qualified backends + dispatch seam + tuned_config + exclusions); reward-hacking-proof correctness gate; Triton→Gluon→TileLang/HipKittens authoring ladder; CDNA ping-pong scheduling prior; Gluon near-peak GEMM (hipBLASLt no longer the bar); add Gluon+HipKittens columns to matrix.

## SOTA refresh (2026-06-09) — Gluon + HipKittens + number refresh + CDNA prior
- Added **Gluon** (Triton low-level dialect): languages/gluon/ (overview, programming_model, gemm_cookbook) + backend cards dense_gemm/scaled_quant_gemm/quant_fp4_mxfp (FP16 1489@98.75%, BF8 3257@99.72%, MXFP4 5255@92.41% — AMD-measured MI355X). Added `gluon` to taxonomy.
- Added **HipKittens** (arXiv 2511.08083) backend cards: dense_gemm, scaled_quant_gemm, attention_prefill_fmha, gqa_mqa_attention, rmsnorm, rope (academic SOTA; honest losses kept e.g. AITER MHA bwd seq8192).
- Matrix generator: authoring langs (gluon/hipkittens/…) now column-grouped after core 6. Matrix+registry regenerated: 225 cards, 225 entries, YAML-valid; gluon/hipkittens columns live in GEMM/attention/norm families.
- **CDNA wave-scheduling prior** added to optimization/mfma_scheduling.md: wave-specialization underperforms on CDNA3/4 → 8-wave ping-pong / 4-wave interleave (HipKittens; adopted in AMD CDNA4 GEMM blogs).
- Number refresh (34 files): GEMM (hipBLASLt 2750/3130 bar beaten by 8-wave 3204), attention (concrete ROCM_AITER_FA 3.6-4.4x, MLA 1.33-1.52x + gfx942/gfx950 nuance), MoE (FlyDSL 1.6x, Kimi +162%, MoRI 2.56x BW), collectives (3-way adaptive + QuickReduce 3x), norm/quant (PTPC-FP8 2.5x), hardware (MLPerf v6.0 MI355X parity-to-win vs B300).

## FlyDSL authoring docs ingested (2026-06-17)
- Ingested the FlyDSL authoring knowledge from the GEAK FlyDSL **skill** (`AMD-AGI/GEAK@c0a1f937:src/minisweagent/skills/flydsl/docs/`) into perf_knowledge as **reference** (NOT as a skill; the skill's SKILL.md router was deliberately not ingested):
  - `languages/flydsl/authoring_tile_programming.md` — write a first correct `@flyc.kernel` (CuTe tile model, 4 patterns, MFMA ref).
  - `languages/flydsl/authoring_optimization.md` — structure-first optimization workflow (fusion→LDS→MFMA-loop→tuning).
  - `languages/flydsl/authoring_gemm_levers.md` — GEMM authoring levers (tiling/LDS/swizzle/epilogue).
  - `languages/flydsl/debugging.md` — correctness/NaN/zeros/mismatch/compile/hang triage (fills a prior gap).
- Complementary to the existing `languages/flydsl/` (which covers *using* aiter's built-in flydsl GEMM library). Frontmatter records `source_commit` for one-way re-sync; skill-orchestration phrasing neutralized; each file ends with `## Sources`. Cross-linked from overview.md deep-dive map + the dense_gemm flydsl card. sources_index regenerated (630 docs).

## Gluon authoring skill ingested (2026-07-30, re-synced 2026-08-05)
- Ingested the Gluon half of `AMD-AGI/TileProgrammingAgentSkills@541a180` (`.cursor/skills/tile-programming-gluon/`) into `expert_skills/skills/gluon_authoring/`, **pruned to the API surface and the port mechanics**: 14 of 70 reference files (~2.7 k of ~11 k lines) and 11 of 51 scripts. `skill.md` and `reference.md` are GEAK-native rewrites (selector schema + 5 mandated sections); the vendored `references/` are unmodified and `scripts/` carries six corrections, all recorded in `skill.md ## Sources` for return upstream.
- Scope: **API surface + do-not-write list + the two port mechanics, no process**. Content is the Gluon API (`references/gluon/`, 10 pages), what compiles and then costs you (`gluon-negative-patterns.md`, `platform-known-issues.md`), and the two mechanics a Triton->Gluon port needs — **layout recovery through the compiler** (`scripts/ttgir_bridge.py`, which hands the `.ttgir` to upstream's own parser and `layoutToGluon()` rather than carrying a mapping table, with a per-layout round-trip proof and LinearLayout-normal-form equivalence) and **conditional pipeline recovery** (`scripts/{gluon_swp.py,patch_reinject.py,pipeline_survey.py}`, `references/gluon/pipeline-reference.md`).
- The skill fixes **only the port** (`## Procedure` steps 1-3): transcribe the pinned tuned-plain `.ttgir` to layout equivalence, then decide from a `plain@ns=1` control whether this kernel owes a software pipeline at all before recovering one, closing on bit-parity plus **>=95% of tuned plain**, with a ranked diagnostic list for missing that bar. The port needs no direction fan-out because it is mechanical rather than a hypothesis (any two agents transcribing the same `.ttgir` land on the same layouts); step 4 and beyond are `kernel_workflow`'s ordinary loop.
- **Pipeline recovery is conditional, and that is the point.** No upstream `gluon_to_ttgir` calls `add_schedule_loops` / `add_pipeline` (3.6.0 / 3.7.0 / 3.7.1 / 3.8.0 all checked) while both passes ship in `libtriton` on all four, so the gap is reachable without a rebuild and — via `gluon_swp.py`, which wraps `gluon_to_ttgir` in-process — without editing any installed file. But of eight measured kernels only two owed a real debt: four had a champion compiled at `num_stages=1` and two shipped a `num_stages` that was itself a pessimisation. Hence step 2a measures before it injects.
- **Deliberately not vendored: the entire optimization regime** — round loop, hardware budget / roofline models, the profiling pipeline (rocprof / ATT / PMC), the lever-card catalogue, bound-class signals, the escalation gate, orchestration, experiment records, benchmark hygiene, and the workload strategy pages. Deciding what to try next and how much budget to spend is `kernel_workflow` / `e2e_workflow`'s job; vendoring a second regime inside an advisory prior would have put it in competition with the workflow's own search. Retained files still cite the dropped paths in 64 places — registered as dead-by-design in `skill.md ## Sources` and `reference.md`, with hardware questions redirected to GEAK's own `perf_knowledge/hardware/`.
- **No operator cards and no new operator.** The index is untouched by content: same 54 operators, same 225 cards, no `taxonomy.md` change. Only `expert_skills/index.yaml` gains the new skill.
- Deliberately **no SOTA cards** in this ingest. No Gluon attention kernel exists, forward or backward, published or measured, so any card would have been a route sketch rather than a result — and a `sota_card` whose measured column is empty invites being read as evidence. Cards land when there is a Gluon number to anchor them; until then the skill carries the mechanics and `languages/gluon/gemm_cookbook.md` carries the one real Gluon measurement AMD has published (near-peak GEMM on gfx950).
- The skill lands as `validation.status: draft` (no on-box Gluon A/B), so it is **not** auto-applied; `use_expert_skills` remains default-OFF and the OFF-identical regression is unaffected. Upstream stays the SSOT; this is a one-way snapshot recorded in `## Sources`.

## FlyDSL attention-authoring levers + gfx942 wave-count correction (2026-08-12)
- Ingested `Attention-Kernels/geak_trans_py2flydsl/fmha_backward/FMHA_BWD_FlyDSL_Skills.md` (882-line first-party build playbook) as a **four-tier merge**, not a copy: the dimension-agnostic levers became a new language card, the regulated procedure an expert skill, the numbers a SOTA card, and the transferable mechanisms amendments to existing `optimization/` cards. Measured on gfx942 MI300X/MI325X, ROCm 7.1.0, SPX/NPS1: a fused five-GEMM MLA 192/128 causal varlen backward at **715–745 µs** vs **984 µs** for aiter's ASM backward with V padded 128→192, and **1.49× / 1.79×** e2e against the two aiter configurations.
- **New**: `languages/flydsl/authoring_attention_levers.md` — the sibling `authoring_gemm_levers.md` had no counterpart for **fused multi-GEMM** kernels, which is where FlyDSL authoring actually differs: the binding constraint is the per-wave resident *operand* set against the 256 arch-VGPR cap, not the tile size, so a GEMM's register intuitions invert. Carries the three pre-code decisions (fusion boundary as a symbolic FLOP ratio, MFMA fragment orientation, which output goes on atomics), the geometry derivations with their divisibility constraints, six ordered levers, five verification gates and the anti-pattern table — all in terms of `HD_QK`/`HD_V`/`BM`/`BN`/`NW`, with the 192/128 build cited as one resolution rather than a default. Linked from `overview.md`'s deep-dive map.
- **New**: `operators/mla_attention/backends/flydsl.md` (`status: sota`, `gens: [gfx942]`, `regimes: [training]`) — the first FlyDSL card for any attention operator and the first backward/training card in the attention family, framed as the measured instance of the levers card. `mla_attention/overview.md` gains `training` to its regimes and a "Training / backward" shape regime documenting the dispatch trap: aiter's gfx942 ASM bwd is gated on `hdim_q == hdim_v` and its ASM *forward* on `hdim_v == 128`, so **no aiter configuration on gfx942 gets both fast**. Registries regenerated from card frontmatter (226 cards; note `_gen_registry.py` writes LF while the committed indices are CRLF — restore CRLF after running it, or the whole file shows as changed).
- **New**: `expert_skills/skills/flydsl_fused_attention_backward/` (`scope: kernel`, `operator: [attention_prefill_fmha, gqa_mqa_attention, mla_attention]`, `regimes: [training]`, `gens: [gfx942, gfx950]`, `to_backend: flydsl`, `isolated_speedup_min: 1.10`). Deliberately **not** an MLA-192/128 selector: the procedure is the same for any fused attention backward, so the selector is the attention family restricted to `training`, and the bar is the shape-independent structural win — the instance's 1.38×/unit-work also collects the baseline's padding tax, which exists only on gfx942 with asymmetric head dims. `regimes: [training]` is what guarantees no prefill/decode kernel can match it, so nothing on a serving path is touched. The manifest measures **two** shape classes (symmetric head dims where a tuned backward dispatches natively, as the generality/do-no-harm run, and the asymmetric instance at `expect_min: 1.25`) and marks gfx950 and non-causal `reverify_knobs` rather than carrying the ratio over. Lands **`draft`** — first-party numbers, but the manifest has not been re-run through `validate_skill.py`, so it is not auto-applied.
- **Correction, not just an addition — and scoped so no GEMM guidance moves.** `optimization/mfma_scheduling.md` previously carried "reach for 8-wave ping-pong or 4-wave interleave" as an unqualified gfx942/gfx950 prior, and `operators/gqa_mqa_attention/backends/hipkittens.md` said "4-wave interleave often wins the backward" — both inherited from HipKittens §3.3.2, author-reported on MI355X and never re-measured. The amendment states the **decision rule** (is the per-wave resident set accumulator-bound and retileable, or operand-bound and scaling with the work slice?) with a two-row table for which way each resolves, and explicitly records that **the GEMM prior is unchanged** — dense/scaled GEMM keeps both starting points and their documented ranking. Only the attention-backward half is corrected, with the measured counter-example: every 4-wave build 15% slower, all shuttling AGPRs, because halving the wave count doubles the per-wave K/V/Kᵀ set against a **256 arch-VGPR cap that does not move with occupancy**. `languages/hipkittens/primitives.md` and the GQA card now scope the paper's backward row to its own shape (symmetric `hdim=128`, non-causal, MI355X). Per the sourcing doctrine the on-box measurement outranks the vendor-labeled claim; HK's own numbers are left intact.
- **Transferable mechanisms** amended into the cross-cutting cards, each with its measured delta and its mechanism: `lds_and_bank_conflicts.md` §5 — **read an operand in the awkward orientation rather than materialising the transpose** (−19%; conflict-free by construction, no XOR swizzle, since the feared conflict lives on the scatter side of a materialised transpose); `occupancy_and_registers.md` — **count `v_accvgpr` moves, not scratch** (AGPR shuttling never appears as `private_seg_size`, so a build can report *less* scratch and be 15% slower), plus the corollary that dropping wave count does not relieve arch-VGPR pressure; `xcd_l2_locality.md` — dispatch order as a **makespan** lever (longest-job-first grid axis, −20%, matching 114/144), model **8 static XCD queues of ~38 CUs** rather than one CU pool, and empty workgroups are free appended but **+29% interleaved**; `languages/flydsl/authoring_optimization.md` — the register-allocation gate as a per-step check, with the two measured spill regressions (−8.6% hoisting address math, −36% folding to one barrier) and why `s_barrier` ending a scheduling region makes branch-free staging worth 7.3%.
- **One doctrine conflict resolved rather than papered over.** `profiling/benchmarking_methodology.md` mandated median-of-7-with-spread; the playbook mandated the minimum, because sustained replays throttle and the median of an *unchanged* kernel drifted 438 → 534 µs. Added as a **scoped exception**: minimum-over-interleaved-replays for isolated single-kernel variant sweeps (build all variants up front, time round-robin in one process, no CUDA graphs), median+spread unchanged as the e2e rule.
- **Transferable mechanisms are written rule-first**, with the 192/128 build demoted to a labelled measured instance in each: the LDS rule is stated as "an MFMA operand does not need its contraction-axis elements to arrive in one load", the register rule as "scratch is not the whole spill surface", the dispatch rule as "when per-block cost varies systematically along one grid axis, put that axis on the slowest one". Each holds for any kernel with the stated property; the attention backward is just where they were measured.
- **No new operator, and nothing existing changes behaviour.** Backward is a `regime` in `taxonomy.md`, not an operator, so the taxonomy is untouched: same 54 operators, 226 cards. No existing card's recommendation is reversed, no default or tuned config is altered, and the one prior that is qualified (wave count) is qualified only for operand-bound kernels. The new skill is `draft` and `regimes: [training]`, so it cannot fire on any current inference path even with `use_expert_skills` on (itself default OFF).

## Multi-GPU fusion cards (2026-12-01)
- **New**: `optimization/multi_gpu_fusion/` (README + 5 technique cards): when a multi-rank fusion pays
  (three per-edge conditions, cheaper-lever ladder, wait vs launch, wrong-reason acceptance, staged
  fusion), tile dependency graph + idle engines + CU partition, synchronization and liveness with the
  gfx950 lowerings, debugging a fused kernel (truncation ladder, watchdog, regalloc-exposed faults),
  measurement (rank-max interleaved A/B, JIT arm isolation, positive control, overlap meter).
  Distilled from GEAK `mode=mega` runs on 8x MI355X and public megakernel work; method only, no
  operator's answer.
- **New**: `case_studies/by_kernel/megamoe_ep8_mi355x.md`: MegaMoE EP8 size regimes, measured
  baselines and fused results per tokens/rank, operator traps, the positive-control recipe.
- Cross-links from `optimization/README.md`, `optimization/kernel_fusion_strategy.md` and
  `case_studies/README.md`. No operator, taxonomy or SOTA-card change.

## MI355X multi-GPU fusion results (2026-12-09)
- **New**: `case_studies/by_kernel/mega_attention_mi355x.md`: four TP4 attention regions on MI355X (output
  boundary, whole verify block, context-parallel tail, DSA verify block): what fused, what limited it, starting
  from a stored implementation.
- **New**: `case_studies/by_model/glm53_tp4ep4_l3_mega_mi355x.md`: GLM-5.3 TP4/EP4 decode, L3 mega fusion of the
  attention and MoE blocks, results to e2e and why the ceiling was low.
- Two learned cards (`mega_moe`, `mega_attention`, gfx950 decode) from the GLM-5.3 run.
- **New**: `case_studies/by_kernel/mega_moe_mi355x.md`: five MoE regions on MI355X (MegaMoE EP8 small and large
  tokens/rank, a replicated-activation TP/EP block, the GLM-5.2 and GLM-5.3 MoE regions): what fused, what limited
  it, the stored starting points.
- `case_studies/by_kernel/megamoe_ep8_mi355x.md`: the full size table (1 to 16384 tokens/rank, decode buckets 128 /
  256 now covered by a single kernel at 1.15-1.19x), the 64-token roofline steps, and what the deployed workload calls.
- **New**: `case_studies/by_kernel/fusion_geak_vs_bare_claude_code_mi300x.md` (the two L3 cases against a bare
  Claude Code session, measured on MI300X), `optimization/multi_gpu_fusion/l3_regions_by_model.md` (L3 regions per model and config) and
  `optimization/multi_gpu_fusion/mi355x_stack_notes.md`; `when_to_fuse.md` gains the measured fuse-or-tune rules.
