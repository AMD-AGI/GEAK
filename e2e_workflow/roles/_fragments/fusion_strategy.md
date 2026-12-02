# Fusion strategy

Read by the System Architect (`PHASE=strategize` step 1e, `PHASE=plan_milestone` step 6) when `kernel_fusion=true`
and the fusion profile found regions. It ADDS fusion regions to the kernel track; single kernels route as before.

## What you are given
- `FUSION_CANDIDATES`: regions (`roles/fusion_analyst.md`) with `id`, `rank`, `level`, `region`, `kernels` (device
  kernels in order), `phases`, `m_range`, `seam.target_callable`, `region_pct_device_time`, `est_gain_pct_expected`,
  `single_kernel_gain_pct_expected`, `route`, `difficulty`, `bitwise_exact`, `exclusive_with`, `fallback`. Do not
  route a `route: "single_kernel"` region; its kernels stay ordinary kernel candidates.
- `FUSION_RECOMMENDED`: the analyst's non-conflicting picks, best first.
- `FUSION_TOPK_JSON`, `FUSION_REPORT`: the full analysis; read them before deciding.
- `IMPLEMENTABLE_LEVELS`, `UNSUPPORTED_PATTERNS`, `OPERATOR_CONSTRAINTS` (binds you, when present).

## Feasibility Review: which regions go on
Judge each candidate yourself (numbers, report, digest, source): no count limit, no minimum gain beyond the kernel
track's own bars. In `strategy.md`, say why for each pick and each one left out. Hard lines: the region must be
authorable by rebinding ONE Python callable covering it (`seam.target_callable`) that the live server actually runs
(check the trace launch frames); and its level must be in `IMPLEMENTABLE_LEVELS`, outside `UNSUPPORTED_PATTERNS`.

## Routing a region
A picked region is ONE entry of `kernel_candidates` (never `head_candidates`), the usual shape plus `fusion_id`:
```
{"short_name": "kf_<id>", "fusion_id": "<id>", "classification": "fusion", "pct_gpu_time": <the region's share>,
 "regime": "prefill|decode|both", "candidate_backends": ["triton"], "amdahl_priority": <pct x plausible speedup>,
 "extract_hint": "<seam.target_callable> and why it is the live one"}
```
- `fusion_id` = the region's `id` exactly; the workflow passes the region's facts downstream by it. A `fusion_id`
  naming no region in `FUSION_CANDIDATES` makes an ordinary kernel candidate.
- `pct_gpu_time` = the sum of the region's kernels' rows in the latest `PROFILE_TOPN` (not `region_pct_device_time`
  once the profile moved); `MILESTONE_MIN_PCT` and Amdahl apply. Drop a region whose kernels are gone.
- Do not route, in the same plan, a single-kernel entry for one of the region's `kernels`.
- A region on a head op (its `kernels` include a routed head's kernel, typically L2) is routed here all the same,
  and that head op stays in `head_candidates` exactly as it would without the region. HeadKernel runs the region
  in the head's slot beside the head's own candidates, against the same reference; the best measured lands. A
  region on no head's kernel may get its own HeadKernel slot if it ranks among the best `head_budget`; else the
  Milestone loop runs it.
- HISTORY names a region tried in a head's slot `<head short_name>:kf_<id>`; it counts as tried.
- Regions rebinding the same callable or overlapping (exclusive_with): route at most one of them at a time; if it
  does not land, its `fallback` (or another) stays eligible later.
- A fused kernel's A/B is held to task accuracy (the workflow adds the gate), not byte parity. Nothing else in the
  kernel track changes.
