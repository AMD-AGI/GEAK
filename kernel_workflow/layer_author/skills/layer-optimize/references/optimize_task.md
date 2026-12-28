# The optimize task (layer-optimize §1-§2)

Folded from OLD `docs/optimize.md` and `knowledge/monokernel_optimize_addendum.md` (now `roles/optimize.md`).

Layout of `W/optimize/task/` (made by `tools/optimize_task.py`, never by hand):

| path | content |
|---|---|
| `reference_io/`, `layer_weights/`, `cache/` | links to the frozen snapshot's large dirs |
| `unittest.py`, `mk_ut/`, `layer_hooks.py`, `hooks/`, `cases.json`, `facts/`, `controls/`, `baseline_overlay/`, `baseline_ref/` | copies of the frozen snapshot (integrity-pinned by `meta.integrity`) |
| `kernel_src/` | the candidate area: starts as the accepted direct seed |
| `seed_src/` | read-only copy of the seed: the timing baseline |
| `meta.json` | frozen meta + the contract verdict's `meta_patch` + `perf_baseline: {kind: "kernel_src", dir: "seed_src", sha256}` |

- Timing legs bind `seed_src/` as the baseline: `GEAK_*_SPEEDUP` = seed time / candidate time. Correctness is
  against the native layer at the calibrated tol (the `meta_patch` tol). A changed `seed_src/` → `PERF_BASELINE: FAIL`.
- The lane edits only `kernel_src/`. Anything else changed makes the unittest refuse to run (integrity) and the
  walkback fail the oracle check.
- The task is a working copy; the acceptance never reads it: the walkback rebuilds every candidate's workspace from
  the ORIGINAL frozen snapshot + `meta_patch`, so nothing the lane did outside `kernel_src/` can leak into a verdict.
- `budget = 0` (nested `kernel_workflow.js mode=layer`) runs no lane: the direct seed is the deliverable.
