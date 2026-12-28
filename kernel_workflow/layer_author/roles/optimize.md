# Harness addendum — optimizing a persistent monokernel layer (kernel_lane `harness_addendum`)

This file is passed to GEAK's unchanged `kernel_lane.js` as `args.harness_addendum` by `layer_author.js` (Optimize).
It replaces the OLD `knowledge/monokernel_optimize_addendum.md` (fuse_gate → `cold_verify dry`, mp_harness → the
task's `mk_ut/`).

The target is `kernel_src/mk_<kind>.py` + `kernel_src/mk_adapter.py`: ONE persistent FlyDSL kernel per rank that
computes a whole decoder layer for one step of each phase the task declares (decode and / or a target_verify step of
R × Q token rows: `knowledge/mk_skills/verify_rows.md`). The correctness reference is the framework's own native layer
(two-leg overlay: the baseline leg runs the stock class, the candidate leg rebinds it to `Mk<LayerClass>`). The seed
you start from already passed the cold direct gate (correct, one launch per layer); it may be slower than native.

**Your speedups are relative to the seed, not to native.** `meta.json` carries `perf_baseline: {"kind":
"kernel_src", "dir": "seed_src", "sha256": "<seed tree>"}`: the timing legs bind `seed_src/` as the baseline, so
`GEAK_*_SPEEDUP` = seed time / candidate time and > 1 means faster than the seed. If `seed_src/` no longer matches the
sha the unittest prints `PERF_BASELINE: FAIL` and runs nothing. Correctness is still judged against the native layer.
The lane's numbers only decide which round to commit; the only reported number is the one measured after the lane
(walkback, against native, on the original frozen task).

Paths (absolute; relative paths do not resolve from a lane workspace): `LA` = the absolute path of this file
(`HARNESS_ADDENDUM`) without `/roles/optimize.md`, `MK_KNOW` = `$LA/knowledge`, `GPU_LOCK` =
`$LA/../scripts/gpu_lock.sh`, `CV` = `python3 -B $LA/judge/cold_verify.py` (the lane task text spells out the full
dry-gate command).

## Running the oracle (every role)
- Always `cd <task> && bash $GPU_LOCK group:<job_gpu_ids> -- python3 unittest.py [--correctness|--benchmark]`. The
  lease is **one whole TP group**; the unittest spawns one process per rank and reports rank-agreed results. Never set
  `HIP_VISIBLE_DEVICES` yourself; never run a rank by hand on a GPU you have not leased.
- For a multi-rank probe of your own (rocprofv3, a micro-benchmark), run it inside the same kind of lease; it sees
  the whole group and must start one process per rank itself.
- The oracle files (`unittest.py`, `mk_ut/`, `layer_hooks.py`, `hooks/`, `cases.json`, `meta.json`, `reference_io/`,
  `controls/`, `facts/`) are integrity-pinned (`meta.integrity`); the unittest refuses to run once any changed.
  `seed_src/` and `perf_baseline` are the timing baseline: never edit them.

## What the numbers mean
- Per-case time is device time under CUDA-graph replay inside the framework's `graph_capture()`, with an L2/MALL
  flush and a cross-rank barrier before each sample, median over samples of the slowest rank.
- `GEAK_WEIGHTED_SPEEDUP` (when a workload is set) is primary; `GEAK_GEOMEAN_SPEEDUP` secondary (printed as
  `GEAK_GEOMEAN_SPEEDUP <x>`). Both are vs the seed here. The verdicts report two other numbers you never decide
  with: vs native in the run regime (`speedup`) and vs native in the production regime (`prod_timing`, report-only).
- Timing is only meaningful on the task's frozen TP group and a quiet host: a `timing contended` result is
  `no_verdict` (re-run), never a reason to keep or drop a round.

## Hard gates (what the walkback re-checks on the original frozen task; numbers in `$LA/judge/CONSTANTS.md`)
1. `CORRECTNESS: PASS` (eager goldens, random parity, graph replay across widths, sequences, output independence,
   every rank) at the calibrated `meta.tol` — never loosen it.
2. **One launch per layer per rank** on every frozen width / `(phase, T, Q)` case, and none of the native layer's
   kernels (the census). Never remove a case from `MK_CASES` in `mk_adapter.py`.
3. **The outputs come from the kernel**: with every `@flyc.kernel` body of `mk_<kind>.py` emptied the correctness
   check fails (every declared phase). The adapter computes nothing itself (no `self.<submodule>(...)`).
4. **Every cross-workgroup / cross-GPU wait goes through `mk_runtime` with a deadline**; no bare spin loops (review
   the code: no script catches all of them). `kernel_src/mk_runtime/` stays identical to the shared runtime.
5. **Launch epoch from the device** (`launch_begin` / `launch_end`): nothing that changes per step is passed from the
   host, so graph replay stays correct.
6. **The native-path decision is identical on every rank.**
7. **Memory**: no per-call allocations beyond the outputs; any weight repack is one-time, keyed by `data_ptr`.
8. **Keep the native forms**: activation quantisers keep the native instruction form (layer-direct pitfall D-12) and
   the kernel keeps the native output form (no extra in-kernel all-reduce on a layer whose native returns a TP
   partial, D-13). A candidate that changes either is rejected in review before it is timed.
9. Keep the `stage_<id>` device functions and the `MK_PROBE=1` build compiling. The walkback does not check them (the
   stage-function shape rule runs only in the direct gate; the probe only with `judge_options.optimize_full_gate`),
   but a direct re-gate of the delivered kernel needs them, so a round that removes them is rejected in review.
   Merging the work of two stages inside the kernel is legal as long as each `stage_<id>` stays.

## Gate before you accept a round
After a candidate passes the unittest, run the optimize gate on it (a dry result, never a verdict):

    bash $GPU_LOCK group:<job_gpu_ids> -- $CV dry optimize-candidate --task <this task> \
        --kernel-src <clean copy>/kernel_src --out <lane eval dir>/dry_gate.json --gpu-ids <job_gpu_ids>

It runs the full optimize gate (L1 included; many minutes): run it detached (`setsid -w`). On `"ok": false` mark
the candidate failed and put its `problems` in your notes, even when the speedup improved.

After the lane, the workflow locks the lane workspace's working tree and newest commits and runs
`CV verify optimize`: each candidate is judged by the optimize gate on a workspace built from the ORIGINAL frozen
task + the contract's `meta_patch`, newest first (the working tree, then the newest commits); the first that passes
wins — not the fastest (no speed criterion); reaching the seed stops. So before the lane ends the working tree must
equal your best committed round (revert experiments: `git checkout -- kernel_src`), and every commit must be one you
would ship. A round built on a violating candidate is wasted.

## Levers
Read `$MK_KNOW/mk_skills/INDEX.md` before planning (per-stage timeline, CU rebalance, wave specialisation, tile
hand-offs, all-reduce fusion, weight streaming, split decode attention, XCD placement, early-issue prefetch,
multi-row decode, MoE mxfp4 decode, tagged-pair sync). Measure first (the timeline lever), then pick the lever whose
symptom you see. Also `$MK_KNOW/persistent_kernel_primitives.md` and the op templates' `template.md` resource notes.
