# Harness addendum — optimizing a persistent monokernel layer

The target is `kernel_src/mk_<kind>.py` + `kernel_src/mk_adapter.py`: ONE persistent FlyDSL kernel per
rank that computes a whole decoder layer for one decode step, including the in-kernel TP all-reduce. The
correctness reference is the framework's own native layer (two-leg overlay: the baseline leg runs the stock
class, the candidate leg rebinds it to `Mk<LayerClass>`). The seed you start from already passed
`fuse_gate` (correct, one launch per layer); it may be slower than native.

**Your speedups are relative to the fused seed, not to native.** The task's `meta.json` carries
`perf_baseline: {"kind": "kernel_src", "dir": "seed_src", "sha256": "<seed tree>"}`: the timing legs bind
`seed_src/` (a snapshot of the seed) as the baseline, exactly like the candidate's `kernel_src/`, so
`GEAK_*_SPEEDUP` = seed time / candidate time and > 1 means faster than the seed. The receipt records
`perf_baseline` (kind, dir, seed sha256). If `seed_src/` no longer matches the marker's sha256 the unittest
prints `PERF_BASELINE: FAIL` and runs nothing. Correctness is still judged against the native layer. The
lane's numbers only decide which round to commit; the only reported number is the one the workflow
measures after the lane (walkback, against native, see below).

In the paths below, `MK_KNOW` is the directory of this file, `MK_SCRIPTS` is `MK_KNOW/../scripts`, and
`GPU_LOCK` is `$SKILL_DIR/scripts/gpu_lock.sh`.

## Running the oracle (every role)
- Always `cd <task> && bash $GPU_LOCK $GPU_ID python3 unittest.py [--correctness|--benchmark]`.
  `GPU_ID` is **one whole TP group** (the lane's `group:<ids>` spec, `job_gpu_ids`): one `gpu_lock.sh`
  call holds every GPU of the group for the whole command. The unittest sees that the leased set already
  is a full group (`tp_group_lock` passes it through), spawns one process per rank, and reports
  rank-agreed results. Never set `HIP_VISIBLE_DEVICES` yourself, and never run a rank by hand on a GPU
  you have not leased.
- For a multi-rank probe of your own (rocprofv3, a micro-benchmark, a debugging script), run it inside
  the same kind of lease, `bash $GPU_LOCK $GPU_ID <cmd>`. The command sees `HIP_VISIBLE_DEVICES` set to
  the whole group and must start one process per rank itself.
- The oracle files (`unittest.py`, `cases.py`, `meta.json`, `reference_io/`, the vendored harness) are
  integrity-pinned. The unittest refuses to run once any of them changed. `seed_src/` and the
  `perf_baseline` marker in `meta.json` are the timing baseline: never edit them either. The sha256 check
  only catches accidental edits; the walkback gate against native is what decides.

## What the numbers mean (benchmark_engineer / verify_engineer)
- Per-case time is device time under **CUDA-graph replay** inside the framework's `graph_capture()`,
  with an L2/MALL flush and a cross-rank barrier before each sample. It is the median over samples of
  the **slowest rank**. That is the serving number; there is no separate eager number to optimize.
- The baseline leg is the fused seed (`perf_baseline`), so speedups are vs the seed. Report them as such;
  never present them as a speedup over native.
- `GEAK_WEIGHTED_SPEEDUP` (when a workload is set) weights the decode widths by serving frequency. It
  is the primary target; `GEAK_GEOMEAN_SPEEDUP` is secondary.

## Hard gates
1. `CORRECTNESS: PASS`. That covers eager goldens, random parity against the native layer, graph replay
   across widths, sequences and output independence, on every rank. Every comparison is against the
   output the native leg produced for the same check. `meta.tol` is calibrated against measured native
   error and negative controls; never loosen it.
2. **One launch per layer per rank** on the eligible path, and none of the native layer's kernels. A
   candidate that splits back into several kernels, or falls back to the native path for eligible
   widths, is not a monokernel.
3. **The outputs come from the kernel.** With every `@flyc.kernel` body of `mk_<kind>.py` emptied, the
   correctness check must fail. The adapter computes nothing itself: it calls no `self.<submodule>(...)`.
4. **Every cross-workgroup or cross-GPU wait goes through `mk_runtime` with a deadline.** No bare spin
   loops. `kernel_src/mk_runtime/` stays identical to the shared runtime (a runtime bug is reported, not
   patched in the candidate).
5. **Launch epoch from the device** (`launch_begin`/`launch_end`). Nothing that changes per step is
   passed from the host, so graph replay stays correct.
6. **The decision on the native path is identical on every rank**, so no rank waits on a peer that
   took the other path.
7. **Memory.** No per-call allocations other than the output tensors. Any weight repack is one-time,
   keyed by `data_ptr`, and its bytes are reported.

Stage boundaries are not a gate: merging stages (a norm into the GEMM before it, two GEMMs sharing an
activation read) is legal. `kernel_src/mk_stages.py` may go away; while it exists the final gate re-runs
the per-stage tests through it and only records the result.

## Gate before you accept (verify_engineer)
Gates 2, 3 and the runtime part of 4 are checked by a script, not by the unittest (bare spin loops are
not caught by it: review the code for them). After a candidate passes the unittest, run on your
clean copy (it takes its own GPU lock on the pool you name: do not wrap it in `$GPU_LOCK`; ~5 minutes,
detached as the process rules say):

    GPU_LOCK=$GPU_LOCK GPU_POOL=$GPU_ID python3 $MK_SCRIPTS/fuse_gate.py check --task $CANONICAL \
        --kernel-src <clean copy>/kernel_src --phase optimize --quick --out $VERIFY_DIR/fuse_gate/gate.json

It prints one JSON object and `FUSE_GATE: PASS|FAIL` on stderr. On `"ok": false` mark the candidate
failed and put its `problems` in your notes, even when the speedup improved. Engineers can run the same
command with `--static-only` (seconds, CPU only) before handing a patch over.

After the lane, the workflow runs the full gate (L1 in a fresh copy, hollowed kernel, launch census, the
per-stage record) on your final state against the ORIGINAL frozen task (baseline: native) and walks back
over the round commits; a state that fails is never installed, and the speedup reported is the gate's
(vs native), not the lane's (vs the seed). A round built on a violating candidate is wasted.

## Monokernel skills (tech_lead / engineers)
Read `MK_KNOW/mk_skills/INDEX.md` before planning. It lists recipes for this kernel class (per-stage
timeline, CU rebalancing, tile hand-offs, all-reduce fusion, weight streaming, split-KV decode
attention, XCD placement) with the symptom each one addresses. Measure first (the timeline skill), then
pick the skill whose symptom you see; the skills are directions, the oracle and the gate decide.
