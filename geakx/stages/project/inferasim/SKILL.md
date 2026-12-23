---
name: inferasim
description: Project the serving effect of measured kernel candidates with InferaSim, calibrated to a measured profile of the reference deployment, by replaying the reference's own client ledger closed-loop and applying each candidate's UT ratios only to the served time they cover.
---

# InferaSim projection

Follow the [Project contract](../README.md). Everything here runs on CPU; one core is
enough (a replay takes seconds to minutes, a `directions` sweep minutes). Tools live in
`../tools/` (stdlib only); every number they print is labelled simulated or measured.

## Install

InferaSim is part of `params.inferasim.repo` at `params.inferasim.ref`. Simulate mode
prices GEMMs and attention with Origami (`params.origami.repo` at `params.origami.ref`),
which builds against a ROCm toolchain (a GPU node's host has one; no GPU is used). The
`origami` package on PyPI is unrelated. Below, `$INFERASIM_REPO`, `$INFERASIM_REF`,
`$ORIGAMI_REPO` and `$ORIGAMI_REF` are those four parameters.

```bash
git clone "$INFERASIM_REPO" infera && git -C infera checkout "$INFERASIM_REF"
git clone --depth 1 --filter=blob:none --sparse --no-checkout "$ORIGAMI_REPO" rocm-libraries
git -C rocm-libraries sparse-checkout set shared/origami bindings/python/rocm-origami
git -C rocm-libraries fetch --depth 1 origin "$ORIGAMI_REF" && git -C rocm-libraries checkout FETCH_HEAD
cmake -S rocm-libraries/shared/origami -B origami-build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_INSTALL_PREFIX="$PWD/origami" -DORIGAMI_BUILD_TESTING=OFF
cmake --build origami-build && cmake --install origami-build
CMAKE_PREFIX_PATH="$PWD/origami:/opt/rocm" \
    python3 -m pip install --target "$PWD/pylib" rocm-libraries/bindings/python/rocm-origami
export PYTHONPATH="$PWD/infera:$PWD/pylib" LD_LIBRARY_PATH="$PWD/origami/lib:$LD_LIBRARY_PATH"
python3 -c "import origami; assert hasattr(origami, 'select_config')"
```

The bindings need the native library's CMake package first; installing them alone fails
with "Could not find origamiConfig.cmake". InferaSim also needs `numpy` and `pyyaml`.

## 1. Workload

Build the trace from the **reference arm's** client export, with the server's KV page size:

```bash
python3 ../tools/trace.py --export <ref>/aiperf_artifacts/profile_export.jsonl \
    --out "$OUT/trace/ref" --block-tokens <page> --repeat 3
```

Repeat until the replay never runs out of sessions inside the measured window
(score.py's `profiling_completed` stays below `profiling_total`).

## 2. Model and serving flags

Pick the InferaSim preset (`infera/projection/configs/models/`) and check its geometry
against the checkpoint config: layers, hidden, heads, experts and top-k, sparse-attention
settings, the draft/next-n layer. A mismatch is a blocker, not a footnote. Take engine,
precision, TP/EP, speculative method and depth, max running requests, page size and KV pool
from the reference's server command. A forced acceptance length
(e.g. `SGLANG_SIMULATE_ACC_LEN`) is passed as `--speculative-acceptance-length`.

```bash
INFERASIM_DES_DUMP="$RUN/des_dump.jsonl" python3 -m infera.projection.cli pareto \
    --model <preset> --engine <engine> --precision <precision> --parallelism tp<N> \
    --concurrency <C> --scenario trace:"$OUT/trace/ref.jsonl" --trace-duration-s 100000 \
    --mode simulate --spec <method>:<depth> --gpu-arch <arch> --max-num-seqs <R> \
    --kv-block-size <page> --jobs 1 --out-dir "$RUN" -- \
    --speculative-acceptance-length <AL> --des-kv-cache-tokens <pool> \
    --des-kernel-shapes "$RUN/kernels.json" [--kernel-calibration CAL] [--kernel-speedups SP]
python3 ../tools/score.py --meta "$OUT/trace/ref.meta.json" --dump "$RUN/des_dump.jsonl" \
    --gpus <N> --export <ref export> --out "$RUN/score.json"
```

Check flags with `--help` for the pinned ref; the run's `kernels.json` lists every
simulated operation (`op`, `pool`, dims, `est_total_ms`), which the op map names.

## 3. Op map and calibration

Write `$OUT/opmap.json` ([format](../tools/speedups.py)): each profile kernel the
calibration claims, and each UT task's simulator operations per phase. Scope an operation
with `dims`/`ranges` when the simulator's op also covers work the kernel does not do.

Uncalibrated, the simulator has run 1.3–1.7× fast: its kernels are analytical and it does
not know the per-step gap between kernels. Calibrate from the profile, never from an A/B:

```bash
python3 ../tools/calibration.py --kernels <profile>/kernels.json \
    --sim-report "$RUN_STOCK/kernels.json" --opmap "$OUT/opmap.json" \
    --measured-tokens <output tokens the profile total covers> --sim-tokens <score.py> \
    --decode-gap-us <wall - device per decode step> --mixed-gap-us <... per prefill step> \
    --out "$OUT/calibration.json"
```

The gap comes from the profile's per-iteration wall and device time, or from the server
log's step law (round time vs running requests; its intercept less the device time).
Rerun with the calibration and compare with the measured reference; that comparison, before
any anchoring, is `reference.simulated` in projection.json and is what the calibration
tolerance judges. When the reference is a later admitted arm than the profiled one,
simulate it as the profiled state plus the admitted kernel changes, then anchor it to its
measured value with one global factor; report the factor and what it absorbed (host,
cache transfer, scheduling changes the model cannot see).

## 4. Candidates

For each candidate, build its speedups from its performance receipts:

```bash
python3 ../tools/speedups.py --kernels <profile>/kernels.json --opmap "$OUT/opmap.json" \
    --task <task>=<task dir>/run/ut_result.json [--task ...] \
    --escalate "<part the simulator cannot price>" \
    --out "$OUT/cand/<name>.speedups.json" --coverage-out "$OUT/cand/<name>.coverage.json"
```

Read the coverage report before running. A phase reported `basis_mismatch` was not
credited: its UT time and the profiled served time disagree beyond the tool's band (eager
vs graph replay, warm vs cold cache, single GPU vs the deployed width, or other callers of
the same kernel). Find which, and state the coverage in the op map with its source. A guard that engages only some rows, a decode-only UT, or cases that
stand for part of the served steps all shrink coverage. Fusions and monokernels also
remove launches and per-step gap that the speedup does not price: escalate them, or give
the reduced gap explicitly as a separate variant.

Run each candidate with the reference's trace and calibration plus its speedups, score it,
and project `candidate / reference - 1` on the campaign metric and on interactivity.

## 5. Deliver

Write `$OUT/projection.json` ([fields](../finalize.py)) and `REPORT.md` (calibration error,
per-candidate coverage, escalations, projections, and the inputs' identities), then run
`python3 "$WORKLOAD_ROOT/stages/project/finalize.py"` with `STAGE=project STAGE_SKILL=inferasim`.

`directions` (`python3 -m infera.projection.core.projection.inference_projection.directions`
with the same model, trace, flags and calibration) ranks areas of the step by lever
(fuse, overlap, tune, lean, launch). Use it to choose where to look next; it is a
simulator bound, not a measured bottleneck.
