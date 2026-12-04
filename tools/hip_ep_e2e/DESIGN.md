# GEAK end to end on hip-ep

**hip-ep** is the ONNX Runtime execution provider for AMD GPUs, and a model on it is an OGA export
measured with OGA's `model_benchmark`. Everything GEAK's end-to-end loop needs from a serving stack
it gets through the adapter contract in `e2e_workflow/scripts/bench_e2e.sh` — launch, health, bench
— so hip-ep joins as a backend, `scripts/adapters/hip_ep.sh`, selected with `args.backend=hip_ep`.
What is different is the runtime underneath that contract, and that is what this directory holds.

Three differences drive every tool here:

- **There is no server.** `model_benchmark` loads, measures and exits. The adapter's launch is a
  placeholder the dispatcher can prove and reap, and health is immediate.
- **A candidate is a rebuilt native package, not a patched module.** hip-ep's kernels live in one
  `libcustom_kernels_<arch>.so` that the session opens at creation, so there is no import seam and
  `OVERLAY_PYTHONPATH` has nothing to carry. `build_kernels.sh` rebuilds the library from the
  release tag plus an overlay of edited sources, `make_pkg.sh` swaps it into a copy of the package,
  and the A/B passes the result as `EXTRA_ENV="HIPEP_PKG=<package>"`.
- **The win is in prefill.** Grade a hip-ep run on `E2E_METRIC=ttft` (`prefill_rate_p50`, which is
  `1000 / P50(TTFT ms)`); on the default output-throughput axis a prefill-only gain reads as 0%.
  Decode rides beside it as that axis's guard, so a candidate cannot buy prefill with decode.

| Tool | Does |
|---|---|
| `hipep_env.py` | package paths, the sysroot loader, the serving-GPU lock, logged subprocesses |
| `bench.py` | `run`: one measurement, in the dispatcher's canonical row form. `ab`: two packages, ABBA-interleaved, with the gate below |
| `parity.py`, `parity_dump.py` | teacher-forced logits parity between two packages |
| `lut_refresh.py` | re-sweeps hip-ep's own autotune tables for this model, with hip-ep's own drivers |
| `make_task.py`, `leaf_runner.py` | a GEAK kernel task built from hip-ep's own unit-test leaf |
| `integrate.py` | an accepted patch, turned into a kernel-library overlay |
| `kprof.py` | a rocprofv3 kernel trace split into prefill and decode shares |
| `build_kernels.sh`, `make_pkg.sh` | rebuild the kernel library; package it |

## Runtime

| Piece | Choice | Why |
|---|---|---|
| hip-ep | the release package (v0.5.3), unzipped | Ships `model_benchmark`, OGA 0.19 and ORT 1.31, which the source build does not |
| ROCm | the TheRock dist the release pins (10.1.0) | The package links against it, and `THEROCK_DIST` is required at runtime |
| glibc | the package needs 2.43; the GEAK container has 2.35 | Its binaries run through an Ubuntu 26.04 loader in a sysroot, so agents run hip-ep in their own container |
| Kernel builds | `cmake` of the release's source tag, `ninja custom_kernels_<arch>` for the arch the package ships | On Qwen3.8-27B a rebuild gives bit-identical logits and a TTFT within 0.5% of the shipped library's |

A package runs with its own `HOME` and temp dir: hip-ep keeps compiled models in the temp dir,
keyed by the model alone, and kernel changes can leave them stale. Every candidate is a rebuilt
library, so the release measured against its own rebuild is both the A/A and the baseline.

That pair answers more than "how noisy is this box". A package against its own rebuild must agree
exactly, so the A/A is also the integrity check on the inputs: on 2026-12-03 a mis-sharded download
of a second model read back as non-finite logits and the A/A refused it, while its timing band
stayed quiet — equally broken on both sides. Run both halves of the A/A before any lane, and treat
a parity failure there as a fact about the model, not a verdict about a candidate.

Every threshold here refuses rather than admits: the 5% band ceiling, the 20% share floor, the
parity bound. Setting one wrong costs a rerun, never a candidate accepted on a number that did not
mean anything — keep that direction when you tune them.

## The autotune tables

hip-ep ships a lookup table per arch, built by its own sweep drivers, and that table is not
necessarily right for a given model's shapes. `lut_refresh.py` re-sweeps it for the model and
rebuilds the library when a table changed. It picks nothing itself: it runs hip-ep's sweep driver
on a private copy of the sources at the release tag, lets hip-ep's `update_lut.py` write the table,
and records per op whether it changed or why it was skipped. Give it the kprof profile: an op
whose kernels hold under 20% of one of its phases is not worth tens of minutes of sweep, and the
record names the share it measured.

That share is the *reachable* one. An op's kernels are not all configured by its table —
hip-ep's grouped small-M GEMM takes its configuration from `smallMWmmaDefaultConfig` whenever its
caller passes `cfg < 0`, which `Runtime/real/qmoe.cpp` always does — so the record carries
`phase_share` beside `out_of_reach`, and the lane's ceiling is the first number. Qwen3.8-27B: 84%
reachable, lane returned about 10%. Qwen3.8-Flash-Next: 27% reachable with 43% out of reach, same
lane returned 5.2% while the kernels it did move gained up to 2x. Reading one number without the
other is how a correct run looks like a disappointing one. On Qwen3.8-27B int4 all 49 swept
`matmul_nbits` points changed, 7 of them covering a prefill `gate_up` shape the shipped table had no
row for, and the resulting package is the candidate measured below.

## Optimizing a kernel

There is no Python frame to capture, so the head kernel's task is built from hip-ep's own unit-test
leaf: `make_task.py` vendors the editable sources (the WMMA core lives in
`include/matmul_nbits_wmma_core*.h`, reached from a five-line wrapper in the `.hip`), the leaf that
checks them, and the model's own MatMulNBits shapes read with hip-ep's `extract_shapes.py`, weighted
by calls per forward times baseline ms. `leaf_runner.py` compiles, checks and times through that
leaf, so a candidate that passes is one hip-ep's own suite accepts. `integrate.py` turns an accepted
patch into an overlay, refusing anything that touches a non-editable file; the tables are then
re-swept on the changed kernel, because which configuration is fastest moves with it.

## Gates

`bench.py ab` is the standalone A/B — the same verdict the workflow's accept arithmetic reaches,
usable without an orchestrator:

- **Timing:** one metric, TTFT or decode ms/token, improves by more than its noise band at every
  timed length, and the other is no worse than its band (1% for each metric). Each value is the
  median over two interleaved (ABBA) rounds; a round is one `model_benchmark` process of three
  repetitions and contributes its p50.
- **Noise:** the band is the A/A's own spread, floored at 1%. Above 5% the A/A itself fails:
  `bench.py ab --aa` judges the band where it measures it, so the run that discovers a noisy box
  is the one that stops. The box moved more between two runs of one package than a candidate
  does, so no verdict would mean anything, and learning that by running a lane costs hours. The
  A/A is declared with `--aa`, not inferred — it is the release against its own rebuild, and a
  rebuild is not byte-identical to the shipped library, so there is nothing to infer it from.
  Each verdict records the band it used and whether that band was measured or defaulted
  (`noise_source`), and `--noise-from` refuses a file that was not run with `--aa`.
- **Parity:** top-1 agreement at least 99% and relative L2 at most 3e-2. hip-ep's own
  lookup-vs-online-autotune switch moves the logits by relL2 7.99e-3 on Qwen3.8-27B and 1.09e-2 on
  Qwen3-0.6B, so a 1e-2 bound would reject hip-ep's own autotune.

Through the workflow the same two gates are the dispatcher's noise band on `prefill_rate_p50` with
decode as its guard, and the `output_parity` / `parity_kind` an integrator reports from
`parity.py`. The roles that need to know any of this are told so by
`e2e_workflow/roles/_fragments/hip_ep.md`.

## Measured

Qwen3.8-27B int4 on gfx1151, release v0.5.3 against the tuning lane's rebuilt package, through
`bench_e2e.sh` and this adapter, three timed rounds per leg:

| | TTFT @1024 | TTFT @2048 | decode |
|---|---|---|---|
| release | 2046.0 ms | 4163.8 ms | — |
| candidate | 1850.2 ms | 3744.0 ms | −0.01% / −0.05% |
| | **−9.57%** | **−10.08%** | held |
