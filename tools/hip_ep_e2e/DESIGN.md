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

## Gates

`bench.py ab` is the standalone A/B — the same verdict the workflow's accept arithmetic reaches,
usable without an orchestrator:

- **Timing:** one metric, TTFT or decode ms/token, improves by more than its noise band at every
  timed length, and the other is no worse than its band (1% for each metric). Each value is the
  median over two interleaved (ABBA) rounds; a round is one `model_benchmark` process of three
  repetitions and contributes its p50.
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
