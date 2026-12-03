# hip-ep runs (backend=hip_ep)

hip-ep (ROCm/hip-ep) is AMD's ONNX Runtime execution provider. It is not a server: the model runs
under onnxruntime-genai's `model_benchmark`, which loads, measures and exits, and every kernel it
dispatches lives in one `libcustom_kernels_<arch>.so` that the session opens at creation. So the
things you would reach for on a Python serving stack are not there, and the tools under
`<GEAK>/tools/hip_ep_e2e/` take their place. Read that directory's `README.md` before your phase.

What is different on this backend, by role.

**Measurement.** `scripts/adapters/hip_ep.sh` is the serving adapter: the benchmark is a batch
process, launch is a placeholder, health is immediate. The package under test is `HIPEP_PKG`, so an
A/B passes the candidate as `EXTRA_ENV="HIPEP_PKG=<package>"` — there is no `OVERLAY_PYTHONPATH`
equivalent, because a candidate is a rebuilt native package, not a patched Python module.

**The axis.** hip-ep's gains land in prompt processing, and decode is bandwidth-bound and does not
move. Grade such a run on `E2E_METRIC=ttft` (`metric_basis: prefill_rate_p50`, which is
`1000 / P50(TTFT ms)`, so higher is better). On the default output-throughput axis a prefill-only
win reads as 0%. Decode is not ignored: it rides along as the guard beside that axis
(`guard_aggregate_output_tok_s_median`), and a candidate that buys prefill with decode is not a win.

**profiler.** `kprof.py` splits a rocprofv3 kernel trace into the prefill and decode phases and
reports each kernel's share of each. Use it instead of a profiler window on a live server: there is
no server to attach to, and the phases are separate processes' worth of work inside one run.

**e2e_integrator.** A candidate is built by `build_kernels.sh` (rebuild the kernel library from the
release tag plus an overlay of edited sources) and packaged by `make_pkg.sh` (the release package
with its library swapped). The engagement proof is therefore not "the module was imported": it is
that the package under test loaded the rebuilt library, which `parity.py` checks from
`/proc/self/maps` as part of its run.

Report `output_parity` and `parity_kind` from `parity.py`, which is stricter than greedy text
parity: it teacher-forces the same tokens through both packages and compares logits, top-1
agreement over every prefill position and the decode steps plus a relative L2. Report
`parity_kind: byte_exact` when the logits are identical and `accuracy` when they are inside
tolerance but not identical.
