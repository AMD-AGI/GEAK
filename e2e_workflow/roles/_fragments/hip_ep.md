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

## The autotune tables are a first-class target

hip-ep picks its own kernel configurations from lookup tables it ships per arch, built by its own
sweep drivers. A table shipped for a family is not necessarily right for *this* model's shapes: on
Qwen3.8-27B int4 the gfx1151 `matmul_nbits` table had no row for the prefill `gate_up` shape at all,
and re-sweeping the 49 points the model actually reaches changed every one of them.

So before optimizing any kernel, refresh the tables for the model and measure that:

```
python3 <GEAK>/tools/hip_ep_e2e/lut_refresh.py --model <model> --out <dir> --arch <gfx> \
    --profile <kprof heads.json> [--ops matmul_nbits,gqa]
bash    <GEAK>/tools/hip_ep_e2e/make_pkg.sh <release package> <dir>/kbuild/libcustom_kernels_*.so <candidate>
```

Pass the profile. A sweep costs tens of minutes per op, so an op whose kernels hold less than 20%
of one of its phases is skipped and `lut_refresh.json` says so with its share — on a model where
attention is a small part of both phases, sweeping the gqa table buys nothing.

That share counts only the kernels the table configures, and `out_of_reach` names the rest. Read
both before you promise a number: a phase can be dominated by a kernel of the same op that this
table does not reach, and then the lane's ceiling is the reachable share, not the op's. On
Qwen3.8-27B the table governs 84% of prefill and the lane returned about 10%; on
Qwen3.8-Flash-Next it governs 27% while the grouped small-M kernel holds another 43%, and the
same lane returned 5.2% — the kernels it did move got up to 2x.

`lut_refresh.py` never picks a configuration itself: it runs hip-ep's own sweep driver on a private
copy of the sources at the release tag, lets hip-ep's `update_lut.py` write each table, rebuilds the
library when a table changed, and records per op in `lut_refresh.json` whether it changed or why it
was skipped. If nothing changed and you passed no `--overlay`, say so and do not build a package —
there is nothing to measure. With an `--overlay` the library is rebuilt either way, because the
overlay itself is the change; `lut_refresh.json` then carries `overlay`, and `changed: false` on
every op means only that the tables held, not that there is nothing to measure.

Measure the A/A first, and let it decide whether to go on:

```
python3 <GEAK>/tools/hip_ep_e2e/bench.py ab --aa --model <model> --base <release> --cand <rebuild> --out <aa>
```

The release against its own rebuild is both the baseline and the noise measurement. If that band is
above 5% on either metric the command fails and says so: between two runs of the same package the
box moved more than a real candidate does — a table refresh is about 10% of TTFT — so nothing
measured now would mean anything. Stop and report the machine was too noisy; a noisy box should
cost minutes, not the hours a lane takes to learn the same thing.

Run parity on that same pair, and treat it as part of the A/A rather than as a candidate check:

```
python3 <GEAK>/tools/hip_ep_e2e/parity.py --model <model> --base <release> --cand <rebuild> --out <aa>
```

A package against its own rebuild must agree exactly. When it does not, the fault is in the inputs,
not in anything a lane could fix: an incomplete or mis-sharded download reads back as non-finite
logits, and timing alone cannot see it — a model that is equally broken on both sides keeps a
perfectly quiet band. Stop and report it as an integrity failure naming the model, and do not
report a noise band from a pair that did not agree.

If it passes, that band is the number this box can actually resolve, so make it the one every
later verdict uses: report it as `noise_band_pct` (the larger of the two metrics, as a percent)
and the A/A's spread as `baseline_spread_pct`. The accept arithmetic takes the Director's band
when it is wider than the default, so reporting it is what makes the gate match the machine —
leave it out and the candidate is judged against a default that was never measured here. Pass the
file itself on with `--noise-from <aa>/ab.json` for any standalone `bench.py ab`.

The candidate package is then an ordinary A/B: pass it as `EXTRA_ENV="HIPEP_PKG=<candidate>"` and
grade it on the TTFT axis like any other hip-ep candidate. `bench.py ab` is the same verdict without
an orchestrator, for a standalone check.

## Optimizing a kernel

The head kernel on this backend is reached through a task built from hip-ep's own unit-test leaf,
not from a captured PyTorch module — there is no Python frame to capture, and the leaf is the
oracle hip-ep's own developers use, so a candidate that passes it is a candidate hip-ep would
accept.

```
python3 <GEAK>/tools/hip_ep_e2e/make_task.py --op matmul_nbits_u4_prefill --arch <gfx> \
    --model <model> --m <lengths> --out <task> [--overlay <current overlay>]
```

The task reads the model's own MatMulNBits shapes with hip-ep's `extract_shapes.py` at the lengths
the A/B times. Build its baseline with `scripts/task_runner.py compile | correctness |
performance` before handing it over; a task that fails at baseline is a tooling problem, not a
kernel opportunity.

Then turn that baseline into the weights, and hand the file on:

```
python3 <GEAK>/tools/hip_ep_e2e/make_task.py --out <task> \
    --workload-from <task>/build/performance_report.json
```

Report its path as `workload_path`. The generic step that would otherwise produce one
(`attribute_weights.py --meta <task>/meta.json`) cannot read a hip-ep task, which writes
`task_meta.json`. Without `workload_path` the lane is not wrong, it is *unweighted*: it accepts on
a plain geomean over the shapes, counting a shape the model calls once per forward the same as one
it calls sixty-four times, and still reports it as verified. Say in the steer which shapes carry
the weight, and carry over the task README's "Not timed here" note so the lane knows what its
number does not cover.

To integrate an accepted patch:

```
python3 <GEAK>/tools/hip_ep_e2e/integrate.py --task <task> --patch <final patch> --out <overlay> \
    [--base-overlay <current overlay>]
python3 <GEAK>/tools/hip_ep_e2e/lut_refresh.py --model <model> --out <dir> --arch <gfx> --overlay <overlay>
bash    <GEAK>/tools/hip_ep_e2e/make_pkg.sh <release package> <dir>/kbuild/libcustom_kernels_*.so <candidate>
```

`integrate.py` refuses a patch that does not apply or that touches anything but the task's editable
files. Re-sweep the tables after a kernel change: which configuration is fastest moves with the
kernel. Then measure the candidate as any other, against the current accepted package rather than
the release, with parity still against the release.

An isolated kernel speedup that does not show end to end is an Amdahl outcome, not a bug. Report
both numbers.
