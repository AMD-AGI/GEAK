# Pitfalls of persistent layer kernels: kernel, integration, measurement

Most of these are integration or robustness issues that a stage gate alone does not see.

## Kernel
- **LDS races after a stage.** A missing barrier at the end of a stage that reuses LDS (or between staging a KV
  block and the current-token write) shows only now and then. Stress the unittest with many bit-exact repeats.
- **Spills turn wins into losses.** Every lever that holds more state (prefetch, shared weight reads, next-round
  loads) can hit the VGPR cap. Check scratch in the ISA.
- **LDS alignment.** Arrays not 16-byte aligned cost wide LDS accesses; align them.
- **Uncached peer / flag accesses.** Peer buffers must be uncached; waits that clear flags need system-scope
  ACQUIRE.
- **Tag wrap** (`tagged_pair_sync.md`).

## Integration with the serving engine
- **KV cache can be reallocated after profiling.** A kernel that captures KV pointers at bind time reads the old
  cache; re-read the KV pointers every step.
- **Graph-capture modes.** With mixed capture modes (e.g. vLLM FULL_AND_PIECEWISE) the engine also captures
  PIECEWISE graphs with small dummy decode batches. If those take the kernel path, the compiled model's own
  graphs of those sizes are never captured, and a later replay of the missing graph faults. Steps in PIECEWISE
  mode (capture or replay) must take the native path; test with a forced-decode run, not only the benchmark.
- **Same path on every rank**, decided from shape, attention metadata and graph mode; a mismatch hangs the
  system-scope waits.
- **Watchdog thread vs graph capture.** A host thread reading the error flag in global capture mode breaks
  capture at start-up; run it in relaxed capture mode.
- **Leaked runners.** A traceback that keeps a frame alive can keep a whole model runner alive; drop references
  on failure.
- **Weight layout mismatch** → disable the kernel on every rank consistently, do not crash.

## Measurement hygiene
- Do not run anything else on the measured GPUs.
- Restart the server before every serving benchmark (no prefix cache carried over); alternate native / kernel
  runs.
- Never pattern-kill processes: you may kill another user's client.
- Standalone bench gains often do not show at the serving metric while the steps the kernel does not take
  (widths > 1, prefill-mixed) dominate it; cover those first.
- TTFT can look worse only because the faster run reaches later, longer trace turns; compare on the same set of
  completed requests.
