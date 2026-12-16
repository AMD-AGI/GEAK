# Timing and tuning a persistent monokernel

A persistent decoder-layer kernel can do useful work on one GPU while another polls a peer flag. Before changing a tile or removing a barrier, measure the full device step and locate the last producer on its critical path.

## Time the device step

Capture one graph per device on its own stream. Warm up all ranks, replay the same inputs on baseline and candidate, and bracket replay with events on each device. If the graph restores mutable inputs for repeatability, measure that copy separately. Compare back-to-back replay with replay after cache eviction. Record the row count, context length, routing and call weights for both versions. [Benchmarking methodology](benchmarking_methodology.md)

In the Muse Spark TP8/EP8 harness, an early rank could spend part of its event interval waiting for a late launch. The harness kept all eight rank times and used the **median of the per-sample minimum** to estimate device execution with the least launch skew. This estimator depends on ranks rendezvousing inside the kernel. For user-visible latency, time the whole step through completion of all participating ranks.

**Measured example.** On eight MI355X GPUs, the target verify cases used 8 or 16 rows, BF16 stream inputs, FP8 KV and MXFP4 experts. Each read-evict sample used a 512 MiB read pass followed by one replay. The table weights each case by its observed calls and compares the installed kernel in image `d231181df079` with PR 153 snapshot `bceb67c`.

| Target verify workload | Baseline | Candidate | Speedup |
| --- | ---: | ---: | ---: |
| Concurrency 6 | 266.9 µs | 205.9 µs | 1.30× |
| Concurrency 10 | 326.1 µs | 248.2 µs | 1.31× |

The older target harness included host coordination and reported roughly 100 ms per call. The device measurements above use 50 read-evict samples per case and subtract the target input-restore time. The 2026-11-30 run records the protocol in `muse_mono_ut_timing_1130/README.md` and the weighted times in its `results/eff.json`.

## Find the last producer

Trace stage entry, publication of each result, and the end of its consumer's wait on **every rank**. Compute timestamp differences on the same device. To compare finish times across ranks, align them to a common phase boundary and account for start skew. Check the proposed improvement with tracing disabled.

In a separate MI355X TP8 Muse trace at context length 1024, the gap between the first and last rank to finish expert down projection was **20.1 µs at 8 rows** and **21.3 µs at 16 rows**. From the last down projection to completion of the cross-rank reduction took another **9.7 µs** and **11.7 µs**, respectively.

- When one rank publishes late, compare routed rows per expert and workgroup assignments on that rank. Test rebalancing against the last producer's finish time and total step time.
- When producers finish together but consumers still wait, trace publication, peer visibility and reduction completion. Test whether a consumer can start from the first ready tile.

The baseline trace in `muse_layer_opt_1106/exp/layer_r3/profiling_summary.md` reports medians over layers 1–7 for workspace `a8fac31`.

## Verify a hand-off or prefetch change

For each shared tile, identify the writer, the readers and the event that permits reuse. A workgroup barrier protects local LDS reuse. Peer publication also needs payload visibility before the ready flag and a matching acquire at the consumer with scope covering both GPUs. Stress successive replays with changed inputs so stale payloads or reused flags become visible.

In the MI300X TP4 MiMo reference, reusing LDS in multi-row MoE gate/up exposed a missing trailing barrier. Prefetching future expert weights also lengthened register live ranges enough to spill in some variants. After moving a load earlier, inspect VGPR allocation and scratch traffic in the generated ISA, then compare uninstrumented layer time. The MiMo observations come from `monokernel_workflow/knowledge/mk_skills/handoff_pitfalls.md` in the `GEAK_monokernel` archive at `673eed28`. [Register and scratch diagnostics](../optimization/occupancy_and_registers.md)
