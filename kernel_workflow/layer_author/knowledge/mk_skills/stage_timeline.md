# Skill: per-stage timeline of a persistent kernel

## When
Always first. A rocprofv3 trace shows one kernel per layer, so it cannot tell which stage is slow.

## Recipe
1. Build a **profiling variant** of the launcher (separate `func.__name__`, e.g. suffix `_prof`, so the
   compile cache never mixes it with the real one) that takes one extra `Int64` argument: a device buffer
   of `n_blocks × n_events` u64.
2. In every workgroup, thread 0 stores `d.realtime()` (`s_memrealtime`, 100 MHz = 10 ns ticks, the same
   clock on every CU) at fixed events: kernel entry, start and end of each stage it works on, before and
   after each wait (mailbox, grid barrier, cross-rank barrier). Store with a plain store; the buffer is
   read after the kernel finishes.
3. Run the variant in a small driver of your own under the whole-TP-group lease
   (`bash $GPU_LOCK group:<ids> -- <driver>`, `roles/optimize.md` "Running the oracle"), one process per rank,
   through the adapter on the captured inputs; replay a captured graph ~20 times and keep the median per event.
4. Per stage: span = max(end) − min(start) over its workgroups; wait time = time spent inside waits.
   Per launch: entry skew (first vs last workgroup entry) and the tail after the last stage.
5. Next to each stage's span, write its **floor**: bytes it must read from HBM (weights for its share of
   this rank + KV for attention at the case's context) ÷ ~4.5 TB/s achievable on MI300X (5.325 TB/s peak,
   `perf_knowledge/hardware/cdna3_mi300/arch.md`). The harness flushes L2 and MALL before every sample,
   so assume HBM, not the 256 MiB Infinity Cache.

## Reading it
- A stage far above its floor → that stage's kernel (`weight_streaming.md`, `decode_attention_split.md`).
- Stages near their floor but the layer still slow → structure: imbalance (`cu_rebalance.md`), waits and
  barriers (`tile_handoff.md`), the all-reduce (`allreduce_fusion.md`).
- Large entry skew → too many workgroups or heavy per-workgroup setup before the first stage.

## Pitfalls
- Timestamps cost a few ns each; keep them out of the real launcher (the variant is a separate build).
- Compare ticks only within one launch; `realtime` is not synchronized across GPUs.
- Do not add the buffer argument to the real kernel "temporarily": the graph-safety and memory gates
  apply to what is installed.

## Check
The timeline is a measurement, not a change: nothing to gate. Keep the driver and the variant under
`kernel_src/` only if the gate still passes with them (static rules apply to every file there);
otherwise keep them in your scratch dir.
