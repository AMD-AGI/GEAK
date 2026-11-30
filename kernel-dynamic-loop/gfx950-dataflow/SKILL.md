---
name: gfx950-dataflow
description: Diagnose memory access and instruction scheduling on gfx950 when a GPU kernel's measured gain falls short of its timing target.
---

# gfx950 data movement

Use the original timed callable and all of its promised outputs as the kernel boundary. Operations owned by its caller belong in a separate end-to-end measurement.

Reducing an input family's time from `t` to `t_new` saves `f * (1 - t_new / t)` of the whole kernel's time, where `f` is the family's share of the incumbent cost. For a conditional change, sum the weighted savings inside and outside its dispatch condition. If most savings appear outside the new path, reference timings and interleaved repeats of the incumbent and candidate on both groups can help decide whether to pursue it.

### Distinguish bandwidth from locality

A scratch control can retain the real addresses, padded strides and index distribution, replace arithmetic with a checksum, and store the checksum to keep the reads live. Compare it with a contiguous read of the same payload. Match the native cache regime, launch count and timer. Interleave repeats with the incumbent when the differences are small.

If the indexed control takes nearly as long as the full computation while the contiguous control is faster, inspect which addresses adjacent lanes in a wave64 request. Consider assigning contiguous segments to lanes or grouping workgroups that reuse a tile in the same XCD's L2. A second implementation can change who owns a tile so a shared input is loaded once. When both controls track the full computation, look for a redundant pass or an intermediate that the producer and consumer can keep in registers or LDS. Preserve every externally visible output.

### Inspect what the compiler emitted

A Triton scratch launch returns a compiled kernel. Save `compiled.asm["amdgcn"]` for the incumbent and a changed implementation. The following filter locates memory operations, matrix instructions, waits and resource declarations in the two listings.

```sh
grep -nE '(global|buffer|flat)_load|ds_(read|write)|v_mfma|s_waitcnt|s_barrier|\.amdhsa_(next_free_vgpr|group_segment_fixed_size|private_segment_fixed_size)' incumbent.s candidate.s
```

Follow one loaded value to its consumer. A wide load followed immediately by a wait may still expose latency. Try issuing an independent tile earlier and inspect the resulting waits, register use and scratch allocation. Estimate the effect with the original call geometry and then measure the correct implementation through the native entry point.
