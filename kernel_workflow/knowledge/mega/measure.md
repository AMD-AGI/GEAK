# Measuring a multi-rank candidate (mode=mega skill)

Use this when you need a number another agent can rely on. Adapt it to the task's UT; the UT's own
correctness check and timing method are the judge, never a timer of your own.

1. Correctness first, on the exact head you measure, with the UT's full correctness command. A failing
   head has no speed.
2. Compare two trees with the same command, the same GPUs and the same environment, in alternating
   order: base, cand, cand, base, base, cand, ... (at least 4 pairs; more when the spread is wide).
   Every run under the GPU lease. Never compare numbers from different sessions or machines.
3. Per case, take the median of the per-pair ratios base/cand, not the ratio of medians of separately
   collected runs.
4. A multi-rank time is the slowest rank (the UT usually reports it; check which number it prints).
5. Noise: 3x the median |a/b - 1| of base/base null pairs (one odd 8-rank run must not set it). A gain whose
   median is inside it, or that loses more than one pair in five, is not a gain (the lane's gate reads it so).
6. Report per case `{name, baseline_ms, optimized_ms, speedup, pairs, pairs_favourable}`, the noise,
   and the commands you ran.
7. Watch for numbers that are too good: a skipped kernel, a cached output, a shape the UT does not test,
   or a candidate that runs the base path. Check the launch count and that the candidate code actually
   ran (a path marker, a profiler line) when a gain is large.
8. A UT launch has a fixed cost (on the MoE EP8 UT: ~33 s to spawn the ranks, initialise the communication and
   build the weights, against ~1 s of timing; one M or all three cost the same; on the TP2 attention UT ~18 s of a
   ~22 s performance run and most of a ~29 s correctness run), and every run waits for the GPU
   lease. To compare many arms of one build, write your own in-process harness that reuses the UT's own setup
   and timing functions, keeps the ranks alive and times the arms back to back; confirm the winner with the UT.
   `scripts/mega_warm.py` is such a harness for kf-style UTs (measured 12-06: attn 0.5 s vs 22.7 s, MoE 1.0 s vs 34.7 s,
   same numbers within noise).
