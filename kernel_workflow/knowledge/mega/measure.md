# Measuring a multi-rank candidate (mode=mega skill)

The number you report comes from `AB_CMD` (the verifier's own script). This is for everything in between.

1. The UT's own correctness and timing are the judge, never a timer of your own; a failing head has no speed, and a
   multi-rank time is the slowest rank.
2. Compare arms with the same command, GPUs and environment, alternating base/cand, every run under the GPU lease;
   take the median of per-pair ratios. A gain inside 3x the median |a/b - 1| of base/base pairs is not a gain.
3. Watch for numbers that are too good: a skipped kernel, a cached output, a shape the UT does not test, or a
   candidate that runs the base path. Check the launch count and that the candidate code ran when a gain is large.
4. A UT launch has a fixed cost (on the MoE EP8 UT: ~33 s to spawn the ranks, initialise the communication and
   build the weights, against ~1 s of timing; on the TP2 attention UT ~18 s of a ~22 s performance run), and every
   run waits for the GPU lease. `DEV_CMD <tree> [<tree> ...]`, when given, times trees back to back with the ranks
   kept alive (checked against the UT); otherwise write such a harness from the UT's own setup and timing. Confirm
   the winner with `AB_CMD`.
