# Fusion levels

## L1 — Element-wise fusion

Several light element-wise kernels: add + mul, activation + transform, the light chain after a norm, runs of
1–5 µs kernels. Prefer when: little compute per kernel, launch overhead is a large share, simple producer-consumer
chain, intermediates round-trip HBM, no added resource pressure. Goal: fewer launches, less intermediate traffic.

## L2 — Operator-wise fusion

One dominant operator plus the light ops around it: GEMM + bias + activation, GEMM + quant, attention + local
pre/post-processing, norm + projection. Prefer when: one operator dominates the region, lighter kernels surround
it, intermediates are large, a prologue/epilogue removes an HBM round trip, and the dominant operator keeps its
optimal tile, VGPR/LDS and occupancy. Goal: dominant operator at full speed, neighbours absorbed.

## L3 — Stage-wise fusion

Several operators of one functional stage, in two forms (the caller says which is implementable):

- **Stage fusion**: one kernel per stage, no heavy expert/GEMM or attention kernel rewritten. E.g. router GEMV +
  split-K reduce + top-k + pooler + norm in one epilogue; extending an existing fused kernel to the served shapes;
  router + metadata + dispatch preparation; consecutive light attention stages.
- **MegaKernel**: one persistent kernel absorbs a heavy expert/GEMM or attention stage with its dispatch, combine
  or communication. E.g. MegaMoE (dispatch + expert GEMM + combine), TP all-reduce overlapped with its GEMM.

Prefer when: several interdependent kernels, no single dominant operator, a clear pipeline, removable launches or
syncs, overlappable communication, enough tokens/batch to keep the pipeline busy. Mega/MegaMoE usually gain more
at high concurrency (prior, not rule).

## L4 — Layer-wise fusion (MonoKernel)

Most or all of a decoder layer in one persistent kernel (e.g. attention, router and MoE as a persistent workgroup
pipeline). Prefer when: low concurrency / latency-sensitive, many short kernels, significant launch/sync overhead,
strong serial dependencies, stages pipelinable at tile/stage level, removable intermediate traffic, acceptable
VGPR/LDS/occupancy loss. Low concurrency alone does not justify it; also check whether GEMM/attention already take
nearly all the time, and whether stage tile/resource requirements conflict.
