# Monokernels and megakernels — start here

A **monokernel** runs a whole decoder layer (or several) for one decode step as one persistent launch per rank,
with the tensor-parallel all-reduce inside it. A **megakernel** here is one expert-parallel operator (e.g. MegaMoE:
dispatch → GEMM1 → GEMM2 → combine) collapsed from several launches into one or two persistent launches across
ranks. Both are built from the same parts: a resident grid, per-tile hand-offs, an in-kernel collective.

Updated 2026-12-16. Distilled from GEAK's `mono_kernel_*` skills and `mega_fusion` knowledge (main, 2026-11-25),
KernelWiki's workload corpus (sgl-amd-mono `7a4a552d` and `afbb25a`), and GEAK runs on MI300X (MiMo-V2.6-Flash),
MI355X (DeepSeek-V4.1-Flash, Qwen3.8-Flash-Next, MegaMoE EP8). Figures are ratios from those runs, not predictions.

| You need to … | Read |
| --- | --- |
| decide whether fusing pays at all | [when to fuse](when_to_fuse.md) |
| build or review the sync: epochs, mailboxes, barriers, all-reduce, residency | [structure and sync](structure_and_sync.md) |
| speed up an existing mono kernel | [levers](levers.md) — ranked, with measured effects and dead ends |
| time it, find the slow stage, prove correctness, debug a hang or fault | [measure and debug](measure_and_debug.md) |
| fuse a multi-rank operator (MegaMoE-style dispatch/GEMM/combine) | [distributed fusion](distributed_fusion.md) |

## Five facts that decide most plans

1. **Decode is bytes plus hand-offs.** Each weight byte is read once per step; layer time ≈ ramps + bytes ÷
   *marginal* stream rate + hand-off latency. A tuned in-kernel 64 MB stream reached 58% of MI300X peak; don't
   use bytes ÷ peak as a stage floor.
2. **Waiting dominates a tuned kernel.** In a tuned FlyDSL layer waves spent ~57% of time waiting on dependencies,
   26% issuing loads, <20% computing. What pays first is a shorter path from a producer's publish to its
   consumer's first useful work — then the stage interiors.
3. **Fusion pays when it removes a wait, not a launch.** Removing N captured graph nodes saves about N × 2.3 µs on
   MI355X; an in-kernel join that replaces a launch boundary is a software max-of-N over resident blocks and can
   cost more than that. Count the wait you remove.
4. **Resident, acyclic, same path on every rank** is the deadlock-freedom argument. One persistent workgroup per CU
   (or a measured residency), waits only on earlier tasks, epoch-derived tags, bounded waits. Residency is a
   correctness precondition: derive it from the compiled binary, not from the problem size.
5. **The source is not the ISA.** On gfx950 `barrier()` does not drain `vmcnt`, an agent release is a cross-XCD L2
   write-back, `const __restrict__` lets the compiler hoist a load above the readiness spin, and the profiler's
   VGPR count is half the real one. Re-prove ordering and occupancy in the emitted ISA after every fusion.

## Related pages

- [Kernel fusion strategy](../optimization/kernel_fusion_strategy.md) — operator-level fusions (epilogue, prologue,
  norm + quant, comm + norm).
- Cards: [`graph-node-launch-floor`](../cards.md#graph-node-launch-floor),
  [`two-wave-group-lds-reuse-race`](../../operator/dense_gemm/cards.md#two-wave-group-lds-reuse-race),
  [`allreduce-residual-rmsnorm-lamport`](../../operator/gemm_epilogue_fused/cards.md#allreduce-residual-rmsnorm-lamport).
- Public code to read for vocabulary: FlyDSL `kernels/monokernel/` (`9b70d465`), sgl-amd-mono
  `sgl_amd_mono/common/` (`plan.py`, `sync.py`, `epoch.py`, `guard.py`, `stamps.py`), AITER
  `aiter/ops/flydsl/kernels/mega_moe*/` (see [fused MoE AITER FlyDSL](../../operator/fused_moe_grouped_gemm/backend/flydsl_aiter.md)).
