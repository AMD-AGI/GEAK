---
title: multi-GPU fusion on MI355X — stack and box issues that cost runs
kind: technique
gens: [gfx950]
regimes: [decode, prefill]
updated: 2026-12-09
sources:
  - GEAK mode=mega and kernel_fusion runs on 8x MI355X, 2026-09 to 2026-12
---

# multi-GPU fusion on MI355X: stack and box issues

Each of these cost at least one run. Check them before blaming a kernel.

## Toolchain
- **rocprofv3 aborts on the AgentX SGLang stacks** (LLVM: `spirv-expand-step` registered more than once, SIGABRT at
  harness start, FlyDSL and the profiler loading two LLVMs). Fall back to `torch.profiler` traces for per-kernel times.
- **FlyDSL version matters**: MegaMoE kernels written for FlyDSL 0.3.0 fail on 0.3.4 with a `RawPtrBufferLoadOp`
  operand-count error. Pin the version the operator was written for.
- **The mori JIT build may not find the libdrm headers** in some images; add the libdrm include path.
- **A globally installed AITER may not build `CustomAllreduce`**; use a task-local AITER copy on `PYTHONPATH`.

## Communication
- **AITER's IPC handle exchange assumes offset 0**: peer-visible buffers must be fresh allocations (e.g. made in an
  init hook before the weights), or peers silently read the wrong memory.
- **AITER's custom all-reduce deadlocked all ranks under agentic serving load** on an MI300X host with NUMA balancing
  on (the same code is used here); check `numa_balancing`, and use RCCL as the fallback while it is investigated.
- mori symmetric heap size has to cover the largest capacity bucket (40 GB was used for MegaMoE up to 16384 tokens).

## The box
- **Other tenants can hold the same GPUs** from another container (hundreds of GB of VRAM, 100% busy, processes not
  visible in this PID namespace). Check memory and utilization before a lease and re-run a positive control that a
  tenant interrupted.
- **One faulty GPU can look like a code bug**: an EP8 fault that followed one physical device across tasks was
  hardware. Reproduce on a different GPU group before debugging the kernel.
- Leftover detached GPU commands from a stopped run keep the lease busy; check for them before starting the next run.

## Data limits
- 32-bit buffer offsets on the KV cache cap a layer's pool at 2^31 bytes (~8.4M token slots for a TP4 MLA layer);
  production pools can exceed it, so use 64-bit page bases.

## Sources
- GEAK mode=mega and kernel_fusion runs on 8x MI355X (gfx950), 2026-09 to 2026-12; each item was hit on a real run.
