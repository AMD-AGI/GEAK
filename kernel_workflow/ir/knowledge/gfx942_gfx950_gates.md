# gfx942 / gfx950 IR transfer gates

The tutorial corpus targets gfx950 and pinned Triton/LLVM versions. Import its
methodology into gfx942 AVO runs only through these gates.

## Architecture facts to re-evaluate

- gfx942: wave64, 32 LDS banks, 64 KiB LDS/CU.
- gfx950: wave64, 64 LDS banks, 160 KiB LDS/CU.
- Tutorial layout defaults use fp16/bf16 `kWidth=8` on gfx950; its layout tool
  uses `kWidth=4` for gfx942.
- gfx950 adds f4/f6/scaled MFMA and `ds_read_tr` paths unavailable on gfx942.
- Occupancy, MFMA latency and compiler scheduling can differ even for common
  operations.

## Compiler/plugin gate

Do not directly load tutorial plugin binaries. The LLIR scheduler and amdgcnas
plugins are tied to a particular Triton/LLVM ABI and primarily validated on
gfx950. A plugin experiment is legal only when:

1. its source is rebuilt against the active compiler,
2. gfx942/opcode support is confirmed,
3. baseline and candidate use the same compiler except for the one plugin,
4. generated ASM is inspected,
5. correctness and paired A/B pass.

Otherwise use the checked-in before/after dumps only as scheduling examples.

## Promotion protocol

- **REFERENCE:** tutorial observation only.
- **HYPOTHESIS:** representable and legal on the target IR/ISA.
- **VALIDATED:** target correctness plus fresh paired improvement.
- **REUSABLE:** validated over multiple shapes and reruns without resource
  regressions.

AVO may test a HYPOTHESIS, but only VALIDATED evidence can enter the lineage.
Tutorial TFLOPS, tile sizes, stage counts and cycle numbers are never commit
thresholds.

## Port checklist

- Set target triple/arch to the real GPU.
- Recompute layout with 32 banks and target MFMA `kWidth`.
- Recompute total LDS across all stages against 64 KiB.
- Inspect generated MFMA opcode and `ds_read`/VMEM schedule.
- Compare VGPR, AGPR, scratch and occupancy.
- Confirm the lever survives lowering; otherwise revert as IR no-op.
- Use the workflow oracle and fresh benchmark protocol.
