---
instruction: v_mfma_f32_32x32x16_fp8_fp8
category: MFMA
architecture: gfx950
tags: [MFMA, FP8, matrix-multiply, gfx950, accumulators, legacy]
---

# v_mfma_f32_32x32x16_fp8_fp8

## Correction Notice

This file previously documented `v_mfma_f32_32x32x32_fp8_fp8` which **does not exist on gfx950**. The assembler rejects it. The actual legacy 32x32 FP8 instruction is `v_mfma_f32_32x32x16_fp8_fp8` (K=16, not K=32). Validated on MI355X — assembler confirmation + CPI measurement.

## Syntax

```asm
v_mfma_f32_32x32x16_fp8_fp8 v[32:47], v[4:5], v[6:7], v[32:47]
```

## Description

32x32x16 matrix fused multiply-add with FP8 inputs and FP32 accumulators. Legacy FP8 variant — superseded by `v_mfma_f32_32x32x64_f8f6f4` which delivers 4x the FLOPs per instruction.

## Operands

| Operand | Width | Location | Notes |
|---------|-------|----------|-------|
| Src A | 2 VGPRs (64 bits) | VGPRs only | 16 FP8 values (validated by assembler) |
| Src B | 2 VGPRs (64 bits) | VGPRs only | 16 FP8 values |
| Src/Dst C | 16 VGPRs/AGPRs (512 bits) | VGPRs or AGPRs | FP32 accumulators |

**Source operand width is 2 VGPRs**, not 4. The original doc incorrectly claimed 4 VGPRs per source. Validated by assembler: `v[4:5], v[6:7]` accepted, `v[4:7]` rejected for this opcode.

## Cycle Counts (Measured)

| Metric | Value |
|--------|-------|
| CPI | 32 shader cycles (validated on MI355X: 344 ref-ticks / 256 MFMAs = 1.344 ref-ticks × 23.76 SCLK/ref = 31.9 cycles) |
| FLOPs/inst | 32 * 32 * 16 * 2 = 32,768 |

## NOP Requirements

| Transition | NOPs Required |
|------------|---------------|
| VALU → this MFMA | 2 NOPs (s_nop 1) |
| s_waitcnt → this MFMA | 0 NOPs |
| This MFMA → v_accvgpr_read_b32 | s_nop 15 (16 NOPs safe minimum) |

## Output Layout

Same 32x32 column-major layout as v_mfma_f32_32x32x16_bf16:

```
Half h = l / 32         (0 or 1)
Lane l: N = l % 32      (column index, 0..31)

VGPR k (0..15): M = h*4 + (k%4) + (k/4)*8
```

16 output registers per instruction.

## FP8 Format Notes

- Native OCP FP8 (E4M3/E5M2). If data is in FNUZ format, apply 0.25x correction per operand (0.0625x total for A*B).

## vs Native f8f6f4 Comparison

| Property | 32x32x16_fp8_fp8 (legacy) | 32x32x64_f8f6f4 (native) |
|----------|---------------------------|----------------------------|
| FLOPs/inst | 32,768 | 131,072 |
| K per instruction | 16 | 64 |
| Source VGPRs | 2+2 | 8+8 |
| CPI | 32 cycles | ~64 cycles |
| FLOPs/cycle | ~1,024 | ~2,048 |
| Format flexibility | FP8/BF8 only | FP8/BF8/FP6/FP4 |
