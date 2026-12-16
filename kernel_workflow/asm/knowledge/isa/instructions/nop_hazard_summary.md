---
instruction: nop_hazard_summary
category: sync
architecture: gfx950
tags: [s_nop, hazard, MFMA, VALU, ACCVGPR, transcendental, readlane, interlock, pipeline]
---

# NOP Hazard Summary for gfx950

## Overview

gfx950 has several missing hardware interlocks that require software NOP insertion. These are the most common source of non-deterministic bugs in hand-written assembly.

## Complete NOP Table

| Transition | NOPs Required | Symptom If Missing |
|-----------|---------------|-------------------|
| VALU write → MFMA read (same VGPR) | s_nop 1; s_nop 1 (2 NOPs) | MFMA reads stale data (values ~17-30 instead of expected) |
| MFMA → v_accvgpr_read_b32 | **Per-variant** (see table below). Minimum 5 NOPs (BF16/F16), 11 NOPs (f8f6f4 16x16x128). | Returns stale (zero) value |
| v_accvgpr_read_b32 → VALU/store | s_nop 1; s_nop 1 (2 NOPs) | Reads stale ACCVGPR copy |
| v_accvgpr_write_b32 → MFMA (same AGPR) | **0 NOPs** (validated on MI355X) | — |
| Transcendental → read result | s_nop 3 (4 cycles) | Reads pre-computation value |
| VALU write → v_readlane_b32 (same VGPR) | s_nop 1 (2 cycles) | Returns pre-VALU value |
| s_waitcnt → MFMA | 0 NOPs | No hazard — waitcnt provides sufficient gap |
| ds_read → MFMA (via waitcnt) | 0 NOPs | Waitcnt gap is sufficient |

## MFMA Drain: Per-Variant Minimum NOPs

Hardware-validated on MI355X (Rainier pollara-1, job 1967). Fine-grained NOP sweep per variant, 3-5 trials each count.

| MFMA Variant | Min NOPs for accvgpr_read | Safe Default |
|-------------|---------------------------|-------------|
| v_mfma_f32_16x16x16_bf16 (legacy) | 5 NOPs (s_nop 4) | s_nop 15 |
| v_mfma_f32_16x16x32_bf16 | 7 NOPs (s_nop 6) | s_nop 15 |
| v_mfma_f32_32x32x16_bf16 | 5 NOPs (s_nop 4) | s_nop 15 |
| v_mfma_f32_16x16x32_f16 | 7 NOPs (s_nop 6) | s_nop 15 |
| v_mfma_f32_32x32x16_f16 | 5 NOPs (s_nop 4) | s_nop 15 |
| v_mfma_f32_16x16x128_f8f6f4 | 11 NOPs (s_nop 10) — **non-monotonic** | s_nop 15 |
| v_mfma_f32_32x32x64_f8f6f4 | 7 NOPs (s_nop 6) | s_nop 15 |
| v_mfma_f64_16x16x4_f64 | 7 NOPs (s_nop 6) | s_nop 15 |
| v_mfma_i32_16x16x64_i8 | 7 NOPs (s_nop 6) | s_nop 15 |

**16x16x128_f8f6f4 has a non-monotonic drain bug**: 4-7 NOPs correct, 8-10 NOPs stale, 11+ NOPs correct. Use s_nop 15 to avoid the failure window.

**Safe universal minimum: s_nop 15 (16 NOPs).** Use 4x s_nop 15 only if you encounter non-deterministic NaN in deep multi-kernel pipelines.

## Transcendental Instructions Affected

All transcendental VALU ops need s_nop 3 before reading their result:
- `v_exp_f32`
- `v_rcp_f32`
- `v_rsq_f32`
- `v_log_f32`
- `v_sqrt_f32`

The hardware does NOT interlock — you get the pre-computation value.

## Scheduling Around NOPs

During NOP windows, schedule independent work:
```asm
v_mfma_f32_16x16x32_bf16 a[0:3], v[0:3], v[4:7], a[0:3]
; --- MFMA executing, co-execute during 32-cycle window ---
s_load_dwordx4 s[12:15], s[0:1], 0x40     ; prefetch next descriptor
ds_read_b128 v[20:23], v16                  ; read next tile
s_waitcnt lgkmcnt(0)                        ; drain LDS read
; --- now safe to read MFMA results ---
s_nop 15
s_nop 15
v_accvgpr_read_b32 v8, a0
```
