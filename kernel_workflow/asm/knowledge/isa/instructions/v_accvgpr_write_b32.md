---
instruction: v_accvgpr_write_b32
category: AGPR
architecture: gfx950
tags: [v_accvgpr_write_b32, AGPR, NOP, MFMA, accum_offset]
---

# v_accvgpr_write_b32

Write a value from a VGPR (or immediate) into an AGPR (accumulator VGPR).

## Quick Facts

| Property | Value |
|----------|-------|
| Encoding | VOP3 |
| Measured round-trip (write+read) CPI | 1.07 ref-clk (median 274 ticks / 256 iters) |
| Normalized round-trip latency | ~6.2 shader cycles (write + read combined) |
| Category | AGPR access |

## Hazards

### accvgpr_write -> MFMA SrcC: 0 NOPs required

**Validated on MI355X**: `v_accvgpr_write_b32` writing an accumulator immediately before an MFMA that uses it as SrcC requires **0 NOPs**. The MFMA reads the correct accumulator value even with no wait. Tested with accvgpr_write of 100.0 followed immediately by MFMA — result is 108.0 (100.0 + 8.0), matching the reference with 16 NOPs.

```asm
v_accvgpr_write_b32 a0, v10      ; initialize accumulator
v_mfma_f32_16x16x32_bf16 a[0:3], v[src_a], v[src_b], a[0:3]  ; reads correct value
```

For MFMA -> MFMA chaining with the same SrcC accumulator (no intervening accvgpr_write), zero NOPs are also needed — the hardware forwards internally.

## Known Bugs / Gotchas

### accum_offset aliasing

Same as `v_accvgpr_read_b32`: VGPRs at index >= `accum_offset` alias AGPRs. Writing to a "VGPR" above accum_offset actually writes an AGPR. This is the source of silent corruption when `accum_offset` is set too low.

### MFMA accumulator initialization

To zero accumulators before a GEMM, either:
1. Use `v_accvgpr_write_b32 a0, 0` for each AGPR (requires NOP before first MFMA)
2. Use MFMA with literal `0` as SrcC: `v_mfma ... a[0:3], v[src_a], v[src_b], 0` (zeroes accumulators implicitly, no extra instruction)

Option 2 is preferred because it avoids the write + NOP overhead.

### BWD attention K-data reload

In backward attention, after `v_perm_b32` clobbers K-data VGPRs for BF16 packing, the K data must be reloaded from AGPRs (where it was saved) or from LDS. If using AGPRs, `v_accvgpr_read` is needed with full NOP drain.

## Common Usage Patterns

### Accumulator initialization
```asm
; Zero all accumulators before GEMM:
v_accvgpr_write_b32 a0, 0
v_accvgpr_write_b32 a1, 0
; ... for all AGPRs
; No NOP needed before MFMA (validated on MI355X)
```

### VGPR-to-AGPR data save
```asm
; Save VGPR data to AGPR for later recovery:
v_accvgpr_write_b32 a16, v_data
; ... K data in v_data can now be clobbered
; Later recovery:
s_nop 15
s_nop 15
v_accvgpr_read_b32 v_data, a16
```

## Sources

- Accumulator initialization patterns
- MFMA NOP table (VALU->MFMA: 2 NOPs)
- K-data AGPR save/restore in BWD attention
- isa-bench: agpr_write_read round-trip latency kernel
