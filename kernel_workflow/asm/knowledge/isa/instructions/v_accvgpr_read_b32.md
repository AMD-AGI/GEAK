---
instruction: v_accvgpr_read_b32
category: AGPR
architecture: gfx950
tags: [v_accvgpr_read_b32, AGPR, NOP, MFMA, accum_offset]
---

# v_accvgpr_read_b32

Read a single AGPR (accumulator VGPR) value into a regular VGPR.

## Quick Facts

| Property | Value |
|----------|-------|
| Encoding | VOP3 |
| Measured round-trip (write+read) CPI | 1.07 ref-clk (median 274 ticks / 256 iters) |
| Normalized round-trip latency | ~6.2 shader cycles (write + read combined) |
| Category | AGPR access |

## Hazards

### MFMA -> v_accvgpr_read_b32: variant-dependent drain

After an MFMA instruction writes to accumulators, reading the result via `v_accvgpr_read_b32` requires a wait. There is NO hardware interlock — without the NOPs, `v_accvgpr_read_b32` returns stale (pre-MFMA) values. The required wait varies by MFMA variant.

**Validated on MI355X** (fine-grained NOP sweep, every count 0-20+, 5 trials each):

| MFMA Variant | CPI | Min NOPs | Safe Recommendation |
|-------------|-----|----------|---------------------|
| 16x16x32_bf16 | 16 | 7 | s_nop 6 |
| 32x32x16_bf16 | 32 | 5 | s_nop 4 |
| 32x32x64_f8f6f4 | 64 | 7 | s_nop 6 |
| 16x16x128_f8f6f4 | 32 | **non-monotonic** | s_nop 10 (see bug below) |

**Universal safe minimum: `s_nop 15` (16 NOPs).** This covers all variants including the f8f6f4 bug.

```asm
v_mfma_f32_32x32x16_bf16 a[0:15], v[src_a], v[src_b], a[0:15]
s_nop 15          ; 16 NOPs — safe for all variants
v_accvgpr_read_b32 v10, a0    ; NOW safe to read
```

### v_mfma_f32_16x16x128_f8f6f4 non-monotonic drain bug

**Hardware bug validated on MI355X.** The 16x16x128_f8f6f4 MFMA has a non-monotonic drain window:
- 0-3 NOPs: **STALE** (returns zero)
- 4-7 NOPs: **CORRECT**
- 8-10 NOPs: **STALE** (returns zero — second failure window!)
- 11+ NOPs: **CORRECT**

This is unique to the 16x16x128_f8f6f4 variant. All other MFMA variants have monotonic drain (once you have enough NOPs, more is always safe). Use `s_nop 10` (11 NOPs) minimum for this variant, or `s_nop 15` to be safe.

### Avoiding AGPRs entirely

The forward attention kernel uses zero AGPRs. All MFMA results are written to regular VGPRs. This avoids the expensive `s_nop 15; s_nop 15` drain sequence entirely. The tradeoff is that VGPR-destination MFMAs have different register pressure characteristics.

## Known Bugs / Gotchas

### accum_offset determines AGPR boundary

VGPRs at index >= `accum_offset` alias AGPRs. If `accum_offset` is set incorrectly in the kernel descriptor, regular VGPR reads above that boundary return AGPR data (garbage). The `.amdhsa_accum_offset` must be set to at least the highest VGPR index used + 1, or match the total VGPR count when no AGPRs are needed.

```
accum_offset = 224:
  v[0:223] = regular VGPRs
  v[224+]  = alias AGPRs (a[0], a[1], ...)
```

### next_free_vgpr must cover accum_offset + n_agprs

The kernel descriptor field `.amdhsa_next_free_vgpr` must be set to at least `accum_offset + n_agprs`, not just the count of regular VGPRs. If this is wrong, the hardware does not allocate enough register file entries and reads/writes to AGPRs corrupt other state.

### BWD attention store pattern

In backward attention kernels using AGPRs as MFMA accumulators, the store path reads accumulators to VGPRs for BF16 conversion:

```asm
v_accvgpr_read_b32 v10, a0
v_accvgpr_read_b32 v11, a1
s_nop 1                         ; gap for read settling
s_nop 1                         ; additional gap
v_cvt_pk_bf16_f32 v10, v10, v11  ; pack to BF16
global_store_dword v[addr], v10, off
```

## Common Usage Patterns

### MFMA accumulator drain (AGPR path)
```asm
; After MFMA chain completes:
s_nop 15         ; 16 NOPs — safe for all variants
v_accvgpr_read_b32 v0, a0
v_accvgpr_read_b32 v1, a1
; ... read all needed accumulators
; Then convert/store
```

### Avoid when possible
```asm
; PREFERRED: use VGPR destinations in MFMA:
v_mfma_f32_32x32x16_bf16 v[0:15], v[src_a], v[src_b], v[0:15]
; No accvgpr_read needed -- results already in VGPRs
```

## Sources

- AGPR count bug, accum_offset aliasing
- MFMA NOP requirements (s_nop 15, variant-dependent minimum, validated on MI355X)
- BWD attention MFMA drain timing
- Optimized kernels use zero AGPRs to avoid this hazard
- isa-bench: agpr_write_read round-trip latency kernel
