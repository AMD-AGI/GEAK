---
instruction: dpp_row_shr
category: vector
architecture: gfx950
tags: [dpp_row_shr, DPP, cross-lane, broken-same-reg, WAW-hazard]
---

# DPP row_shr (Data-Parallel Primitives row shift right)

DPP modifier that shifts data right within a 16-lane row. Applied as a modifier to VALU instructions (e.g., `v_add_f32 dst, src0, src1 row_shr:N`).

## Quick Facts

| Property | Value |
|----------|-------|
| Encoding | DPP modifier on VOP2/VOP1 |
| Category | Cross-lane / DPP |

## Hazards

DPP `row_shr` is non-functional when src0 == dst register on gfx950 (WAW hazard — returns unshifted value). Works correctly when src0 ≠ dst.

## Known Bugs / Gotchas

### BROKEN when src0 == dst on gfx950

DPP `row_shr` on `v_add_f32` is broken specifically when **src0 and dst are the same register**. The DPP modifier silently has no effect — the instruction operates on same-lane data only.

```asm
; BROKEN -- src0 == dst, DPP modifier silently ignored:
v_add_f32 v4, v4, v4 row_shr:1 bound_ctrl:0
; v4 ends up as v4 + v4 (same lane), NOT v4_shifted + v4

; WORKS -- src0 != dst, DPP correctly shifts src0:
v_add_f32 v5, v3, v4 row_shr:1
; v5 = v3[lane-1] + v4[lane] (DPP shifts src0, src1 unchanged)
```

Hardware-validated on MI355X: when src0 ≠ dst, row_shr correctly shifts the src0 operand across lanes. The breakage is a WAW hazard when the DPP source register is simultaneously the destination.

This was discovered during softmax cross-lane reduction implementation. The butterfly reduction pattern using `v_add_f32 v4, v4, v4 row_shr:N` (same register for src0 and dst) produced no cross-lane movement at all.

### Workaround: v_readlane_b32 loop

For reductions (where src0==dst is the natural pattern), use a `v_readlane_b32` loop:

```asm
; Reduction: sum 64 lanes of v4
s_nop 1              ; hazard guard if VALU just wrote v4
v_readlane_b32 s_tmp, v4, 0
v_mov_b32 v_acc, s_tmp
v_readlane_b32 s_tmp, v4, 1
v_add_f32 v_acc, v_acc, s_tmp   ; or use SGPR accumulation
; ... repeat for all 64 lanes
```

### Alternative: ds_bpermute_b32 for specific patterns

For half-wave exchange (lane XOR 32) as used in softmax, `ds_bpermute_b32` is more efficient than 64 readlane iterations:

```asm
; Exchange with partner lane (lane XOR 32):
ds_bpermute_b32 v_partner, v_partner_addr, v_value
s_waitcnt lgkmcnt(0)
v_max3_f32 v_result, v_prev, v_value, v_partner
```

### Scope of breakage

The src0==dst breakage is confirmed for `row_shr` on `v_add_f32`. DPP with separate src0/dst registers works correctly. Other DPP operations (row_shl, row_ror, row_bcast, quad_perm) have not been tested for this same-register hazard. Treat DPP with src0==dst as suspect on gfx950.

## Common Usage Patterns

### Safe usage: ensure src0 ≠ dst
```asm
; WORKS: src0 (v3) != dst (v5)
v_add_f32 v5, v3, v4 row_shr:1

; BROKEN: src0 (v4) == dst (v4)
v_add_f32 v4, v4, v4 row_shr:1
```

For reductions (where accumulating into the same register is the natural pattern), use `v_readlane_b32` loop or `ds_bpermute_b32`.

## Sources

- Hardware-validated on MI355X: DPP row_shr broken when src0==dst, works when src0≠dst
- v_readlane_b32 loop validated as replacement for reduction patterns
- gfx950 reference: DPP same-register hazard
