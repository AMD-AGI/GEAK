// link_format.h -- how a [MAXM][32] fp32 slice crosses xGMI: bf16, or int8 / int7 with a per-row scale.
// What: thread (row m, c4) holds columns c4*4..+3 of row m as an f32x4; the 8 lanes c4 = 0..7 of a row are 8
//   consecutive lanes of one wave (lane = 8 * (row % 8) + c4).
//   F = 0: bf16 [m][32], 64 B/row, exact up to bf16 rounding.
//   F = 1: int8 [m][32] at byte 0 + an fp32 row scale at byte MAXM_*32 + 4m (written and read by lane c4 = 0): 36 B/row.
//   F = 2: int7 x 4 in bits 0..27 of each lane's word + one nibble of the fp32 row scale in bits 28..31 (lane c4 holds
//          scale bits 4c4..4c4+3): 32 B/row, one 4-byte access per lane.
//   Scale = row amax / 127 (F=1) or / 63 (F=2); values round to nearest (v_rndne).
// Preconditions: all 8 lanes of a row call lx_enc / lx_dec together (the scale is reduced / rebuilt with lane
//   shuffles across them); for F = 1 the row scales sit at byte MAXM_ * 32 of the block (lx_st / lx_ld template arg).
// LOSSY (F = 1, 2): on the source operator (attention-output all-reduce, TP4, 64 tokens) the int7 link made the
//   kernel 2.24x instead of 1.90x and raised the residual-stream error from 0.0006 to 0.0025 relL2 (baseline 0.0006),
//   which a per-output precision gate rejects. Use F = 0 unless the task's precision rule allows the loss.
// Source: attention-output TP4 one-launch kernel (muse_attn/fused_kernel.hip @ d124266) lines 446-525.
// Verified in: that kernel (F = 2 at 64 / 256 tokens, F = 0 at 8 tokens; graph replay x256 correct; MI355X 12-10).
//   hipcc note from the source: __builtin_bit_cast(float, v[1]) on an ext-vector element miscompiled to 0 (gfx950);
//   u2f(v.y) is used instead.
#pragma once
#include "sync.h"


__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
  __bf16 x = (__bf16)a, y = (__bf16)b;
  return (uint32_t)__builtin_bit_cast(uint16_t, x) | ((uint32_t)__builtin_bit_cast(uint16_t, y) << 16);
}
__device__ __forceinline__ float bf_lo(uint32_t v) { return __builtin_bit_cast(float, v << 16); }
__device__ __forceinline__ float bf_hi(uint32_t v) { return __builtin_bit_cast(float, v & 0xffff0000u); }
__device__ __forceinline__ float u2f(uint32_t u) { float f; __builtin_memcpy(&f, &u, 4); return f; }
__device__ __forceinline__ uint32_t f2u(float f) { uint32_t u; __builtin_memcpy(&u, &f, 4); return u; }
__device__ __forceinline__ uint32_t or8(uint32_t v) {   // OR over the 8 lanes of a row group
  v |= (uint32_t)__shfl_xor((int)v, 1);
  v |= (uint32_t)__shfl_xor((int)v, 2);
  v |= (uint32_t)__shfl_xor((int)v, 4);
  return v;
}

template <int F>
__device__ __forceinline__ u32x2 lx_enc(f32x4 o, int c4) {
  if constexpr (F == 0) {
    return (u32x2){pack_bf16x2(o[0], o[1]), pack_bf16x2(o[2], o[3])};
  } else {
    constexpr float QM = F == 1 ? 127.f : 63.f;
    constexpr uint32_t MK = F == 1 ? 0xffu : 0x7fu;
    constexpr int SH = F == 1 ? 8 : 7;
    float a = fmaxf(fmaxf(fabsf(o[0]), fabsf(o[1])), fmaxf(fabsf(o[2]), fabsf(o[3])));
    a = fmaxf(a, __shfl_xor(a, 1));
    a = fmaxf(a, __shfl_xor(a, 2));
    a = fmaxf(a, __shfl_xor(a, 4));
    const float sc = a * (1.f / QM);
    const float inv = a > 0.f ? QM / a : 0.f;
    uint32_t q = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) q |= ((uint32_t)(int)__builtin_rintf(o[k] * inv) & MK) << (SH * k);
    const uint32_t sb = f2u(sc);
    if constexpr (F == 2) q |= ((sb >> (4 * c4)) & 0xfu) << 28;
    return (u32x2){q, F == 1 ? (c4 == 0 ? sb : 0u) : 0u};
  }
}
template <int F>
__device__ __forceinline__ f32x4 lx_dec(u32x2 v, int c4) {
  if constexpr (F == 0) {
    return (f32x4){bf_lo(v.x), bf_hi(v.x), bf_lo(v.y), bf_hi(v.y)};
  } else if constexpr (F == 1) {
    const float sc = u2f(or8(v.y));   // only lane c4 = 0 holds the scale bits
    const uint32_t q = v.x;
    return (f32x4){(float)((int)(q << 24) >> 24) * sc, (float)((int)(q << 16) >> 24) * sc,
                   (float)((int)(q << 8) >> 24) * sc, (float)((int)q >> 24) * sc};
  } else {
    const uint32_t q = v.x;
    const float sc = u2f(or8((q >> 28) << (4 * c4)));
    return (f32x4){(float)((int)(q << 25) >> 25) * sc, (float)((int)(q << 18) >> 25) * sc,
                   (float)((int)(q << 11) >> 25) * sc, (float)((int)(q << 4) >> 25) * sc};
  }
}
// store / load row m, lane c4 of one slice block (r = buffer resource of the block); AUX = store cache policy
template <int F, int AUX, int MAXM_ = 256>
__device__ __forceinline__ void lx_st(u32x2 v, __amdgpu_buffer_rsrc_t r, int m, int c4) {
  if constexpr (F == 0) {
    __builtin_amdgcn_raw_buffer_store_b64(v, r, (m * 32 + c4 * 4) * 2, 0, AUX);
  } else {
    __builtin_amdgcn_raw_buffer_store_b32(v.x, r, m * 32 + c4 * 4, 0, AUX);
    if (F == 1 && c4 == 0) __builtin_amdgcn_raw_buffer_store_b32(v.y, r, MAXM_ * 32 + m * 4, 0, AUX);
  }
}
template <int F, int MAXM_ = 256>
__device__ __forceinline__ u32x2 lx_ld(__amdgpu_buffer_rsrc_t r, int m, int c4) {
  if constexpr (F == 0) {
    return __builtin_amdgcn_raw_buffer_load_b64(r, (m * 32 + c4 * 4) * 2, 0, CP_SYS);
  } else {
    u32x2 v;
    v.x = __builtin_amdgcn_raw_buffer_load_b32(r, m * 32 + c4 * 4, 0, CP_SYS);
    v.y = 0u;
    if (F == 1 && c4 == 0) v.y = __builtin_amdgcn_raw_buffer_load_b32(r, MAXM_ * 32 + m * 4, 0, CP_SYS);
    return v;
  }
}
