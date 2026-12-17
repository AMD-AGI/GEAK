// mk_common.h -- device helpers shared by the gfx942 attention parts (namespace mka).
// bf16 is raw uint16 bits with round-to-nearest-even conversion (bit-identical to both source kernels for finite
// values); MFMA v_mfma_f32_16x16x16bf16_1k operand views; 64-lane wave reductions; non-temporal 16 B access.
// Source: attn30b_tp2_1L/mega_attn.hip:13-94,199-208 and attn32b_tp4_1L/fl_ops.hip:77-90,416-418.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace mka {
typedef uint16_t bf16;
typedef short s4 __attribute__((ext_vector_type(4)));
typedef float f4 __attribute__((ext_vector_type(4)));
typedef unsigned u4v __attribute__((ext_vector_type(4)));
union V16 { u4v u; unsigned short e[8]; };  // 8 bf16 values
union U16 { u4v u; short s[8]; s4 h[2]; };  // 8 bf16 as two MFMA k=4 halves

__device__ __forceinline__ float b2f(bf16 u) { return __uint_as_float(((unsigned)u) << 16); }
__device__ __forceinline__ bf16 f2b(float f) {
  unsigned u = __float_as_uint(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (bf16)(u >> 16);
}
__device__ __forceinline__ float rb(float f) { return b2f(f2b(f)); }  // round to bf16, back to fp32
__device__ __forceinline__ unsigned pk(float a, float b) { return (unsigned)f2b(a) | ((unsigned)f2b(b) << 16); }
__device__ __forceinline__ void unpack8(uint4 v, float* f) {
  f[0] = __uint_as_float(v.x << 16); f[1] = __uint_as_float(v.x & 0xffff0000u);
  f[2] = __uint_as_float(v.y << 16); f[3] = __uint_as_float(v.y & 0xffff0000u);
  f[4] = __uint_as_float(v.z << 16); f[5] = __uint_as_float(v.z & 0xffff0000u);
  f[6] = __uint_as_float(v.w << 16); f[7] = __uint_as_float(v.w & 0xffff0000u);
}
__device__ __forceinline__ s4 lo4(uint4 v) { s4 r; r[0] = (short)(v.x & 0xffff); r[1] = (short)(v.x >> 16); r[2] = (short)(v.y & 0xffff); r[3] = (short)(v.y >> 16); return r; }
__device__ __forceinline__ s4 hi4(uint4 v) { s4 r; r[0] = (short)(v.z & 0xffff); r[1] = (short)(v.z >> 16); r[2] = (short)(v.w & 0xffff); r[3] = (short)(v.w >> 16); return r; }
__device__ __forceinline__ f4 mfma(s4 a, s4 b, f4 c) { return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b, c, 0, 0, 0); }

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
  for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
  return v;
}
__device__ __forceinline__ float wmax(float v) {
#pragma unroll
  for (int o = 32; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 64));
  return v;
}
__device__ __forceinline__ void nt_st16(void* p, uint4 v) { u4v t = {v.x, v.y, v.z, v.w}; __builtin_nontemporal_store(t, (u4v*)p); }
__device__ __forceinline__ uint4 nt_ld16(const void* p) { u4v t = __builtin_nontemporal_load((const u4v*)p); return make_uint4(t[0], t[1], t[2], t[3]); }
}  // namespace mka
