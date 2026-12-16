// prims.h -- gfx942 register/buffer/format helpers shared by all mega parts.
// What: raw buffer resources + 16 B buffer loads (vmcnt-only accounting, OOB offset -> 0), bf16 / fp8 e4m3fnuz
//       packing, SiLU, workgroup LDS-only barrier, compile-time int tag.
// Params: none.  Preconditions: buffer offsets are byte offsets < 2^31; an offset >= num_records returns 0 (used to
//       mask invalid rows without branches).  fp8 is e4m3fnuz (max 240), bf16 rounding is round-to-nearest-even.
// Source: moe_ep8_1L/kernel_src/mega_moe.hip lines 41-42, 64-69, 84-90, 99-100, 116-120, 228-256 (unchanged).
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef unsigned short bf16_t;
typedef float wf4 __attribute__((ext_vector_type(4)));
typedef unsigned wu4 __attribute__((ext_vector_type(4)));
typedef unsigned v4u __attribute__((ext_vector_type(4)));
typedef __amdgpu_buffer_rsrc_t rsrc_t;

template <int N> struct IC { static constexpr int value = N; };
#define UNROLL _Pragma("unroll")   // same as a '#pragma unroll' line before the loop
#define UNROLL8 _Pragma("unroll 8")

// buffer resource over [p, p + nbytes); base made wave-uniform
__device__ __forceinline__ rsrc_t mkrsn(const void* p, int nbytes) {
  const unsigned long long u = (unsigned long long)p;
  const unsigned lo = __builtin_amdgcn_readfirstlane((unsigned)u), hi = __builtin_amdgcn_readfirstlane((unsigned)(u >> 32));
  return __builtin_amdgcn_make_buffer_rsrc((void*)(((unsigned long long)hi << 32) | lo), (short)0, __builtin_amdgcn_readfirstlane(nbytes), 0x00020000);
}
// AUX = cache policy bits: 0 default, 2 nt (streamed weights), 0x11 sc0|sc1 (system-coherent read of peer-written data)
template <int AUX = 0>
__device__ __forceinline__ wu4 wld4(rsrc_t r, int voff, int soff) {
  return __builtin_bit_cast(wu4, __builtin_amdgcn_raw_buffer_load_b128(r, voff, soff, AUX));
}

__device__ __forceinline__ bf16_t f2bf(float f) {
  unsigned u = __float_as_uint(f);
  u += 0x7fff + ((u >> 16) & 1);
  return (bf16_t)(u >> 16);
}
__device__ __forceinline__ uint32_t bf16_pack(float lo, float hi) {
  uint32_t x = __float_as_uint(lo), y = __float_as_uint(hi);
  x += 0x7FFFu + ((x >> 16) & 1u);
  y += 0x7FFFu + ((y >> 16) & 1u);
  return __builtin_amdgcn_perm(y, x, 0x07060302u);
}
__device__ __forceinline__ float c240(float v) { return fminf(fmaxf(v, -240.f), 240.f); }
__device__ __forceinline__ unsigned pack4_fp8(float a, float b, float c, float d) {   // 4 x fp32 -> 4 x e4m3fnuz (saturating)
  a = c240(a); b = c240(b); c = c240(c); d = c240(d);
  int r = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
  r = __builtin_amdgcn_cvt_pk_fp8_f32(c, d, r, true);
  return (unsigned)r;
}
__device__ __forceinline__ float silu_mul(float g, float u) { return g / (1.0f + __expf(-g)) * u; }
__device__ __forceinline__ void lds_sync() {   // workgroup barrier ordering LDS only (no global-memory wait)
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
__device__ __forceinline__ long as_long(uint32_t lo, uint32_t hi) { return (long)(((unsigned long)hi << 32) | lo); }
