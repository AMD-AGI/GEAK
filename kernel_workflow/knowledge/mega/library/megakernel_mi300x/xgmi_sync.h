// xgmi_sync.h -- VERBATIM excerpts of the cross-rank / cross-WG synchronisation helpers used by the two verified
// EP=8 MoE runs (v2.4, v2.6). Library edits are limited to: this header comment, `#pragma once`, the include line,
// the namespace wrappers (the sources define overlapping names), and the "// ---- from" provenance lines.
// The function bodies and their macros are copied byte-for-byte from the listed source lines.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace xs_epx {
// ---- from v2.4 ep_exchange.hip lines 77-79 (EPX_FENCE default) and 80-149
#ifndef EPX_FENCE
#define EPX_FENCE 2
#endif
typedef unsigned v4u __attribute__((ext_vector_type(4)));

// remote payload store: plain (FENCE 0/1) or write-through system-coherent sc0|sc1 (FENCE 2)
__device__ __forceinline__ void st_remote(uint4* p, uint4 v) {
#if EPX_FENCE == 2
  v4u x = {v.x, v.y, v.z, v.w};
  // s_nop 1: the hazard recognizer does not see inline asm; a VALU write of the data VGPRs of a >64-bit
  // VMEM store needs wait states (gfx94x VMEM-store-data hazard), else the store sends the new values.
  asm volatile("global_store_dwordx4 %0, %1, off sc0 sc1\n\ts_nop 1" ::"v"(p), "v"(x) : "memory");
#else
  *p = v;
#endif
}
__device__ __forceinline__ void st_remote(uint2* p, uint2 v) {
#if EPX_FENCE == 2
  typedef unsigned v2u __attribute__((ext_vector_type(2)));
  v2u x = {v.x, v.y};
  asm volatile("global_store_dwordx2 %0, %1, off sc0 sc1" ::"v"(p), "v"(x) : "memory");
#else
  *p = v;
#endif
}
__device__ __forceinline__ void st_remote(int* p, int v) {
#if EPX_FENCE == 2
  asm volatile("global_store_dword %0, %1, off sc0 sc1" ::"v"(p), "v"(v) : "memory");
#else
  *p = v;
#endif
}
__device__ __forceinline__ void st_remote(float* p, float v) { st_remote(reinterpret_cast<int*>(p), __float_as_int(v)); }

// per-thread part of the block release (before __syncthreads)
__device__ __forceinline__ void release_sys() {
#if EPX_FENCE == 0
  __threadfence_system();
#else
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#endif
}
// block leader part (after __syncthreads, before the counter atomic)
__device__ __forceinline__ void release_leader() {
#if EPX_FENCE == 1
  __threadfence_system();
#endif
}

__device__ __forceinline__ unsigned ld_sys(unsigned* p) {
  return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

// acquire after a wait: invalidate only (no L2 write-back as in __threadfence_system's release half)
#ifndef EPX_SLP
#define EPX_SLP 1
#endif
#ifndef EPX_ACQ
#define EPX_ACQ 1
#endif
__device__ __forceinline__ void acquire_sys() {
#if EPX_ACQ
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
#else
  __threadfence_system();
#endif
}

__device__ __forceinline__ void wait_ge(unsigned* p, unsigned target) {
  while ((int)(ld_sys(p) - target) < 0) {
    __builtin_amdgcn_s_sleep(EPX_SLP);
  }
}
}  // namespace xs_epx

namespace xs_fw {
// ---- from v2.4 fw_moe.hip line 54 (SYS) and lines 77-78
#define SYS __HIP_MEMORY_SCOPE_SYSTEM
template <typename T> __device__ __forceinline__ T ld_coh(const T* p) { return __hip_atomic_load((T*)p, __ATOMIC_RELAXED, SYS); }
template <typename T> __device__ __forceinline__ void st_coh(T* p, T v) { __hip_atomic_store(p, v, __ATOMIC_RELAXED, SYS); }
// ---- from v2.4 fw_moe.hip line 141 (OOB_OFF) and lines 145-147 (buffer rsrc used for out-of-range zero loads)
#define OOB_OFF 0x7ffff000
__device__ __forceinline__ __amdgpu_buffer_rsrc_t mk_rs(const void* p) {
  return __builtin_amdgcn_make_buffer_rsrc((void*)p, 0, 0x7ff00000, 0x00020000);
}
}  // namespace xs_fw

namespace xs_xchg {
// ---- from v2.6 xchg.hip lines 110-130
__device__ __forceinline__ int ld_flag(int* p) {
  return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void st_flag(int* p, int v) {
  __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
#ifndef XCHG_FENCE
#define XCHG_FENCE 1
#endif
#if XCHG_FENCE == 0
__device__ __forceinline__ void fence_rel() { __builtin_amdgcn_fence(__ATOMIC_RELEASE, ""); }
__device__ __forceinline__ void fence_acq() { __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, ""); }
#else
// payload lives in uncached (fine-grained) heap memory: no L2 writeback/invalidate needed, only completion order.
__device__ __forceinline__ void fence_rel() { asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); }
#if XCHG_FENCE == 1
__device__ __forceinline__ void fence_acq() { asm volatile("buffer_inv sc0\n\ts_waitcnt vmcnt(0)" ::: "memory"); }
#else
__device__ __forceinline__ void fence_acq() { asm volatile("" ::: "memory"); }
#endif
#endif
}  // namespace xs_xchg
