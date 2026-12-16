// sync.h -- waits, flags, buffer resources and the per-CTA call epoch of a one-launch kernel on gfx950 (MI355X).
// What:
//   * epoch: CTA b keeps a call counter ep[b] (zeroed once); a call reads e = ep[b] + 1 at entry and writes ep[b] = e
//     at exit. Flags hold e, counters reach e * n, buffers alternate by parity e & 1: nothing is reset between calls,
//     so CUDA-graph replays need no host state.
//   * spin_agent / spin_sys: relaxed agent- or system-scope polls with s_sleep(1) until (int)(v - target) >= 0
//     (wrap-safe). spin_l2 / st_l2: same-XCD flag as a plain buffer store (lands in this XCD's L2) polled with sc1
//     loads (miss L1, hit L2). Every spin traps after SPIN_TIMEOUT_TICKS of the 100 MHz s_memrealtime clock and
//     leaves {0xdead0000 | block, value seen, target} in g_mega_fail, so a broken invariant fails the run instead of
//     hanging the lease.
//   * buffer stores with cache policy CP_SC1 (16) or CP_SYS (17 = sc0|sc1, write-through, coherent for every XCD and
//     peer GPU); vm_wait = s_waitcnt vmcnt(0) (counts stores too).
//   * xcc_check: the CTA's XCD (s_getreg HW_REG_XCC_ID) must be b & 7; per-XCD data placement relies on it.
// Preconditions:
//   * ep[] and every flag word zeroed once at allocation; all CTAs of a launch co-resident (the source kernel: 256
//     CTAs x 256 threads, one per CU).
//   * st_l2/spin_l2 only between CTAs of the SAME XCD, and on ordinary (cached) allocations: a plain store is not
//     seen from another XCD. Plain stores + L1-invalidated plain loads were NOT coherent within one XCD in the source
//     kernel (a poll saw the old epoch forever); use spin_l2 (sc1 loads) or agent-scope atomics.
//   * flags and data another GPU writes live in uncached memory (hipExtMallocWithFlags(..., hipDeviceMallocUncached),
//     shared over IPC as fresh allocations).
// Source: attention-output TP4 one-launch kernel (muse_attn/fused_kernel.hip @ d124266) lines 342-444 (clock, trap,
//   spins, mkr, vm_wait), 543-552 + 1743 (epoch, XCC check), 307-308 (cache policies).
// Verified in: that kernel, 1 launch per rank, graph replay x256 correct, 2.51x / 2.24x / 1.79x at 8 / 64 / 256 tokens
//   vs the 9-kernel baseline (1.90x at 64 with a bf16 link), MI355X 12-10.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

#ifndef SPIN_TIMEOUT_TICKS
#define SPIN_TIMEOUT_TICKS 6000000000ull   // 60 s at 100 MHz: far above cross-rank skew, below a 900 s lease kill
#endif
#define CP_SC1 16
#define CP_SYS 17

typedef __attribute__((__vector_size__(8 * sizeof(__bf16)))) __bf16 bf16x8;
typedef __attribute__((__vector_size__(4 * sizeof(float)))) float f32x4;
typedef __attribute__((ext_vector_type(4))) unsigned int u32x4;
typedef __attribute__((ext_vector_type(2))) unsigned int u32x2;

__device__ uint32_t g_mega_fail[4];

__device__ __forceinline__ uint64_t rt_now() { return __builtin_amdgcn_s_memrealtime(); }

#define spin_fail(have, target)                         \
  do {                                                  \
    g_mega_fail[0] = 0xdead0000u | blockIdx.x;          \
    g_mega_fail[1] = (have);                            \
    g_mega_fail[2] = (target);                          \
    __builtin_trap();                                   \
  } while (0)

__device__ __forceinline__ __amdgpu_buffer_rsrc_t mkr(const void* ptr) {
  return __builtin_amdgcn_make_buffer_rsrc((void*)ptr, (short)0, 0x7fffffff, 0x00020000);
}
__device__ __forceinline__ void vm_wait() { asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); }

__device__ __forceinline__ void spin_agent(const uint32_t* ptr, uint32_t target) {
  const uint64_t t0 = rt_now();
  uint32_t v;
  while ((int)((v = __hip_atomic_load(ptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) - target) < 0) {
    __builtin_amdgcn_s_sleep(1);
    if (rt_now() - t0 > SPIN_TIMEOUT_TICKS) spin_fail(v, target);
  }
}
__device__ __forceinline__ void spin_sys(const uint32_t* ptr, uint32_t target) {
  const uint64_t t0 = rt_now();
  uint32_t v;
  while ((int)((v = __hip_atomic_load(ptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)) - target) < 0) {
    __builtin_amdgcn_s_sleep(1);
    if (rt_now() - t0 > SPIN_TIMEOUT_TICKS) spin_fail(v, target);
  }
}
// same-XCD flag: plain store into this XCD's L2; poll with sc1 loads (L1 miss, L2 hit)
__device__ __forceinline__ void st_l2(uint32_t* ptr, uint32_t v) {
  __builtin_amdgcn_raw_buffer_store_b32(v, mkr(ptr), 0, 0, 0);
}
__device__ __forceinline__ void spin_l2(const uint32_t* ptr, uint32_t target) {
  const uint64_t t0 = rt_now();
  const __amdgpu_buffer_rsrc_t r = mkr(ptr);
  uint32_t v;
  while (true) {
    asm volatile("" ::: "memory");
    v = __builtin_amdgcn_raw_buffer_load_b32(r, 0, 0, CP_SC1);
    if ((int)(v - target) >= 0) break;
    __builtin_amdgcn_s_sleep(1);
    if (rt_now() - t0 > SPIN_TIMEOUT_TICKS) spin_fail(v, target);
  }
}
__device__ __forceinline__ void st_agent(uint32_t* p, uint32_t v) { __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
__device__ __forceinline__ void st_sys(uint32_t* p, uint32_t v) { __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM); }
// drop this CU's L1 after a same-XCD wait (the XCD's L2 is the coherence point for the data that follows)
__device__ __forceinline__ void l1_inv() { asm volatile("buffer_inv sc0" ::: "memory"); }

// call epoch of this CTA (s_e: a __shared__ word). All threads call it at entry; epoch_end at exit.
__device__ __forceinline__ uint32_t epoch_begin(const uint32_t* ep, uint32_t* s_e) {
  if (threadIdx.x == 0) *s_e = ep[blockIdx.x] + 1;
  __syncthreads();
  return *s_e;
}
__device__ __forceinline__ void epoch_end(uint32_t* ep, uint32_t e) {
  __syncthreads();
  if (threadIdx.x == 0) ep[blockIdx.x] = e;
}

__device__ __forceinline__ uint32_t xcc_id() {
  uint32_t hw;
  asm volatile("s_getreg_b32 %0, hwreg(HW_REG_XCC_ID)" : "=s"(hw));
  return hw & 7;
}
// trap unless CTA b runs on XCD b & 7 (round-robin dispatch); call once from thread 0
__device__ __forceinline__ void xcc_check() {
  const uint32_t x = xcc_id();
  if (x != (blockIdx.x & 7)) spin_fail(x, blockIdx.x & 7);
}
