// grid_barrier.h -- device-wide phase barriers for a persistent one-launch kernel (namespace mka).
// Both are XCD-hierarchical (MI300X: 8 XCDs, block b is dispatched to XCD b % 8), use monotone generations (no reset,
// CUDA-graph replay safe) and need every block of the grid co-resident (grid <= occupancy * CUs).
//
// (1) flag_barrier: flag-array barrier, no same-address atomics. Each member stores its generation into its own
//     slot; the XCD group leader (blockIdx < 8) gathers its members, writes back its XCD L2 (agent release),
//     publishes the group slot, waits for all 8 groups, invalidates (agent acquire) and releases its members via a
//     group-go slot; members invalidate their L1 only (buffer_inv sc0).
//     Preconditions: gridDim.x % 8 == 0, gridDim.x <= 1024, blocks of an XCD group really run on one XCD (the
//     members' stores reach that XCD's L2 at vmcnt(0); only the leader writes it back). slots: >= 2048 + 256 u32,
//     zeroed once at allocation. Call flag_barrier_init once at kernel start.
//     Source: attn30b_tp2_1L/mega_attn.hip:145-195 (pruned build BARMODE 35), 1502-1503. Used for all 3-5 phase
//     boundaries of the 30B TP=2 kernel (1.36x vs the stock 13-kernel path).
// (2) bar_arrive / bar_wait (split-phase) and bar_sync: counter barrier, any grid size. Arrivals hit 8 per-XCD
//     counters, the last arriver of a group bumps the global counter, the global last arriver stores the generation
//     into all 8 group flags; pollers spin on their group flag. Work placed between arrive and wait overlaps the
//     barrier. rel = false / acq = false skip the agent release / acquire when the published data lives in uncached
//     memory (stores complete at vmcnt(0)). bar: >= 18 * 32 u32, zeroed once; use one bar set per barrier site so
//     the returned generation equals the launch count (usable as the all-reduce epoch).
//     Source: attn32b_tp4_1L/mk.hip:37-77 (grid 608, MK_BSLEEP 2). Used for the 2 phase boundaries of the 32B TP=4
//     kernel (1.23x).
#pragma once
#include <hip/hip_runtime.h>

namespace mka {

__device__ __forceinline__ unsigned flag_barrier_init(const unsigned* sl) {
  return (blockIdx.x < 8) ? __hip_atomic_load(sl + 1024 + 32 * blockIdx.x, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)
                          : __hip_atomic_load(sl + blockIdx.x, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ __forceinline__ void flag_barrier(unsigned* sl, unsigned& gen) {
  gen++;
  __builtin_amdgcn_s_waitcnt(0);
  __syncthreads();
  const unsigned ng = gridDim.x >> 3, gi = blockIdx.x & 7;
  if (blockIdx.x < 8) {
    if (threadIdx.x < 64) {
      for (unsigned j = threadIdx.x + 1; j < ng; j += 64)
        while (__hip_atomic_load(sl + gi + 8 * j, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < gen) __builtin_amdgcn_s_sleep(1);
      __builtin_amdgcn_wave_barrier();
      if (threadIdx.x == 0) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __hip_atomic_store(sl + 1024 + 32 * gi, gen, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      }
      if (threadIdx.x < 8)
        while (__hip_atomic_load(sl + 1024 + 32 * threadIdx.x, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < gen) __builtin_amdgcn_s_sleep(1);
      __builtin_amdgcn_wave_barrier();
      if (threadIdx.x == 0) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        __hip_atomic_store(sl + 2048 + 32 * gi, gen, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      }
    }
  } else if (threadIdx.x == 0) {
    __hip_atomic_store(sl + blockIdx.x, gen, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    while (__hip_atomic_load(sl + 2048 + 32 * gi, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < gen) __builtin_amdgcn_s_sleep(1);
    asm volatile("buffer_inv sc0\n\ts_waitcnt vmcnt(0)" ::: "memory");
  }
  __syncthreads();
}

__device__ __forceinline__ unsigned bar_arrive(unsigned* bar, bool rel = true) {
  __shared__ unsigned s_gen;
  asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
  __syncthreads();
  if (threadIdx.x == 0) {
    if (rel) __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    const unsigned G = gridDim.x, x = blockIdx.x & 7;
    const unsigned nx = (G - x + 7) / 8;
    const unsigned old = __hip_atomic_fetch_add(bar + x * 32, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    const unsigned gen = old / nx + 1u;
    if (old % nx == nx - 1u) {
      const unsigned o2 = __hip_atomic_fetch_add(bar + 8 * 32, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      if ((o2 & 7u) == 7u) {
        for (int y = 0; y < 8; ++y) __hip_atomic_store(bar + (10 + y) * 32, gen, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      }
    }
    s_gen = gen;
  }
  __syncthreads();
  return s_gen;
}

template <int SLEEP = 2>
__device__ __forceinline__ void bar_wait(unsigned* bar, unsigned gen, bool acq = true) {
  if (threadIdx.x == 0) {
    unsigned* xf = bar + (10 + (blockIdx.x & 7)) * 32;
    while ((int)(__hip_atomic_load(xf, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) - gen) < 0) __builtin_amdgcn_s_sleep(SLEEP);
    if (acq) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  }
  __syncthreads();
}

template <int SLEEP = 2>
__device__ __forceinline__ unsigned bar_sync(unsigned* bar, bool rel = true, bool acq = true) {
  const unsigned g = bar_arrive(bar, rel);
  bar_wait<SLEEP>(bar, g, acq);
  return g;
}

}  // namespace mka
