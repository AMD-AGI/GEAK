// xgmi_sync.h -- cross-rank epoch flags over peer pointers + XCD-local counters for one persistent kernel per rank.
// What:
//   * epoch: every block keeps a launch counter st[b]; ep = st[b], tgt = ep + 1, par = ep & 1 (buffer parity).
//     All flags/counters are monotone (flag >= tgt, counter >= tgt * n) -> no reset, CUDA/HIP-graph replay safe.
//   * peer signal: data stores to peer memory, s_waitcnt vmcnt(0) (store acks over xGMI), block barrier, then one
//     relaxed SYSTEM-scope store of tgt to the peer flag.  Peer wait: relaxed SYSTEM-scope loads (bypass caches) in a
//     block-wide vote loop with s_sleep.
//   * XCD-local (same-L2) publication: release = s_waitcnt vmcnt(0) (stores are write-through to the XCD L2),
//     acquire = buffer_inv sc0 (drop this CU's L1).  Counters use AGENT-scope atomics.  Only valid between blocks on
//     the SAME XCD (blocks b, b+8, b+16, ... share an XCD on MI300X; block 0 is not guaranteed to be on XCD 0).
// Params: NTH (threads/block), SLEEP (s_sleep units per poll round; both source kernels used 3).
// Preconditions: peer flags/data live in fine-grained, uncached memory mapped on every rank (mori shmem symmetric heap,
//   shmem_ptr_p2p peer pointers); zero-initialised once; all blocks of a launch co-resident (1 block / CU).
// Source: moe_ep8_1L mega_moe.hip lines 70-82 (ordering), 1269-1272 + 1917 (epoch), 1339-1341 (signal),
//   1527-1535 + 1880-1884 (wait vote), 1659-1661 + 1721-1728 (XCD flag / barrier), 1920-1927 (XCC probe).
// Measured in: moe_ep8_1L (1.81x vs stock 8-kernel EP8 MoE path) and moe_ep4_1L_port (1.45x).
#pragma once
#include <hip/hip_runtime.h>

__device__ __forceinline__ unsigned ld_acq_sys(const int* p) {
  return (unsigned)__hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void st_sys(int* p, int v) { __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM); }
__device__ __forceinline__ unsigned ld_agent(unsigned* p) { return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
// same-XCD publication: stores are write-through to the XCD's L2; wait for their acks (also: peer store acks).
__device__ __forceinline__ void xcd_release() { asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); }
// same-XCD acquire: invalidate this CU's vector L1 so later loads see L2.
__device__ __forceinline__ void xcd_acquire() { asm volatile("buffer_inv sc0\n\ts_waitcnt vmcnt(0)" ::: "memory"); }

// epoch of this launch for block b (st: one unsigned per block, zeroed once). Call at kernel start by all threads.
struct Epoch { unsigned ep, tgt, par; };
__device__ __forceinline__ Epoch epoch_begin(const unsigned* st, unsigned* s_tmp /* __shared__ */) {
  if (threadIdx.x == 0) *s_tmp = st[blockIdx.x];
  __syncthreads();
  const unsigned ep = *s_tmp;
  __syncthreads();
  return Epoch{ep, ep + 1, ep & 1};
}
// at kernel end, after the last use of this launch's buffers by this block
__device__ __forceinline__ void epoch_end(unsigned* st, unsigned tgt) {
  __syncthreads();
  if (threadIdx.x == 0) st[blockIdx.x] = tgt;
}

// signal: this block's peer stores are complete, then threads tid < n raise flag_ptr(tid) := tgt (system scope)
template <class F>
__device__ __forceinline__ void peer_signal(int n, unsigned tgt, F flag_ptr) {
  xcd_release();
  __syncthreads();
  if ((int)threadIdx.x < n) st_sys(flag_ptr((int)threadIdx.x), (int)tgt);
}
// wait until flag_ptr(i) >= tgt for all i < n (block vote; all flag loads of a round in flight together)
template <int NTH, int SLEEP = 3, class F>
__device__ __forceinline__ void peer_wait_all(int n, unsigned tgt, F flag_ptr) {
  for (;;) {
    int ok = 1;
    for (int i = threadIdx.x; i < n; i += NTH) ok &= ld_acq_sys(flag_ptr(i)) >= tgt;
    if (__syncthreads_and(ok)) break;
    __builtin_amdgcn_s_sleep(SLEEP);
  }
}

// XCD-local: publish value tgt into *flag (after this block's L2 stores), wait for *flag >= need, arrive on a counter
__device__ __forceinline__ void xcd_flag_set(unsigned* flag, unsigned tgt) {
  xcd_release();
  __syncthreads();
  if (threadIdx.x == 0) __hip_atomic_store(flag, tgt, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
template <int SLEEP = 3>
__device__ __forceinline__ void xcd_wait_ge(unsigned* p, unsigned need) {
  if (threadIdx.x == 0) { while (ld_agent(p) < need) __builtin_amdgcn_s_sleep(SLEEP); }
  __syncthreads();
  xcd_acquire();
}
__device__ __forceinline__ void xcd_arrive(unsigned* ctr) {
  xcd_release();
  __syncthreads();
  if (threadIdx.x == 0) __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
// barrier of nblk blocks on one XCD (ctr: one per XCD, 128 B apart from other counters)
template <int SLEEP = 3>
__device__ __forceinline__ void xcd_barrier(unsigned* ctr, unsigned tgt, unsigned nblk) {
  xcd_arrive(ctr);
  xcd_wait_ge<SLEEP>(ctr, tgt * nblk);
}

// hardware XCC id of the calling wave (host check of the block -> XCD grouping before relying on xcd_* above)
__device__ __forceinline__ unsigned xcc_id() {
  unsigned v;
  asm volatile("s_getreg_b32 %0, hwreg(HW_REG_XCC_ID)" : "=s"(v));
  return v & 0xf;
}
