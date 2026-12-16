// slice_allreduce.h -- in-kernel all-reduce of a [M][32] fp32 slice per CTA across WORLD GPUs, pull mode:
// reduce-scatter to the slice's owner rank, then all-gather from it, every byte read by its consumer.
// What (CTA b of every rank holds its partial of slice b in LDS, fp32 [rows][32]):
//   1. non-owner: sar_push stores its partial (link format F) into its OWN buffer, block RS[par][b], write-through,
//      then raises flag RSF(rank, b) := e in the OWNER's buffer (one system-scope store).
//   2. owner: sar_owner waits for the WORLD-1 flags, pulls every peer's block over xGMI (all loads of a row chunk in
//      flight together), adds them to its own fp32 partial (peer order rank+1, rank+2, ...), stores the result into
//      its own block AG[par][b] and raises AGF(b) := e in every peer's buffer. It returns the result in ob[].
//   3. non-owner: sar_gather waits for AGF(b), pulls the result from the owner's AG block into ob[].
//   Thread layout: c4 = t & 7 (columns c4*4..+3), r0 = t >> 3, row m = r0 + 32 i for i < RPT (256 threads).
//   Pull beat push by ~2-3 us at 64 tokens in the source kernel: a remote read costs one round trip, and the reader
//   issues all of them at once.
// Buffer of each rank (xb[r], uncached, mapped on every rank; zeroed once):
//   [0, SIG) flags: RSF(src, b) at word src * G + b, AGF(b) at word WORLD * G + b | RS [2 par][G] blocks |
//   AG [2 par][G] blocks; a block is MAXM * 64 bytes (bf16 [MAXM][32]; int8 / int7 fit in it).
// Preconditions: WORLD a power of two <= 64; (WORLD + 1) * G * 4 <= SIG; every rank uses the same e (per-CTA call
//   epoch, sync.h) and par = e & 1; the owner of slice b is the same on every rank; M <= MAXM; 256 threads; buffers
//   from hipExtMallocWithFlags(..., hipDeviceMallocUncached) shared as fresh allocations (aiter's IPC exchange assumed
//   offset 0: a sub-allocation made peers read the wrong memory silently). F = 1, 2 are lossy (link_format.h).
// Source: attention-output TP4 one-launch kernel (muse_attn/fused_kernel.hip @ d124266) lines 30-32 (layout),
//   962-967 (push), 1031-1048 (flag owner, wait AG), 1088-1116 (AG pull), 1137-1218 (owner pull + sum), 1238-1268 (AG
//   store + flags). The owner choice there (XOWN: 2 XCDs per rank) and the row-stat work between are left out.
// Verified in: that kernel, TP4 (graph replay x256, 2.51x / 2.24x / 1.79x at 8 / 64 / 256 tokens; F = 0 at 64 tokens
//   gave 1.90x with the baseline's errors), MI355X 12-10.
#pragma once
#include "link_format.h"

template <int WORLD, int G, int MAXM_ = 256, size_t SIG = 65536>
struct SarLayout {
  static_assert((WORLD & (WORLD - 1)) == 0 && WORLD <= 64, "WORLD: power of two <= 64");
  static_assert((size_t)(WORLD + 1) * G * 4 <= SIG, "flags must fit in SIG");
  static constexpr size_t BLOCK = (size_t)MAXM_ * 64;
  static constexpr size_t RS = SIG, AG = SIG + 2 * G * BLOCK, BYTES = SIG + 4 * G * BLOCK;
  static __device__ __forceinline__ uint32_t* rsf(char* x, int src, int b) { return (uint32_t*)x + src * G + b; }
  static __device__ __forceinline__ uint32_t* agf(char* x, int b) { return (uint32_t*)x + WORLD * G + b; }
  static __device__ __forceinline__ char* rs(char* x, int par, int b) { return x + RS + ((size_t)par * G + b) * BLOCK; }
  static __device__ __forceinline__ char* ag(char* x, int par, int b) { return x + AG + ((size_t)par * G + b) * BLOCK; }
};

// non-owner: store this rank's partial (obuf: fp32 [rows][32] in LDS) into its own RS block, then flag the owner
template <int WORLD, int G, int RPT, int F, int MAXM_ = 256>
__device__ __forceinline__ void sar_push(const float* obuf, char* const* xb, int rank, int owner, int b, int M, uint32_t e) {
  using L = SarLayout<WORLD, G, MAXM_>;
  const int t = threadIdx.x, c4 = t & 7, r0 = t >> 3;
  const __amdgpu_buffer_rsrc_t r = mkr(L::rs(xb[rank], e & 1, b));
#pragma unroll
  for (int i = 0; i < RPT; ++i) {
    const int m = r0 + 32 * i;
    const u32x2 pk = lx_enc<F>(*(const f32x4*)&obuf[m * 32 + c4 * 4], c4);   // every lane of the row: scale reduce
    if (m < M) lx_st<F, CP_SYS, MAXM_>(pk, r, m, c4);
  }
  vm_wait();
  __syncthreads();
  if (t == 0) st_sys(L::rsf(xb[owner], rank, b), e);
}

// owner: pull + sum the peers' partials into ob[] (link format F), publish them, flag every peer
template <int WORLD, int G, int RPT, int F, int MAXM_ = 256>
__device__ __forceinline__ void sar_owner(const float* obuf, char* const* xb, int rank, int b, int M, uint32_t e,
                                          u32x2 (&ob)[RPT]) {
  using L = SarLayout<WORLD, G, MAXM_>;
  const int t = threadIdx.x, c4 = t & 7, r0 = t >> 3, par = e & 1;
  if (t < WORLD && t != rank) spin_sys(L::rsf(xb[rank], t, b), e);
  __syncthreads();
  __amdgpu_buffer_rsrc_t rq[WORLD - 1];
#pragma unroll
  for (int j = 0; j < WORLD - 1; ++j) rq[j] = mkr(L::rs(xb[(rank + 1 + j) & (WORLD - 1)], par, b));
  // issue every remote load of a row before its first use (a per-load branch serialised the round trips)
#pragma unroll
  for (int i = 0; i < RPT; ++i) {
    const int m = min(r0 + 32 * i, M - 1);
    u32x2 pv[WORLD - 1];
#pragma unroll
    for (int j = 0; j < WORLD - 1; ++j) pv[j] = lx_ld<F, MAXM_>(rq[j], m, c4);
    f32x4 o = *(const f32x4*)&obuf[m * 32 + c4 * 4];
#pragma unroll
    for (int j = 0; j < WORLD - 1; ++j) o += lx_dec<F>(pv[j], c4);
    const u32x2 qv = lx_enc<F>(o, c4);
    ob[i] = (r0 + 32 * i < M) ? qv : (u32x2){0u, 0u};
  }
  const __amdgpu_buffer_rsrc_t ra = mkr(L::ag(xb[rank], par, b));
#pragma unroll
  for (int i = 0; i < RPT; ++i)
    if (r0 + 32 * i < M) lx_st<F, CP_SYS, MAXM_>(ob[i], ra, r0 + 32 * i, c4);
  vm_wait();
  __syncthreads();
  if (t < WORLD && t != rank) st_sys(L::agf(xb[t], b), e);
}

// non-owner: wait for the owner's flag, pull the reduced slice into ob[] (link format F)
template <int WORLD, int G, int RPT, int F, int MAXM_ = 256>
__device__ __forceinline__ void sar_gather(char* const* xb, int rank, int owner, int b, int M, uint32_t e,
                                           u32x2 (&ob)[RPT]) {
  using L = SarLayout<WORLD, G, MAXM_>;
  const int t = threadIdx.x, c4 = t & 7, r0 = t >> 3;
  if (t == 0) spin_sys(L::agf(xb[rank], b), e);
  __syncthreads();
  const __amdgpu_buffer_rsrc_t ra = mkr(L::ag(xb[owner], e & 1, b));
#pragma unroll
  for (int i = 0; i < RPT; ++i) {
    const int m = r0 + 32 * i;
    ob[i] = m < M ? lx_ld<F, MAXM_>(ra, m, c4) : (u32x2){0u, 0u};
  }
  vm_wait();
}
