// rowstat_finalize.h -- post-attention RMSNorm + gated residual + pre-FFN RMSNorm of a row, computed per 32-column
// slice from four row sums, so a CTA that owns a slice needs ONE row-stat sync instead of two full-row passes.
// Math (per token row, H channels, o = all-reduced attention output, a = alpha * stream, b = beta * o):
//   r1 = rsqrt(sum(o^2) / H + EPS1)                  post-attn norm of o, no weight
//   ns = a + b * r1                                    new residual stream
//   sum(ns^2) = sum(a^2) + 2 r1 sum(a b) + r1^2 sum(b^2)
//   r2 = rsqrt(sum(ns^2) / H + EPS2),  ffn_in = bf16(ns * r2 * gw)   pre-FFN norm with weight gw
// What:
//   * rowstat_lane: the 8 lanes of a row (c4 = 0..7, 4 columns each) reduce the slice's partial sums; lane c4 < 4 gets
//     stat c4 of {o^2, a^2, a b, b^2} (one atomic instruction per row).
//   * stat_add: agent-scope atomic add into replica (b & (SR-1)) of the row's stats (SR replicas spread the
//     same-address contention: 256 CTAs on one address was slow); stats are double-buffered by call parity and the
//     NEXT call's buffer is zeroed by stats_zero_next during this call.
//   * grid_arrive: the row-stat sync: each CTA stores e into its own arrival word, then 256 lanes poll the 256 words
//     (plain stores + many pollers instead of one 256-way read-modify-write counter).
//   * rowstat_read: sum of the SR replicas of a row (sc1 loads, lanes c4 take replicas c4, c4+8, ...), reduced over the
//     row's 8 lanes; finalize_row applies the math above.
//   * rbuf_off: ffn_in in MFMA 16x16x32 A order ([M/16][H/32][64][8]) for the router tile (router_tile.h).
// Preconditions: 256 threads, c4 = t & 7, r0 = t >> 3, rows r0 + 32 i; all G CTAs of the grid co-resident (grid_arrive
//   is a grid-wide wait); stats buffer [2 par][SR][MAXM][4] fp32 zeroed once at allocation, arrival words [G] zeroed
//   once; the same e on every CTA (sync.h epoch).
// Source: attention-output TP4 one-launch kernel (muse_attn/fused_kernel.hip @ d124266) lines 568 + 581-588 (parity,
//   zeroing), 729-734 (stat_add), 1019-1049 (lane-spread stats), 1433-1550 non-owner-stat branch (replica read,
//   finalize, rbuf store); arrival words: MUSE_FLAGBAR. This replica form is the one of the run's round-1..3 heads
//   (7b50c31 verified 1.457x at 64 tokens, TP4); the final d124266 default publishes per-XCD owner stats instead.
// Verified in: those kernels on MI355X, 12-09/10 (TP4, UT correctness with graph replay x256).
#pragma once
#include "../common/sync.h"
#include "../common/link_format.h"

// lane c4 < 4 returns stat c4 of the row's slice (a = alpha*stream, bo = beta*o, o = all-reduced output)
__device__ __forceinline__ float rowstat_lane(f32x4 a, f32x4 bo, f32x4 o, int c4) {
  const f32x4 a2 = a * a, ab = a * bo, b2 = bo * bo;
  float soo = o[0] * o[0] + o[1] * o[1] + o[2] * o[2] + o[3] * o[3];
  float sss = a2[0] + a2[1] + a2[2] + a2[3];
  float sso = ab[0] + ab[1] + ab[2] + ab[3];
  float sbb = b2[0] + b2[1] + b2[2] + b2[3];
#pragma unroll
  for (int msk = 1; msk < 8; msk <<= 1) {
    soo += __shfl_xor(soo, msk);
    sss += __shfl_xor(sss, msk);
    sso += __shfl_xor(sso, msk);
    sbb += __shfl_xor(sbb, msk);
  }
  return c4 == 0 ? soo : c4 == 1 ? sss : c4 == 2 ? sso : sbb;
}
template <int SR, int MAXM_>
__device__ __forceinline__ void stat_add(float* stats_par, int b, int m, int c4, float v) {
  if (c4 < 4) __hip_atomic_fetch_add(stats_par + ((b & (SR - 1)) * MAXM_ + m) * 4 + c4, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
// zero this CTA's share of the next call's stats buffer (all of it: the next call may have a larger M)
template <int SR, int MAXM_, int G>
__device__ __forceinline__ void stats_zero_next(float* stats, uint32_t e, int b) {
  float* nxt = stats + (size_t)((e & 1) ^ 1) * SR * MAXM_ * 4;
  for (int i = threadIdx.x; i < (SR * MAXM_ * 4) / G; i += 256)
    __hip_atomic_store(nxt + b * ((SR * MAXM_ * 4) / G) + i, 0.f, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
// grid-wide sync on per-CTA arrival words (G <= 256)
template <int G>
__device__ __forceinline__ void grid_arrive(uint32_t* arr, uint32_t e) {
  vm_wait();
  __syncthreads();
  if (threadIdx.x == 0) st_agent(arr + blockIdx.x, e);
  if (threadIdx.x < G) spin_agent(arr + threadIdx.x, e);
  __syncthreads();
}
template <int SR, int MAXM_>
__device__ __forceinline__ f32x4 rowstat_read(const float* stats_par, int m, int c4) {
  const __amdgpu_buffer_rsrc_t rs = mkr(stats_par);
  f32x4 st = (f32x4){0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int rep = c4; rep < SR; rep += 8)
    st += __builtin_bit_cast(f32x4, __builtin_amdgcn_raw_buffer_load_b128(rs, (rep * MAXM_ + m) * 16, 0, CP_SC1));
#pragma unroll
  for (int msk = 1; msk < 8; msk <<= 1)
#pragma unroll
    for (int q = 0; q < 4; ++q) st[q] += __shfl_xor(st[q], msk);
  return st;
}
template <int H>
__device__ __forceinline__ void finalize_row(f32x4 st, f32x4 a, f32x4 bo, f32x4 gw, f32x4& ns, f32x4& f,
                                             float eps1 = 1e-8f, float eps2 = 1e-5f) {
  const float r1 = rsqrtf(st[0] * (1.f / H) + eps1);
  const float q = st[1] + 2.f * r1 * st[2] + r1 * r1 * st[3];
  const float r2 = rsqrtf(q * (1.f / H) + eps2);
  ns = a + bo * r1;
  f = ns * r2 * gw;
}
template <int H>
__host__ __device__ __forceinline__ size_t rbuf_off(int m, int n) {
  return ((((size_t)(m >> 4) * (H / 32) + (n >> 5)) * 64 + ((n >> 3) & 3) * 16 + (m & 15)) * 8 + (n & 7));
}
