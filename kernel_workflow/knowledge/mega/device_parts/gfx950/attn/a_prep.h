// a_prep.h -- attention-output GEMM input: per-head RMSNorm (head_dim 64, no weight) * sigmoid(gate) -> bf16, written
// in MFMA 16x16x32 operand order; plus the per-XCD barrier that publishes it to the XCD's GEMM CTAs.
// What:
//   * aprep_task<KD>(attn, gate, abuf, M, rt, h): ONE WAVE computes row tile rt (rows rt*16..+15) x head h: lane L
//     takes row rt*16 + L%16 and the 8-element chunks L/16 of the head's two k-steps (2h, 2h+1); y =
//     bf16(bf16(x * rsqrt(mean(x^2) + 1e-5)) * sigmoid(g)), sigmoid as rcp(1 + exp2(-g * log2 e)). Each store writes
//     one contiguous 1 KB block of abuf.
//   * A layout (aidx): abuf[((rt * (KD/32) + ks) * 64 + lane) * 8 + i] = A[rt*16 + lane%16][ks*32 + (lane/16)*8 + i]:
//     the A operand of __builtin_amdgcn_mfma_f32_16x16x32_bf16 for row tile rt, k-step ks is one bf16x8 load per lane.
//   * xcd_barrier(cnt, e, n): every CTA of an XCD stores its share, vm_wait, block barrier, one agent-scope add on the
//     XCD's counter; thread 0 waits for e * n; then l1_inv (the XCD's L2 holds the data, this CU's L1 may be stale).
// Preconditions: M <= rows of abuf; rows >= M of a tile read row M-1 (clamped), so abuf has rt*16+15 < 16*ceil(M/16)
//   rows; head_dim 64 (2 k-steps); KD a multiple of 64; the barrier's n CTAs on ONE XCD (b & 7 == x, see sync.h);
//   counters zeroed once.
// Source: attention-output TP4 one-launch kernel (muse_attn/fused_kernel.hip @ d124266) lines 592-616 (task, loads),
//   659-687 (norm, gate, store), 698-722 (per-XCD barrier). In the source every XCD builds its own copy of A (32 CTAs
//   x MT tasks) so the GEMM reads it from its own L2.
// Verified in: that kernel (TP4, graph replay x256 correct; 2.51x / 2.24x / 1.79x at 8 / 64 / 256 tokens), MI355X.
#pragma once
#include "../common/sync.h"

__device__ __forceinline__ size_t aidx(int rt, int ks, int lane, int ksteps) {
  return ((size_t)(rt * ksteps + ks) * 64 + lane) * 8;
}

template <int KD>
__device__ __forceinline__ void aprep_task(const __bf16* attn, const __bf16* gate, __bf16* abuf, int M, int rt, int h) {
  static_assert(KD % 64 == 0, "head_dim 64 -> 2 k-steps of 32");
  const int l = threadIdx.x & 63;
  const int m = min(rt * 16 + (l & 15), M - 1);
  bf16x8 xs[2], gs[2];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const size_t off = (size_t)m * KD + h * 64 + hh * 32 + (l >> 4) * 8;
    xs[hh] = *(const bf16x8*)(attn + off);
    gs[hh] = *(const bf16x8*)(gate + off);
  }
  float xf[2][8];
  float ss = 0.f;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh)
#pragma unroll
    for (int i = 0; i < 8; ++i) { xf[hh][i] = (float)xs[hh][i]; ss += xf[hh][i] * xf[hh][i]; }
  ss += __shfl_xor(ss, 16);
  ss += __shfl_xor(ss, 32);
  const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    bf16x8 y;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float xn = (float)(__bf16)(xf[hh][i] * r);
      const float sg = __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f((float)gs[hh][i] * -1.4426950408889634f));
      y[i] = (__bf16)(xn * sg);
    }
    *(bf16x8*)(abuf + aidx(rt, 2 * h + hh, l, KD / 32)) = y;
  }
}

// all CTAs of one XCD: publish this CTA's stores, wait until n CTAs of the XCD have (counter target e * n)
__device__ __forceinline__ void xcd_barrier(uint32_t* cnt, uint32_t e, uint32_t n) {
  vm_wait();
  __syncthreads();
  if (threadIdx.x == 0) {
    __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    spin_agent(cnt, e * n);
  }
  __syncthreads();
  l1_inv();
}
