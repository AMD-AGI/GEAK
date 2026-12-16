// gemm_slice.h -- one CTA computes a [MT*16][32] fp32 slice of A[M][KD] x W^T (32 output columns, all rows) with
// __builtin_amdgcn_mfma_f32_16x16x32_bf16 (a gfx950 instruction; gfx942 has no 16x16x32 bf16 MFMA).
// What: wave w takes the K quarter [w*KD/4, (w+1)*KD/4); its W slice (KD/128 k-steps x 2 column tiles of 16) sits in
//   registers, streamed in batches behind the A batches of the first row group (batch u issued right after A batch u);
//   A is read in batches of KB k-steps with PA batches in flight ahead of the MFMAs. The 4 waves' partials meet in LDS
//   (red) and are summed into obuf[row][32] in fixed wave order 0..3.
//   W layout (host, wperm_host): wp[((ct * KS + ks) * 64 + lane) * 8 + i] = W[ct*16 + lane%16][ks*32 + (lane/16)*8 + i],
//   KS = KD / 32: the B operand of k-step ks, column tile ct is one bf16x8 per lane. CTA b uses column tiles 2b, 2b+1.
//   A layout: a_prep.h aidx (MFMA operand order). Output (MFMA C): acc[i] -> row 4*(lane/16) + i, col lane%16.
// Params: MT row tiles (rows MT*16; RG = min(MT, 8) row tiles per group), KD.
// Preconditions: 256 threads; KD == 2048 (16 k-steps per wave; other KD change the register budget); LDS: red
//   4*RG*16*32 floats + obuf MT*16*32 floats (MT=4: 40 KB); abuf holds MT*16 rows; W in global memory, read once per
//   call with nontemporal loads.
// Source: attention-output TP4 one-launch kernel (muse_attn/fused_kernel.hip @ d124266) lines 617-633 (W slice
//   loads), 870-919 (pipelined A batches + MFMA, MUSE_WSTREAM path), 945-959 (K-quarter reduction); KB 4 / PA 1 at
//   RG <= 4, KB 2 at RG 8 as there. Here W batch u follows A batch u from the start (the source issues W batch 0 before
//   its A prep, the rest the same way): same values, a slightly different issue order.
// Verified in: that kernel (o_proj [M,2048] x W_o slice, TP4; 2.24x at 64 tokens), MI355X 12-10.
#pragma once
#include "../common/sync.h"

template <int KD = 2048>
static inline void wperm_host(const uint16_t* W, int N, uint16_t* wp) {   // W [N][KD] bf16 bits -> MFMA B order
  const int KS = KD / 32;
  for (int ct = 0; ct < N / 16; ++ct)
    for (int ks = 0; ks < KS; ++ks)
      for (int l = 0; l < 64; ++l)
        for (int i = 0; i < 8; ++i)
          wp[(((size_t)ct * KS + ks) * 64 + l) * 8 + i] = W[(size_t)(ct * 16 + (l & 15)) * KD + ks * 32 + (l >> 4) * 8 + i];
}

template <int MT, int KD = 2048>
__device__ __forceinline__ void gemm_slice32(const __bf16* abuf, const __bf16* wp, int b, float* red, float* obuf) {
  static_assert(KD == 2048, "16 k-steps per wave");
  constexpr int KS = KD / 32, RG = MT < 8 ? MT : 8;
  constexpr int KB = RG <= 4 ? 4 : 2, NB = 16 / KB, PA = 1, NBUF = PA + 1;
  const int t = threadIdx.x, w = t >> 6, l = t & 63;
  bf16x8 wreg[16][2];
  const __bf16* wb0 = wp + ((size_t)((2 * b) * KS + w * 16) * 64 + l) * 8;
  auto ldws = [&](int k0, int nk) {
#pragma unroll
    for (int kk = 0; kk < nk; ++kk)
#pragma unroll
      for (int ct = 0; ct < 2; ++ct)
        wreg[k0 + kk][ct] = __builtin_nontemporal_load((const bf16x8*)(wb0 + (size_t)(ct * KS + k0 + kk) * 512));
  };
#pragma unroll
  for (int g0 = 0; g0 < MT; g0 += RG) {
    f32x4 acc[RG][2];
#pragma unroll
    for (int r = 0; r < RG; ++r)
#pragma unroll
      for (int ct = 0; ct < 2; ++ct) acc[r][ct] = (f32x4){0.f, 0.f, 0.f, 0.f};
    const __bf16* abase = abuf + ((size_t)(g0 * KS + w * 16) * 64 + l) * 8;
    bf16x8 a[NBUF][KB][RG];
    auto lda = [&](int buf, int kb) {
#pragma unroll
      for (int kk = 0; kk < KB; ++kk)
#pragma unroll
        for (int r = 0; r < RG; ++r) a[buf][kk][r] = *(const bf16x8*)(abase + (size_t)(r * KS + kb * KB + kk) * 512);
    };
    auto mm = [&](int buf, int kb) {
#pragma unroll
      for (int kk = 0; kk < KB; ++kk)
#pragma unroll
        for (int r = 0; r < RG; ++r)
#pragma unroll
          for (int ct = 0; ct < 2; ++ct)
            acc[r][ct] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a[buf][kk][r], wreg[kb * KB + kk][ct], acc[r][ct], 0, 0, 0);
    };
    // A batch kb+PA and W batch kb+PA are issued before batch kb's MFMAs (vmcnt completes in issue order)
#pragma unroll
    for (int i = 0; i < PA; ++i) {
      lda(i, i);
      if (g0 == 0) ldws(i * KB, KB);
    }
#pragma unroll
    for (int kb = 0; kb < NB; ++kb) {
      const int j = kb + PA;
      if (j < NB) {
        lda(j % NBUF, j);
        if (g0 == 0) ldws(j * KB, KB);
      }
      __builtin_amdgcn_sched_barrier(0);
      mm(kb % NBUF, kb);
      __builtin_amdgcn_sched_barrier(0);
    }
#pragma unroll
    for (int r = 0; r < RG; ++r)
#pragma unroll
      for (int ct = 0; ct < 2; ++ct)
#pragma unroll
        for (int i = 0; i < 4; ++i)
          red[(w * RG * 16 + r * 16 + 4 * (l >> 4) + i) * 32 + ct * 16 + (l & 15)] = acc[r][ct][i];
    __syncthreads();
    for (int idx = t; idx < RG * 16 * 8; idx += 256) {
      const int row = idx >> 3, c4 = idx & 7;
      f32x4 s = *(f32x4*)&red[(0 * RG * 16 + row) * 32 + c4 * 4];
      s += *(f32x4*)&red[(1 * RG * 16 + row) * 32 + c4 * 4];
      s += *(f32x4*)&red[(2 * RG * 16 + row) * 32 + c4 * 4];
      s += *(f32x4*)&red[(3 * RG * 16 + row) * 32 + c4 * 4];
      *(f32x4*)&obuf[(g0 * 16 + row) * 32 + c4 * 4] = s;
    }
    __syncthreads();
  }
}
