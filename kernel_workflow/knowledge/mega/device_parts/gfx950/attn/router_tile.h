// router_tile.h -- MoE router logits (fp32 [M][256] = ffn_in[M][8192] x W_r^T) inside the one-launch attention-output
// kernel: CTA (xcc, li) reduces one 16-expert x 512-k tile with MFMA 16x16x32 bf16 and adds it into the logits.
// What: CTA b (xcc = b & 7, li = b >> 3) takes experts [16 (li >> 1), +16) and the 16 k-steps (32-column slices)
//   b' = xcc + 8 (16 (li & 1) + s), s < 16: slices produced by CTAs of its own XCD, so ffn_in stays in this XCD's L2.
//   It waits for those 16 slices' flags (same-XCD L2 flags, sync.h st_l2/spin_l2), drops its L1, then wave w computes
//   row tiles w, w+4, ... (16 MFMAs per tile, next tile's A loads in flight) and adds 16x16 partials with agent-scope
//   float atomics (16 k-tiles meet in every logit).
//   HILO = true: W_r is fp32 split into bf16 hi + bf16 lo (lo = bf16(w - hi), stored right after hi); every k-step runs
//   a second MFMA on lo. The logits then match an fp32 router (relL2 0.0017 vs the stock 0.0018 on the TP4 task) where
//   bf16 weights alone gave 0.0024-0.0035.
//   Layouts: ffn_in in MFMA A order (rowstat_finalize.h rbuf_off), W_r in B order: gemm_slice.h wperm_host<8192> over
//   the 256 expert rows (hi block, then lo block).
// Preconditions: 256 CTAs x 256 threads, all co-resident; logits zeroed before any CTA adds (the source zeroes them in
//   its first phase, two grid-wide syncs earlier); slice flags sflag[b'] hold e once slice b' of rbuf is stored (plain
//   stores + vm_wait + barrier + st_l2 by the producing CTA, on the same XCD); M <= MT * 16.
// Source: attn_tp4_1L (attention-output TP4 one-launch kernel, fused_kernel.hip) lines 1625-1735
//   (16-slice x 16-expert path: W loads from global memory, flag wait, MFMA, atomics), the form it runs at 8 and 256
//   tokens; at 64 tokens it loads the W tile earlier, during the all-reduce flag wait, into LDS (lines 1000-1018), left
//   out here. HILO: the same kernel with the lo-weight MFMAs added (12-10 precision check on card: UT correctness x256
//   replays, logits relL2 0.0017, 64 tokens 1.90x with the bf16 link).
// Verified in: attn_tp4_1L (bf16 weights, TP4, MI355X 12-10) and the HILO variant above.
#pragma once
#include "../common/sync.h"

template <int MT, bool HILO = false, int HID = 8192, int NE = 256>
__device__ __forceinline__ void router_tile(const __bf16* rbuf, const __bf16* wr, float* logits, int M,
                                            const uint32_t* sflag, uint32_t e) {
  static_assert(HID == 8192 && NE == 256, "geometry of 256 CTAs: 16 expert tiles x 8 XCDs x 2 k halves");
  constexpr int KS = HID / 32;
  const int b = blockIdx.x, t = threadIdx.x, w = t >> 6, l = t & 63, xcc = b & 7, li = b >> 3;
  const int kh = li & 1, e16 = li >> 1;
  bf16x8 rreg[16], rlo[HILO ? 16 : 1];
#pragma unroll
  for (int s = 0; s < 16; ++s) {
    rreg[s] = __builtin_nontemporal_load((const bf16x8*)(wr + ((size_t)(e16 * KS + xcc + 8 * (kh * 16 + s)) * 64 + l) * 8));
    if constexpr (HILO)
      rlo[s] = __builtin_nontemporal_load(
          (const bf16x8*)(wr + (size_t)NE * HID + ((size_t)(e16 * KS + xcc + 8 * (kh * 16 + s)) * 64 + l) * 8));
  }
  if (t < 16) spin_l2(sflag + xcc + 8 * (kh * 16 + t), e);
  __syncthreads();
  l1_inv();
  constexpr int RW = (MT + 3) / 4;
  const __bf16* rb = rbuf + (size_t)l * 8;
  if (w < MT) {
    bf16x8 av[2][16];
#pragma unroll
    for (int s = 0; s < 16; ++s) av[0][s] = *(const bf16x8*)(rb + (size_t)(w * KS + xcc + 8 * (kh * 16 + s)) * 512);
#pragma unroll
    for (int q = 0; q < RW; ++q) {
      const int r = w + 4 * q;
      if (q + 1 < RW && r + 4 < MT) {
#pragma unroll
        for (int s = 0; s < 16; ++s)
          av[(q + 1) & 1][s] = *(const bf16x8*)(rb + (size_t)((r + 4) * KS + xcc + 8 * (kh * 16 + s)) * 512);
      }
      if (r < MT) {
        f32x4 racc = (f32x4){0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int s = 0; s < 16; ++s) racc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(av[q & 1][s], rreg[s], racc, 0, 0, 0);
        if constexpr (HILO) {
#pragma unroll
          for (int s = 0; s < 16; ++s) racc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(av[q & 1][s], rlo[s], racc, 0, 0, 0);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int m = r * 16 + 4 * (l >> 4) + i;
          if (m < M)
            __hip_atomic_fetch_add(logits + m * NE + e16 * 16 + (l & 15), racc[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
      }
    }
  }
}
