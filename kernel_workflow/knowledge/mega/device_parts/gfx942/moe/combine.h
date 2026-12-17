// combine.h -- owner-side combine: wait for the TOPK per-(token,k) flags, sum the int8 slots -> bf16 output row.
// What: block b of the token owner polls cflag[b*TOPK + k] >= tgt (system scope, block vote, s_sleep), then each thread
//   reads 16 features of all TOPK slots (int8 + fp32 scale per 16 features, routing weight already applied by
//   gemm2_push.h) and writes out[16c .. 16c+15] = bf16(sum_k q_k * scale_k).
// Params: H (% 16 == 0), TOPK, MAXT, NTH, SLEEP (3 in the source).
// Layout: comb (this rank, peer-written, uncached heap) [2][MAXT][TOPK] slots of 2*H bytes: int8[H], f32[H/16];
//   cflag (this rank, peer-written) [MAXT][TOPK] i32.  out row 16 B aligned.
// Source: moe_ep8_1L mega_moe.hip lines 1863-1914 (CQ8 + EPIC path; bf16-slot and progressive variants removed).
// Measured in: moe_ep8_1L (H 4096, TOPK 8, 256 threads) and moe_ep4_1L_port.
#pragma once
#include "../common/prims.h"
#include "../common/xgmi_sync.h"

template <int H, int TOPK, int MAXT, int NTH, int SLEEP = 3>
__device__ __forceinline__ void combine_reduce(const uint8_t* comb_mine, const int* cflag_mine, int b, unsigned par,
                                               unsigned tgt, bf16_t* out_row) {
  static_assert(H % 16 == 0, "shape");
  const int tid = threadIdx.x;
  peer_wait_all<NTH, SLEEP>(TOPK, tgt, [&](int k) { return cflag_mine + b * TOPK + k; });
  const uint8_t* cq = comb_mine + ((size_t)par * MAXT + b) * TOPK * 2 * H;   // slot (t,k) base: cq + k * 2H
  for (int c = tid; c < H / 16; c += NTH) {
    float acc[16];
    UNROLL for (int i = 0; i < 16; i++) acc[i] = 0.f;
    uint4 qv[TOPK]; float qs[TOPK];
    UNROLL for (int k = 0; k < TOPK; k++) { qv[k] = *(const uint4*)(cq + (size_t)k * 2 * H + 16 * c); qs[k] = *(const float*)(cq + (size_t)k * 2 * H + H + 4 * c); }
    UNROLL for (int k = 0; k < TOPK; k++) {
      const unsigned w[4] = {qv[k].x, qv[k].y, qv[k].z, qv[k].w};
      UNROLL for (int i = 0; i < 16; i++) acc[i] += (float)(int)(signed char)(w[i >> 2] >> (8 * (i & 3))) * qs[k];
    }
    unsigned o[8];
    UNROLL for (int i = 0; i < 8; i++) o[i] = (unsigned)f2bf(acc[2 * i]) | ((unsigned)f2bf(acc[2 * i + 1]) << 16);
    uint4* op = (uint4*)(out_row + 16 * c);
    op[0] = make_uint4(o[0], o[1], o[2], o[3]);
    op[1] = make_uint4(o[4], o[5], o[6], o[7]);
  }
}
