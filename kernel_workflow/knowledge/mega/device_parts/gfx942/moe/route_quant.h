// route_quant.h -- one token per block: top-k routing (renormalised softmax) + per-1x128 fp8 activation quant.
// What: top-TOPK of NE fp32 logits by parallel rank counting in LDS (ties -> lower expert index), weights =
//   softmax over the selected logits (== softmax + renormalise), bitmask of destination ranks (expert / NLOC);
//   the bf16 row of H features -> fp8 e4m3fnuz with one fp32 scale = amax/240 per 128 features (8 lanes x 16 features).
// Params: H (hidden, % 128 == 0), NE (experts, <= NTH), TOPK (<= 8), NLOC (experts per rank), NTH (threads/block).
// Out: q[u] / scale[u] = fp8 16 features [16c, 16c+16) and the scale of block c/8, c = tid + NTH*u (valid if c < H/16);
//   sm.ids / sm.w / sm.mask.  All threads must call; sm visible to all threads on return.
// Source: moe_ep8_1L mega_moe.hip lines 1276-1319 (EP4 port identical except mask = id / NLOC, line 1340).
// Measured in: moe_ep8_1L (NE 128, TOPK 8, NLOC 16, H 4096) and moe_ep4_1L_port (NLOC 32).
#pragma once
#include "../common/prims.h"

template <int NE, int TOPK>
struct RouteSmem { float l[NE]; float v[TOPK]; int ids[TOPK]; float w[TOPK]; int mask; };

template <int H, int NTH> struct RouteQ { static constexpr int NCH = (H / 16 + NTH - 1) / NTH; };

template <int H, int NE, int TOPK, int NLOC, int NTH>
__device__ __forceinline__ void route_topk_quant(const bf16_t* x_row, const float* logit_row, RouteSmem<NE, TOPK>& sm,
                                                 uint4 (&q)[RouteQ<H, NTH>::NCH], float (&scale)[RouteQ<H, NTH>::NCH]) {
  static_assert(H % 128 == 0 && NE <= NTH && TOPK <= 8, "shape");
  constexpr int NCH = RouteQ<H, NTH>::NCH;
  const int tid = threadIdx.x;
  uint4 r0[NCH], r1[NCH];
  UNROLL for (int u = 0; u < NCH; ++u) {
    const int c = tid + NTH * u;
    const uint4* xp = (const uint4*)(x_row + 16 * c);
    r0[u] = c < H / 16 ? xp[0] : make_uint4(0, 0, 0, 0);
    r1[u] = c < H / 16 ? xp[1] : make_uint4(0, 0, 0, 0);
  }
  if (tid < NE) sm.l[tid] = logit_row[tid];
  __syncthreads();
  if (tid < NE) {
    const float l = sm.l[tid];
    int rk = 0;
    UNROLL8 for (int jj = 0; jj < NE; jj++) { const float lj = sm.l[jj]; rk += (lj > l) || (lj == l && jj < tid); }
    if (rk < TOPK) { sm.ids[rk] = tid; sm.v[rk] = l; }
  }
  __syncthreads();
  if (tid == 0) {
    float sum = 0.f, e[TOPK];
    UNROLL for (int k = 0; k < TOPK; k++) { e[k] = __expf(sm.v[k] - sm.v[0]); sum += e[k]; }
    int mask = 0;
    UNROLL for (int k = 0; k < TOPK; k++) { sm.w[k] = e[k] / sum; mask |= 1 << (sm.ids[k] / NLOC); }
    sm.mask = mask;
  }
  UNROLL for (int u = 0; u < NCH; ++u) {   // quant: thread handles cols 16c .. 16c+15; 8 lanes = one 128 block
    float f[16];
    unsigned w[8] = {r0[u].x, r0[u].y, r0[u].z, r0[u].w, r1[u].x, r1[u].y, r1[u].z, r1[u].w};
    UNROLL for (int i = 0; i < 8; i++) { f[2 * i] = __uint_as_float(w[i] << 16); f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u); }
    float am = 0.f;
    UNROLL for (int i = 0; i < 16; i++) am = fmaxf(am, fabsf(f[i]));
    am = fmaxf(am, __shfl_xor(am, 1)); am = fmaxf(am, __shfl_xor(am, 2)); am = fmaxf(am, __shfl_xor(am, 4));
    const float sc = fmaxf(am, 1e-10f) / 240.f, inv = 1.f / sc;
    scale[u] = sc;
    q[u].x = pack4_fp8(f[0] * inv, f[1] * inv, f[2] * inv, f[3] * inv);
    q[u].y = pack4_fp8(f[4] * inv, f[5] * inv, f[6] * inv, f[7] * inv);
    q[u].z = pack4_fp8(f[8] * inv, f[9] * inv, f[10] * inv, f[11] * inv);
    q[u].w = pack4_fp8(f[12] * inv, f[13] * inv, f[14] * inv, f[15] * inv);
  }
  __syncthreads();
}
