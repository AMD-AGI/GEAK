// add_rmsnorm_fp8.h -- fused residual add + RMSNorm + per-token dynamic fp8 quant of one row (namespace mka).
// One 256-thread block per row; thread tid owns 16 B chunks c = tid + j*256 (j < NC), i.e. columns 8c .. 8c+7.
//   y = rb(ar + resid1)            -> rout[row] (bf16, the new residual stream)
//   z = y * rsqrt(mean(y^2) + eps) * w_post
//   s = max(amax(z), floor) / 240  -> s[row];  q8[row] = fp8_e4m3fnuz(clamp(z / s, +-240))
// av: the all-reduced value per element, already bf16-exact (common/allreduce_tile.h ar1_row8 / ar2_row8); rsv:
// resid1 = rb(x + resid) chunks (stored by the QKV phase, or recomputed as in mk_frow); wpv: w_post chunks.
// Template: H = hidden (H % 8 == 0). Pre: red = >= 4 floats of LDS (caller syncs before reusing it for the next
// row), rows 16 B aligned.
// Source: attn32b_tp4_1L/mk.hip:544-600 (mk_post; AR_H 5120 / NC 3 -> template H; MK_TR dropped); same row math as
//   attn30b_tp2_1L/mega_attn.hip:1958-1991 (S5, H 2048: 1 chunk per thread, floor 1e-10, no clamp). Measured with
//   the kernels: 1.36x (30B TP=2), 1.23x (32B TP=4) vs the stock path.
#pragma once
#include "mk_common.h"

namespace mka {

template <int H> struct RowChunks { static constexpr int NC = (H / 8 + 255) / 256; };

template <int H>
__device__ __forceinline__ void add_rmsnorm_fp8_row(int row, float (&av)[RowChunks<H>::NC][8], const V16 (&rsv)[RowChunks<H>::NC],
                                                    const V16 (&wpv)[RowChunks<H>::NC], bf16* rout, uint8_t* q8, float* s,
                                                    float eps, float* red, float amax_floor = 1e-12f) {
  constexpr int NT = 256, NC = RowChunks<H>::NC, NCH = H / 8;
  const int tid = threadIdx.x;
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < NC; j++) {
    const int c = tid + j * NT;
    if (c < NCH) {
      V16 ro;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const float rv = rb(av[j][e] + b2f(rsv[j].e[e]));
        ro.e[e] = f2b(rv);
        av[j][e] = rv;
        ss += rv * rv;
      }
      *(u4v*)(rout + (size_t)row * H + c * 8) = ro.u;
    }
  }
  ss = wsum(ss);
  if ((tid & 63) == 0) red[tid >> 6] = ss;
  __syncthreads();
  const float rsn = rsqrtf((red[0] + red[1] + red[2] + red[3]) / H + eps);
  float am = 0.f;
#pragma unroll
  for (int j = 0; j < NC; j++) {
    const int c = tid + j * NT;
    if (c < NCH) {
#pragma unroll
      for (int e = 0; e < 8; e++) { av[j][e] = av[j][e] * rsn * b2f(wpv[j].e[e]); am = fmaxf(am, fabsf(av[j][e])); }
    }
  }
  am = wmax(am);
  __syncthreads();
  if ((tid & 63) == 0) red[tid >> 6] = am;
  __syncthreads();
  am = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
  const float sc = fmaxf(am, amax_floor) / 240.f;
  const float isc = 1.f / sc;
#pragma unroll
  for (int j = 0; j < NC; j++) {
    const int c = tid + j * NT;
    if (c < NCH) {
      float t[8];
#pragma unroll
      for (int e = 0; e < 8; e++) t[e] = fminf(fmaxf(av[j][e] * isc, -240.f), 240.f);
      unsigned lo = 0, hi = 0;
      lo = __builtin_amdgcn_cvt_pk_fp8_f32(t[0], t[1], lo, false);
      lo = __builtin_amdgcn_cvt_pk_fp8_f32(t[2], t[3], lo, true);
      hi = __builtin_amdgcn_cvt_pk_fp8_f32(t[4], t[5], hi, false);
      hi = __builtin_amdgcn_cvt_pk_fp8_f32(t[6], t[7], hi, true);
      *(uint2*)(q8 + (size_t)row * H + c * 8) = make_uint2(lo, hi);
    }
  }
  if (tid == 0) s[row] = sc;
}

}  // namespace mka
