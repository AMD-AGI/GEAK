// qk_norm_rope.h -- per-head RMSNorm + NeoX RoPE (head_dim 128) and the stand-alone QKV epilogue with the paged
// KV-cache write (namespace mka). One wave per (row, head); lane t owns elements t and t + 64 (the NeoX pair).
//
// head_norm_rope: n = rb(x * rsqrt(mean(x^2) + eps) * w); o1 = n1*cos - n2*sin, o2 = n2*cos + n1*sin (fp32, caller
//   rounds). Source: attn32b_tp4_1L/mk.hip:233-239 (mk_nr2); same math as attn30b mega_attn.hip:1545-1553.
// qkv_epilogue_wave<H, HQ, HKV>: for (row, hd), hd in [0, HQ + 2*HKV): sums the KS fp32 split-K partials of the
//   add+norm-folded QKV GEMM, applies the input RMSNorm rstd = rsqrt(sum_k ssp[k][row] / H + eps), rounds to bf16;
//   q heads -> norm(qw) + rope -> qn[row][hd][128]; k heads -> norm(kw) + rope -> kc[slot][hd-HQ][128];
//   v heads -> vc[slot][hd-HQ-HKV][128].
//   Layouts: qkvp [KS][Mpad][(HQ+2*HKV)*128] fp32, ssp [KS][Mpad] fp32, cos/sin [max_pos][64] bf16, pos/slot int64
//   per row, paged NHD cache [num_pages*page][HKV][128] bf16 (slot = page_id * page + offset).
//   Source: attn30b_tp2_1L/mega_attn.hip:1528-1565 (stage S1b, used at M <= 16). H/HQ/HKV/NQKV macros -> template
//   parameters. Kernel: 1.36x (30B TP=2). The fused form (inside attention) is decode_attn.h.
#pragma once
#include "mk_common.h"

namespace mka {

__device__ __forceinline__ void head_norm_rope(float x1, float x2, float w1, float w2, float c, float sv, float eps,
                                               float& o1, float& o2) {
  const float ss = wsum(x1 * x1 + x2 * x2);
  const float rr = rsqrtf(ss * (1.0f / 128) + eps);
  const float n1 = rb(x1 * rr * w1), n2 = rb(x2 * rr * w2);
  o1 = n1 * c - n2 * sv;
  o2 = n2 * c + n1 * sv;
}

template <int H, int HQ, int HKV>
__device__ __forceinline__ void qkv_epilogue_wave(int row, int hd, int ks, int Mpad, const float* __restrict__ qkvp,
                                                  const float* __restrict__ ssp, const bf16* qw, const bf16* kw,
                                                  const bf16* cosb, const bf16* sinb, const long long* pos,
                                                  const long long* slot, bf16* qn, bf16* kc, bf16* vc, float eps) {
  constexpr int D = 128, NQKV = (HQ + 2 * HKV) * D;
  const int lane = threadIdx.x & 63;
  float ss = 0.f;
  for (int kk = 0; kk < ks; kk++) ss += ssp[(size_t)kk * Mpad + row];
  const float rstd = rsqrtf(ss / H + eps);
  float v0 = 0.f, v1 = 0.f;
  for (int kk = 0; kk < ks; kk++) {
    const float* src = qkvp + ((size_t)kk * Mpad + row) * NQKV + hd * D;
    v0 += src[lane];
    v1 += src[lane + 64];
  }
  v0 = rb(v0 * rstd);
  v1 = rb(v1 * rstd);
  if (hd < HQ + HKV) {
    const bf16* nw = hd < HQ ? qw : kw;
    const long long ps = pos[row];
    float y0, y1;
    head_norm_rope(v0, v1, b2f(nw[lane]), b2f(nw[lane + 64]), b2f(cosb[ps * 64 + lane]), b2f(sinb[ps * 64 + lane]),
                   eps, y0, y1);
    bf16* dst = hd < HQ ? qn + ((size_t)row * HQ + hd) * D : kc + ((size_t)slot[row] * HKV + (hd - HQ)) * D;
    dst[lane] = f2b(y0);
    dst[lane + 64] = f2b(y1);
  } else {
    bf16* dst = vc + ((size_t)slot[row] * HKV + (hd - HQ - HKV)) * D;
    dst[lane] = f2b(v0);
    dst[lane + 64] = f2b(v1);
  }
}

}  // namespace mka
