// gemm_smallm.h -- small-M (decode, M <= 256) bf16 GEMM block tiles for QKV and o_proj (namespace mka).
// out[tok][n] = sum_k A[tok][k] * W[n][k]; W row-major [N][K] bf16 (nn.Linear layout), fp32 MFMA 16x16x16 accumulation.
// Block = 256 threads (4 waves). Both tiles produce fp32 split-K partials; the consumer sums them.
// Input add+RMSNorm folding (both sources): A = bf16(rb(x + resid) * w_in), the per-row rstd is applied by the
// consumer (sum of squares of resid1 = rb(x + resid) is accumulated alongside; see addnorm_a8 / AOpAddNorm).
//
// (1) gemm_tile_ksplit<NT, K>: tile 16 rows x NT*16 cols, k range [kb, ke) split over the 4 waves (each wave a
//     contiguous quarter), A via a loader functor aload(row_in_tile, k) -> 8 bf16 (uint4), result reduced through LDS
//     into lds[16][NT*16] (fp32). Pre: (ke - kb) % 128 == 0, 16 B aligned rows, lds >= 4*16*NT*16 floats.
//     Source: attn30b_tp2_1L/mega_attn.hip:210-241 (QKV at M <= 16: NT 2 with the add+norm aload of :1245-1266;
//     o_proj default). H (= 2048 = K of both GEMMs there) -> template K.
// (2) gemm_astage<MB, KL, NKB, WL, AOp>: tile MB*16 rows x 64 cols x NKB*32 k; wave w owns cols n0+16w..+16 and
//     keeps its whole W slice in registers (wr, all NKB 16 B loads in flight; may be preloaded by the caller with
//     wload/wload_rows and wpre = true, e.g. before a barrier); A is staged through LDS in KL-wide stages,
//     software-pipelined (stage st+1 loads issued before stage st MFMAs). WL: W loaded row-contiguous (8 rows x 128 B
//     per instruction, ~1.5x HBM rate) and transposed through a wave-private LDS tile (KL % 64 == 0).
//     Writes out[tok][n0 .. n0+64) fp32 for tok < M (out has row stride N).
//     Pre: k0 + NKB*32 <= K, (NKB*32) % KL == 0, LDS = lds bytes in [0, gemm_astage_lds<MB,KL,WL>()).
//     Source: attn32b_tp4_1L/mk.hip:79-217 (QKV: K 5120 split 10, MB 1/4/16, KL 512/128/32, WL = MB <= 4;
//     o_proj: K 2048 split 4, NKB 16, W preloaded across the attention phase); a.x/a.resid/a.w_in/a.attn/a.rss
//     -> AOp, a.m -> M, MK_TS diagnostics dropped. Kernel: 1.23x (32B TP=4).
#pragma once
#include "mk_common.h"

namespace mka {

// A operand of the add+RMSNorm-folded GEMM for 8 consecutive k: returns bf16(rb(x+resid) * w_in); r1 = rb(x+resid).
__device__ __forceinline__ uint4 addnorm_a8(uint4 xv, uint4 rv, uint4 wv, float& ss, uint4* r1o) {
  float xf[8], rf[8], wf[8], r1[8];
  unpack8(xv, xf); unpack8(rv, rf); unpack8(wv, wf);
#pragma unroll
  for (int e = 0; e < 8; e++) { r1[e] = rb(xf[e] + rf[e]); ss += r1[e] * r1[e]; }
  if (r1o) *r1o = make_uint4(pk(r1[0], r1[1]), pk(r1[2], r1[3]), pk(r1[4], r1[5]), pk(r1[6], r1[7]));
  return make_uint4(pk(r1[0] * wf[0], r1[1] * wf[1]), pk(r1[2] * wf[2], r1[3] * wf[3]),
                    pk(r1[4] * wf[4], r1[5] * wf[5]), pk(r1[6] * wf[6], r1[7] * wf[7]));
}

template <int NT, int K, class AL>
__device__ __forceinline__ void gemm_tile_ksplit(const bf16* __restrict__ W, int n0, int kb, int ke, AL aload, float* lds) {
  constexpr int NTHR = 256;
  const int lane = threadIdx.x & 63, w = threadIdx.x >> 6, r = lane & 15, g = lane >> 4;
  const int kw = (ke - kb) >> 2;
  const int k0 = kb + w * kw;
  f4 acc[NT];
#pragma unroll
  for (int i = 0; i < NT; i++) acc[i] = f4{0.f, 0.f, 0.f, 0.f};
  const bf16* wp = W + (size_t)(n0 + r) * K + 8 * g;
#pragma unroll 4
  for (int k = k0; k < k0 + kw; k += 32) {
    uint4 a = aload(r, k + 8 * g);
    uint4 bv[NT];
#pragma unroll
    for (int i = 0; i < NT; i++) bv[i] = *(const uint4*)(wp + (size_t)i * 16 * K + k);
#pragma unroll
    for (int i = 0; i < NT; i++) {
      acc[i] = mfma(lo4(a), lo4(bv[i]), acc[i]);
      acc[i] = mfma(hi4(a), hi4(bv[i]), acc[i]);
    }
  }
  float* my = lds + w * 16 * NT * 16;
#pragma unroll
  for (int i = 0; i < NT; i++)
#pragma unroll
    for (int j = 0; j < 4; j++) my[(4 * g + j) * NT * 16 + 16 * i + r] = acc[i][j];
  __syncthreads();
  for (int e = threadIdx.x; e < 16 * NT * 16; e += NTHR)
    lds[e] = lds[e] + lds[e + 16 * NT * 16] + lds[e + 2 * 16 * NT * 16] + lds[e + 3 * 16 * NT * 16];
  __syncthreads();
}

// ---- gemm_astage A operands: fetch raw 16 B chunks (row offset off = tok*K + k, column k), make the bf16 A chunk
struct AOpAddNorm {  // QKV: A = bf16(rb(x+resid)*w_in); rss != nullptr: tiles with n0 == 0 atomically add sum(r1^2) per row
  const bf16 *x, *resid, *w_in;
  float* rss;
  static constexpr int NR = 3;
  __device__ void fetch(u4v (&v)[NR], size_t off, int k) const {
    v[0] = *(const u4v*)(x + off); v[1] = *(const u4v*)(resid + off); v[2] = *(const u4v*)(w_in + k);
  }
  __device__ u4v make(const u4v (&v)[NR], float& sq) const {
    V16 xv, rv, wv, o;
    xv.u = v[0]; rv.u = v[1]; wv.u = v[2];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float tt = rb(b2f(xv.e[e]) + b2f(rv.e[e]));
      sq += tt * tt;
      o.e[e] = f2b(tt * b2f(wv.e[e]));
    }
    return o.u;
  }
};
struct AOpRows {  // o_proj: A = bf16 rows (attention output)
  const bf16* a;
  float* rss = nullptr;
  static constexpr int NR = 1;
  __device__ void fetch(u4v (&v)[NR], size_t off, int) const { v[0] = *(const u4v*)(a + off); }
  __device__ u4v make(const u4v (&v)[NR], float&) const { return v[0]; }
};

template <int MB, int KL, bool WL>
constexpr int gemm_astage_lds() { return (MB * 16 * (KL + 8) * 2 + 15) / 16 * 16 + (WL ? 64 * 72 * 2 : 0); }

template <int NKB>  // MFMA layout: lane (r, g) reads row n0+16w+r, 16 B at k0 + 32 kb + 8 g
__device__ __forceinline__ void wload(const bf16* __restrict__ W, int K, int n0, int k0, U16 (&wr)[NKB]) {
  const int w = threadIdx.x >> 6, l = threadIdx.x & 63, r = l & 15, g = l >> 4;
  const u4v* wp = (const u4v*)(W + (size_t)(n0 + w * 16 + r) * K + k0 + g * 8);
#pragma unroll
  for (int kb = 0; kb < NKB; ++kb) wr[kb].u = __builtin_nontemporal_load(wp + kb * 4);
}
template <int NKB>  // row-contiguous layout for WL: register kb = 2 s + i, qq = l + 64 i: row 16 w + qq / 8, chunk 8 s + qq % 8
__device__ __forceinline__ void wload_rows(const bf16* __restrict__ W, int K, int n0, int k0, U16 (&wr)[NKB]) {
  const int w = threadIdx.x >> 6, l = threadIdx.x & 63;
#pragma unroll
  for (int kb = 0; kb < NKB; ++kb) {
    const int s = kb >> 1, qq = l + 64 * (kb & 1);
    wr[kb].u = __builtin_nontemporal_load((const u4v*)(W + (size_t)(n0 + 16 * w + (qq >> 3)) * K + k0 + (s * 8 + (qq & 7)) * 8));
  }
}

template <int MB, int KL, int NKB, bool WL, class AOp>
__device__ __forceinline__ void gemm_astage(const bf16* __restrict__ W, int K, int N, int n0, int k0, int M,
                                            float* __restrict__ out, bf16* lds, U16 (&wr)[NKB], bool wpre, const AOp& aop) {
  constexpr int NTH = 256, MP = MB * 16, LDA = KL + 8, NS = NKB * 32 / KL, NR = AOp::NR;
  static_assert(NS * KL == NKB * 32, "KL");
  static_assert(!WL || KL % 64 == 0, "WL needs KL % 64 == 0");
  constexpr int AB = (MP * LDA * 2 + 15) / 16 * 16, LDW = 72;
  const int w = threadIdx.x >> 6, l = threadIdx.x & 63, r = l & 15, g = l >> 4;
  bf16* wl = lds + AB / 2 + w * 16 * LDW;
  if (!wpre && !WL) wload<NKB>(W, K, n0, k0, wr);
  f4 acc[MB];
#pragma unroll
  for (int tb = 0; tb < MB; ++tb) acc[tb] = f4{0.f, 0.f, 0.f, 0.f};
  constexpr int NCK = MP * KL / 8, NCH = (NCK + NTH - 1) / NTH;
  constexpr int PF = (WL && NS > 2) ? 2 : 1;  // A stages prefetched ahead (register ring)
  u4v raw[PF][NCH][NR];
  auto fetch = [&](int st) {
#pragma unroll
    for (int i = 0; i < NCH; ++i) {
      const int c = threadIdx.x + i * NTH, t = c / (KL / 8), kq = (c % (KL / 8)) * 8;
      if (c < NCK && t < M) aop.fetch(raw[st % PF][i], (size_t)t * K + k0 + st * KL + kq, k0 + st * KL + kq);
    }
  };
  const bool doss = aop.rss && n0 == 0;  // row sum of squares once per row (column tile 0)
  constexpr int GL = (KL / 8) >= 16 ? 16 : (KL / 8);
  static_assert((KL / 8) % GL == 0 && (GL & (GL - 1)) == 0, "GL");
  auto commit = [&](int st) {
#pragma unroll
    for (int i = 0; i < NCH; ++i) {
      const int c = threadIdx.x + i * NTH, t = c / (KL / 8), kq = (c % (KL / 8)) * 8;
      float sq = 0.f;
      if (c < NCK) {
        u4v v = u4v{0u, 0u, 0u, 0u};
        if (t < M) v = aop.make(raw[st % PF][i], sq);
        *(u4v*)(lds + t * LDA + kq) = v;
      }
      if (doss) {
#pragma unroll
        for (int o = 1; o < GL; o <<= 1) sq += __shfl_xor(sq, o, 64);
        if ((threadIdx.x & (GL - 1)) == 0 && c < NCK && t < M) atomicAdd(aop.rss + t, sq);
      }
    }
  };
#pragma unroll
  for (int st = 0; st < PF; ++st) if (st < NS) fetch(st);
  if (!wpre && WL) wload_rows<NKB>(W, K, n0, k0, wr);  // after the first A stages: their loads return first
#pragma unroll
  for (int st = 0; st < NS; ++st) {
    __syncthreads();
    commit(st);
    if (st + PF < NS) fetch(st + PF);
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < KL / 32; ++kk) {
      U16 aw;
      if (WL) {
        const int s = (st * KL) / 64 + kk / 2;
        if ((kk & 1) == 0) {  // transpose stage s (64 k) of this wave's 16 rows through LDS (wave-private, in-order)
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int qq = l + 64 * i;
            *(u4v*)(wl + (qq >> 3) * LDW + (qq & 7) * 8) = wr[2 * s + i].u;
          }
          asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        }
        aw.u = *(const u4v*)(wl + r * LDW + (kk & 1) * 32 + g * 8);
      } else {
        aw = wr[st * (KL / 32) + kk];
      }
#pragma unroll
      for (int tb = 0; tb < MB; ++tb) {
        U16 b;
        b.u = *(const u4v*)(lds + (tb * 16 + r) * LDA + kk * 32 + g * 8);
        acc[tb] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(aw.h[0], b.h[0], acc[tb], 0, 0, 0);
        acc[tb] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(aw.h[1], b.h[1], acc[tb], 0, 0, 0);
      }
    }
  }
#pragma unroll
  for (int tb = 0; tb < MB; ++tb) {
    const int tok = tb * 16 + r;
    if (tok < M) *(f4*)(out + (size_t)tok * N + n0 + w * 16 + g * 4) = acc[tb];
  }
}

}  // namespace mka
