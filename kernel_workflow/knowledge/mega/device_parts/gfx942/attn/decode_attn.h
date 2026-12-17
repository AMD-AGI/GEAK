// decode_attn.h -- split-KV paged decode attention item with the fused QKV epilogue and in-kernel split combine
// (namespace mka). One 256-thread block per item (seq, kv head, split); the 4 waves stride over the split's pages.
//  prologue: q = rope(norm_qw(rb(rb(sum_KSQ qpart) * rstd))) for the G q heads of the kv head (rstd from rss), the
//    wave owning the split's last page writes the new token's k (norm_kw + rope) / v into the paged cache and only
//    then issues its page loads (the other waves issue their first DEPTH pages before the q math).
//  core: one page (16 tokens) per step: S^T = K Q^T on MFMA 16x16x16 bf16 (G q heads padded to 16 columns; K rows
//    loaded 4 tokens x 256 B per instruction, transposed through a wave-private XOR-swizzled 4 KiB LDS tile),
//    online softmax in exp2 domain (sl2 = softmax_scale * log2 e), P rounded to bf16, O^T += V^T P^T; DEPTH pages
//    in flight per wave (register ring).
//  combine: the 4 waves merge in LDS; splits == 1 -> attn written directly; else the block writes fp32 (O, m, l)
//    partials, bumps cnt[seq*HKV + kvh] and the last-arriving split combines all splits, writes attn, resets cnt.
// Params: G = q heads per kv head (4, 8 or 16), HKV = kv heads per rank, H = hidden (input RMSNorm), KSQ = QKV
//   split-K factor, DEPTH = pages in flight per wave. head_dim 128 and page 16 are fixed.
// Preconditions: every page of the sequence is full (ctx = np * 16) and the new token is the sequence's last token
//   (its slot lies in page bt[seq][np-1]); pps = ceil(np / splits) <= 256, pps * (splits - 1) < np; item index Lb
//   in [0, M*HKV*splits) with (M*HKV) % 8 == 0 so all splits of a (seq, kvh) land on blocks of one XCD (Lb % 8);
//   rss[seq] holds the complete sum of squares of resid1 (e.g. from gemm_astage AOpAddNorm), qpart [KSQ][M][NQKV];
//   cnt zeroed once (self-resetting); uncp = true iff part_o/part_ml are in uncached memory (no fences needed);
//   LDS = decode_attn_lds<G>() bytes at sm. Cache layout NHD [pages][16][HKV][128] bf16; cos/sin [pos][64] bf16.
// Source: attn32b_tp4_1L/mk.hip:229-542 (mk_attn_pre rss path + mk_attn, launched with DEPTH 4 at M 8, 2 at M 64,
//   1 at M 256; splits 16/4/1; KSQ 8/10/10). Hard-coded 2 kv heads, 8 q heads, 2560 / 5120 / 16 offsets, the
//   unused x+resid sum-of-squares fallback and MK_TS diagnostics were lifted / dropped. Kernel: 1.23x (32B TP=4).
#pragma once
#include "mk_common.h"
#include "qk_norm_rope.h"

namespace mka {

struct DecodeAttnArgs {
  const float* qpart;           // [KSQ][M][(G+2)*HKV*128] fp32 split-K partials (rstd not applied)
  const float* rss;             // [M] sum of squares of resid1 rows
  const bf16 *qw, *kw, *cosT, *sinT;
  const long long *pos, *slot;  // [M]
  bf16 *kc, *vc;                // paged cache
  const int* bt;                // [M][np] page ids
  float *part_o, *part_ml;      // [M*HKV*splits][G][128], [M*HKV*splits][G][2]
  int* cnt;                     // [M*HKV]
  bf16* attn;                   // [M][HKV*G*128]
  int m, np, splits, pps;
  float eps, sl2;
  bool uncp;
};

template <int G> struct DecodeAttnLds {
  static constexpr int NW = 4, D = 128;
  static constexpr int O = 0, ML = (NW * G * D * 4 > NW * 4096 ? NW * G * D * 4 : NW * 4096);
  static constexpr int Q = ML + NW * G * 2 * 4, BLK = Q + G * D * 2, RED = BLK + 256 * 4, LAST = RED + 32, BYTES = LAST + 16;
};
template <int G> constexpr int decode_attn_lds() { return DecodeAttnLds<G>::BYTES; }

template <int G, int HKV, int H, int KSQ, int DEPTH>
__device__ __forceinline__ void decode_attn_item(const DecodeAttnArgs& a, int Lb, unsigned char* sm) {
  static_assert(G % 4 == 0 && G <= 16, "G");
  using L = DecodeAttnLds<G>;
  constexpr int NW = 4, D = 128, NT = 256, HQ = G * HKV, NQKV = (HQ + 2 * HKV) * D;
  const int splits = a.splits, j8 = Lb >> 3;
  const int hd = (Lb & 7) + 8 * (j8 / splits), split = j8 % splits;
  const int seq = hd / HKV, kvh = hd % HKV;
  const int w = threadIdx.x >> 6, l = threadIdx.x & 63, r = l & 15, g = l >> 4;
  float (*o_lds)[G][D] = (float (*)[G][D])(sm + L::O);
  float (*ml_lds)[G][2] = (float (*)[G][2])(sm + L::ML);
  bf16 (*q_lds)[D] = (bf16 (*)[D])(sm + L::Q);
  int* blk_lds = (int*)(sm + L::BLK);
  float* red = (float*)(sm + L::RED);
  int* last_flag = (int*)(sm + L::LAST);
  const int M = a.m, np = a.np;
  const int pbase = split * a.pps;
  const int pcnt = min(a.pps, np - pbase);
  // ---- pre: per-lane rope / norm-weight operands, page ids -> LDS, input RMSNorm sum of squares
  float pc_, ps_, qw0, qw1, kw0, kw1;
  long long sl;
  __syncthreads();
  {
    const long long p0 = a.pos[seq];
    sl = a.slot[seq];
    qw0 = b2f(a.qw[l]); qw1 = b2f(a.qw[l + 64]);
    kw0 = b2f(a.kw[l]); kw1 = b2f(a.kw[l + 64]);
    pc_ = b2f(a.cosT[p0 * 64 + l]); ps_ = b2f(a.sinT[p0 * 64 + l]);
  }
  for (int i = threadIdx.x; i < pcnt; i += NT) blk_lds[i] = a.bt[(size_t)seq * np + pbase + i];
  if (threadIdx.x == 0) red[0] = a.rss[seq], red[1] = red[2] = red[3] = 0.f;
  __syncthreads();
  // ---- q-side partial loads first (loads return in order), then the first KV pages
  const bool kvw = split == splits - 1 && w == (pcnt - 1) % NW;
  constexpr int QPW = G / NW;
  float qs[QPW][2], ks2[2] = {0.f, 0.f}, vs2[2] = {0.f, 0.f};
  auto qsum = [&](int col) {
    float t = 0.f;
#pragma unroll
    for (int ks = 0; ks < KSQ; ++ks) t += a.qpart[((size_t)ks * M + seq) * NQKV + col];
    return t;
  };
#pragma unroll
  for (int i = 0; i < QPW; ++i) {
    const int c0 = (kvh * G + w + i * NW) * D;
    qs[i][0] = qsum(c0 + l); qs[i][1] = qsum(c0 + l + 64);
  }
  if (kvw) {
    const int c0 = (HQ + kvh) * D, c1 = (HQ + HKV + kvh) * D;
    ks2[0] = qsum(c0 + l); ks2[1] = qsum(c0 + l + 64);
    vs2[0] = qsum(c1 + l); vs2[1] = qsum(c1 + l + 64);
  }
  const u4v* vbase = (const u4v*)(a.vc + (size_t)kvh * D + (size_t)(g * 4) * (HKV * D)) + r;
  U16 K[DEPTH][4], V[DEPTH][4];
  unsigned short* kt = (unsigned short*)(sm + L::O + w * 4096);
  const u4v* kbase2 = (const u4v*)(a.kc + (size_t)kvh * D + (size_t)(l >> 4) * (HKV * D)) + (l & 15);
  auto load = [&](U16* kr, U16* vr, int p) {
    const size_t base = (size_t)blk_lds[p] * (16 * HKV * D / 8);
#pragma unroll
    for (int i = 0; i < 4; ++i) kr[i].u = __builtin_nontemporal_load(kbase2 + base + i * 4 * (HKV * D / 8));
#pragma unroll
    for (int j = 0; j < 4; ++j) vr[j].u = __builtin_nontemporal_load(vbase + base + j * (HKV * D / 8));
  };
  const int n = pcnt > w ? (pcnt - w + NW - 1) / NW : 0;
  const bool dp = DEPTH > 1 && n >= DEPTH && n % DEPTH == 0;
  const bool early = dp || (n > 1 || split != splits - 1);
  auto issue = [&]() {
    if (dp) {
#pragma unroll
      for (int d = 0; d < DEPTH; ++d) load(K[d], V[d], w + d * NW);
    } else if (n > 0 && early) {
      load(K[0], V[0], w);
    }
  };
  if (!kvw) issue();
  const float rs = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.0f / H) + a.eps);
#pragma unroll
  for (int i = 0; i < QPW; ++i) {
    const int hh = w + i * NW;
    float o1, o2;
    head_norm_rope(rb(qs[i][0] * rs), rb(qs[i][1] * rs), qw0, qw1, pc_, ps_, a.eps, o1, o2);
    q_lds[hh][l] = f2b(o1);
    q_lds[hh][l + 64] = f2b(o2);
  }
  if (kvw) {  // new token's k / v -> cache, completed before this wave reads the page that holds it
    float o1, o2;
    head_norm_rope(rb(ks2[0] * rs), rb(ks2[1] * rs), kw0, kw1, pc_, ps_, a.eps, o1, o2);
    bf16* dst = a.kc + (size_t)sl * HKV * D + kvh * D;
    dst[l] = f2b(o1);
    dst[l + 64] = f2b(o2);
    bf16* dv = a.vc + (size_t)sl * HKV * D + kvh * D;
    dv[l] = f2b(rb(vs2[0] * rs));
    dv[l + 64] = f2b(rb(vs2[1] * rs));
    __builtin_amdgcn_s_waitcnt(0);
    issue();
  }
  __syncthreads();
  s4 qb[8];
  {
    U16 t[4];
    if (r < G) {
      const u4v* qp = (const u4v*)(&q_lds[r][0]);
#pragma unroll
      for (int i = 0; i < 4; ++i) t[i].u = qp[i * 4 + g];
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) t[i].u = u4v{0u, 0u, 0u, 0u};
    }
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) qb[kk] = t[kk >> 1].h[kk & 1];
  }
  f4 o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = f4{0.f, 0.f, 0.f, 0.f};
  float mrun = -INFINITY, lrun = 0.f;
  const float sl2 = a.sl2;
  auto compute = [&](const U16* kq0, const U16* vq) {
    U16 kq[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int t = 4 * i + (l >> 4), c = l & 15;
      *(u4v*)(kt + t * 128 + ((c ^ t) * 8)) = kq0[i].u;
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#pragma unroll
    for (int i = 0; i < 4; ++i) kq[i].u = *(const u4v*)(kt + r * 128 + (((g + 4 * i) ^ r) * 8));
    f4 s = f4{0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) s = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(kq[kk >> 1].h[kk & 1], qb[kk], s, 0, 0, 0);
    float mx = fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3])) * sl2;
    mx = fmaxf(mx, __shfl_xor(mx, 16, 64));
    mx = fmaxf(mx, __shfl_xor(mx, 32, 64));
    const float mnew = fmaxf(mrun, mx);
    const float corr = exp2f(mrun - mnew);
    mrun = mnew;
    float pv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) pv[i] = exp2f(s[i] * sl2 - mnew);
    lrun = lrun * corr + (pv[0] + pv[1]) + (pv[2] + pv[3]);
    s4 pb;
#pragma unroll
    for (int i = 0; i < 4; ++i) pb[i] = (short)f2b(pv[i]);
#pragma unroll
    for (int db = 0; db < 8; ++db) {
      s4 vv;
#pragma unroll
      for (int j = 0; j < 4; ++j) vv[j] = vq[j].s[db];
      o[db] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(vv, pb, o[db] * corr, 0, 0, 0);
    }
  };
  if (dp) {
    for (int j = 0; j < n - DEPTH; j += DEPTH) {
#pragma unroll
      for (int d = 0; d < DEPTH; ++d) {
        compute(K[d], V[d]);
        load(K[d], V[d], w + (j + d + DEPTH) * NW);
      }
    }
#pragma unroll
    for (int d = 0; d < DEPTH; ++d) compute(K[d], V[d]);
  } else {
    for (int j = 0; j < n; ++j) {
      if (j > 0 || !early) load(K[0], V[0], w + j * NW);
      compute(K[0], V[0]);
    }
  }
  lrun += __shfl_xor(lrun, 16, 64);
  lrun += __shfl_xor(lrun, 32, 64);
  // ---- merge the 4 waves in LDS
  if (r < G) {
#pragma unroll
    for (int db = 0; db < 8; ++db)
#pragma unroll
      for (int i = 0; i < 4; ++i) o_lds[w][r][(g * 4 + i) * 8 + db] = o[db][i];
    if (g == 0) { ml_lds[w][r][0] = mrun; ml_lds[w][r][1] = lrun; }
  }
  __syncthreads();
  constexpr int PER = G * D / NT;
  const int h = threadIdx.x / (D / PER), d0 = (threadIdx.x % (D / PER)) * PER;
  float Mx = -INFINITY;
#pragma unroll
  for (int ww = 0; ww < NW; ++ww) Mx = fmaxf(Mx, ml_lds[ww][h][0]);
  float Ls = 0.f, acc[PER];
#pragma unroll
  for (int i = 0; i < PER; ++i) acc[i] = 0.f;
#pragma unroll
  for (int ww = 0; ww < NW; ++ww) {
    const float mw = ml_lds[ww][h][0];
    const float f = mw == -INFINITY ? 0.f : exp2f(mw - Mx);
    Ls += ml_lds[ww][h][1] * f;
#pragma unroll
    for (int i = 0; i < PER; ++i) acc[i] += o_lds[ww][h][d0 + i] * f;
  }
  bf16* op = a.attn + ((size_t)seq * HQ + kvh * G + h) * D + d0;
  if (splits == 1) {
    const float il = 1.f / Ls;
#pragma unroll
    for (int i = 0; i < PER; ++i) op[i] = f2b(acc[i] * il);
    return;
  }
  // ---- split partials + last-arriver combine
  const size_t pidx = ((size_t)seq * HKV + kvh) * splits;
  typedef float fP __attribute__((ext_vector_type(PER)));
  {
    fP t;
#pragma unroll
    for (int i = 0; i < PER; ++i) t[i] = acc[i];
    *(fP*)(a.part_o + ((pidx + split) * G + h) * D + d0) = t;
  }
  if (d0 == 0) *(float2*)(a.part_ml + ((pidx + split) * G + h) * 2) = make_float2(Mx, Ls);
  __builtin_amdgcn_s_waitcnt(0);
  __syncthreads();
  if (threadIdx.x == 0) {
    __builtin_amdgcn_s_waitcnt(0);
    // fence-free publication assumes all splits of (seq, kvh) run on this XCD (XCC_ID == blockIdx % 8); else fence
    const unsigned xcc = __builtin_amdgcn_s_getreg((3 << 11) | (0 << 6) | 20) & 7;
    if (!a.uncp && xcc != (blockIdx.x & 7)) __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    const int prev = __hip_atomic_fetch_add(a.cnt + seq * HKV + kvh, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    *last_flag = (prev == splits - 1);
  }
  __syncthreads();
  if (!*last_flag) return;
  if (!a.uncp) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  constexpr int CH = 8;
  float MM = -INFINITY, LL = 0.f, a2[PER];
#pragma unroll
  for (int i = 0; i < PER; ++i) a2[i] = 0.f;
  for (int s0 = 0; s0 < splits; s0 += CH) {
    float2 mlv[CH];
    fP pv[CH];
#pragma unroll
    for (int c = 0; c < CH; ++c) {
      const int sp = s0 + c < splits ? s0 + c : s0;
      mlv[c] = *(const float2*)(a.part_ml + ((pidx + sp) * G + h) * 2);
      pv[c] = *(const fP*)(a.part_o + ((pidx + sp) * G + h) * D + d0);
    }
    float cm = MM;
#pragma unroll
    for (int c = 0; c < CH; ++c) if (s0 + c < splits) cm = fmaxf(cm, mlv[c].x);
    const float fo = MM == -INFINITY ? 0.f : exp2f(MM - cm);
    LL *= fo;
#pragma unroll
    for (int i = 0; i < PER; ++i) a2[i] *= fo;
#pragma unroll
    for (int c = 0; c < CH; ++c) {
      if (s0 + c < splits) {
        const float2 ml = mlv[c];
        const float f = ml.x == -INFINITY ? 0.f : exp2f(ml.x - cm);
        LL += ml.y * f;
#pragma unroll
        for (int i = 0; i < PER; ++i) a2[i] += pv[c][i] * f;
      }
    }
    MM = cm;
  }
  const float il = 1.f / LL;
#pragma unroll
  for (int i = 0; i < PER; ++i) op[i] = f2b(a2[i] * il);
  if (threadIdx.x == 0) a.cnt[seq * HKV + kvh] = 0;
}

}  // namespace mka
