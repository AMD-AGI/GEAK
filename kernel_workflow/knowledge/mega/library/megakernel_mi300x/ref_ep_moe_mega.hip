// mono lane: ONE persistent kernel per rank for the EP8 fp8 block-scale MoE layer (gfx942).
//   front: topk+renorm, 1x128 fnuz fp8 quant, P2P push of each token row to its dest ranks'
//          static [parity][src][token] receive slots + meta (ids, weights) to every rank, per-token flags
//   per XCD x (experts 2x, 2x+1; blocks b%8==x): leader builds per-expert row lists from received ids,
//          all XCD blocks gather rows into a cacheable A buffer, XCD-local join
//   GEMM1 (+SiLU*up, fp8 1x32 requant) items, then GEMM2 items gated per expert (XCD-local counters),
//   GEMM2 epilogue pushes weighted bf16 rows straight into the token owner's [t][k] slot;
//   last GEMM2 item of an expert publishes per-(token,k) flags; owner sums 8 slots -> bf16 out.
// All counters/flags are monotone (epoch = per-block launch count): graph-replay safe.
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <stdint.h>

#define H 4096
#define INTER 1536
#define NLOC 16
#define TOPK 8
#define MAXT 128
#define MAXROWS 1024
#define NTH 256
#ifndef RC
#define RC 2
#endif
#define G1_STRIPS 48   // 1536 / 32
#define G2_STRIPS 128  // 4096 / 32
#ifndef SLEEP_SYS
#define SLEEP_SYS 10
#endif
#ifndef SLEEP_L2
#define SLEEP_L2 3
#endif
#ifndef XFIRST
#define XFIRST 1
#endif
#ifndef TSW
#define TSW 8
#endif
#define TS(i) do { if (a.ts && tid == 0) a.ts[b * TSW + (i)] = __builtin_amdgcn_s_memrealtime(); } while (0)

typedef float f16v __attribute__((ext_vector_type(16)));
typedef unsigned short bf16_t;

struct Args {
  const bf16_t* x; const float* logits; bf16_t* out;
  const uint8_t* w1; const float* w1s; const uint8_t* w2; const float* w2s;
  int M; int rank; int NB;
  uint8_t* recv_x[8];  // [2][8][128][4096]
  float* recv_s[8];    // [2][8][128][32]
  int* meta[8];        // [2][8][128][16]
  int* dflag[8];       // [8][128]
  bf16_t* comb[8];     // [2][128][8][4096]
  int* cflag[8];       // [128][8]
  uint8_t* A1; float* A1s;    // [16][1024][4096], [16][32][1024]
  uint8_t* act; float* acts;  // [16][1024][1536], [16][48][1024]
  int* list; float* lw; int* cnt;  // [16][1024], [16][1024], [16]
  unsigned* sync;  // cnt1 @0 (16, stride 32), cnt2 @512, xflag @1024 (8 stride 32), xbar @1280
  unsigned* st;    // per block epoch
  unsigned long long* ts;  // optional [G][8] phase timestamps (s_memrealtime)
  int dbg;                 // debug controls (timing experiments only): bit0 = GEMM2 pushes to own rank
};

__device__ __forceinline__ float bf2f(bf16_t v) { return __uint_as_float(((unsigned)v) << 16); }
__device__ __forceinline__ bf16_t f2bf(float f) {
  unsigned u = __float_as_uint(f);
  u += 0x7fff + ((u >> 16) & 1);
  return (bf16_t)(u >> 16);
}
__device__ __forceinline__ unsigned ld_acq_sys(int* p) {
  return (unsigned)__hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void st_sys(int* p, int v) {
  __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ unsigned ld_agent(unsigned* p) {
  return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
// same-XCD publication: stores are write-through to the XCD's L2; wait for their acks.
__device__ __forceinline__ void xcd_release() { asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); }
// same-XCD acquire: invalidate this CU's vector L1 so later loads see L2.
__device__ __forceinline__ void xcd_acquire() { asm volatile("buffer_inv sc0\n\ts_waitcnt vmcnt(0)" ::: "memory"); }

__device__ __forceinline__ float c240(float v) { return fminf(fmaxf(v, -240.f), 240.f); }
__device__ __forceinline__ unsigned pack4_fp8(float a, float b, float c, float d) {
  a = c240(a); b = c240(b); c = c240(c); d = c240(d);
  int r = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
  r = __builtin_amdgcn_cvt_pk_fp8_f32(c, d, r, true);
  return (unsigned)r;
}


#define LDSZ 256
__shared__ __attribute__((aligned(16))) float lds[LDSZ];

// explicit global-address-space accesses (Args is passed by reference into noinline helpers -> generic pointers
// would lower to FLAT ops whose vmcnt+lgkmcnt accounting forces s_waitcnt 0 before every use)
// -> use raw buffer loads (vmcnt-only accounting) for every hot-loop load
typedef unsigned v4u __attribute__((ext_vector_type(4)));
typedef __amdgpu_buffer_rsrc_t rsrc_t;
__device__ __forceinline__ rsrc_t mkrs(const void* p) {
  const unsigned long long u = (unsigned long long)p;
  const unsigned lo = __builtin_amdgcn_readfirstlane((unsigned)u), hi = __builtin_amdgcn_readfirstlane((unsigned)(u >> 32));
  return __builtin_amdgcn_make_buffer_rsrc((void*)(((unsigned long long)hi << 32) | lo), (short)0, 0x7fffffff, 0x00020000);
}
__device__ __forceinline__ uint4 bld16(rsrc_t r, unsigned off) { v4u v = __builtin_amdgcn_raw_buffer_load_b128(r, off, 0, 0); return make_uint4(v.x, v.y, v.z, v.w); }
__device__ __forceinline__ float bldf(rsrc_t r, unsigned off) { return __builtin_bit_cast(float, __builtin_amdgcn_raw_buffer_load_b32(r, off, 0, 0)); }
__device__ __forceinline__ void stg16(void* p, uint4 v) { *(uint4*)(p) = v; }
__device__ __forceinline__ void stgf(float* p, float v) { *p = v; }

// ---------------------------------------------------------------- weight-streaming expert GEMMs (gemm_first body)
// 16 CTAs per expert (both experts of an XCD on that XCD); CTA s owns GEMM1 features [96s, 96s+96) of gate and up
// and GEMM2 output features [256s, 256s+256); ALL rows of the expert per pass (<=128 rows), weights read once.
// GEMM1: fp8 MFMA 16x16x32 (C^T = W x X^T), x k-block staged in LDS, silu*up -> bf16 act (same XCD L2).
// GEMM2: bf16 MFMA 16x16x16 with in-register fp8->bf16 weights (pre-scaled), weighted bf16 push to the owner.
typedef float wf4 __attribute__((ext_vector_type(4)));
typedef short ws4 __attribute__((ext_vector_type(4)));
typedef float wf2 __attribute__((ext_vector_type(2)));
typedef unsigned wu4 __attribute__((ext_vector_type(4)));
typedef unsigned wu2 __attribute__((ext_vector_type(2)));
#define WRC 128
#define XROW 144
#define NKB1 32
#define NKS2 24
#define W1_KB (4 * 6 * 64)
#define W1_CTA (NKB1 * W1_KB)
#define W2_KS (4 * 4 * 64)
#define W2_CTA (NKS2 * W2_KS)
#define WNB1 2
#define WNB2 4
#ifndef W2ENC
#define W2ENC 1   // 1: w2 bytes stored re-encoded (region.py lay 2) -> fp8->bf16 remap in 2.5 VALU per dword
#endif
#ifndef G2_FAST
#define G2_FAST 1
#endif
#define ACT_PRE 0x1p100f
#define APS (G2_FAST ? ACT_PRE : 1.0f)   // act stored pre-scaled by 2^100 when G2_FAST (exact)
__shared__ __attribute__((aligned(16))) uint8_t stg[2][WRC * XROW];
__shared__ float stsc[2][WRC];
__shared__ float sw1[24 * 32];
__shared__ float sw2[32 * 12];
__shared__ unsigned long long s_dst[WRC];
__shared__ unsigned long long s_cfl[8];     // FLG: peer cflag bases (flag loop reads codes from LDS)   // EPIC: per-row push destination (comb slot of the owner, slice 0)

__device__ __forceinline__ rsrc_t mkrsn(const void* p, int nbytes) {
  const unsigned long long u = (unsigned long long)p;
  const unsigned lo = __builtin_amdgcn_readfirstlane((unsigned)u), hi = __builtin_amdgcn_readfirstlane((unsigned)(u >> 32));
  return __builtin_amdgcn_make_buffer_rsrc((void*)(((unsigned long long)hi << 32) | lo), (short)0, __builtin_amdgcn_readfirstlane(nbytes), 0x00020000);
}
template <int AUX = 0>
__device__ __forceinline__ wu4 wld4(rsrc_t r, int voff, int soff) {
  return __builtin_bit_cast(wu4, __builtin_amdgcn_raw_buffer_load_b128(r, voff, soff, AUX));
}
__device__ __forceinline__ float wld1(rsrc_t r, int voff, int soff) {
  return __builtin_bit_cast(float, __builtin_amdgcn_raw_buffer_load_b32(r, voff, soff, 0));
}
__device__ __forceinline__ uint32_t bf16_pack(float lo, float hi) {
  uint32_t x = __float_as_uint(lo), y = __float_as_uint(hi);
  x += 0x7FFFu + ((x >> 16) & 1u);
  y += 0x7FFFu + ((y >> 16) & 1u);
  return __builtin_amdgcn_perm(y, x, 0x07060302u);
}
__device__ __forceinline__ uint32_t bf16_pack_fast(float lo, float hi) {
  return __builtin_amdgcn_perm(__float_as_uint(hi) + 0x8000u, __float_as_uint(lo) + 0x8000u, 0x07060302u);
}
__device__ __forceinline__ float silu_mul(float g, float u) { return g / (1.0f + __expf(-g)) * u; }
__device__ __forceinline__ void lds_sync() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
__device__ __forceinline__ long as_long(uint32_t lo, uint32_t hi) { return (long)(((unsigned long)hi << 32) | lo); }
template <int N> struct IC { static constexpr int value = N; };

// part 1: GEMM1 for all rows of expert e (R rows), act -> a.act (bf16 [e][1024][1536]); G2 weights prefetched into wc
#ifndef DIRECTX
#define DIRECTX 1
#endif
#ifndef G1HIT
#define G1HIT 0
#endif
#ifndef G2HIT
#define G2HIT 0
#endif
#ifndef G2NOACT
#define G2NOACT 0
#endif
#ifndef G2NOBAR
#define G2NOBAR 0
#endif
#ifndef JR
#define JR 1      // 1: w2 prologue loads after the G1 act stores; join release waits vmcnt(12) instead of 0
#endif
#ifndef JA
#define JA 1      // 1: join acquire = buffer_inv sc0 only (no trailing vmcnt(0) drain)
#endif
#ifndef JW
#define JW 0      // n>0: the last n CTAs of an expert to finish GEMM1 skip the w2 L2 warm
#endif
__device__ __forceinline__ void ws_g1(const Args& a, const int e, const int s, const int R, const unsigned par, wu4 (&wb)[WNB1][6], wu4 (&wc)[WNB2][4]) {
  constexpr int D1 = WNB1 - 1, D2 = WNB2 - 1, WAUX = 2;
  const int tid = threadIdx.x, lane = tid & 63, w = tid >> 6, j = lane & 15, q = lane >> 4;
  const rsrc_t rw1 = mkrsn(a.w1 + (size_t)(e * 16 + s) * W1_CTA * 16, 0x7fffffff);
  const rsrc_t rw2 = mkrsn(a.w2 + (size_t)(e * 16 + s) * W2_CTA * 16, 0x7fffffff);
  const int vw1 = (w * 6 * 64 + lane) * 16, vw2 = (w * 4 * 64 + lane) * 16;
  const uint8_t* xg = a.A1 + (size_t)e * MAXROWS * H;
  const float* xgs = a.A1s + (size_t)e * MAXROWS * 32;
  const rsrc_t rab = mkrsn(a.act + (size_t)e * MAXROWS * INTER * 2, 0x7fffffff);
  const int xr = tid >> 1, xh = tid & 1;
  const int fb = 96 * s + 24 * w;
  const int fq = fb + 4 * q;
  const int rb0 = fq >> 7, rb1 = 12 + (fq >> 7);
  const int f2 = fb + 16 + 4 * (q & 1);
  const int rb2 = (q < 2 ? 0 : 12) + (f2 >> 7);
  for (int pb = 0; pb < R; pb += WRC) {
    const int nrow = min(WRC, R - pb), ng = (nrow + 15) >> 4;
    {
#pragma unroll
      for (int d = 0; d < D1; ++d)
#pragma unroll
        for (int i = 0; i < 6; ++i) wb[d][i] = wld4<WAUX>(rw1, vw1, d * W1_KB * 16 + i * 1024);
    }
    const bool xok = xr < nrow;
#if DIRECTX
    // x rows read straight from this rank's receive slots (no gather): row -> (src rank, token) slot via the list
    const int code = xok ? a.list[e * MAXROWS + pb + xr] : 0;
    const int slot = (code >> 16) * MAXT + ((code >> 3) & 255);
    const rsrc_t rx = mkrsn(a.recv_x[a.rank] + (size_t)par * 8 * MAXT * H, 8 * MAXT * H);
    const rsrc_t rxs = mkrsn(a.recv_s[a.rank] + (size_t)par * 8 * MAXT * 32, 8 * MAXT * 128);
    const int vx = xok ? slot * H + xh * 64 : 8 * MAXT * H, vxs = xok ? slot * 128 : 8 * MAXT * 128;
#else
    const rsrc_t rx = mkrsn(xg, R * H), rxs = mkrsn(xgs, R * 128);
    const int vx = xok ? (pb + xr) * H + xh * 64 : R * H, vxs = xok ? (pb + xr) * 128 : R * 128;
#endif
    wu4 xb[WNB1][4];
    float xsb[WNB1];
#pragma unroll
    for (int d = 0; d < D1; ++d) {
#pragma unroll
      for (int i = 0; i < 4; ++i) xb[d][i] = wld4(rx, vx, d * 128 + i * 16);
      xsb[d] = wld1(rxs, vxs, d * 4);
    }
    auto g1pass = [&](auto ngc) __attribute__((always_inline)) {
      constexpr int NG = decltype(ngc)::value;
      constexpr int GC = NG <= 4 ? NG : (NG % 4 == 0 ? 4 : 3);
      wf4 acc[3][NG];
#pragma unroll
      for (int t = 0; t < 3; ++t)
#pragma unroll
        for (int g = 0; g < NG; ++g) acc[t][g] = wf4{0.f, 0.f, 0.f, 0.f};
      auto st1 = [&](const int kb, const int b) __attribute__((always_inline)) {
        uint8_t* sb = stg[b & 1];
#pragma unroll
        for (int i = 0; i < 4; ++i) *reinterpret_cast<wu4*>(sb + xr * XROW + xh * 64 + 16 * i) = xb[b][i];
        if (xh == 0) stsc[b & 1][xr] = xsb[b];
        {
          const int nbuf = (b + D1) % WNB1;
          const int kn = kb + D1 < NKB1 ? kb + D1 : NKB1 - 1;
#pragma unroll
          for (int i = 0; i < 4; ++i) xb[nbuf][i] = wld4(rx, vx, kn * 128 + i * 16);
          xsb[nbuf] = wld1(rxs, vxs, kn * 4);
#pragma unroll
          for (int i = 0; i < 6; ++i) wb[nbuf][i] = wld4<WAUX>(rw1, vw1, (G1HIT ? (kn & 3) : kn) * W1_KB * 16 + i * 1024);
        }
        lds_sync();
        const float sw0 = sw1[rb0 * 32 + kb], swu = sw1[rb1 * 32 + kb], sw2v = sw1[rb2 * 32 + kb];
        long wa[3][4];
#pragma unroll
        for (int t = 0; t < 3; ++t) {
          wa[t][0] = as_long(wb[b][2 * t].x, wb[b][2 * t].y);
          wa[t][1] = as_long(wb[b][2 * t].z, wb[b][2 * t].w);
          wa[t][2] = as_long(wb[b][2 * t + 1].x, wb[b][2 * t + 1].y);
          wa[t][3] = as_long(wb[b][2 * t + 1].z, wb[b][2 * t + 1].w);
        }
#pragma unroll
        for (int g0 = 0; g0 < NG; g0 += GC) {
          long bb[GC][4];
          float scx[GC];
#pragma unroll
          for (int gi = 0; gi < GC; ++gi) {
            const uint8_t* bp = sb + ((g0 + gi) * 16 + j) * XROW + q * 32;
            const wu4 b0 = *reinterpret_cast<const wu4*>(bp);
            const wu4 b1 = *reinterpret_cast<const wu4*>(bp + 16);
            scx[gi] = stsc[b & 1][(g0 + gi) * 16 + j];
            bb[gi][0] = as_long(b0.x, b0.y); bb[gi][1] = as_long(b0.z, b0.w);
            bb[gi][2] = as_long(b1.x, b1.y); bb[gi][3] = as_long(b1.z, b1.w);
          }
          wf4 tmp[3][GC];
#pragma unroll
          for (int gi = 0; gi < GC; ++gi)
#pragma unroll
            for (int t = 0; t < 3; ++t) tmp[t][gi] = wf4{0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int k = 0; k < 4; ++k)
#pragma unroll
            for (int gi = 0; gi < GC; ++gi)
#pragma unroll
              for (int t = 0; t < 3; ++t)
                tmp[t][gi] = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(wa[t][k], bb[gi][k], tmp[t][gi], 0, 0, 0);
#pragma unroll
          for (int gi = 0; gi < GC; ++gi) {
            acc[0][g0 + gi] += tmp[0][gi] * (scx[gi] * sw0);
            acc[1][g0 + gi] += tmp[1][gi] * (scx[gi] * swu);
            acc[2][g0 + gi] += tmp[2][gi] * (scx[gi] * sw2v);
          }
        }
      };
#pragma unroll
      for (int b = 0; b < WNB1; ++b) st1(b, b);
      for (int kb0 = WNB1; kb0 < NKB1; kb0 += WNB1) {
#pragma unroll
        for (int b = 0; b < WNB1; ++b) st1(kb0 + b, b);
      }
      if (!JR && pb + WRC >= R) {
#pragma unroll
        for (int d = 0; d < D2; ++d)
#pragma unroll
          for (int t = 0; t < 4; ++t) wc[d][t] = wld4<WAUX>(rw2, vw2, d * W2_KS * 16 + t * 1024);
      }
#pragma unroll
      for (int g = 0; g < NG; ++g) {
        if (g < ng) {
          const int lr = g * 16 + j;
          const bool ok = lr < nrow;
          wf4 gt = acc[0][g], up = acc[1][g];
          if (ok) {
            wu2 v;
            v.x = bf16_pack(APS * silu_mul(gt[0], up[0]), APS * silu_mul(gt[1], up[1]));
            v.y = bf16_pack(APS * silu_mul(gt[2], up[2]), APS * silu_mul(gt[3], up[3]));
            __builtin_amdgcn_raw_buffer_store_b64(v, rab, ((pb + lr) * INTER + fq) * 2, 0, 0);
          }
          wf4 t2 = acc[2][g];
          wf4 u2;
#pragma unroll
          for (int r = 0; r < 4; ++r) u2[r] = __shfl_xor(t2[r], 32);
          if (ok && q < 2) {
            wu2 v;
            v.x = bf16_pack(APS * silu_mul(t2[0], u2[0]), APS * silu_mul(t2[1], u2[1]));
            v.y = bf16_pack(APS * silu_mul(t2[2], u2[2]), APS * silu_mul(t2[3], u2[3]));
            __builtin_amdgcn_raw_buffer_store_b64(v, rab, ((pb + lr) * INTER + f2) * 2, 0, 0);
          }
        }
      }
      if (JR && pb + WRC >= R) {   // G2 prologue weights issued AFTER the act stores: the join waits only for the stores
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int d = 0; d < D2; ++d)
#pragma unroll
          for (int t = 0; t < 4; ++t) wc[d][t] = wld4<WAUX>(rw2, vw2, d * W2_KS * 16 + t * 1024);
        __builtin_amdgcn_sched_barrier(0);
      }
    };
    if (ng <= 1) g1pass(IC<1>{});
    else if (ng <= 2) g1pass(IC<2>{});
    else if (ng <= 3) g1pass(IC<3>{});
    else if (ng <= 4) g1pass(IC<4>{});
    else if (ng <= 6) g1pass(IC<6>{});
    else g1pass(IC<8>{});
    if (pb + WRC < R) lds_sync();
  }
}

// part 2: GEMM2 for all rows of expert e; weighted bf16 push into the owner's comb[par][t][k] slot
#ifndef G2NOW
#define G2NOW 0   // timing only: 1 = no w2 loads in the G2 loop, 2 = only odd experts skip them
#endif
#ifndef W2AUX
#define W2AUX 2
#endif
__device__ __forceinline__ void ws_g2(const Args& a, const int e, const int s, const int R, const unsigned par, wu4 (&wc)[WNB2][4]) {
  constexpr int D2 = WNB2 - 1, WAUX = W2AUX;
  const bool now = G2NOW == 1 || (G2NOW == 2 && (e & 1));
  const int tid = threadIdx.x, lane = tid & 63, w = tid >> 6, j = lane & 15, q = lane >> 4;
  const rsrc_t rw2 = mkrsn(a.w2 + (size_t)(e * 16 + s) * W2_CTA * 16, 0x7fffffff);
  const int vw2 = (w * 4 * 64 + lane) * 16;
  const int xr = tid >> 1, xh = tid & 1;
  const int nb0 = 256 * s + 64 * w;
  const int nblk = nb0 >> 7;
  const rsrc_t ra = mkrsn(a.act + (size_t)e * MAXROWS * INTER * 2, R * INTER * 2);
  for (int pb = 0; pb < R; pb += WRC) {
    const int nrow = min(WRC, R - pb), ng = (nrow + 15) >> 4;
    if (pb > 0) {
#pragma unroll
      for (int d = 0; d < D2; ++d)
#pragma unroll
        for (int t = 0; t < 4; ++t) wc[d][t] = wld4<WAUX>(rw2, vw2, d * W2_KS * 16 + t * 1024);
    }
    auto g2pass = [&](auto ngc) __attribute__((always_inline)) {
    constexpr int NG = decltype(ngc)::value;
    const int ngx = NG == 8 ? ng : NG;
    const int va = xr < nrow ? (pb + xr) * INTER * 2 + xh * 64 : R * INTER * 2;
    wu4 ab[WNB2][4];
#pragma unroll
    for (int d = 0; d < D2; ++d)
#pragma unroll
      for (int i = 0; i < 4; ++i) ab[d][i] = wld4(ra, va, d * 128 + i * 16);
    wf4 acc[4][8];
#pragma unroll
    for (int t = 0; t < 4; ++t)
#pragma unroll
      for (int g = 0; g < 8; ++g) acc[t][g] = wf4{0.f, 0.f, 0.f, 0.f};
    auto st2 = [&](const int ks, const int b) __attribute__((always_inline)) {
      uint8_t* sb = stg[b & 1];
#pragma unroll
      for (int i = 0; i < 4; ++i) *reinterpret_cast<wu4*>(sb + xr * XROW + xh * 64 + 16 * i) = ab[b][i];
      {
        const int nbuf = (b + D2) % WNB2;
        const int kn = ks + D2 < NKS2 ? ks + D2 : NKS2 - 1;
#pragma unroll
        for (int i = 0; i < 4; ++i) if (!G2NOACT) ab[nbuf][i] = wld4(ra, va, kn * 128 + i * 16);
#pragma unroll
        for (int t = 0; t < 4; ++t) if (!now) wc[nbuf][t] = wld4<WAUX>(rw2, vw2, (G2HIT ? (kn & 3) : kn) * W2_KS * 16 + t * 1024);
      }
      if (!G2NOBAR) lds_sync();
      const float sc = sw2[nblk * 12 + (ks >> 1)];
      if (G2_FAST && ks > 0 && (ks & 1) == 0) {  // k-block switch: acc holds sum/sc_prev -> rescale to sum/sc
        const float r = sw2[nblk * 12 + (ks >> 1) - 1] / sc;
#pragma unroll
        for (int g = 0; g < 8; ++g)
          if (g < ngx)
#pragma unroll
            for (int t = 0; t < 4; ++t) acc[t][g] *= r;
      }
      uint32_t wv[4][8];
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const uint32_t u[4] = {wc[b][t].x, wc[b][t].y, wc[b][t].z, wc[b][t].w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
#ifdef G2_NOCVT
          wv[t][2 * k] = u[k]; wv[t][2 * k + 1] = u[k] ^ 0x5555; continue;
#endif
          if (G2_FAST && W2ENC) {  // bytes pre-encoded [s e0 m2 m1 m0 e3 e2 e1]: H = b&0x87, L = (b<<1)&0xf0
            if (k == 0) {
#pragma unroll
              for (int kk = 0; kk < 4; ++kk) {
                const uint32_t hh = u[kk] & 0x87878787u, ll = (u[kk] << 1) & 0xf0f0f0f0u;
                wv[t][2 * kk] = __builtin_amdgcn_perm(hh, ll, 0x05010400u);
                wv[t][2 * kk + 1] = __builtin_amdgcn_perm(hh, ll, 0x07030602u);
              }
            }
            continue;
          }
          if (G2_FAST) {  // exact fp8(e4m3fnuz) -> bf16 bit remap; value = fp8 * 2^-119 (fixed in the epilogue)
            const uint32_t x0 = __builtin_amdgcn_perm(u[k], u[k], 0x010c000cu);
            const uint32_t x1 = __builtin_amdgcn_perm(u[k], u[k], 0x030c020cu);
            wv[t][2 * k] = (x0 & 0x80008000u) | ((x0 >> 4) & 0x07f007f0u);
            wv[t][2 * k + 1] = (x1 & 0x80008000u) | ((x1 >> 4) & 0x07f007f0u);
            continue;
          }
          wf2 lo = __builtin_amdgcn_cvt_pk_f32_fp8(u[k], false);
          wf2 hi = __builtin_amdgcn_cvt_pk_f32_fp8(u[k], true);
          wv[t][2 * k] = bf16_pack_fast(lo[0] * sc, lo[1] * sc);
          wv[t][2 * k + 1] = bf16_pack_fast(hi[0] * sc, hi[1] * sc);
        }
      }
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        if (g < ngx) {
          const uint8_t* bp = sb + (g * 16 + j) * XROW + q * 32;
          const wu4 b0 = *reinterpret_cast<const wu4*>(bp);
          const wu4 b1 = *reinterpret_cast<const wu4*>(bp + 16);
          const uint32_t bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
          for (int t = 0; t < 4; ++t) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const ws4 av = __builtin_bit_cast(ws4, ((unsigned long)wv[t][2 * k + 1] << 32) | wv[t][2 * k]);
              const ws4 bvv = __builtin_bit_cast(ws4, ((unsigned long)bv[2 * k + 1] << 32) | bv[2 * k]);
#ifdef G2_NOMFMA
              acc[t][g][k] += __builtin_bit_cast(float, (unsigned)(av[0] ^ bvv[1]));
#else
              acc[t][g] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(av, bvv, acc[t][g], 0, 0, 0);
#endif
            }
          }
        }
      }
    };
#pragma unroll
    for (int b = 0; b < WNB2; ++b) st2(b, b);
    for (int ks0 = WNB2; ks0 < NKS2; ks0 += WNB2) {
#pragma unroll
      for (int b = 0; b < WNB2; ++b) st2(ks0 + b, b);
    }
#ifdef TSX
    if (a.ts && tid == 0) a.ts[blockIdx.x * TSW + 7] = __builtin_amdgcn_s_memrealtime();
#endif
    const float esc = G2_FAST ? sw2[nblk * 12 + 11] * 0x1p19f : 1.0f;   // 2^119 / 2^100
#ifndef EPI_LDS
#define EPI_LDS 1
#endif
    if (EPI_LDS) {
      // epilogue: weighted bf16 tile -> LDS (64 rows x 256 features per half), then 512 B contiguous row pushes
      // (16 B per lane) into the owner's comb[par][t][k] slot
      constexpr int OROW = 528;
      uint8_t* ob = &stg[0][0];
      const int s256 = 256 * s;
#ifndef EPIC
#define EPIC 1
#endif
      // EPIC: row codes and weights staged in LDS once, so the push loop has no global loads (a vmcnt wait
      // for a load issued after remote stores would drain every earlier store's XGMI ack: one round trip per iteration)
      int* s_code = (int*)lds;
      float* s_lw = lds + WRC;
      if (EPIC) {
        for (int i = tid; i < nrow; i += NTH) {
          const int code = a.list[e * MAXROWS + pb + i];
          s_code[i] = code;
          s_lw[i] = a.lw[e * MAXROWS + pb + i];   // esc differs per wave (nblk)
          const int sr = code >> 16, t_ = (code >> 3) & 255, k_ = code & 7;
          s_dst[i] = (unsigned long long)(a.comb[(a.dbg & 1) ? a.rank : sr] + (((size_t)par * MAXT + t_) * 8 + k_) * H + s256);
        }
      }
      if (tid < 8) s_cfl[tid] = (unsigned long long)a.cflag[tid];
      lds_sync();
#pragma unroll
      for (int gh = 0; gh < 8; gh += 4) {
        if (gh * 16 < nrow) {
#pragma unroll
          for (int gg = 0; gg < 4; ++gg) {
            const int g = gh + gg;
            if (g < ngx) {
              const int lr = g * 16 + j;
              const float wt = lr < nrow ? (EPIC ? s_lw[lr] : a.lw[e * MAXROWS + pb + lr]) * esc : 0.f;
#pragma unroll
              for (int t = 0; t < 4; ++t) {
                const wf4 v = acc[t][g] * wt;
                *reinterpret_cast<uint2*>(ob + (gg * 16 + j) * OROW + (64 * w + 16 * t + 4 * q) * 2) =
                    make_uint2(bf16_pack(v[0], v[1]), bf16_pack(v[2], v[3]));
              }
            }
          }
          lds_sync();
#if TSW > 8
          if (gh == 0 && a.ts && tid == 0) a.ts[blockIdx.x * TSW + 8] = __builtin_amdgcn_s_memrealtime();
#endif
          const int nr = min(64, nrow - gh * 16);
#ifndef ROTP
#define ROTP 1
#endif
          const int rot = ROTP ? (s * nr) >> 4 : 0;   // CTAs of an expert start at different rows (spread dest ranks)
#ifndef CQ8
#define CQ8 1   // combine payload: int8 + one fp32 scale per CQG features (slot (t,k): 4096 B data, then fp32 scales at +4096)
#endif
#if CQ8 && (!EPIC || !EPI_LDS)
#error "CQ8 needs EPIC=1 and EPI_LDS=1"
#endif
#if CQ8 && EPIC
          for (int i = tid; i < nr * 16; i += NTH) {
            int r = (i >> 4) + rot; r = r >= nr ? r - nr : r;
            const int c = i & 15;   // features 16c .. 16c+15 of this CTA's 256-slice; group of 32 = lanes c, c^1
            const uint4 p0 = *reinterpret_cast<const uint4*>(ob + r * OROW + c * 32);
            const uint4 p1 = *reinterpret_cast<const uint4*>(ob + r * OROW + c * 32 + 16);
            const unsigned pw[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
            float f[16];
            float am = 0.f;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
              f[2 * u] = __uint_as_float(pw[u] << 16); f[2 * u + 1] = __uint_as_float(pw[u] & 0xffff0000u);
              am = fmaxf(am, fmaxf(fabsf(f[2 * u]), fabsf(f[2 * u + 1])));
            }
#ifndef CQG
#define CQG 16   // features per fp32 scale (16: one per lane, the 16 lanes of a row write one full 64 B scale line)
#endif
            if (CQG == 32) am = fmaxf(am, __shfl_xor(am, 1));
            const float inv = am > 0.f ? 127.f / am : 0.f;
            unsigned qw[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
              unsigned wd = 0;
#pragma unroll
              for (int v = 0; v < 4; ++v) wd |= ((unsigned)(int)__builtin_rintf(f[4 * u + v] * inv) & 0xffu) << (8 * v);
              qw[u] = wd;
            }
#ifdef __HIP_DEVICE_COMPILE__
            uint8_t* sb8 = (uint8_t*)s_dst[gh * 16 + r] - 2 * s256;   // slot base
            *(__attribute__((address_space(1))) v4u*)(unsigned long long)(sb8 + s256 + 16 * c) = v4u{qw[0], qw[1], qw[2], qw[3]};
            if (CQG == 16) *(__attribute__((address_space(1))) float*)(unsigned long long)(sb8 + 4096 + 4 * ((s256 >> 4) + c)) = am * (1.f / 127.f);
            else if ((c & 1) == 0) *(__attribute__((address_space(1))) float*)(unsigned long long)(sb8 + 4096 + 4 * ((s256 >> 5) + (c >> 1))) = am * (1.f / 127.f);
#endif
          }
#else
          for (int i = tid; i < nr * 32; i += NTH) {
            int r = (i >> 5) + rot; r = r >= nr ? r - nr : r;
            const int c = i & 31;
#if EPIC
            bf16_t* dst = (bf16_t*)s_dst[gh * 16 + r] + c * 8;
#else
            const int code = a.list[e * MAXROWS + pb + gh * 16 + r];
            const int sr = code >> 16, t_ = (code >> 3) & 255, k_ = code & 7;
            bf16_t* dst = a.comb[(a.dbg & 1) ? a.rank : sr] + (((size_t)par * MAXT + t_) * 8 + k_) * H + s256 + c * 8;
#endif
            const uint4 pv = *reinterpret_cast<const uint4*>(ob + r * OROW + c * 16);
#if EPIC
#ifdef __HIP_DEVICE_COMPILE__
#ifndef PNT
#define PNT 0   // dev: 1 = remote push stores nontemporal
#endif
            if (PNT) __builtin_nontemporal_store(v4u{pv.x, pv.y, pv.z, pv.w}, (__attribute__((address_space(1))) v4u*)(unsigned long long)dst);
            else *(__attribute__((address_space(1))) v4u*)(unsigned long long)dst = v4u{pv.x, pv.y, pv.z, pv.w};   // global, not flat: no lgkmcnt coupling
#endif
#else
            *reinterpret_cast<uint4*>(dst) = pv;
#endif
          }
#endif
          lds_sync();
        }
      }
#ifdef EPITS
      if (a.ts && tid == 0) a.ts[blockIdx.x * 8 + 1] = __builtin_amdgcn_s_memrealtime();
#endif
    } else {
    // epilogue: weighted bf16 push of out features [nb0 + 16t + 4q, +4) of row lr into its owner slot
  #pragma unroll
      for (int g = 0; g < 8; ++g) {
        if (g < ngx) {
          const int lr = g * 16 + j;
          if (lr < nrow) {
            const int code = a.list[e * MAXROWS + pb + lr];
            const float wt = a.lw[e * MAXROWS + pb + lr] * esc;
            const int sr = code >> 16, t_ = (code >> 3) & 255, k_ = code & 7;
            bf16_t* dst = a.comb[(a.dbg & 1) ? a.rank : sr] + (((size_t)par * MAXT + t_) * 8 + k_) * H + nb0 + 4 * q;
  #pragma unroll
            for (int t = 0; t < 4; ++t) {
              const wf4 v = acc[t][g] * wt;
              uint2 pv = make_uint2(bf16_pack(v[0], v[1]), bf16_pack(v[2], v[3]));
              *(uint2*)(dst + 16 * t) = pv;
            }
          }
        }
      }
    }
    };
#ifndef G2T
#define G2T 1   // 1: GEMM2 pass instantiated per exact group count (1..4), generic guarded path otherwise
#endif
    if (G2T && ng == 1) g2pass(IC<1>{});
    else if (G2T && ng == 2) g2pass(IC<2>{});
    else if (G2T && ng == 3) g2pass(IC<3>{});
    else if (G2T && ng == 4) g2pass(IC<4>{});
    else g2pass(IC<8>{});
    if (pb + WRC < R) lds_sync();
  }
}

// ------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(NTH, 1) mega_moe_kernel(Args a) {
  __shared__ int s_i[64];
  __shared__ float s_f[16];
  __shared__ unsigned s_u[4];
  __shared__ float s_l[128], s_v[TOPK];
  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
  const int b = blockIdx.x, rank = a.rank, M = a.M, NB = a.NB;
#ifndef EARLYLD
#define EARLYLD 0   // token CTAs issue the x row and logits loads together with the epoch load (3 loads in flight, not in series)
#endif
  uint4 ex0 = {}, ex1 = {};
  float elg = 0.f;
  if (EARLYLD && b < M) {
    const uint4* xp = (const uint4*)(a.x + (size_t)b * H + 16 * tid);
    ex0 = xp[0]; ex1 = xp[1];
    if (tid < 128) elg = a.logits[b * 128 + tid];
  }
  if (tid == 0) s_u[0] = a.st[b];
  __syncthreads();
  const unsigned ep = s_u[0], tgt = ep + 1, par = ep & 1;
  __syncthreads();
  TS(0);

  // ============================ front: token b ============================
  if (b < M) {
    // top-8 by parallel rank counting (no serial shuffle chain); ties broken by lower index
#if XFIRST
    const uint4* xp = (const uint4*)(a.x + (size_t)b * H + 16 * tid);
    uint4 r0 = EARLYLD ? ex0 : xp[0], r1 = EARLYLD ? ex1 : xp[1];
#endif
#ifndef FPP
#define FPP 0   // front: meta/dflag peer pointers loaded up front (a per-lane pointer load after the x pushes waited vmcnt(0) = one extra XGMI round trip)
#endif
    int* mptr = FPP ? a.meta[(tid >> 4) & 7] : nullptr;
    int* fptr = FPP ? a.dflag[tid & 7] : nullptr;
    if (tid < 128) s_l[tid] = EARLYLD ? elg : a.logits[b * 128 + tid];
    __syncthreads();
    if (tid < 128) {
      const float l = s_l[tid];
      int rk = 0;
#pragma unroll 8
      for (int jj = 0; jj < 128; jj++) { const float lj = s_l[jj]; rk += (lj > l) || (lj == l && jj < tid); }
      if (rk < TOPK) { s_i[rk] = tid; s_v[rk] = l; }
    }
    __syncthreads();
    if (tid == 0) {
      float sum = 0.f, e[TOPK];
#pragma unroll
      for (int k = 0; k < TOPK; k++) { e[k] = __expf(s_v[k] - s_v[0]); sum += e[k]; }
      int mask = 0;
#pragma unroll
      for (int k = 0; k < TOPK; k++) { s_f[k] = e[k] / sum; mask |= 1 << (s_i[k] >> 4); }
      s_i[8] = mask;
    }
    // quant: thread handles cols 16*tid .. +16
#if !XFIRST
    const uint4* xp = (const uint4*)(a.x + (size_t)b * H + 16 * tid);
    uint4 r0 = xp[0], r1 = xp[1];
#endif
    float f[16];
    unsigned w[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
#pragma unroll
    for (int i = 0; i < 8; i++) { f[2 * i] = __uint_as_float(w[i] << 16); f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u); }
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++) am = fmaxf(am, fabsf(f[i]));
    am = fmaxf(am, __shfl_xor(am, 1)); am = fmaxf(am, __shfl_xor(am, 2)); am = fmaxf(am, __shfl_xor(am, 4));
    float scale = fmaxf(am, 1e-10f) / 240.f, inv = 1.f / scale;
    uint4 q;
    q.x = pack4_fp8(f[0] * inv, f[1] * inv, f[2] * inv, f[3] * inv);
    q.y = pack4_fp8(f[4] * inv, f[5] * inv, f[6] * inv, f[7] * inv);
    q.z = pack4_fp8(f[8] * inv, f[9] * inv, f[10] * inv, f[11] * inv);
    q.w = pack4_fp8(f[12] * inv, f[13] * inv, f[14] * inv, f[15] * inv);
    __syncthreads();
    TS(7);
    if (FPP) asm volatile("" : "+v"(mptr), "+v"(fptr));   // materialise both before the remote stores
    const int mask = s_i[8];
    const size_t slot = ((size_t)par * 8 + rank) * MAXT + b;
#pragma unroll
#ifndef ROTD
#define ROTD 1
#endif
    for (int d0 = 0; d0 < 8; d0++) {
      const int d = ROTD ? ((d0 + rank + b) & 7) : d0;   // spread dest ranks over the links
      if (mask & (1 << d)) {
        *(uint4*)(a.recv_x[d] + slot * H + 16 * tid) = q;
        if ((tid & 7) == 0) a.recv_s[d][slot * 32 + (tid >> 3)] = scale;
      }
    }
    if (tid < 128) {
      int d = tid >> 4, wi = tid & 15;
      (FPP ? mptr : a.meta[d])[slot * 16 + wi] = wi < 8 ? s_i[wi] : __float_as_int(s_f[wi - 8]);
    }
    xcd_release();
    __syncthreads();
    if (tid < 8) st_sys((FPP ? fptr : a.dflag[tid]) + rank * MAXT + b, (int)tgt);
  }

  TS(1);
  const int x = b & 7, j = b >> 3;
  const int e0 = 2 * x, e1 = 2 * x + 1;
  // warm L2/MALL with this CTA's first G1 weight k-blocks while HBM is idle (dispatch/list/gather window)
#ifndef NPF
#define NPF 4
#endif
  unsigned pfx = 0;
  if (NPF > 0 && j < 32) {
    const int e = 2 * x + (j >> 4), s = j & 15;
    const rsrc_t rp = mkrsn(a.w1 + (size_t)(e * 16 + s) * W1_CTA * 16, 0x7fffffff);
    const int vw = ((tid >> 6) * 6 * 64 + (tid & 63)) * 16;
#pragma unroll
    for (int kb = 0; kb < NPF; ++kb)
#pragma unroll
      for (int i = 0; i < 6; ++i) pfx ^= __builtin_amdgcn_raw_buffer_load_b32(rp, vw, kb * W1_KB * 16 + i * 1024, 0);
  }
#ifndef W2M
#define W2M 8     // idle CTAs (j >= 32) warm w2 k-steps WNB2-1 .. WNB2-1+W2M of their XCD streams into MALL from kernel start (line-stride b32)
#endif
#ifndef W2MMIN
#define W2MMIN 0  // W2MS=1: warm only when M >= W2MMIN
#endif
#ifndef W2MMAX
#define W2MMAX 32    // warm only when M <= W2MMAX (on c1b4743 the warm costs t64 ~3% in the UT, helps t32)
#endif
#ifndef W2MAUX
#define W2MAUX 0
#endif
#ifndef W2MS
#define W2MS 1    // 1: one b32 load per 128 B line (8 KB per wave instruction), 24 waves per XCD, 32 instructions in flight
#endif
#ifndef W1M
#define W1M 0     // >0: the idle CTAs first warm w1 k-blocks NPF .. NPF+W1M of their XCD's 32 streams (line stride)
#endif
  if (W1M > 0 && j >= 32 && j < 38) {
    const int h = j - 32, wv = tid >> 6, ln = tid & 63;
    const int nu = (M >= W2MMIN ? W1M : 0) * 96;   // units of 8 KB: (kb, stream, third), kb-major
#pragma unroll 1
    for (int u0 = h * 4 + wv; u0 < nu; u0 += 24 * 32) {
      unsigned v[32];
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        const int u = u0 + 24 * i;
        const int uu = u < nu ? u : u0;
        const int kb = NPF + uu / 96, r = uu % 96, st = r / 3, th = r - 3 * st;
        const rsrc_t rp = mkrsn(a.w1 + (size_t)((2 * x + (st >> 4)) * 16 + (st & 15)) * W1_CTA * 16, 0x7fffffff);
        v[i] = __builtin_amdgcn_raw_buffer_load_b32(rp, ln * 128, kb * W1_KB * 16 + th * 8192, W2MAUX);
      }
#pragma unroll
      for (int i = 0; i < 32; ++i) pfx ^= v[i];
    }
  }
  if (W2M > 0 && W2MS == 1 && j >= 32 && j < 38) {
    const int h = j - 32, wv = tid >> 6, ln = tid & 63;
    const int nu = (M >= W2MMIN && M <= W2MMAX ? W2M : 0) * 64;   // units of 8 KB: (ks, stream, half), ks-major
#pragma unroll 1
    for (int u0 = h * 4 + wv; u0 < nu; u0 += 24 * 32) {
      unsigned v[32];
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        const int u = u0 + 24 * i;
        const int uu = u < nu ? u : u0;
        const int ks = WNB2 - 1 + (uu >> 6), st = (uu >> 1) & 31, hf = uu & 1;
        const rsrc_t rp = mkrsn(a.w2 + (size_t)((2 * x + (st >> 4)) * 16 + (st & 15)) * W2_CTA * 16, 0x7fffffff);
        v[i] = __builtin_amdgcn_raw_buffer_load_b32(rp, ln * 128, ks * W2_KS * 16 + hf * 8192, W2MAUX);
      }
#pragma unroll
      for (int i = 0; i < 32; ++i) pfx ^= v[i];
    }
  }
  if (W2M > 0 && !W2MS && j >= 32 && j < 38) {
    const int h = j - 32;
    const int vw = ((tid >> 6) * 4 * 64 + (tid & 63)) * 16;
    // (ks, stream) pairs, ks-major; this CTA takes pairs p = h, h+6, ...; 8 pairs per batch (32 loads per wave in flight)
    const int np = W2M * 32;
#pragma unroll 1
    for (int p0 = h; p0 < np; p0 += 6 * 8) {
      unsigned v[8][4];
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int p = p0 + 6 * u;
        const int pp = p < np ? p : h;
        const int ks = WNB2 - 1 + pp / 32, st = pp & 31;
        const rsrc_t rp = mkrsn(a.w2 + (size_t)((2 * x + (st >> 4)) * 16 + (st & 15)) * W2_CTA * 16, 0x7fffffff);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[u][i] = __builtin_amdgcn_raw_buffer_load_b32(rp, vw, ks * W2_KS * 16 + i * 1024, W2MAUX);
      }
#pragma unroll
      for (int u = 0; u < 8; ++u)
#pragma unroll
        for (int i = 0; i < 4; ++i) pfx ^= v[u][i];
    }
  }
  unsigned* cnt1 = a.sync;
  unsigned* cnt2 = a.sync + 512;
  unsigned* xflag = a.sync + 1024 + 32 * x;
  unsigned* xbar = a.sync + 1280 + 32 * x;
#ifndef W2J0
#define W2J0 32   // W2MS=2: CTAs j in [W2J0, 38) warm (j >= 16 are never token CTAs or leaders for M <= 128)
#endif
#ifndef W2B
#define W2B 4     // W2MS=2: 8 KB loads per wave per batch
#endif
#ifndef W2STOP
#define W2STOP 3  // W2MS=2: bit0 main CTAs stop at xflag, bit1 idle CTAs (j >= 32) stop at xflag
#endif
  if (W2M > 0 && W2MS == 2 && j >= W2J0 && j < 38) {
    const int wv = tid >> 6, ln = tid & 63;
    const int nwk = (38 - W2J0) * 4, gw = (j - W2J0) * 4 + wv;
    const int nu = W2M * 64;   // 8 KB units (ks, stream, half), ks-major
    const bool stop = (j < 32) ? (W2STOP & 1) : (W2STOP & 2);
#pragma unroll 1
    for (int u0 = gw; u0 < nu; u0 += nwk * W2B) {
      if (stop && __builtin_amdgcn_readfirstlane(ld_agent(xflag)) >= tgt) break;
      unsigned v[W2B];
#pragma unroll
      for (int i = 0; i < W2B; ++i) {
        const int u = u0 + nwk * i;
        const int uu = u < nu ? u : u0;
        const int ks = WNB2 - 1 + (uu >> 6), st = (uu >> 1) & 31, hf = uu & 1;
        const rsrc_t rp = mkrsn(a.w2 + (size_t)((2 * x + (st >> 4)) * 16 + (st & 15)) * W2_CTA * 16, 0x7fffffff);
        v[i] = __builtin_amdgcn_raw_buffer_load_b32(rp, ln * 128, ks * W2_KS * 16 + hf * 8192, W2MAUX);
      }
#pragma unroll
      for (int i = 0; i < W2B; ++i) pfx ^= v[i];
    }
  }

  // ============================ leader: wait dispatch, build row lists ============================
  if (j == 0) {
    int* dfl = a.dflag[rank];
    // all flag loads of a round issued together (independent uncached loads), block-wide vote
    for (;;) {
      int ok = 1;
      for (int i = tid; i < 8 * M; i += NTH) {
        int s = i / M, t = i - s * M;
        ok &= ld_acq_sys(dfl + s * MAXT + t) >= tgt;
      }
      if (__syncthreads_and(ok)) break;
      __builtin_amdgcn_s_sleep(SLEEP_SYS);
    }
    __syncthreads();
#ifdef FRONTTS
    TS(14);
#endif
    const int P = 8 * M;
    const int ge0 = rank * NLOC + e0, ge1 = rank * NLOC + e1;
    int k0[4], k1[4], c0 = 0, c1 = 0;
    float wv0[4], wv1[4];
    const int* mt = a.meta[rank] + (size_t)par * 8 * MAXT * 16;
#pragma unroll
    for (int u = 0; u < 4; u++) {
      k0[u] = -1; k1[u] = -1; wv0[u] = 0.f; wv1[u] = 0.f;
      const int p = tid * 4 + u;
      if (p < P) {
        const int s = p / M, t = p - s * M;
        const int4* m4 = (const int4*)(mt + (s * MAXT + t) * 16);
        const int4 i0 = m4[0], i1 = m4[1], f0 = m4[2], f1 = m4[3];
        const int idv[8] = {i0.x, i0.y, i0.z, i0.w, i1.x, i1.y, i1.z, i1.w};
        const int wvv[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
#pragma unroll
        for (int k = 0; k < 8; k++) {
          if (idv[k] == ge0) { k0[u] = k; wv0[u] = __int_as_float(wvv[k]); }
          if (idv[k] == ge1) { k1[u] = k; wv1[u] = __int_as_float(wvv[k]); }
        }
      }
      c0 += k0[u] >= 0; c1 += k1[u] >= 0;
    }
    // block exclusive scan of c0 and c1 (packed)
    int* sc = (int*)lds;
    int v = c0 | (c1 << 16);
#ifndef WSCAN
#define WSCAN 0   // wave shuffle scan + one barrier (was 8 rounds x 2 block barriers)
#endif
    int incl;
    if (WSCAN) {
      int wi = v;
#pragma unroll
      for (int o = 1; o < 64; o <<= 1) { const int u = __shfl_up(wi, o); if (lane >= o) wi += u; }
      if (lane == 63) sc[wave] = wi;
      __syncthreads();
      int pre = 0;
#pragma unroll
      for (int w2 = 0; w2 < NTH / 64; ++w2) pre += w2 < wave ? sc[w2] : 0;
      incl = wi + pre;
    } else {
    sc[tid] = v;
    __syncthreads();
    for (int o = 1; o < NTH; o <<= 1) {
      int add = tid >= o ? sc[tid - o] : 0;
      __syncthreads();
      sc[tid] += add;
      __syncthreads();
    }
    incl = sc[tid];
    }
    int excl = incl - v;
    int o0 = excl & 0xffff, o1 = excl >> 16;
#pragma unroll
    for (int u = 0; u < 4; u++) {
      const int p = tid * 4 + u, s = p / M, t = p - s * M;
      if (k0[u] >= 0) { a.list[e0 * MAXROWS + o0] = (s << 16) | (t << 3) | k0[u]; a.lw[e0 * MAXROWS + o0] = wv0[u]; o0++; }
      if (k1[u] >= 0) { a.list[e1 * MAXROWS + o1] = (s << 16) | (t << 3) | k1[u]; a.lw[e1 * MAXROWS + o1] = wv1[u]; o1++; }
    }
    if (tid == NTH - 1) { a.cnt[e0] = incl & 0xffff; a.cnt[e1] = incl >> 16; }
    xcd_release();
    __syncthreads();
    if (tid == 0) __hip_atomic_store(xflag, tgt, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }

#ifndef TSX
  TS(2);
#endif
  // ============================ XCD gather of received rows ============================
  if (tid == 0) { while (ld_agent(xflag) < tgt) __builtin_amdgcn_s_sleep(SLEEP_L2); }
  __syncthreads();
  xcd_acquire();
  const int n0 = a.cnt[e0], n1 = a.cnt[e1];
  if (DIRECTX) {
    if (tid == 0) __hip_atomic_fetch_add(xbar, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);  // keep the epoch count
  } else {
  {
    const uint8_t* rx = a.recv_x[rank] + (size_t)par * 8 * MAXT * H;
    const float* rs = a.recv_s[rank] + (size_t)par * 8 * MAXT * 32;
    for (int r = j; r < n0 + n1; r += NB) {
      int e = r < n0 ? e0 : e1, i = r < n0 ? r : r - n0;
      int code = a.list[e * MAXROWS + i];
      int s = code >> 16, t = (code >> 3) & 255;
      const size_t src = (size_t)s * MAXT + t;
      *(uint4*)(a.A1 + ((size_t)e * MAXROWS + i) * H + 16 * tid) = *(const uint4*)(rx + src * H + 16 * tid);
      if (tid < 32) a.A1s[((size_t)e * MAXROWS + i) * 32 + tid] = rs[src * 32 + tid];
    }
  }
  xcd_release();
  __syncthreads();
  if (tid == 0) {
    __hip_atomic_fetch_add(xbar, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    while (ld_agent(xbar) < tgt * (unsigned)NB) __builtin_amdgcn_s_sleep(SLEEP_L2);
  }
  __syncthreads();
  xcd_acquire();
  }
  TS(3);

  if (j < 32) {
    const int e = 2 * x + (j >> 4), s = j & 15;
    const int R = (j >> 4) ? n1 : n0;
    for (int i = tid; i < 24 * 32; i += NTH) sw1[i] = a.w1s[e * 24 * 32 + i];
    for (int i = tid; i < 32 * 12; i += NTH) sw2[i] = a.w2s[e * 32 * 12 + i];
    __syncthreads();
    wu4 wb[WNB1][6], wc[WNB2][4];
    ws_g1(a, e, s, R, par, wb, wc);
#ifdef TSX
    TS(2);
#endif
    if (JR && R > 0) asm volatile("s_waitcnt vmcnt(12)" ::: "memory");
    else xcd_release();
    __syncthreads();
    if (tid == 0) {
      const unsigned o = __hip_atomic_fetch_add(cnt1 + 32 * e, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      s_u[2] = JW > 0 ? (o + 1u > tgt * 16u - (unsigned)JW) : 0u;
    }
#ifndef NPF2
#define NPF2 0
#endif
    if (JW > 0) __syncthreads();
    if (NPF2 > 0 && !(JW > 0 && s_u[2])) {  // warm the next G2 k-steps into L2 while waiting for the expert's G1 join
      const rsrc_t rp = mkrsn(a.w2 + (size_t)(e * 16 + s) * W2_CTA * 16, 0x7fffffff);
      const int vw = ((tid >> 6) * 4 * 64 + (tid & 63)) * 16;
#pragma unroll
      for (int ks = WNB2 - 1; ks < WNB2 - 1 + NPF2; ++ks)
#pragma unroll
        for (int i = 0; i < 4; ++i) pfx ^= __builtin_amdgcn_raw_buffer_load_b32(rp, vw, ks * W2_KS * 16 + i * 1024, 0);
    }
    if (tid == 0) {
      while (ld_agent(cnt1 + 32 * e) < tgt * 16u) __builtin_amdgcn_s_sleep(SLEEP_L2);
    }
    __syncthreads();
    if (JA) asm volatile("buffer_inv sc0" ::: "memory");
    else xcd_acquire();
    TS(4);
    ws_g2(a, e, s, R, par, wc);
#if TSW > 8
    TS(9);
#endif
    // publish: wait for this CTA's pushes, count per expert; the last CTA raises the per-(token,k) flags
    xcd_release();
    __syncthreads();
#if TSW > 8
    TS(10);
#endif
    if (tid == 0)
      s_u[1] = (__hip_atomic_fetch_add(cnt2 + 32 * e, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u == tgt * 16u);
    __syncthreads();
    if (s_u[1]) {
#ifndef FLG
#define FLG 1
#endif
      if (FLG && EPIC && R <= WRC) {   // codes of the (single) pass are still in LDS
        for (int i = tid; i < R; i += NTH) {
          const int code = ((const int*)lds)[i];
          const int sr = code >> 16, t = (code >> 3) & 255, k = code & 7;
          st_sys((int*)s_cfl[sr] + t * 8 + k, (int)tgt);
        }
      } else
      for (int i = tid; i < R; i += NTH) {
        const int code = a.list[e * MAXROWS + i];
        const int sr = code >> 16, t = (code >> 3) & 255, k = code & 7;
        st_sys(a.cflag[sr] + t * 8 + k, (int)tgt);
      }
#if TSW > 8
      TS(12);
#endif
    }
  }
#ifndef HWK
#define HWK 0     // >0: the idle CTAs (j >= 32) warm w2 k-steps WNB2-1 .. WNB2-1+HWK of their XCD's 32 streams into L2
#endif
#ifndef HWT
#define HWT 1     // ... once HWT CTAs of the expert have finished GEMM1
#endif
  if (HWK > 0 && j >= 32 && j < 38) {
    const int h = j - 32, e = 2 * x + (h & 1), s0 = h >> 1;
    if (tid == 0) {
      while (ld_agent(cnt1 + 32 * e) < (tgt - 1u) * 16u + (unsigned)HWT) __builtin_amdgcn_s_sleep(SLEEP_L2);
    }
    __syncthreads();
    const int vw = ((tid >> 6) * 4 * 64 + (tid & 63)) * 16;
#pragma unroll 1
    for (int ks = WNB2 - 1; ks < WNB2 - 1 + HWK; ++ks)
#pragma unroll 1
      for (int s = s0; s < 16; s += 3) {
        const rsrc_t rp = mkrsn(a.w2 + (size_t)(e * 16 + s) * W2_CTA * 16, 0x7fffffff);
#pragma unroll
        for (int i = 0; i < 4; ++i) pfx ^= __builtin_amdgcn_raw_buffer_load_b32(rp, vw, ks * W2_KS * 16 + i * 1024, 0);
      }
  }
  if (pfx == 0x9e3779b9u && ep == 0xffffffffu) a.st[b] = pfx;  // keep the prefetch loads alive
  TS(5);
  // ============================ combine: token b ============================
#ifndef PCOMB
#define PCOMB 0
#endif
#if CQ8 && PCOMB
#error "CQ8 needs PCOMB=0 (bf16 progressive combine)"
#endif
  if (PCOMB && b < M) {   // progressive combine: accumulate each (t,k) slot as soon as its flag is up
    float acc[16];
#pragma unroll
    for (int c = 0; c < 16; c++) acc[c] = 0.f;
    const bf16_t* cb = a.comb[rank] + ((size_t)par * MAXT + b) * 8 * H + 16 * tid;
    int* cf = a.cflag[rank] + b * 8;
    unsigned done = 0;
    for (;;) {
      unsigned rdy = 0;
#pragma unroll
      for (int k = 0; k < 8; k++) rdy |= (ld_acq_sys(cf + k) >= tgt) ? (1u << k) : 0u;   // uniform address per k
      rdy = __builtin_amdgcn_readfirstlane(rdy);
      const unsigned nw = rdy & ~done;
#pragma unroll
      for (int k = 0; k < 8; k++) {
        if (nw & (1u << k)) {
          uint4 u0 = *(const uint4*)(cb + (size_t)k * H), u1 = *(const uint4*)(cb + (size_t)k * H + 8);
          unsigned w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
          for (int i = 0; i < 8; i++) { acc[2 * i] += __uint_as_float(w[i] << 16); acc[2 * i + 1] += __uint_as_float(w[i] & 0xffff0000u); }
        }
      }
      done |= nw;
      if (done == 0xffu) break;
      __builtin_amdgcn_s_sleep(SLEEP_SYS);
    }
#if TSW > 8
    TS(13);
#endif
    unsigned o[8];
#pragma unroll
    for (int i = 0; i < 8; i++) o[i] = (unsigned)f2bf(acc[2 * i]) | ((unsigned)f2bf(acc[2 * i + 1]) << 16);
    uint4* op = (uint4*)(a.out + (size_t)b * H + 16 * tid);
    op[0] = make_uint4(o[0], o[1], o[2], o[3]);
    op[1] = make_uint4(o[4], o[5], o[6], o[7]);
  }
  if (!PCOMB && b < M) {
    for (;;) {
      int ok = tid < 8 ? (ld_acq_sys(a.cflag[rank] + b * 8 + tid) >= tgt) : 1;
      if (__syncthreads_and(ok)) break;
      __builtin_amdgcn_s_sleep(SLEEP_SYS);
    }
#if TSW > 8
    TS(13);
#endif
    float acc[16];
#pragma unroll
    for (int c = 0; c < 16; c++) acc[c] = 0.f;
    const bf16_t* cb = a.comb[rank] + ((size_t)par * MAXT + b) * 8 * H + 16 * tid;
    if (CQ8 && EPIC) {
      const uint8_t* cq = (const uint8_t*)cb - 32 * tid;   // slot (t,k) base: cq + k * 2H
      uint4 qv[8]; float qs[8];
#pragma unroll
      for (int k = 0; k < 8; k++) { qv[k] = *(const uint4*)(cq + (size_t)k * 2 * H + 16 * tid); qs[k] = *(const float*)(cq + (size_t)k * 2 * H + 4096 + 4 * (CQG == 16 ? tid : (tid >> 1))); }
#pragma unroll
      for (int k = 0; k < 8; k++) {
        const unsigned w[4] = {qv[k].x, qv[k].y, qv[k].z, qv[k].w};
#pragma unroll
        for (int i = 0; i < 16; i++) acc[i] += (float)(int)(signed char)(w[i >> 2] >> (8 * (i & 3))) * qs[k];
      }
    } else
#pragma unroll
    for (int k = 0; k < 8; k++) {
      uint4 u0 = *(const uint4*)(cb + (size_t)k * H), u1 = *(const uint4*)(cb + (size_t)k * H + 8);
      unsigned w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
      for (int i = 0; i < 8; i++) { acc[2 * i] += __uint_as_float(w[i] << 16); acc[2 * i + 1] += __uint_as_float(w[i] & 0xffff0000u); }
    }
    unsigned o[8];
#pragma unroll
    for (int i = 0; i < 8; i++) o[i] = (unsigned)f2bf(acc[2 * i]) | ((unsigned)f2bf(acc[2 * i + 1]) << 16);
    uint4* op = (uint4*)(a.out + (size_t)b * H + 16 * tid);
    op[0] = make_uint4(o[0], o[1], o[2], o[3]);
    op[1] = make_uint4(o[4], o[5], o[6], o[7]);
  }
  __syncthreads();
  TS(6);
  if (tid == 0) a.st[b] = tgt;
}

// XCD probe: records the hardware XCC id of each block
__global__ void xcc_probe(int* out) {
  if (threadIdx.x == 0) {
    unsigned v;
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_XCC_ID)" : "=s"(v));
    out[blockIdx.x] = (int)(v & 0xf);
  }
}

static Args g_args;
static int g_dbg = 0;
void set_dbg(int64_t v) { g_dbg = (int)v; }

void setup(std::vector<int64_t> recv_x, std::vector<int64_t> recv_s, std::vector<int64_t> meta,
           std::vector<int64_t> dflag, std::vector<int64_t> comb, std::vector<int64_t> cflag,
           int64_t A1, int64_t A1s, int64_t act, int64_t acts, int64_t list, int64_t lw, int64_t cnt,
           int64_t sync, int64_t st, int64_t rank, int64_t NB) {
  for (int i = 0; i < 8; i++) {
    g_args.recv_x[i] = (uint8_t*)recv_x[i]; g_args.recv_s[i] = (float*)recv_s[i];
    g_args.meta[i] = (int*)meta[i]; g_args.dflag[i] = (int*)dflag[i];
    g_args.comb[i] = (bf16_t*)comb[i]; g_args.cflag[i] = (int*)cflag[i];
  }
  g_args.A1 = (uint8_t*)A1; g_args.A1s = (float*)A1s; g_args.act = (uint8_t*)act; g_args.acts = (float*)acts;
  g_args.list = (int*)list; g_args.lw = (float*)lw; g_args.cnt = (int*)cnt;
  g_args.sync = (unsigned*)sync; g_args.st = (unsigned*)st; g_args.rank = (int)rank; g_args.NB = (int)NB;
}

void run(int64_t x, int64_t logits, int64_t out, int64_t w1, int64_t w1s, int64_t w2, int64_t w2s, int64_t M, int64_t ts) {
  Args a = g_args;
  a.ts = (unsigned long long*)ts;
  a.dbg = g_dbg;
  a.x = (const bf16_t*)x; a.logits = (const float*)logits; a.out = (bf16_t*)out;
  a.w1 = (const uint8_t*)w1; a.w1s = (const float*)w1s; a.w2 = (const uint8_t*)w2; a.w2s = (const float*)w2s;
  a.M = (int)M;
  hipLaunchKernelGGL(mega_moe_kernel, dim3(8 * a.NB), dim3(NTH), 0, at::cuda::getCurrentCUDAStream(), a);
}

void probe(int64_t out, int64_t nblk) {
  hipLaunchKernelGGL(xcc_probe, dim3(nblk), dim3(64), 0, at::cuda::getCurrentCUDAStream(), (int*)out);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("setup", &setup);
  m.def("run", &run);
  m.def("probe", &probe);
  m.def("set_dbg", &set_dbg);
  m.attr("w2lay") = (G2_FAST && W2ENC) ? 2 : 0;
}
