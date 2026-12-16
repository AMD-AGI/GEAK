// gemm1_silu.h -- weight-streaming fp8 block-scale GEMM1 (gate|up) + SiLU*up -> fp8 act; one expert slice per CTA.
// What: NCTA = H/256 CTAs per expert; CTA s owns act features [96s, 96s+96) and ALL R rows (passes of <= 128 rows,
//   weights read once per pass).  fp8 MFMA 16x16x32, C^T = W x X^T per 128-wide k-block; x k-block in LDS (double
//   buffer, one barrier per k-block), w1/x register ring 1 k-block ahead, x read straight from the receive slots via
//   the row list, fp32 x(1x128) * w1(128x128) scales per k-block.  Epilogue: silu(gate)*up -> fp8 e4m3fnuz, ONE f32
//   scale per (row, 96-feature CTA block) = amax/240, bytes in MFMA lane order (aperm); after the act stores of the
//   last pass the first w2 k-step of GEMM2 is issued into wc.
// Params (MoeGemmShape): H, INTER, NSRC (= WS), MAXT, MAXROWS, TOPK.  Needs INTER == 96*H/256, H/128 even in [4, 32],
//   INTER % 384 == 0, (H/256) % 4 == 0; 256 threads; R <= MAXROWS.  Built with -mllvm -amdgpu-mfma-vgpr-form
//   (source build flag; without it the GEMM2 test instantiation spills 16 B/lane).
// Layouts: w1 shuffled once on host (tests/moe_ref.h shuffle_w1): byte [e][s][kb][w][t][v][q][i][b] =
//   W1[e][row][kb*128 + q*32 + v*16 + b], W1 [E][2*INTER][H] (gate rows, then up rows), fb = 96s + 24w,
//   row = t0: fb+i | t1: INTER+fb+i | t2: i<8 ? fb+16+i : INTER+fb+8+i.  w1s [E][2*INTER/128][H/128],
//   w2s [E][H/128][INTER/128] f32.  recv_x/recv_s: dispatch.h slots of THIS rank; list: row_list.h.
//   act [E][MAXROWS][INTER] fp8 (feature f at byte aperm(f)), acts [E][MAXROWS][NCTA] f32: plain device memory,
//   published through the XCD L2 -> GEMM2 of the expert must run on CTAs of the SAME XCD.
// Caller: gemm_load_scales + g1_issue_first_w1 (may overlap the list wait), __syncthreads, ws_g1, g1_arrive.
// Source: moe_ep8_1L mega_moe.hip 197-226, 369-783 (default build: WNB1=2 G1SC G1CO LR=3 DIRECTX=1 W1E JR SB1 G1N5
//   G2F8; dev knobs, timing arms and the SS2 small-M variant removed), 1614-1633, 1750-1755.
// Measured in: moe_ep8_1L (H 4096, INTER 1536, 16 CTAs/expert, 2 experts/XCD), moe_ep4_1L_port (4 experts/XCD).
#pragma once
#include "../common/prims.h"
#include "../common/xgmi_sync.h"
#include "dispatch.h"

template <int H_, int INTER_, int NSRC_, int MAXT_, int MAXROWS_, int TOPK_ = 8>
struct MoeGemmShape {
  static constexpr int H = H_, INTER = INTER_, NSRC = NSRC_, MAXT = MAXT_, MAXROWS = MAXROWS_, TOPK = TOPK_;
  static constexpr int NKB1 = H / 128, NKS2 = INTER / 64, NCTA = H / 256, NWB1 = 2 * INTER / 128, NWB2 = INTER / 128;
  static constexpr int W1_CTA = NKB1 * 24576, W2_CTA = NKS2 * 16384;   // bytes of one (expert, CTA) weight stream
  static_assert(INTER == 96 * NCTA && NKB1 % 2 == 0 && NKB1 >= 4 && NKB1 <= 32 && INTER % 384 == 0 && NCTA % 4 == 0, "shape");
  static_assert(MAXT <= 256 && TOPK <= 8, "row code");
};
constexpr int WRC = 128, XROW = 144, GNTH = 256;

template <class S> struct MoeGemmSmem {   // one instance per kernel, shared by GEMM1 and GEMM2 (~62 KB for H 4096)
  __attribute__((aligned(16))) uint8_t stg[2][WRC * XROW];
  float sxs[WRC * (S::NKB1 + 1)];                    // G1 x scales / G2 act scale ratios
  float sw1[S::NWB1 * S::NKB1], sw2[S::NKB1 * S::NWB2], sw2r[S::NKB1 * S::NWB2];
  int s_code[WRC]; float s_lw[WRC];
  unsigned long long s_dst[WRC], s_cfl[S::NSRC];
  unsigned s_last;
};
template <class S> struct MoeGemmBufs {
  const uint8_t* w1; const uint8_t* w2; const float* w1s; const float* w2s;
  const uint8_t* recv_x; const float* recv_s;
  uint8_t* act; float* acts;
  const int* list; const float* lw;
  uint8_t* comb[S::NSRC]; int* cflag[S::NSRC];   // GEMM2 push targets (peer pointers, see gemm2_push.h)
};

__device__ __forceinline__ int aperm(int f) {   // act byte position of feature f: per 64-group, MFMA 16x16x32 lane order
  const int k = f & 63;
  return (f & ~63) | (((k & 31) >> 3) << 4) | ((k >> 5) << 3) | (k & 7);
}

template <class S>
__device__ __forceinline__ void gemm_load_scales(const MoeGemmBufs<S>& a, MoeGemmSmem<S>& sm, int e) {
  constexpr int N1 = S::NWB1 * S::NKB1, N2 = S::NKB1 * S::NWB2;
  for (int i = threadIdx.x; i < N1; i += GNTH) sm.sw1[i] = a.w1s[e * N1 + i];
  for (int i = threadIdx.x; i < N2; i += GNTH) {
    sm.sw2[i] = a.w2s[e * N2 + i];
    sm.sw2r[i] = (i % S::NWB2) ? a.w2s[e * N2 + i - 1] / a.w2s[e * N2 + i] : 1.0f;
  }
}
template <class S>
__device__ __forceinline__ void g1_issue_first_w1(const MoeGemmBufs<S>& a, int e, int s, wu4 (&wb)[2][6]) {
  const rsrc_t rw1 = mkrsn(a.w1 + (size_t)(e * S::NCTA + s) * S::W1_CTA, 0x7fffffff);
  const int vw1 = ((threadIdx.x >> 6) * 6 * 64 + (threadIdx.x & 63)) * 16;
  UNROLL for (int i = 0; i < 6; ++i) wb[0][i] = wld4<2>(rw1, vw1, i * 1024);
}

template <class S>
__device__ __forceinline__ void ws_g1(const MoeGemmBufs<S>& a, MoeGemmSmem<S>& sm, const int e, const int s, const int R,
                                      const unsigned par, wu4 (&wb)[2][6], wu4 (&wc)[2][4]) {
  constexpr int NKB1 = S::NKB1, H = S::H, INTER = S::INTER, MAXROWS = S::MAXROWS, SLOTS = S::NSRC * S::MAXT;
  constexpr int W1_KB = 4 * 6 * 64, SXS = NKB1 + 1;
  const int tid = threadIdx.x, lane = tid & 63, w = tid >> 6, j = lane & 15, q = lane >> 4;
  const rsrc_t rw1 = mkrsn(a.w1 + (size_t)(e * S::NCTA + s) * S::W1_CTA, 0x7fffffff);
  const rsrc_t rw2 = mkrsn(a.w2 + (size_t)(e * S::NCTA + s) * S::W2_CTA, 0x7fffffff);
  const int vw1 = (w * 6 * 64 + lane) * 16, vw2 = (w * 4 * 64 + lane) * 16;
  const rsrc_t rab = mkrsn(a.act + (size_t)e * MAXROWS * INTER, 0x7fffffff);
  const int fb = 96 * s + 24 * w;
  const int fq = fb + 4 * q;
  const int rb0 = fq >> 7, rb1 = INTER / 128 + (fq >> 7);
  const int f2 = fb + 16 + 4 * (q & 1);
  const int rb2 = (q < 2 ? 0 : INTER / 128) + (f2 >> 7);
  const rsrc_t rx = mkrsn(a.recv_x + (size_t)par * SLOTS * H, SLOTS * H);
  const rsrc_t rxs = mkrsn(a.recv_s + (size_t)par * SLOTS * NKB1, SLOTS * NKB1 * 4);
  for (int pb = 0; pb < R; pb += WRC) {
    const int nrow = min(WRC, R - pb), ng = (nrow + 15) >> 4;
    if (pb > 0) {
      UNROLL for (int i = 0; i < 6; ++i) wb[0][i] = wld4<2>(rw1, vw1, i * 1024);
    }
    // x rows straight from the receive slots; 8 consecutive lanes read one row's 128 B k-block (rows 32i + tid/8)
    int vxi[4], xlo[4], vsi[4];
    const int c = tid & 7;
    UNROLL for (int i = 0; i < 4; ++i) {
      const int ri = 32 * i + (tid >> 3);
      xlo[i] = ri * XROW + 16 * c;
      const int cd = ri < nrow ? a.list[e * MAXROWS + pb + ri] : 0;
      const int sl = code_src(cd) * S::MAXT + code_tok(cd);
      vxi[i] = ri < nrow ? sl * H + 16 * c : SLOTS * H;
      vsi[i] = (ri < nrow && 4 * c < NKB1) ? sl * NKB1 * 4 + 16 * c : SLOTS * NKB1 * 4;
    }
    wu4 scv[4];
    UNROLL for (int i = 0; i < 4; ++i) scv[i] = wld4(rxs, vsi[i], 0);
    wu4 xb[2][4];
    UNROLL for (int i = 0; i < 4; ++i) xb[0][i] = wld4(rx, vxi[i], 0);
    auto g1pass = [&](auto ngc) __attribute__((always_inline)) {
      constexpr int NG = decltype(ngc)::value;
      constexpr int GC = NG == 4 ? 4 : (NG <= 4 ? NG : (NG % 4 == 0 ? 4 : 3));
      constexpr int NLI = (NG * 16 + 31) / 32 < 4 ? (NG * 16 + 31) / 32 : 4;   // x chunks (32 rows each) this pass needs
      wf4 acc[3][NG];
      UNROLL for (int t = 0; t < 3; ++t)
        UNROLL for (int g = 0; g < NG; ++g) acc[t][g] = wf4{0.f, 0.f, 0.f, 0.f};
      if (4 * c < NKB1) {   // x scales of rows 32i + tid/8, k-blocks 4c..4c+3 (read after the stage-0 barrier)
        UNROLL for (int i = 0; i < 4; ++i) {
          float* d = sm.sxs + (32 * i + (tid >> 3)) * SXS + 4 * c;
          d[0] = __uint_as_float(scv[i].x); d[1] = __uint_as_float(scv[i].y); d[2] = __uint_as_float(scv[i].z); d[3] = __uint_as_float(scv[i].w);
        }
      }
      auto st1 = [&](const int kb, const int b) __attribute__((always_inline)) {
        uint8_t* sb = sm.stg[kb & 1];
        __builtin_amdgcn_sched_barrier(0);   // keep this stage's x LDS stores out of the previous stage's MFMA block
        UNROLL for (int i = 0; i < NLI; ++i) *reinterpret_cast<wu4*>(sb + xlo[i]) = xb[b][i];
        {
          const int nbuf = b ^ 1, kn = kb + 1 < NKB1 ? kb + 1 : NKB1 - 1;
          UNROLL for (int i = 0; i < NLI; ++i) xb[nbuf][i] = wld4(rx, vxi[i], kn * 128);
          UNROLL for (int i = 0; i < 6; ++i) wb[nbuf][i] = wld4<2>(rw1, vw1, kn * W1_KB * 16 + i * 1024);
        }
        lds_sync();
        const float sw0 = sm.sw1[rb0 * NKB1 + kb], swu = sm.sw1[rb1 * NKB1 + kb], sw2v = sm.sw1[rb2 * NKB1 + kb];
        long wa[3][4];
        UNROLL for (int t = 0; t < 3; ++t) {
          wa[t][0] = as_long(wb[b][2 * t].x, wb[b][2 * t].y);
          wa[t][1] = as_long(wb[b][2 * t].z, wb[b][2 * t].w);
          wa[t][2] = as_long(wb[b][2 * t + 1].x, wb[b][2 * t + 1].y);
          wa[t][3] = as_long(wb[b][2 * t + 1].z, wb[b][2 * t + 1].w);
        }
        UNROLL for (int g0 = 0; g0 < NG; g0 += GC) {
          long bb[GC][4];
          float scx[GC];
          UNROLL for (int gi = 0; gi < GC; ++gi) {
            if (g0 + gi >= NG) continue;
            const uint8_t* bp = sb + ((g0 + gi) * 16 + j) * XROW + q * 32;
            const wu4 b0 = *reinterpret_cast<const wu4*>(bp);
            const wu4 b1 = *reinterpret_cast<const wu4*>(bp + 16);
            scx[gi] = sm.sxs[((g0 + gi) * 16 + j) * SXS + kb];
            bb[gi][0] = as_long(b0.x, b0.y); bb[gi][1] = as_long(b0.z, b0.w);
            bb[gi][2] = as_long(b1.x, b1.y); bb[gi][3] = as_long(b1.z, b1.w);
          }
          wf4 tmp[3][GC];
          UNROLL for (int gi = 0; gi < GC; ++gi)
            UNROLL for (int t = 0; t < 3; ++t) if (g0 + gi < NG) tmp[t][gi] = wf4{0.f, 0.f, 0.f, 0.f};
          UNROLL for (int k = 0; k < 4; ++k)
            UNROLL for (int gi = 0; gi < GC; ++gi)
              UNROLL for (int t = 0; t < 3; ++t)
                if (g0 + gi < NG) tmp[t][gi] = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(wa[t][k], bb[gi][k], tmp[t][gi], 0, 0, 0);
          UNROLL for (int gi = 0; gi < GC; ++gi) {
            if (g0 + gi >= NG) continue;
            acc[0][g0 + gi] += tmp[0][gi] * (scx[gi] * sw0);
            acc[1][g0 + gi] += tmp[1][gi] * (scx[gi] * swu);
            acc[2][g0 + gi] += tmp[2][gi] * (scx[gi] * sw2v);
          }
        }
      };
      st1(0, 0); st1(1, 1); st1(2, 0); st1(3, 1);
      for (int kb0 = 4; kb0 < NKB1; kb0 += 2) {
        UNROLL for (int b = 0; b < 2; ++b) st1(kb0 + b, b);
      }
      {   // act = silu(gate)*up -> fp8, one scale per (row, this CTA's 96 features): wave amax -> LDS -> CTA amax
        float* wam = reinterpret_cast<float*>(&sm.stg[0][0]);   // [4][WRC]; stg[0] last read in stage NKB1-2
        UNROLL for (int g = 0; g < NG; ++g) {
          const wf4 gt = acc[0][g], up = acc[1][g], t2 = acc[2][g];
          wf4 u2;
          UNROLL for (int r = 0; r < 4; ++r) u2[r] = __shfl_xor(t2[r], 32);
          float mx = 0.f;
          UNROLL for (int r = 0; r < 4; ++r) {
            acc[0][g][r] = silu_mul(gt[r], up[r]);
            acc[2][g][r] = q < 2 ? silu_mul(t2[r], u2[r]) : 0.f;
            mx = fmaxf(mx, fmaxf(fabsf(acc[0][g][r]), fabsf(acc[2][g][r])));
          }
          mx = fmaxf(mx, __shfl_xor(mx, 16));
          mx = fmaxf(mx, __shfl_xor(mx, 32));
          if (q == 0) wam[w * WRC + g * 16 + j] = mx;
        }
        lds_sync();
        const rsrc_t rsa = mkrsn(a.acts + (size_t)e * MAXROWS * S::NCTA, 0x7fffffff);
        const int pq0 = aperm(fq), pq2 = aperm(f2);
        UNROLL for (int g = 0; g < NG; ++g) {
          const int lr = g * 16 + j;
          if (g < ng && lr < nrow) {
            const float mx = fmaxf(fmaxf(wam[lr], wam[WRC + lr]), fmaxf(wam[2 * WRC + lr], wam[3 * WRC + lr]));
            const float inv = mx > 0.f ? 240.f / mx : 0.f;
            const wf4 v0 = acc[0][g] * inv, v2 = acc[2][g] * inv;
            __builtin_amdgcn_raw_buffer_store_b32(pack4_fp8(v0[0], v0[1], v0[2], v0[3]), rab, (pb + lr) * INTER + pq0, 0, 0);
            if (q < 2) __builtin_amdgcn_raw_buffer_store_b32(pack4_fp8(v2[0], v2[1], v2[2], v2[3]), rab, (pb + lr) * INTER + pq2, 0, 0);
            if (w == 0 && q == 0) __builtin_amdgcn_raw_buffer_store_b32(__float_as_uint(mx > 0.f ? mx * (1.f / 240.f) : 1.f), rsa, ((pb + lr) * S::NCTA + s) * 4, 0, 0);
          }
        }
      }
      if (pb + WRC >= R) {   // GEMM2 prologue w2 k-step issued AFTER the act stores: the join waits only for the stores
        __builtin_amdgcn_sched_barrier(0);
        UNROLL for (int t = 0; t < 4; ++t) wc[0][t] = wld4<2>(rw2, vw2, t * 1024);
        __builtin_amdgcn_sched_barrier(0);
      }
    };
    if (ng <= 1) g1pass(IC<1>{});
    else if (ng <= 2) g1pass(IC<2>{});
    else if (ng <= 3) g1pass(IC<3>{});
    else if (ng <= 4) g1pass(IC<4>{});
    else if (ng == 5) g1pass(IC<5>{});
    else if (ng <= 6) g1pass(IC<6>{});
    else if (ng == 7) g1pass(IC<7>{});
    else g1pass(IC<8>{});
    if (pb + WRC < R) lds_sync();
  }
}

// after ws_g1: wait for the act stores (the 4 w2 prologue loads issued after them may stay in flight), count on the
// expert's XCD-local join counter (target tgt * NCTA, see g2_wait_join)
__device__ __forceinline__ void g1_arrive(unsigned* cnt1_e, int R) {
  if (R > 0) asm volatile("s_waitcnt vmcnt(4)" ::: "memory");
  else xcd_release();
  __syncthreads();
  if (threadIdx.x == 0) __hip_atomic_fetch_add(cnt1_e, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
