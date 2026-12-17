// gemm2_push.h -- fp8 GEMM2 (act x w2^T) + weighted int8 P2P push into the token owner's combine slot.
// What: CTA s of expert e owns output features [256s, 256s+256) and all R rows (passes of <= 128 rows).  fp8 MFMA
//   16x16x32, 64-wide k-steps, act k-step in LDS (double buffer), act/w2 ring 1 k-step ahead; the fp32 acc is
//   rescaled in place at every act-block (96) / w2-block (128) boundary (period 6 k-steps); final scale = last w2
//   block * last act block * routing weight.  Epilogue: tile -> bf16 in LDS (64 rows per half) -> per (row, 16
//   features) int8 + f32 scale (amax/127) stored into comb[src][par][t][k] (rows rotated per CTA).
//   g2_publish: the expert's LAST CTA raises cflag[src][t*TOPK + k] := tgt for each row (system scope).
// Params: MoeGemmShape (gemm1_silu.h); 256 threads.
// Layouts: w2 shuffled once on host (tests/moe_ref.h shuffle_w2): byte [e][s][ks][w][t][q][i][h][bb] =
//   W2[e][256s + 64w + 16t + i][64ks + 32h + 8q + bb], W2 [E][H][INTER].  Per rank, peer-visible uncached heap:
//   comb [2][MAXT][TOPK] slots of 2*H B = int8[H] + f32[H/16]; cflag [MAXT][TOPK] i32.  a.comb/cflag[r]: rank r's.
// Caller: g2_wait_join(cnt1_e, tgt); wc = w2 k-step 0 from ws_g1 of the same expert, else reload = true (EP4
//   interleaved schedule); g2_publish after.
// Source: moe_ep8_1L mega_moe.hip 810-1228 (default build: G2F8 WNB2=2 G2T G2N56 EPI_LDS EPIC ROTP CQ8 CQG=16; bf16
//   GEMM2 path and dev knobs removed), 1769-1800; reload from moe_ep4_1L_port line 816/832.
// Measured in: moe_ep8_1L (H 4096, INTER 1536, WS 8) and moe_ep4_1L_port (WS 4).
#pragma once
#include "gemm1_silu.h"

template <class S>
__device__ __forceinline__ void g2_wait_join(unsigned* cnt1_e, unsigned tgt) {
  if (threadIdx.x == 0) { while (ld_agent(cnt1_e) < tgt * (unsigned)S::NCTA) __builtin_amdgcn_s_sleep(3); }
  __syncthreads();
  asm volatile("buffer_inv sc0" ::: "memory");
}

template <class S>
__device__ __forceinline__ void ws_g2(const MoeGemmBufs<S>& a, MoeGemmSmem<S>& sm, const int e, const int s, const int R,
                                      const unsigned par, wu4 (&wc)[2][4], const bool reload = false) {
  constexpr int NKS2 = S::NKS2, H = S::H, INTER = S::INTER, MAXROWS = S::MAXROWS, NCTA = S::NCTA, NWB2 = S::NWB2;
  constexpr int W2_KS = 4 * 4 * 64, AKS = 64, SAT = NCTA + 1;
  const int tid = threadIdx.x, lane = tid & 63, w = tid >> 6, j = lane & 15, q = lane >> 4;
  const rsrc_t rw2 = mkrsn(a.w2 + (size_t)(e * NCTA + s) * S::W2_CTA, 0x7fffffff);
  const int vw2 = (w * 4 * 64 + lane) * 16;
  const int nb0 = 256 * s + 64 * w;
  const int nblk = nb0 >> 7;
  const rsrc_t ra = mkrsn(a.act + (size_t)e * MAXROWS * INTER, R * INTER);
  float* sat = sm.sxs;   // [row][SAT]: act scale ratios s[b-1]/s[b] (b = 1..NCTA-1; [0] = 1), [NCTA] = s[NCTA-1]
  for (int pb = 0; pb < R; pb += WRC) {
    const int nrow = min(WRC, R - pb), ng = (nrow + 15) >> 4;
    if (pb > 0 || reload) {
      UNROLL for (int t = 0; t < 4; ++t) wc[0][t] = wld4<2>(rw2, vw2, t * 1024);
    }
    auto g2pass = [&](auto ngc) __attribute__((always_inline)) {
      constexpr int NG = decltype(ngc)::value;
      const int ngx = NG == 8 ? ng : NG;
      constexpr int NLI = (NG * 16 + 63) / 64;   // act chunks (64 rows each) this pass needs
      int vai[4], alo[4];
      UNROLL for (int i = 0; i < 4; ++i) {   // 4 lanes x 16 B per row (64 B k-step), 64 rows per chunk
        const int ri = 64 * i + (tid >> 2), c = tid & 3;
        vai[i] = ri < nrow ? (pb + ri) * INTER + 16 * c : R * INTER;
        alo[i] = ri * XROW + 16 * c;
      }
      wu4 ab[2][4];
      UNROLL for (int i = 0; i < NLI; ++i) ab[0][i] = wld4(ra, vai[i], 0);
      wf4 acc[4][8];
      UNROLL for (int t = 0; t < 4; ++t)
        UNROLL for (int g = 0; g < 8; ++g) acc[t][g] = wf4{0.f, 0.f, 0.f, 0.f};
      if (tid < WRC) {   // act scale ratio table of the pass (visible after the first k-step barrier)
        const rsrc_t rsa = mkrsn(a.acts + (size_t)e * MAXROWS * NCTA, R * NCTA * 4);
        const int vs = tid < nrow ? (pb + tid) * NCTA * 4 : R * NCTA * 4;
        float sv[NCTA];
        UNROLL for (int i = 0; i < NCTA / 4; ++i) {
          const wu4 u = wld4(rsa, vs, 16 * i);
          sv[4 * i] = __uint_as_float(u.x); sv[4 * i + 1] = __uint_as_float(u.y); sv[4 * i + 2] = __uint_as_float(u.z); sv[4 * i + 3] = __uint_as_float(u.w);
        }
        const bool ok = tid < nrow;
        float* d = sat + tid * SAT;
        d[0] = 1.f;
        UNROLL for (int i = 1; i < NCTA; ++i) d[i] = ok ? sv[i - 1] * __builtin_amdgcn_rcpf(sv[i]) : 1.f;
        d[NCTA] = ok ? sv[NCTA - 1] : 0.f;
      }
      auto st2 = [&](const int ks, const int b, auto phc) __attribute__((always_inline)) {
        constexpr int PH = decltype(phc)::value;   // ks mod 6 (chunk phase 2PH, 2PH+1 of the 12-chunk act/w2 block pattern)
        uint8_t* sb = sm.stg[b & 1];
        UNROLL for (int i = 0; i < NLI; ++i) *reinterpret_cast<wu4*>(sb + alo[i]) = ab[b][i];
        {
          const int nbuf = b ^ 1, kn = ks + 1 < NKS2 ? ks + 1 : NKS2 - 1;
          UNROLL for (int i = 0; i < NLI; ++i) ab[nbuf][i] = wld4(ra, vai[i], kn * AKS);
          UNROLL for (int t = 0; t < 4; ++t) wc[nbuf][t] = wld4<2>(rw2, vw2, kn * W2_KS * 16 + t * 1024);
        }
        lds_sync();
        wu4 bq[8];
        UNROLL for (int g = 0; g < NG; ++g) bq[g] = *reinterpret_cast<const wu4*>(sb + (g * 16 + j) * XROW + 16 * q);
        auto half = [&](auto hc) __attribute__((always_inline)) {
          constexpr int HH = decltype(hc)::value, CP = 2 * PH + HH;
          if constexpr (CP % 3 == 0 || CP % 4 == 0) {   // segment boundary at chunk c = 2 ks + HH: acc *= S_old / S_new
            const int c = 2 * ks + HH;
            const float wr = (CP % 4 == 0) ? sm.sw2r[nblk * NWB2 + (c >> 2)] : 1.f;
            UNROLL for (int g = 0; g < NG; ++g) {
              const float r = (CP % 3 == 0) ? wr * sat[(g * 16 + j) * SAT + c / 3] : wr;
              UNROLL for (int t = 0; t < 4; ++t) acc[t][g] *= r;
            }
          }
          UNROLL for (int g = 0; g < NG; ++g) {
            const long bv = HH ? as_long(bq[g].z, bq[g].w) : as_long(bq[g].x, bq[g].y);
            UNROLL for (int t = 0; t < 4; ++t) {
              const long av = HH ? as_long(wc[b][t].z, wc[b][t].w) : as_long(wc[b][t].x, wc[b][t].y);
              acc[t][g] = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(av, bv, acc[t][g], 0, 0, 0);
            }
          }
        };
        half(IC<0>{});
        half(IC<1>{});
      };
      for (int ks0 = 0; ks0 < NKS2; ks0 += 6) {   // 6 k-steps = 12 chunks = one act-block (3) x w2-block (4) period
        st2(ks0, 0, IC<0>{}); st2(ks0 + 1, 1, IC<1>{}); st2(ks0 + 2, 0, IC<2>{});
        st2(ks0 + 3, 1, IC<3>{}); st2(ks0 + 4, 0, IC<4>{}); st2(ks0 + 5, 1, IC<5>{});
      }
      const float esc = sm.sw2[nblk * NWB2 + NWB2 - 1];
      // epilogue: weighted bf16 tile -> LDS (64 rows x 256 features per half), then int8 rows pushed into the owner's
      // slot.  Row codes / weights / destinations staged in LDS first, so the push loop has no global loads (a vmcnt
      // wait for a load issued after remote stores would drain every earlier store's xGMI ack).
      constexpr int OROW = 528;
      uint8_t* ob = &sm.stg[0][0];
      const int s256 = 256 * s;
      for (int i = tid; i < nrow; i += GNTH) {
        const int code = a.list[e * MAXROWS + pb + i];
        sm.s_code[i] = code;
        sm.s_lw[i] = a.lw[e * MAXROWS + pb + i] * sat[i * SAT + NCTA];
        sm.s_dst[i] = (unsigned long long)(a.comb[code_src(code)] + (((size_t)par * S::MAXT + code_tok(code)) * S::TOPK + code_k(code)) * 2 * H);
      }
      if (tid < S::NSRC) sm.s_cfl[tid] = (unsigned long long)a.cflag[tid];
      lds_sync();
      UNROLL for (int gh = 0; gh < 8; gh += 4) {
        if (gh * 16 < nrow) {
          UNROLL for (int gg = 0; gg < 4; ++gg) {
            const int g = gh + gg;
            if (g < ngx) {
              const int lr = g * 16 + j;
              const float wt = lr < nrow ? sm.s_lw[lr] * esc : 0.f;
              UNROLL for (int t = 0; t < 4; ++t) {
                const wf4 v = acc[t][g] * wt;
                *reinterpret_cast<uint2*>(ob + (gg * 16 + j) * OROW + (64 * w + 16 * t + 4 * q) * 2) =
                    make_uint2(bf16_pack(v[0], v[1]), bf16_pack(v[2], v[3]));
              }
            }
          }
          lds_sync();
          const int nr = min(64, nrow - gh * 16);
          const int rot = (s * nr) / NCTA;   // CTAs of an expert start at different rows (spread dest ranks)
          for (int i = tid; i < nr * 16; i += GNTH) {
            int r = (i >> 4) + rot; r = r >= nr ? r - nr : r;
            const int c = i & 15;   // features 16c .. 16c+15 of this CTA's 256-slice
            const uint4 p0 = *reinterpret_cast<const uint4*>(ob + r * OROW + c * 32);
            const uint4 p1 = *reinterpret_cast<const uint4*>(ob + r * OROW + c * 32 + 16);
            const unsigned pw[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
            float f[16];
            float am = 0.f;
            UNROLL for (int u = 0; u < 8; ++u) {
              f[2 * u] = __uint_as_float(pw[u] << 16); f[2 * u + 1] = __uint_as_float(pw[u] & 0xffff0000u);
              am = fmaxf(am, fmaxf(fabsf(f[2 * u]), fabsf(f[2 * u + 1])));
            }
            const float inv = am > 0.f ? 127.f / am : 0.f;
            unsigned qw[4];
            UNROLL for (int u = 0; u < 4; ++u) {
              unsigned wd = 0;
              UNROLL for (int v = 0; v < 4; ++v) wd |= ((unsigned)(int)__builtin_rintf(f[4 * u + v] * inv) & 0xffu) << (8 * v);
              qw[u] = wd;
            }
#ifdef __HIP_DEVICE_COMPILE__
            uint8_t* sb8 = (uint8_t*)sm.s_dst[gh * 16 + r];   // slot base
            *(__attribute__((address_space(1))) v4u*)(unsigned long long)(sb8 + s256 + 16 * c) = v4u{qw[0], qw[1], qw[2], qw[3]};
            *(__attribute__((address_space(1))) float*)(unsigned long long)(sb8 + H + 4 * ((s256 >> 4) + c)) = am * (1.f / 127.f);
#endif
          }
          lds_sync();
        }
      }
    };
    if (ng == 1) g2pass(IC<1>{});
    else if (ng == 2) g2pass(IC<2>{});
    else if (ng == 3) g2pass(IC<3>{});
    else if (ng == 4) g2pass(IC<4>{});
    else if (ng == 5) g2pass(IC<5>{});
    else if (ng == 6) g2pass(IC<6>{});
    else g2pass(IC<8>{});
    if (pb + WRC < R) lds_sync();
  }
}

// after ws_g2: wait for this CTA's pushes, count on cnt2_e; the expert's last CTA raises the per-(token,k) flags
template <class S>
__device__ __forceinline__ void g2_publish(const MoeGemmBufs<S>& a, MoeGemmSmem<S>& sm, int e, int R, unsigned tgt, unsigned* cnt2_e) {
  xcd_release();
  __syncthreads();
  if (threadIdx.x == 0)
    sm.s_last = (__hip_atomic_fetch_add(cnt2_e, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u == tgt * (unsigned)S::NCTA);
  __syncthreads();
  if (!sm.s_last) return;
  for (int i = threadIdx.x; i < R; i += GNTH) {
    const int code = R <= WRC ? sm.s_code[i] : a.list[e * S::MAXROWS + i];   // single pass: codes still in LDS
    int* cf = R <= WRC ? (int*)sm.s_cfl[code_src(code)] : a.cflag[code_src(code)];
    st_sys(cf + code_tok(code) * S::TOPK + code_k(code), (int)tgt);
  }
}
