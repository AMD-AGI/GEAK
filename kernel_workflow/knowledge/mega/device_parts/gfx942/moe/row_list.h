// row_list.h -- receive side of dispatch: wait for all dispatch flags, build per-expert row lists of EPL local experts.
// What: one "leader" block per expert group (e.g. per XCD) polls the WS*M dflags (system scope, block vote, s_sleep),
//   loads all meta rows (sc0|sc1 buffer loads, all 16 loads of a thread in flight), finds the entries routed to its EPL
//   experts, does a block-wide packed exclusive scan (2 counts per int) and writes, per expert le0+q:
//   list[(le0+q)*MAXROWS + i] = row_code(src, t, k), lw[...] = routing weight, cnt[le0+q] = rows.
//   Then publishes xflag := tgt (agent scope).  Consumers on the SAME XCD: xcd_wait_ge(xflag, tgt), then read cnt/list.
//   Row order inside a list: ascending (src rank, token).
// Params: EPL (experts per leader, 1..8; EP8 used 2, EP4 4), WS, MAXT, MAXROWS (list capacity per expert), NTH.
// Preconditions: dispatch.h layout; 1 <= M; WS * M <= 4 * NTH; rows per expert < 65536; sc = __shared__ int[8 * ((EPL+1)/2)].
// Source: moe_ep4_1L_port mega_moe.hip lines 1590-1681 (LHL=1 meta loads; EP8 = same algorithm for 2 experts,
//   moe_ep8_1L lines 1527-1607 with plain meta loads).
// Measured in: moe_ep8_1L (EPL 2, WS 8) and moe_ep4_1L_port (EPL 4, WS 4).
#pragma once
#include "dispatch.h"

template <int EPL, int WS, int MAXT, int MAXROWS, int NTH, int SLEEP = 3>
__device__ __forceinline__ void build_row_lists(const int* dflag_mine, const int* meta_mine, unsigned par, int M,
                                                int ge0 /* global id of expert le0 */, int le0, unsigned tgt,
                                                int* list, float* lw, int* cnt, int* sc, unsigned* xflag) {
  static_assert(EPL >= 1 && EPL <= 8 && NTH <= 512, "shape");
  constexpr int NP = (EPL + 1) / 2;
  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
  peer_wait_all<NTH, SLEEP>(WS * M, tgt, [&](int i) { const int s = i / M; return dflag_mine + s * MAXT + (i - s * M); });
  __syncthreads();
  const int* mt = meta_mine + (size_t)par * WS * MAXT * 16;
  const int P = WS * M;
  int kk[EPL][4], cc[EPL];
  float wv[EPL][4];
  UNROLL for (int q = 0; q < EPL; q++) cc[q] = 0;
  wu4 mld[4][4];
  {   // all 16 meta loads of a thread issued up front (clamped), one round trip
    const rsrc_t rmt = mkrsn(mt, WS * MAXT * 64);
    UNROLL for (int u = 0; u < 4; u++) {
      const int p = min(tid * 4 + u, P - 1), s = p / M, t = p - s * M;
      UNROLL for (int c = 0; c < 4; c++) mld[u][c] = wld4<0x11>(rmt, (s * MAXT + t) * 64, 16 * c);
    }
  }
  UNROLL for (int u = 0; u < 4; u++) {
    UNROLL for (int q = 0; q < EPL; q++) { kk[q][u] = -1; wv[q][u] = 0.f; }
    if (tid * 4 + u < P) {
      const int idv[8] = {(int)mld[u][0].x, (int)mld[u][0].y, (int)mld[u][0].z, (int)mld[u][0].w,
                          (int)mld[u][1].x, (int)mld[u][1].y, (int)mld[u][1].z, (int)mld[u][1].w};
      const unsigned wvv[8] = {mld[u][2].x, mld[u][2].y, mld[u][2].z, mld[u][2].w, mld[u][3].x, mld[u][3].y, mld[u][3].z, mld[u][3].w};
      UNROLL for (int k = 0; k < 8; k++) {
        const int l = idv[k] - ge0;
        UNROLL for (int q = 0; q < EPL; q++)
          if (l == q) { kk[q][u] = k; wv[q][u] = __uint_as_float(wvv[k]); }
      }
    }
    UNROLL for (int q = 0; q < EPL; q++) cc[q] += kk[q][u] >= 0;
  }
  // block exclusive scans of the EPL counts, packed in pairs (wave shuffle scan + one barrier)
  int v[NP], wi[NP];
  UNROLL for (int pp = 0; pp < NP; pp++) { v[pp] = cc[2 * pp] | ((2 * pp + 1 < EPL ? cc[2 * pp + 1] : 0) << 16); wi[pp] = v[pp]; }
  UNROLL for (int o = 1; o < 64; o <<= 1) {
    UNROLL for (int pp = 0; pp < NP; pp++) { const int x = __shfl_up(wi[pp], o); if (lane >= o) wi[pp] += x; }
  }
  if (lane == 63) {
    UNROLL for (int pp = 0; pp < NP; pp++) sc[8 * pp + wave] = wi[pp];
  }
  __syncthreads();
  int inc[NP], oo[EPL];
  UNROLL for (int pp = 0; pp < NP; pp++) {
    int pre = 0;
    UNROLL for (int w2 = 0; w2 < NTH / 64; ++w2) pre += w2 < wave ? sc[8 * pp + w2] : 0;
    inc[pp] = wi[pp] + pre;
    const int ex = inc[pp] - v[pp];
    oo[2 * pp] = ex & 0xffff;
    if (2 * pp + 1 < EPL) oo[2 * pp + 1] = ex >> 16;
  }
  UNROLL for (int u = 0; u < 4; u++) {
    const int p = tid * 4 + u, s = p / M, t = p - s * M;
    UNROLL for (int q = 0; q < EPL; q++) {
      if (kk[q][u] >= 0) {
        list[(le0 + q) * MAXROWS + oo[q]] = row_code(s, t, kk[q][u]);
        lw[(le0 + q) * MAXROWS + oo[q]] = wv[q][u];
        oo[q]++;
      }
    }
  }
  if (tid == NTH - 1) {
    UNROLL for (int q = 0; q < EPL; q++) cnt[le0 + q] = (q & 1) ? (inc[q >> 1] >> 16) : (inc[q >> 1] & 0xffff);
  }
  xcd_flag_set(xflag, tgt);
}
