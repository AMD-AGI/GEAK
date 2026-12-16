// dispatch.h -- P2P dispatch of one token's fp8 row + 1x128 scales + routing meta into the owners' receive slots.
// What: after route_topk_quant, push the fp8 row and its H/128 scales to every rank in the token's dest mask
//   (dest order rotated by rank + token to spread xGMI links), write the meta row (TOPK ids, TOPK weights) to EVERY
//   rank, wait for the store acks, then raise the per-(src rank, token) dispatch flag of every rank := tgt.
// Params: H, NE, TOPK (<= 8), WS (ranks), MAXT (max tokens per rank, <= 256), NTH (>= 16 * WS).
// Layout (per rank, all in the peer-visible uncached heap, slot = (par * WS + src) * MAXT + t):
//   recv_x [2][WS][MAXT][H] fp8 | recv_s [2][WS][MAXT][H/128] f32 | meta [2][WS][MAXT][16] i32
//   (ids at [0, TOPK), fp32 weight bits at [8, 8 + TOPK), rest -1) | dflag [WS][MAXT] i32 (epoch tags).
//   Parity par = epoch & 1 double-buffers the slots, so launch i+1 may dispatch while a slow peer still reads launch i.
// Preconditions: every pointer in DispatchPeers is a peer mapping of the same symmetric-heap offset (index = rank);
//   x rows 16 B aligned; block b handles token b of this rank (b < M <= MAXT).
// Source: moe_ep8_1L mega_moe.hip lines 1283-1284, 1321-1341 (FPP pointer preload from the EP4 port, FPP=1 there).
// Measured in: moe_ep8_1L (WS 8) and moe_ep4_1L_port (WS 4).
#pragma once
#include "route_quant.h"
#include "../common/xgmi_sync.h"

template <int WS>
struct DispatchPeers { uint8_t* recv_x[WS]; float* recv_s[WS]; int* meta[WS]; int* dflag[WS]; };

// row code used by row lists / combine: source rank, token, top-k slot
__device__ __forceinline__ int row_code(int src, int t, int k) { return (src << 16) | (t << 3) | k; }
__device__ __forceinline__ int code_src(int c) { return c >> 16; }
__device__ __forceinline__ int code_tok(int c) { return (c >> 3) & 255; }
__device__ __forceinline__ int code_k(int c) { return c & 7; }

template <int H, int NE, int TOPK, int WS, int MAXT, int NTH>
__device__ __forceinline__ void dispatch_push(const DispatchPeers<WS>& p, int rank, int b, unsigned par, unsigned tgt,
                                              const RouteSmem<NE, TOPK>& sm, const uint4 (&q)[RouteQ<H, NTH>::NCH],
                                              const float (&scale)[RouteQ<H, NTH>::NCH]) {
  static_assert(NTH >= 16 * WS && MAXT <= 256 && TOPK <= 8, "shape");
  constexpr int NCH = RouteQ<H, NTH>::NCH;
  const int tid = threadIdx.x;
  // peer meta/flag pointers loaded before the row pushes (a pointer load after them would wait for every store ack)
  int* mptr = p.meta[min(tid >> 4, WS - 1)];
  int* fptr = p.dflag[tid % WS];
  asm volatile("" : "+v"(mptr), "+v"(fptr));
  const int mask = sm.mask;
  const size_t slot = ((size_t)par * WS + rank) * MAXT + b;
  for (int d0 = 0; d0 < WS; d0++) {
    const int d = (d0 + rank + b) % WS;   // spread dest ranks over the links
    if (mask & (1 << d)) {
      UNROLL for (int u = 0; u < NCH; ++u) {
        const int c = tid + NTH * u;
        if (c < H / 16) {
          *(uint4*)(p.recv_x[d] + slot * H + 16 * c) = q[u];
          if ((c & 7) == 0) p.recv_s[d][slot * (H / 128) + (c >> 3)] = scale[u];
        }
      }
    }
  }
  if (tid < 16 * WS) {
    const int wi = tid & 15;
    mptr[slot * 16 + wi] = wi < TOPK ? sm.ids[wi] : (wi >= 8 && wi - 8 < TOPK ? __float_as_int(sm.w[wi - 8]) : -1);
  }
  xcd_release();
  __syncthreads();
  if (tid < WS) st_sys(fptr + rank * MAXT + b, (int)tgt);
}
