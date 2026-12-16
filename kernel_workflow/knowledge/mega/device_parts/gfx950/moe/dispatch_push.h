// dispatch_push.h -- the source side of the MoE EP dispatch in a one-launch kernel, before any gate:
//   * route_push (owner CTA): this source's raw routes (top-k expert ids, weight bits, token count) to EVERY
//     destination's ROUTES slot, then ROUTES_DONE[slot][src] := epoch there. Each destination plans locally from them
//     (dispatch_plan.h); no count -> plan -> header round trip.
//   * dedup_push (producer CTAs): ONE fp8 row + E8M0 scales per (token, destination rank) that any of the token's
//     experts lives on, quantized in flight (mx_quant_row.h) into the destination's TOKROW slot at row
//     slot * (NPES*MTPR + 1) + src * MTPR + token -- exactly the low 24 bits of the route's source encoding, so a
//     consumer finds the row from the plan alone. Then PROWS_DONE[slot][src][producer] := epoch at every destination
//     (per-row readiness: a tile waits only for the producers of its rows), and the last producer of the call (a
//     counter that only rises, +DB per call) raises ROWS_DONE[slot][src] := epoch.
// Work split: unit u = token * NPES + d (u = producer_slot * NW + wave, stride DB * NW); destination
//   (d + src) % NPES, so the ranks start on different destinations.
// Layouts (int32 words, symmetric buffers, one copy per destination rank):
//   ROUTES[2 slots][RW] with RW = 2 * NPES * MTPR * K + NPES: ids [NPES][MTPR*K] | weight bits [NPES][MTPR*K] |
//   token count [NPES]; ROUTES_DONE [2][NPES]; PROWS_DONE [2][NPES][64]; ROWS_DONE [2][NPES];
//   TOKROW [2 (NPES*MTPR + 1)][HID] bytes; TOKSC [same rows][HID/128] words.
// Preconditions: K <= 64; DB <= 64 producers; producer_slot < DB; NPES * MTPR < 2^24; every peer pointer
//   from uncached symmetric memory (the source: mori heap, uncached); flags zeroed once; slot / epoch from
//   entry_ticket.h. CM: cache policy of the row stores (19 = sc0 | nt | sc1 in the source: write-through, then only an
//   agent-scope release before the flags; CM = 0 needs a system release, as the source does).
// Source: moe_ep4_1L (MegaMoE EP4 one-launch kernel, AITER FlyDSL, kernels/mega_moe/dispatch.py
//   emit_route_push lines 449-500, emit_dedup_push lines 370-446 with signal_rows and per_cta_flags; default cache
//   policies: rows 19, routes 0), re-expressed in HIP. The FlyDSL kernel ran on card.
// Verified in: that kernel, MegaMoE EP4 (top-6 of 256 experts, hidden 7168), 1 launch, 1.35x at 64 tokens/rank, MI355X
//   12-10; these headers in test_dispatch_plan.hip (4 GPUs, bit-exact rows, flags, plans).
#pragma once
#include "mx_quant_row.h"

template <int NPES, int MTPR, int K>
struct RouteLayout {
  static constexpr int NR = MTPR * K, WTS = NPES * NR, CNT = 2 * NPES * NR, RW = CNT + NPES;
};

template <int NPES, int MTPR, int K, int CM = 0>
__device__ __forceinline__ void route_push(int rank, const int* topk_ids, const int* topk_wbits, int cur_tok, int slot,
                                           uint32_t epoch, int* const* peer_routes, uint32_t* const* peer_routes_done) {
  using L = RouteLayout<NPES, MTPR, K>;
  const int tid = threadIdx.x, nth = blockDim.x;
  for (int wk = tid; wk < cur_tok * K; wk += nth) {
    const int ex = topk_ids[wk], wt = topk_wbits[wk];
#pragma unroll
    for (int d = 0; d < NPES; ++d) {
      const __amdgpu_buffer_rsrc_t r = mkr(peer_routes[d] + (size_t)slot * L::RW);
      __builtin_amdgcn_raw_buffer_store_b32((uint32_t)ex, r, (rank * L::NR + wk) * 4, 0, CM);
      __builtin_amdgcn_raw_buffer_store_b32((uint32_t)wt, r, (L::WTS + rank * L::NR + wk) * 4, 0, CM);
    }
  }
  if (tid < NPES)
    __builtin_amdgcn_raw_buffer_store_b32((uint32_t)cur_tok, mkr(peer_routes[tid] + (size_t)slot * L::RW),
                                          (L::CNT + rank) * 4, 0, CM);
  vm_wait();
  __syncthreads();
  if (tid < NPES) {
    if (CM == 0) __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
    st_sys(peer_routes_done[tid] + slot * NPES + rank, epoch);
  }
}

template <int NPES, int EPR, int MTPR, int K, int HID, int CM = 19>
__device__ __forceinline__ void dedup_push(int rank, const __bf16* x, const int* topk_ids, int cur_tok, int db,
                                           int producer_slot, int slot, uint32_t epoch, uint8_t* const* peer_tokrow,
                                           uint32_t* const* peer_toksc, uint32_t* const* peer_prows,
                                           uint32_t* rows_cnt, uint32_t* const* peer_rows_done) {
  static_assert(K <= 64, "one lane per route of a token");
  constexpr int NW = 4;   // waves per CTA (256 threads)
  const int tid = threadIdx.x, lane = tid & 63, warp = tid >> 6;
  for (int u = producer_slot * NW + warp; u < cur_tok * NPES; u += db * NW) {
    const int token = u / NPES, dest = (u - token * NPES + rank) % NPES;
    const int ge = lane < K ? topk_ids[token * K + lane] : -1;
    const bool match = ge >= 0 && ge < NPES * EPR && ge / EPR == dest;
    if (__ballot(match) != 0ull) {
      const int row = slot * (NPES * MTPR + 1) + rank * MTPR + token;
      mx_quant_copy_row<HID, CM>(x + (size_t)token * HID, peer_tokrow[dest] + (size_t)row * HID,
                                 peer_toksc[dest] + (size_t)row * (HID / 128));
    }
  }
  vm_wait();
  __syncthreads();
  if (tid == 0) {
    if (CM == 0) __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
    else __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#pragma unroll
    for (int d = 0; d < NPES; ++d) st_sys(peer_prows[d] + (slot * NPES + rank) * 64 + producer_slot, epoch);
    const uint32_t arrived = __hip_atomic_fetch_add(rows_cnt, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if ((arrived + 1) % (uint32_t)db == 0) {   // last producer of this call
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#pragma unroll
      for (int d = 0; d < NPES; ++d) st_sys(peer_rows_done[d] + slot * NPES + rank, epoch);
    }
  }
}
