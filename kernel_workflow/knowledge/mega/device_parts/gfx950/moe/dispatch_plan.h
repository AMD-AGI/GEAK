// dispatch_plan.h -- the destination side of the MoE EP dispatch: the expert plan built locally from every source's
// pushed routes (dispatch_push.h route_push), in a deterministic row order that any consumer CTA can rebuild for the
// one m-tile it claimed, so its GEMM starts before the owner's whole plan is out.
// What:
//   * local_plan (owner CTA): waits ROUTES_DONE[slot][src] for every source, then
//     - entry order: entry e = src * MTPR*K + route, routes of local experts only; a route's row within its expert is
//       the number of earlier entries routed to that expert (per-wave counts by ballot, per-(round, wave) totals in
//       LDS, one exclusive scan per expert) -- deterministic, no atomics in the order;
//     - per expert: rows padded to TILE_M, row bases by a wave scan, tile metadata (expert id, row base, valid rows),
//       expert_tile_end, num_valid, max_expert_tiles;
//     - srcmap[row] = (src * MTPR + token) | (k_slot << 24) and the route's weight bits at its row;
//     then an agent release and plan_ready[ready_index] := ready_value (system scope).
//   * early_tile_plan (any CTA, all threads): waits for the same routes, histograms the local experts with LDS
//     atomics (16-byte route loads), finds the expert and tile of its claimed m-tile and writes that tile's srcmap rows
//     in the same entry order into an LDS tile record: [0, TILE_M) srcmap (pad NPES*MTPR), [32] local expert (-1:
//     none), [33] valid rows, [34] m-tiles this call, [35] source mask of its rows.
//   * early_tile_rows_wait: each valid row of the record waits for PROWS_DONE of the producer that pushed it (the
//     producer is a function of (token, source): dispatch_push.h unit mapping).
// LDS: local_plan needs 1 KB + 4 * rounds * 4 * 64 bytes at lds (rounds = ceil(NPES*MTPR*K / 256)); early_tile_plan
//   needs 512 bytes of scratch and a 36-word tile record.
// Preconditions: 256 threads; EPR <= 64; TILE_M <= 32; NPES*MTPR*K <= 256 * 32 (decode sizes) and % 4 == 0;
//   ceil(NPES*MTPR*K / 1024) * 4 <= 63; routes / flags / token rows in uncached memory (acquires are then
//   workgroup-scope, as in the source; cached memory needs system acquires); outputs are local buffers.
// Source: moe_ep4_1L (MegaMoE EP4 one-launch kernel, AITER FlyDSL, kernels/mega_moe/dispatch.py emit_local_plan lines
//   517-735 with lds_base and det_order, emit_early_tile_plan lines 738-886; per-row wait mega_moe_stage1.py lines
//   808-824), re-expressed in HIP. The FlyDSL kernel ran on card.
// Verified in: that kernel, MegaMoE EP4 (top-6 of 256 experts, 64 local experts, 64 tokens/rank), 1 launch, 1.35x at 64
//   tokens/rank, MI355X 12-10; these headers in test_dispatch_plan.hip (4 GPUs: plan and every early tile record
//   equal a host model).
#pragma once
#include "dispatch_push.h"

__device__ __forceinline__ int wave_incl_scan(int v) {
  const int lane = threadIdx.x & 63;
#pragma unroll
  for (int d = 1; d < 64; d <<= 1) {
    const int o = __shfl_up(v, d);
    if (lane >= d) v += o;
  }
  return v;
}
__device__ __forceinline__ int wave_max(int v) {
#pragma unroll
  for (int d = 1; d < 64; d <<= 1) v = max(v, __shfl_xor(v, d));
  return v;
}
__device__ __forceinline__ int wave_or(int v) {
#pragma unroll
  for (int d = 1; d < 64; d <<= 1) v |= __shfl_xor(v, d);
  return v;
}
__device__ __forceinline__ int readlane(int v, int l) { return __shfl(v, l); }

struct PlanOut {   // local (non-symmetric) plan buffers of this destination
  int *sorted_expert, *tile_row_base, *tile_expected, *expert_tile_end, *num_valid, *max_expert_tiles, *srcmap,
      *sweights;
};

template <int NPES, int EPR, int MTPR, int K, int TILE_M>
__device__ __forceinline__ void local_plan(int rank, const int* routes_slot, const uint32_t* routes_done, int slot,
                                           uint32_t epoch, PlanOut po, uint32_t* plan_ready, int ready_index,
                                           uint32_t ready_value, int* lds) {
  using L = RouteLayout<NPES, MTPR, K>;
  constexpr int TH = 256, NW = 4, TOTAL = NPES * L::NR, ROUNDS = (TOTAL + TH - 1) / TH;
  constexpr int NBITS = EPR <= 1 ? 1 : 32 - __builtin_clz(EPR - 1);
  static_assert(EPR <= 64 && TOTAL <= TH * 32, "one wave of experts; decode sizes");
  const int tid = threadIdx.x, lane = tid & 63, warp = tid >> 6, lo = rank * EPR;
  int* cw = lds + 256;   // [ROUNDS * NW][64]
  if (tid < NPES) spin_sys(routes_done + slot * NPES + tid, epoch);
#pragma unroll
  for (int z = 0; z < ROUNDS; ++z) cw[tid + z * TH] = 0;
  __syncthreads();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  bool kl[ROUNDS];
  int kle[ROUNDS], kpos[ROUNDS], ke[ROUNDS];
  const unsigned long long below_mask = (1ull << lane) - 1ull;
#pragma unroll
  for (int j = 0; j < ROUNDS; ++j) {
    const int e = tid + j * TH;
    const bool in = e < TOTAL;
    const int se = in ? e : 0, src = se / L::NR, route = se - src * L::NR;
    const int ntok = routes_slot[L::CNT + src], le = routes_slot[se] - lo;
    const bool loc = in && route < ntok * K && le >= 0 && le < EPR;
    const int sle = loc ? le : 0;
    unsigned long long same = __ballot(loc);
#pragma unroll
    for (int bt = 0; bt < NBITS; ++bt) {
      const bool bit = (sle >> bt) & 1;
      const unsigned long long bb = __ballot(bit);
      same &= bit ? bb : ~bb;
    }
    const unsigned long long below = same & below_mask;
    if (loc && below == 0ull) cw[(j * NW + warp) * 64 + sle] = __popcll(same);
    kl[j] = loc; kle[j] = sle; kpos[j] = __popcll(below); ke[j] = se;
  }
  __syncthreads();
  if (tid < 64) {   // expert tid: exclusive scan over (round, wave)
    int acc = 0;
    for (int i = 0; i < ROUNDS * NW; ++i) { const int v = cw[i * 64 + tid]; cw[i * 64 + tid] = acc; acc += v; }
    lds[tid] = acc;
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < ROUNDS; ++j) kpos[j] += cw[(j * NW + warp) * 64 + kle[j]];
  if (warp == 0) {   // totals -> padded row bases, tile metadata
    const bool ve = lane < EPR;
    const int total = ve ? lds[lane] : 0;
    const int ntiles = (total + TILE_M - 1) / TILE_M, padded = ntiles * TILE_M;
    const int incl = wave_incl_scan(padded), base = incl - padded;
    const int total_rows = readlane(incl, EPR - 1), maxt = wave_max(ntiles);
    if (ve) {
      lds[64 + lane] = base;
      lds[128 + lane] = total;
      po.expert_tile_end[lane] = base / TILE_M + ntiles;
    }
    if (lane == 0) { po.num_valid[0] = total_rows; po.max_expert_tiles[0] = maxt; }
  }
  vm_wait();
  __syncthreads();
  constexpr int MAXT = (NPES * MTPR + TILE_M - 1) / TILE_M;
  for (int it = tid; it < EPR * MAXT; it += TH) {
    const int le = it / MAXT, t = it - le * MAXT, base = lds[64 + le], tot = lds[128 + le], r = t * TILE_M;
    if (r < tot) {
      const int ti = (base + r) / TILE_M;
      po.sorted_expert[ti] = lo + le;
      po.tile_row_base[ti] = base + r;
      po.tile_expected[ti] = min(tot - r, TILE_M);
    }
  }
#pragma unroll
  for (int j = 0; j < ROUNDS; ++j) {
    if (kl[j]) {
      const int row = lds[64 + kle[j]] + kpos[j];
      const int src = ke[j] / L::NR, route = ke[j] - src * L::NR, token = route / K, ks = route - token * K;
      po.srcmap[row] = (src * MTPR + token) | (ks << 24);
      po.sweights[row] = routes_slot[L::WTS + ke[j]];
    }
  }
  vm_wait();
  __syncthreads();
  if (tid == 0) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    st_sys(plan_ready + ready_index, ready_value);
  }
}

enum { EARLY_EXPERT = 32, EARLY_VALID = 33, EARLY_MTILES = 34, EARLY_SRCMASK = 35 };

template <int NPES, int EPR, int MTPR, int K, int TILE_M>
__device__ __forceinline__ void early_tile_plan(int rank, const int* routes_slot, const uint32_t* routes_done, int slot,
                                                uint32_t epoch, int claimed, int n_tiles, int* scratch, int* tile) {
  using L = RouteLayout<NPES, MTPR, K>;
  constexpr int TH = 256, NW = 4, TOTAL = NPES * L::NR, NCH = TOTAL / 4, CR = (NCH + TH - 1) / TH;
  static_assert(EPR <= 64 && TILE_M <= 32 && L::NR % 4 == 0 && CR * NW <= 63, "early tile limits");
  const int tid = threadIdx.x, lane = tid & 63, warp = tid >> 6, lo = rank * EPR;
  int* hist = scratch;
  int* cw = scratch + 64;
  if (tid < 64) hist[tid] = 0;
  if (tid < TILE_M) tile[tid] = NPES * MTPR;
  if (tid == 0) tile[EARLY_SRCMASK] = 0;
  if (tid < NPES) spin_sys(routes_done + slot * NPES + tid, epoch);
  __syncthreads();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  int ksrc[CR], kr0[CR];
  bool kloc[CR][4];
  int kle[CR][4];
#pragma unroll
  for (int j = 0; j < CR; ++j) {
    const int c = tid + j * TH;
    const bool in = c < NCH;
    const int sc = in ? c : 0, src = (sc * 4) / L::NR, r0 = sc * 4 - src * L::NR;
    const int ntok = routes_slot[L::CNT + src];
    const u32x4 ids = __builtin_amdgcn_raw_buffer_load_b128(mkr(routes_slot), sc * 16, 0, 0);   // 16-byte route load
    const int idv[4] = {(int)ids[0], (int)ids[1], (int)ids[2], (int)ids[3]};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int le = idv[i] - lo;
      const bool loc = in && r0 + i < ntok * K && le >= 0 && le < EPR;
      kloc[j][i] = loc;
      kle[j][i] = loc ? le : 0;
      if (loc) atomicAdd(&hist[kle[j][i]], 1);
    }
    ksrc[j] = src; kr0[j] = r0;
  }
  vm_wait();
  __syncthreads();
  if (warp == 0) {
    const bool ve = lane < EPR;
    const int total = ve ? hist[lane] : 0;
    const int ntiles = (total + TILE_M - 1) / TILE_M;
    const int tend = wave_incl_scan(ntiles), mtiles = readlane(tend, 63), mt = claimed / n_tiles;
    const int le = readlane(wave_incl_scan(ve && tend <= mt ? 1 : 0), 63);
    const bool has = mt < mtiles;
    const int sle = has ? le : 0;
    const int le_end = readlane(tend, sle), le_tiles = readlane(ntiles, sle), le_total = readlane(total, sle);
    const int t = mt - (le_end - le_tiles), vrem = le_total - t * TILE_M;
    const int vrows = has ? min(vrem, TILE_M) : 0;
    if (lane == 0) {
      tile[EARLY_EXPERT] = has ? le : -1;
      tile[EARLY_VALID] = vrows;
      tile[EARLY_MTILES] = mtiles;
      cw[63] = t * TILE_M;
    }
  }
  __syncthreads();
  const int my_le = tile[EARLY_EXPERT], row0 = cw[63];
  int fl[CR][4], cnt[CR], scn[CR];
#pragma unroll
  for (int j = 0; j < CR; ++j) {
    cnt[j] = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) { fl[j][i] = kloc[j][i] && kle[j][i] == my_le; cnt[j] += fl[j][i]; }
    scn[j] = wave_incl_scan(cnt[j]);
    if (lane == 63) cw[j * NW + warp] = scn[j];
  }
  __syncthreads();
  int pre = 0, srcmask = 0;
#pragma unroll
  for (int j = 0; j < CR; ++j) {
    int pj = pre;
    for (int w = 0; w < NW; ++w) pj += w < warp ? cw[j * NW + w] : 0;
    int pos = pj + scn[j] - cnt[j] - row0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const bool put = fl[j][i] && pos >= 0 && pos < TILE_M;
      if (put) {
        const int route = kr0[j] + i, token = route / K, ks = route - token * K;
        tile[pos] = (ksrc[j] * MTPR + token) | (ks << 24);
        srcmask |= 1 << ksrc[j];
      }
      pos += fl[j][i];
    }
    for (int w = 0; w < NW; ++w) pre += cw[j * NW + w];
  }
  srcmask = wave_or(srcmask);
  if (lane == 0) atomicOr(&tile[EARLY_SRCMASK], srcmask);
  vm_wait();
  __syncthreads();
}

// each valid row of the tile record waits for the producer CTA that pushed it (db producers, 4 waves each)
template <int NPES, int MTPR>
__device__ __forceinline__ void early_tile_rows_wait(int rank, const int* tile, const uint32_t* prows, int slot,
                                                     uint32_t epoch, int db) {
  const int tid = threadIdx.x;
  if (tid < 32 && tid < tile[EARLY_VALID]) {
    const int enc = tile[tid] & 0xffffff, src = enc / MTPR, tok = enc - src * MTPR;
    const int unit = tok * NPES + (rank + NPES - src) % NPES, prod = (unit / 4) % db;
    spin_sys(prows + (slot * NPES + src) * 64 + prod, epoch);
  }
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  __syncthreads();
}
