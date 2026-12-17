// allreduce_tile.h -- lossless (bf16 wire, fixed rank-order fp32 sum) cross-rank all-reduce of o_proj output tiles
// inside a persistent kernel, over IPC-mapped peer buffers (namespace mkar). Result rows are bit-identical on all ranks.
// Common preconditions: every buffer below is allocated per rank with hipExtMallocWithFlags(hipDeviceMallocUncached),
//   zeroed once, exported with hipIpcGetMemHandle and opened on every peer (hipIpcOpenMemHandle); index [r] = rank r's
//   buffer as mapped in this process (own rank: local pointer). Data: 16 B non-temporal stores, then s_waitcnt
//   vmcnt(0), then a relaxed system-scope flag store; readers poll flags (relaxed, system scope) and read with
//   non-temporal loads. Epochs are per-launch, monotone and equal on all ranks; flags are never reset.
//
// (1) One-shot push (ar1_*): every producer block stores its bf16 tile into recv of EVERY rank (slot [par][src=rank]),
//     then publishes epoch E in its flag slot [src][slot] on every rank; a row consumer waits for all TP*nslots slots
//     and sums the TP sources in rank order (fp32) -> bf16. par = E & 1 double-buffers recv so a fast rank's next
//     launch never overwrites rows a peer still reads. E: device epoch, ar1_epoch(epoch) at kernel start; block 0
//     stores E back to *epoch after a grid barrier that every block passed after loading it.
//     recv[r]: [2][TP][MAXM][H] bf16; flag[r]: [TP][SLOTS] u32.
//     Source: attn30b_tp2_1L/mega_attn.hip:1492-1493,1525 (epoch), 1855-1866 (push), 1886-1896 (signal),
//     1912-1930 (wait), 1951-1956 (sum); TP 2 / H 2048 / local+peer pointers -> templates TP, H, MAXM, SLOTS.
//     Kernel: 1.36x (Qwen3-30B-A3B attention block, TP=2).
// (2) Two-shot per 64-column tile (ar2_*): after the KSO fp32 split-K o_proj partials of tile nt are written, the
//     last-arriving item (counter ocnt[nt], self-resetting) sums them to bf16; non-owner ranks push the tile to the
//     owner (rank nt % TP) inbox rs[owner][src]; the owner waits for the TP-1 peer tiles, sums in rank order, rounds
//     to bf16 and pushes the result into ag of every rank, flagging gathered tile nt; final rows wait for all H/64
//     gathered-tile flags (ar2_wait_all) and read their row from the local ag. ep: e.g. the generation returned by a
//     per-launch grid barrier (attn/grid_barrier.h bar_sync). Reuse of rs/ag across launches is safe because a
//     launch ends only after its final rows consumed every gathered tile.
//     rs[r]: [TP][MAXM][H] bf16, ag[r]: [MAXM][H] bf16, flag[r]: >= FT + (TP+1)*(H/64) u32; opart [KSO][M][H] fp32
//     (unc = true iff opart is uncached: no release/acquire fences); 256-thread blocks; last: 1 int of LDS.
//     Source: attn32b_tp4_1L/mk.hip:602-710 (mk_otile, ARTILE 1), 733-779 (mk_frow wait + ag read); AR_H 5120,
//     80 tiles, 4 ranks, MK_KSO 4 -> templates H, TP, KSO; one-shot branch (ARTILE 2) and MK_TS dropped.
//     Kernel: 1.23x (Qwen3-32B attention block, TP=4).
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace mkar {
typedef uint16_t bf16;
typedef unsigned u4v __attribute__((ext_vector_type(4)));
typedef float f4 __attribute__((ext_vector_type(4)));
union V16 { u4v u; unsigned short e[8]; };
__device__ __forceinline__ float us2f(unsigned short u) { return __uint_as_float(((unsigned)u) << 16); }
__device__ __forceinline__ unsigned short f2us(float f) {
  unsigned u = __float_as_uint(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (unsigned short)(u >> 16);
}

// ------------------------------------------------------------------ (1) one-shot push
template <int TP> struct Ar1Ptrs { bf16* recv[TP]; unsigned* flag[TP]; };

__device__ __forceinline__ unsigned ar1_epoch(const unsigned* epoch) {
  return __hip_atomic_load(epoch, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1;
}

// 8 bf16 (v) of row `row`, columns col..col+7, into slot [par][rank] of every rank's recv
template <int TP, int H, int MAXM>
__device__ __forceinline__ void ar1_push16(const Ar1Ptrs<TP>& P, int rank, int par, int row, int col, uint4 v) {
  const size_t off = ((size_t)(par * TP + rank) * MAXM + row) * H + col;
  const u4v t = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int d = 0; d < TP; d++) __builtin_nontemporal_store(t, (u4v*)(P.recv[(rank + d) % TP] + off));
}

// whole block: after its pushes, publish E in flag slot [rank][slot] of every rank (active: block had tiles)
template <int TP, int SLOTS>
__device__ __forceinline__ void ar1_signal(const Ar1Ptrs<TP>& P, int rank, int slot, unsigned E, bool active) {
  __builtin_amdgcn_s_waitcnt(0);
  __syncthreads();
  if (threadIdx.x == 0 && active) {
#pragma unroll
    for (int d = 0; d < TP; d++)
      __hip_atomic_store(P.flag[(rank + d) % TP] + rank * SLOTS + slot, E, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  }
}

// whole block: wait until slots [src][0, nslots) of this rank reached E for every src (wave 0 polls all at once)
template <int TP, int SLOTS>
__device__ __forceinline__ void ar1_wait(const unsigned* flag_local, int nslots, unsigned E) {
  if (threadIdx.x < 64) {
    for (;;) {
      bool ok = true;
#pragma unroll 8
      for (int j = threadIdx.x; j < TP * nslots; j += 64) {
        const int src = j / nslots, bb = j - src * nslots;
        ok &= __hip_atomic_load(flag_local + src * SLOTS + bb, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) >= E;
      }
      if (__all(ok)) break;
      __builtin_amdgcn_s_sleep(1);
    }
  }
  __syncthreads();
}

// all-reduced 8 values (bf16-exact fp32) of row `row`, columns c0..c0+7, from the local recv
template <int TP, int H, int MAXM>
__device__ __forceinline__ void ar1_row8(const bf16* recv_local, int par, int row, int c0, float (&y)[8]) {
  float acc[8];
#pragma unroll
  for (int e = 0; e < 8; e++) acc[e] = 0.f;
#pragma unroll
  for (int src = 0; src < TP; src++) {
    V16 v;
    v.u = __builtin_nontemporal_load((const u4v*)(recv_local + ((size_t)(par * TP + src) * MAXM + row) * H + c0));
#pragma unroll
    for (int e = 0; e < 8; e++) acc[e] += us2f(v.e[e]);
  }
#pragma unroll
  for (int e = 0; e < 8; e++) y[e] = us2f(f2us(acc[e]));
}

// ------------------------------------------------------------------ (2) two-shot per 64-column tile
template <int TP> struct Ar2Ptrs { unsigned* flag[TP]; bf16* rs[TP]; bf16* ag[TP]; };

template <int TP, int H, int MAXM, int KSO, int MB, int FT = 1536>
__device__ __forceinline__ void ar2_otile(const Ar2Ptrs<TP>& P, int rank, int M, int nt, unsigned ep,
                                          const float* opart, int* ocnt, bool unc, int* last) {
  constexpr int NP = (MB * 16 + 31) / 32, NTILE = H / 64, TF = FT, AGT = FT + TP * NTILE;
  const int tid = threadIdx.x;
  asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
  __syncthreads();
  if (tid == 0) {
    if (!unc) __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    const int prev = __hip_atomic_fetch_add(ocnt + nt, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    *last = prev == KSO - 1;
  }
  __syncthreads();
  if (!*last) return;
  if (!unc) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  if (tid == 0) ocnt[nt] = 0;
  const int c = nt * 64 + (tid & 7) * 8, r0 = tid >> 3;
  const int owner = nt % TP;
  V16 mine[NP];
#pragma unroll
  for (int p = 0; p < NP; ++p) {
    const int row = r0 + p * 32;
    if (row < M) {
      f4 lo = f4{0.f, 0.f, 0.f, 0.f}, hi = lo;
#pragma unroll
      for (int ks = 0; ks < KSO; ++ks) {
        const float* q = opart + ((size_t)ks * M + row) * H + c;
        lo += *(const f4*)q;
        hi += *(const f4*)(q + 4);
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) { mine[p].e[e] = f2us(lo[e]); mine[p].e[e + 4] = f2us(hi[e]); }
    }
  }
  if (owner != rank) {
#pragma unroll
    for (int p = 0; p < NP; ++p) {
      const int row = r0 + p * 32;
      if (row < M) __builtin_nontemporal_store(mine[p].u, (u4v*)(P.rs[owner] + ((size_t)rank * MAXM + row) * H + c));
    }
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __syncthreads();
    if (tid == 0) __hip_atomic_store(P.flag[owner] + TF + rank * NTILE + nt, ep, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    return;
  }
  if (tid < TP && tid != rank) {
    while ((int)(__hip_atomic_load(P.flag[rank] + TF + tid * NTILE + nt, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) - ep) < 0)
      __builtin_amdgcn_s_sleep(1);
  }
  __syncthreads();
#pragma unroll
  for (int p = 0; p < NP; ++p) {
    const int row = r0 + p * 32;
    if (row < M) {
      float av[8];
#pragma unroll
      for (int e = 0; e < 8; e++) av[e] = 0.f;
#pragma unroll
      for (int rr = 0; rr < TP; rr++) {
        V16 v;
        if (rr == rank) v = mine[p];
        else v.u = __builtin_nontemporal_load((const u4v*)(P.rs[rank] + ((size_t)rr * MAXM + row) * H + c));
#pragma unroll
        for (int e = 0; e < 8; e++) av[e] += us2f(v.e[e]);
      }
      V16 sb;
#pragma unroll
      for (int e = 0; e < 8; e++) sb.e[e] = f2us(av[e]);
#pragma unroll
      for (int d = 0; d < TP; d++) __builtin_nontemporal_store(sb.u, (u4v*)(P.ag[d] + (size_t)row * H + c));
    }
  }
  asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __syncthreads();
  if (tid < TP) __hip_atomic_store(P.flag[tid] + AGT + nt, ep, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

// whole block: wait for all H/64 gathered-tile flags of this rank (polled in parallel, one load latency per round)
template <int TP, int H, int FT = 1536>
__device__ __forceinline__ void ar2_wait_all(const unsigned* flag_local, unsigned ep) {
  constexpr int NF = H / 64, NPOLL = (NF + 255) / 256;
  const unsigned* fb = flag_local + FT + TP * NF;
  bool rdy[NPOLL];
#pragma unroll
  for (int i = 0; i < NPOLL; i++) rdy[i] = (int)threadIdx.x + 256 * i >= NF;
  for (;;) {
    bool all = true;
#pragma unroll
    for (int i = 0; i < NPOLL; i++) {
      if (!rdy[i]) rdy[i] = (int)(__hip_atomic_load(fb + threadIdx.x + 256 * i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) - ep) >= 0;
      all = all && rdy[i];
    }
    if (__syncthreads_and(all)) break;
    __builtin_amdgcn_s_sleep(1);
  }
}

// all-reduced 8 values (bf16-exact fp32) of row `row`, columns c0..c0+7, from the local ag (after ar2_wait_all)
template <int H>
__device__ __forceinline__ void ar2_row8(const bf16* ag_local, int row, int c0, float (&y)[8]) {
  V16 v;
  v.u = __builtin_nontemporal_load((const u4v*)(ag_local + (size_t)row * H + c0));
#pragma unroll
  for (int e = 0; e < 8; e++) y[e] = us2f(v.e[e]);
}

}  // namespace mkar
