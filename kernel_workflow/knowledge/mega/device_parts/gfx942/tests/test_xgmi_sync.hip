// test_xgmi_sync.hip -- common/xgmi_sync.h on one GPU: WS simulated ranks = WS blocks, "peer memory" = WS buffers.
// Each rank-block pushes a payload to every peer, signals, waits for all peers' flags, checks what it received.
// Three launches (epochs 1..3) with parity-tagged payloads check monotone-epoch reuse; plus an XCD-group barrier test.
#include "../common/xgmi_sync.h"
#include "moe_ref.h"

constexpr int NTH = 256, N = 1024;   // ints per (dest, src) payload

template <int WS> struct Peers { int* data[WS]; int* flag[WS]; };

template <int WS>
__global__ void __launch_bounds__(NTH, 1) k_peer(Peers<WS> p, unsigned* st, int* err) {
  __shared__ unsigned s_tmp;
  const Epoch ep = epoch_begin(st, &s_tmp);
  const int r = blockIdx.x;
  for (int d = 0; d < WS; d++)
    for (int i = threadIdx.x; i < N; i += NTH) p.data[d][((ep.par * WS) + r) * N + i] = (int)(ep.tgt * 100000 + r * N + i);
  peer_signal((int)WS, ep.tgt, [&](int d) { return p.flag[d] + r; });
  peer_wait_all<NTH>(WS, ep.tgt, [&](int s) { return p.flag[r] + s; });
  for (int s = 0; s < WS; s++)
    for (int i = threadIdx.x; i < N; i += NTH)
      if (__hip_atomic_load(&p.data[r][((ep.par * WS) + s) * N + i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) != (int)(ep.tgt * 100000 + s * N + i))
        atomicAdd(err, 1);
  epoch_end(st, ep.tgt);
}

// XCD-group barrier: blocks b, b+8, ... share counter ctr[32 * (b % 8)]; each block writes a word before the barrier and
// reads its group neighbours' words after it
__global__ void __launch_bounds__(NTH, 1) k_xbar(unsigned* ctr, unsigned* st, int* words, int nb, int* err) {
  __shared__ unsigned s_tmp;
  const Epoch ep = epoch_begin(st, &s_tmp);
  const int b = blockIdx.x, x = b & 7;
  if (threadIdx.x == 0) words[b] = (int)ep.tgt * 1000 + b;
  xcd_barrier(ctr + 32 * x, ep.tgt, (unsigned)nb);
  if (threadIdx.x < nb) {
    const int o = x + 8 * threadIdx.x;
    if (__hip_atomic_load(&words[o], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != (int)ep.tgt * 1000 + o) atomicAdd(err, 1);
  }
  epoch_end(st, ep.tgt);
}

template <int WS>
static int run_peer(const char* name) {
  Peers<WS> p;
  for (int d = 0; d < WS; d++) {
    // peer memory must be uncached (the precondition of peer_signal/peer_wait_all; mori's shmem heap is): with cached
    // hipMalloc a writer's stores can sit in its own XCD's L2 and a reader on another XCD sees stale data
    HIPCHECK(hipExtMallocWithFlags((void**)&p.data[d], 2 * WS * N * sizeof(int), hipDeviceMallocUncached));
    HIPCHECK(hipMemset(p.data[d], 0, 2 * WS * N * sizeof(int)));
    HIPCHECK(hipExtMallocWithFlags((void**)&p.flag[d], WS * sizeof(int), hipDeviceMallocUncached));
    HIPCHECK(hipMemset(p.flag[d], 0, WS * sizeof(int)));
  }
  unsigned* st; int* err;
  HIPCHECK(hipMalloc(&st, WS * 4)); HIPCHECK(hipMemset(st, 0, WS * 4));
  HIPCHECK(hipMalloc(&err, 4)); HIPCHECK(hipMemset(err, 0, 4));
  for (int it = 0; it < 3; it++) hipLaunchKernelGGL(k_peer<WS>, dim3(WS), dim3(NTH), 0, 0, p, st, err);
  HIPCHECK(hipDeviceSynchronize());
  const int e = dev_download(err, 1)[0];
  return report(name, e, 3L * WS * WS * N);
}

int main() {
  int fails = run_peer<8>("xgmi_sync peer EP8 (WS 8)") + run_peer<4>("xgmi_sync peer EP4 (WS 4)");
  const int NB = 4;   // blocks per XCD group
  unsigned *ctr, *st; int *words, *err;
  HIPCHECK(hipMalloc(&ctr, 256 * 4)); HIPCHECK(hipMemset(ctr, 0, 256 * 4));
  HIPCHECK(hipMalloc(&st, 8 * NB * 4)); HIPCHECK(hipMemset(st, 0, 8 * NB * 4));
  HIPCHECK(hipMalloc(&words, 8 * NB * 4)); HIPCHECK(hipMalloc(&err, 4)); HIPCHECK(hipMemset(err, 0, 4));
  for (int it = 0; it < 3; it++) hipLaunchKernelGGL(k_xbar, dim3(8 * NB), dim3(NTH), 0, 0, ctr, st, words, NB, err);
  HIPCHECK(hipDeviceSynchronize());
  fails += report("xgmi_sync xcd_barrier", dev_download(err, 1)[0], 3L * 8 * NB * NB);
  return fails;
}
