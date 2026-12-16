// test_sync.hip -- common/sync.h on gfx950.
//  1. XCD placement: every CTA of a 256-CTA grid reports its XCC id; xcc_check() must hold (b & 7).
//  2. Three launches (epochs 1..3), payload poisoned before each: same-XCD hand-off by st_l2 / spin_l2 + l1_inv
//     (plain stores and loads), cross-XCD hand-off by an agent counter (target e * 256) with CP_SYS stores / loads.
//  3. Peer hand-off GPU 0 -> GPU 1 over xGMI, 200 rounds: CP_SYS stores into GPU 1's uncached buffer, vm_wait,
//     st_sys flag; GPU 1 spins with spin_sys and reads with CP_SYS loads (skipped with one GPU).
//  4. s_memrealtime rate: ticks across one host second (the spin timeout assumes 100 MHz).
//  5. A spin whose flag never comes traps (child process) instead of hanging.
// Build: hipcc --offload-arch=gfx950 -O3 test_sync.hip -o /tmp/t_sync && /tmp/t_sync
#define SPIN_TIMEOUT_TICKS 50000000ull   // 0.5 s: the trap test (5) must not wait 60 s
#include "../common/sync.h"
#include "test_util.h"
#include <sys/wait.h>
#include <unistd.h>

constexpr int G = 256, NT = 256;

__global__ void __launch_bounds__(NT, 1) k_xcc(uint32_t* out) {
  if (threadIdx.x == 0) out[blockIdx.x] = xcc_id();
}

__global__ void __launch_bounds__(NT, 1) k_flags(uint32_t* ep, uint32_t* arr, uint32_t* cnt, uint32_t* d1, uint32_t* d2,
                                                 uint32_t* err) {
  __shared__ uint32_t s_e;
  const uint32_t e = epoch_begin(ep, &s_e);
  const int b = blockIdx.x, t = threadIdx.x, x = b & 7;
  if (t == 0) xcc_check();
  // same XCD: plain store, flag in this XCD's L2
  d1[b * NT + t] = e * 100000u + b * NT + t;
  vm_wait();
  __syncthreads();
  if (t == 0) st_l2(arr + b, e);
  if (t < G / 8) spin_l2(arr + x + 8 * t, e);
  __syncthreads();
  l1_inv();
  for (int j = 0; j < G / 8; ++j) {
    const int o = x + 8 * j;
    if (d1[o * NT + t] != e * 100000u + o * NT + t) atomicAdd(err, 1u);
  }
  // across XCDs: write-through stores, agent counter, coherent loads
  __builtin_amdgcn_raw_buffer_store_b32(e * 7u + b * NT + t, mkr(d2), (b * NT + t) * 4, 0, CP_SYS);
  vm_wait();
  __syncthreads();
  if (t == 0) {
    __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    spin_agent(cnt, e * G);
  }
  __syncthreads();
  for (int j = 1; j < 8; ++j) {   // the CTAs b + j of the 7 other XCDs
    const int o = (b + j) % G;
    if (__builtin_amdgcn_raw_buffer_load_b32(mkr(d2), (o * NT + t) * 4, 0, CP_SYS) != e * 7u + o * NT + t)
      atomicAdd(err, 1u);
  }
  epoch_end(ep, e);
}

constexpr int PN = 4096;
__global__ void __launch_bounds__(NT, 1) k_produce(uint32_t* peer_data, uint32_t* peer_flag, uint32_t e) {
  for (int i = threadIdx.x; i < PN; i += NT)
    __builtin_amdgcn_raw_buffer_store_b32(e * 8192u + i, mkr(peer_data), i * 4, 0, CP_SYS);
  vm_wait();
  __syncthreads();
  if (threadIdx.x == 0) st_sys(peer_flag, e);
}
__global__ void __launch_bounds__(NT, 1) k_consume(const uint32_t* data, const uint32_t* flag, uint32_t e, uint32_t* err) {
  if (threadIdx.x == 0) spin_sys(flag, e);
  __syncthreads();
  for (int i = threadIdx.x; i < PN; i += NT)
    if (__builtin_amdgcn_raw_buffer_load_b32(mkr(data), i * 4, 0, CP_SYS) != e * 8192u + i) atomicAdd(err, 1u);
}

__global__ void k_clock(uint64_t* out) { if (threadIdx.x == 0) *out = rt_now(); }
__global__ void k_never(const uint32_t* flag) { if (threadIdx.x == 0) spin_agent(flag, 1); }

int main() {
  int fail = 0, ndev = 0;
  HK(hipGetDeviceCount(&ndev));
  HK(hipSetDevice(0));
  hipDeviceProp_t pr;
  HK(hipGetDeviceProperties(&pr, 0));
  printf("device %s (%s): %d CUs, %zu B LDS per block, %zu B LDS per CU, warp %d\n", pr.name, pr.gcnArchName,
         pr.multiProcessorCount, pr.sharedMemPerBlock, pr.maxSharedMemoryPerMultiProcessor, pr.warpSize);

  uint32_t* xo = dzero<uint32_t>(G);
  k_xcc<<<G, NT>>>(xo);
  HK(hipDeviceSynchronize());
  auto xh = dget(xo, G);
  bool rr = true;
  for (int b = 0; b < G; ++b) rr &= xh[b] == (uint32_t)(b & 7);
  fail |= check("xcc: CTA b runs on XCD b & 7 (256 CTAs)", rr);

  uint32_t *ep = dzero<uint32_t>(G), *arr = dzero<uint32_t>(G), *cnt = dzero<uint32_t>(1);
  uint32_t *d1 = dzero<uint32_t>(G * NT), *d2 = dzero<uint32_t>(G * NT), *err = dzero<uint32_t>(1);
  for (int it = 0; it < 3; ++it) {
    HK(hipMemset(d1, 0xff, G * NT * 4));
    HK(hipMemset(d2, 0xff, G * NT * 4));
    k_flags<<<G, NT>>>(ep, arr, cnt, d1, d2, err);
  }
  HK(hipDeviceSynchronize());
  const auto eh = dget(ep, G);
  bool ep3 = true;
  for (auto v : eh) ep3 &= v == 3;
  fail |= check("epoch: every CTA at 3 after 3 launches", ep3);
  fail |= report("same-XCD L2 flags + cross-XCD agent counter, 3 calls", dget(err, 1)[0], 0);

  if (ndev >= 2) {
    int can = 0;
    HK(hipDeviceCanAccessPeer(&can, 0, 1));
    if (can) {
      HK(hipDeviceEnablePeerAccess(1, 0));
      HK(hipSetDevice(1));
      uint32_t *pd, *pf, *perr = dzero<uint32_t>(1);
      HK(hipExtMallocWithFlags((void**)&pd, PN * 4, hipDeviceMallocUncached));
      HK(hipExtMallocWithFlags((void**)&pf, 64, hipDeviceMallocUncached));
      HK(hipMemset(pf, 0, 64));
      hipStream_t s1, s0;
      HK(hipStreamCreate(&s1));
      HK(hipSetDevice(0));
      HK(hipStreamCreate(&s0));
      for (uint32_t e = 1; e <= 200; ++e) {
        HK(hipSetDevice(1));
        HK(hipMemsetAsync(pd, 0xff, PN * 4, s1));
        HK(hipStreamSynchronize(s1));
        k_consume<<<1, NT, 0, s1>>>(pd, pf, e, perr);
        HK(hipSetDevice(0));
        k_produce<<<1, NT, 0, s0>>>(pd, pf, e);
        HK(hipStreamSynchronize(s0));
        HK(hipSetDevice(1));
        HK(hipStreamSynchronize(s1));
      }
      fail |= report("peer GPU0 -> GPU1: CP_SYS stores + st_sys / spin_sys, 200", dget(perr, 1)[0], 0);
      HK(hipSetDevice(0));
    } else {
      printf("peer test skipped: GPU 0 cannot access GPU 1\n");
    }
  }

  uint64_t* ck = dzero<uint64_t>(2);
  k_clock<<<1, 64>>>(ck);
  HK(hipDeviceSynchronize());
  usleep(1000000);
  k_clock<<<1, 64>>>(ck + 1);
  HK(hipDeviceSynchronize());
  const auto c = dget(ck, 2);
  const double mhz = (double)(c[1] - c[0]) / 1e6;
  printf("s_memrealtime: %.1f M ticks across ~1 s of host sleep\n", mhz);
  fail |= check("s_memrealtime ~100 MHz (90..115 M ticks per host second)", mhz > 90 && mhz < 115);

  fflush(stdout);
  const pid_t pid = fork();
  if (pid == 0) {
    uint32_t* f = dzero<uint32_t>(1);
    k_never<<<1, 64>>>(f);
    const hipError_t e = hipDeviceSynchronize();
    _exit(e == hipSuccess ? 0 : 3);
  }
  int st = 0;
  waitpid(pid, &st, 0);
  fail |= check("a spin with no flag traps (child process ends with an error)", !(WIFEXITED(st) && WEXITSTATUS(st) == 0));

  printf(fail ? "FAIL\n" : "PASS\n");
  return fail;
}
