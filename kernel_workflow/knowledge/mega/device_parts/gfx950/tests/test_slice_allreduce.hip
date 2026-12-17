// test_slice_allreduce.hip -- common/slice_allreduce.h across 4 real GPUs (one process, peer access, uncached
// buffers), 256 CTAs per rank, slice b owned by rank b % 4. Calls 1..4 with M = 64, 256, 8, 64 (parity alternates):
// every rank must hold the same reduced slice. F = 0 is checked exactly against a host model of the rounding (peer
// partials in bf16, owner partial fp32, peer order owner+1, +2, +3, result in bf16); F = 2 (int7) within its steps.
// Needs 4 GPUs (HIP_VISIBLE_DEVICES with 4 of them).
// Build: hipcc --offload-arch=gfx950 -O3 test_slice_allreduce.hip -o /tmp/t_sar && /tmp/t_sar
#include "../common/slice_allreduce.h"
#include "test_util.h"

constexpr int W = 4, G = 256, NT = 256, RPT = 8;
using L = SarLayout<W, G>;
struct XB { char* x[W]; };

__host__ __device__ inline float partial(int rank, int b, int m, int c) {
  const float s = (float)(((rank * 131 + b * 31 + m * 7 + c * 3) % 97) - 48) / 48.f;
  return s * (1.f + (b % 5)) + 0.01f * rank;
}

template <int F>
__global__ void __launch_bounds__(NT, 1) k_ar(XB xb, int rank, int M, uint32_t* ep, float* out) {
  __shared__ uint32_t s_e;
  __shared__ __attribute__((aligned(16))) float obuf[256 * 32];
  const uint32_t e = epoch_begin(ep, &s_e);
  const int b = blockIdx.x, t = threadIdx.x, c4 = t & 7, r0 = t >> 3, owner = b % W;
  for (int i = t; i < 256 * 32; i += NT) obuf[i] = partial(rank, b, i / 32, i % 32);
  __syncthreads();
  u32x2 ob[RPT];
  if (rank != owner) {
    sar_push<W, G, RPT, F>(obuf, xb.x, rank, owner, b, M, e);
    sar_gather<W, G, RPT, F>(xb.x, rank, owner, b, M, e, ob);
  } else {
    sar_owner<W, G, RPT, F>(obuf, xb.x, rank, b, M, e, ob);
  }
#pragma unroll
  for (int i = 0; i < RPT; ++i) {
    const int m = r0 + 32 * i;
    const f32x4 v = lx_dec<F>(ob[i], c4);
    if (m < M) *(f32x4*)(out + ((size_t)b * 256 + m) * 32 + c4 * 4) = v;
  }
  epoch_end(ep, e);
}

template <int F>
static int run(XB xb, uint32_t* ep[W], float* out[W], hipStream_t st[W]) {
  int fail = 0;
  const int Ms[4] = {64, 256, 8, 64};
  for (int call = 0; call < 4; ++call) {
    const int M = Ms[call];
    for (int r = 0; r < W; ++r) {
      HK(hipSetDevice(r));
      HK(hipMemsetAsync(out[r], 0xff, (size_t)G * 256 * 32 * 4, st[r]));
      k_ar<F><<<G, NT, 0, st[r]>>>(xb, r, M, ep[r], out[r]);
    }
    for (int r = 0; r < W; ++r) { HK(hipSetDevice(r)); HK(hipStreamSynchronize(st[r])); }
    double worst = 0;
    for (int r = 0; r < W; ++r) {
      HK(hipSetDevice(r));
      const auto o = dget(out[r], (size_t)G * 256 * 32);
      for (int b = 0; b < G; ++b) {
        const int ow = b % W;
        for (int m = 0; m < M; ++m) {
          float exact[32], model[32], amax[W] = {0}, amo = 0;
          for (int c = 0; c < 32; ++c) {
            exact[c] = 0;
            for (int q = 0; q < W; ++q) exact[c] += partial(q, b, m, c);
            float s = partial(ow, b, m, c);
            for (int j = 0; j < W - 1; ++j) s += hrb(partial((ow + 1 + j) & (W - 1), b, m, c));
            model[c] = hrb(s);
            for (int q = 0; q < W; ++q) amax[q] = fmaxf(amax[q], fabsf(partial(q, b, m, c)));
            amo = fmaxf(amo, fabsf(exact[c]));
          }
          for (int c = 0; c < 32; ++c) {
            const float y = o[((size_t)b * 256 + m) * 32 + c];
            if (F == 0) worst = fmax(worst, y == model[c] ? 0 : 1e9);
            else {
              double lim = 0.5 * amo / 63 * 1.05 + 1e-6;   // the result's own step (its row amax is near amo)
              for (int q = 0; q < W; ++q) if (q != ow) lim += 0.5 * amax[q] / 63;
              worst = fmax(worst, fabs(y - exact[c]) > lim ? fabs(y - exact[c]) / lim : 0);
            }
          }
        }
      }
    }
    char name[96];
    snprintf(name, sizeof name, "slice all-reduce F=%d, 4 GPUs, call %d (M %d)", F, call + 1, M);
    fail |= report(name, worst, 0);
  }
  return fail;
}

int main() {
  int nd = 0;
  HK(hipGetDeviceCount(&nd));
  if (nd < W) { printf("needs %d GPUs, found %d: FAIL\n", W, nd); return 1; }
  XB xb;
  uint32_t* ep[W];
  float* out[W];
  hipStream_t st[W];
  for (int r = 0; r < W; ++r) {
    HK(hipSetDevice(r));
    for (int q = 0; q < W; ++q) {
      if (q == r) continue;
      int can = 0;
      HK(hipDeviceCanAccessPeer(&can, r, q));
      if (!can) { printf("GPU %d cannot access GPU %d: FAIL\n", r, q); return 1; }
      const hipError_t pe = hipDeviceEnablePeerAccess(q, 0);
      if (pe != hipSuccess && pe != hipErrorPeerAccessAlreadyEnabled) HK(pe);
    }
    HK(hipExtMallocWithFlags((void**)&xb.x[r], L::BYTES, hipDeviceMallocUncached));
    HK(hipMemset(xb.x[r], 0, L::BYTES));
    ep[r] = dzero<uint32_t>(G);
    out[r] = dzero<float>((size_t)G * 256 * 32);
    HK(hipStreamCreate(&st[r]));
  }
  int fail = run<0>(xb, ep, out, st);
  fail |= run<2>(xb, ep, out, st);   // epochs continue (5..8): the flags only rise
  printf(fail ? "FAIL\n" : "PASS\n");
  return fail;
}
