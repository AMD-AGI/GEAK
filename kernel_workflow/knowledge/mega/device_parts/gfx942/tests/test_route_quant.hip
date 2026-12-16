// test_route_quant.hip -- moe/route_quant.h: top-k ids/weights/rank mask vs host, fp8 1x128 quant vs bf16 input.
#include "../moe/route_quant.h"
#include "moe_ref.h"
#include <algorithm>

constexpr int NTH = 256;

template <class P>
__global__ void __launch_bounds__(NTH, 1) k_route(const bf16_t* x, const float* logits, int* ids, float* wts, int* mask,
                                                  uint8_t* q, float* sc) {
  __shared__ RouteSmem<P::NE, P::TOPK> sm;
  constexpr int NCH = RouteQ<P::H, NTH>::NCH;
  uint4 qv[NCH]; float s[NCH];
  const int b = blockIdx.x;
  route_topk_quant<P::H, P::NE, P::TOPK, P::NLOC, NTH>(x + (size_t)b * P::H, logits + b * P::NE, sm, qv, s);
#pragma unroll
  for (int u = 0; u < NCH; ++u) {
    const int c = threadIdx.x + NTH * u;
    if (c < P::H / 16) {
      *(uint4*)(q + (size_t)b * P::H + 16 * c) = qv[u];
      if ((c & 7) == 0) sc[b * (P::H / 128) + (c >> 3)] = s[u];
    }
  }
  if (threadIdx.x < P::TOPK) { ids[b * P::TOPK + threadIdx.x] = sm.ids[threadIdx.x]; wts[b * P::TOPK + threadIdx.x] = sm.w[threadIdx.x]; }
  if (threadIdx.x == 0) mask[b] = sm.mask;
}

template <class P>
static int run(const char* name, int M) {
  constexpr int H = P::H, NE = P::NE, K = P::TOPK;
  std::vector<uint16_t> x((size_t)M * H);
  std::vector<float> lg((size_t)M * NE);
  for (auto& v : x) v = f_to_bf(rndf(-3.f, 3.f) * (rnd() % 64 == 0 ? 20.f : 1.f));
  for (auto& v : lg) v = rndf(-4.f, 4.f);
  for (int b = 0; b < M; b += 7) lg[b * NE + 5] = lg[b * NE + 9];   // ties -> lower index first
  bf16_t* dx = (bf16_t*)dev_upload(x); float* dl = dev_upload(lg);
  int *dids, *dmask; float *dw, *dsc; uint8_t* dq;
  HIPCHECK(hipMalloc(&dids, M * K * 4)); HIPCHECK(hipMalloc(&dw, M * K * 4)); HIPCHECK(hipMalloc(&dmask, M * 4));
  HIPCHECK(hipMalloc(&dq, (size_t)M * H)); HIPCHECK(hipMalloc(&dsc, M * (H / 128) * 4));
  hipLaunchKernelGGL(k_route<P>, dim3(M), dim3(NTH), 0, 0, dx, dl, dids, dw, dmask, dq, dsc);
  HIPCHECK(hipDeviceSynchronize());
  auto ids = dev_download(dids, M * K); auto w = dev_download(dw, M * K); auto mask = dev_download(dmask, M);
  auto q = dev_download(dq, (size_t)M * H); auto sc = dev_download(dsc, M * (H / 128));
  long bad = 0, tot = 0;
  for (int b = 0; b < M; b++) {
    std::vector<int> ord(NE);
    for (int i = 0; i < NE; i++) ord[i] = i;
    std::stable_sort(ord.begin(), ord.end(), [&](int i, int j) { return lg[b * NE + i] > lg[b * NE + j]; });
    double sum = 0; for (int k = 0; k < K; k++) sum += exp(lg[b * NE + ord[k]] - lg[b * NE + ord[0]]);
    int m = 0;
    for (int k = 0; k < K; k++) {
      const double wr = exp(lg[b * NE + ord[k]] - lg[b * NE + ord[0]]) / sum;
      bad += ids[b * K + k] != ord[k] || fabs(w[b * K + k] - wr) > 1e-5; tot++;
      m |= 1 << (ord[k] / P::NLOC);
    }
    bad += mask[b] != m; tot++;
    for (int c = 0; c < H / 128; c++) {
      float am = 0; for (int i = 0; i < 128; i++) am = fmaxf(am, fabsf(bf_to_f(x[(size_t)b * H + 128 * c + i])));
      const float s = fmaxf(am, 1e-10f) / 240.f;
      bad += fabsf(sc[b * (H / 128) + c] - s) > 1e-6f * s; tot++;
      for (int i = 0; i < 128; i++) {
        const float xv = bf_to_f(x[(size_t)b * H + 128 * c + i]), dv = fp8_to_f(q[(size_t)b * H + 128 * c + i]) * s;
        bad += !(fabsf(dv - xv) <= 0.0625f * fabsf(xv) + s * 0x1p-10f); tot++;
      }
    }
  }
  return report(name, bad, tot);
}

int main() {
  return run<ShapeEP8>("route_quant EP8 (NLOC 16)", 128) + run<ShapeEP4>("route_quant EP4 (NLOC 32)", 128);
}
