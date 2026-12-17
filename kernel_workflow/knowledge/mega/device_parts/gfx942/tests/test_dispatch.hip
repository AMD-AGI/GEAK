// test_dispatch.hip -- moe/dispatch.h on one GPU: WS simulated ranks (WS*M blocks, block = (rank, token)) push into WS
// receive-slot buffer sets.  Checks: rows/scales land exactly in the routed ranks' slots (others untouched), meta rows
// on every rank, dispatch flags == tgt.  Two launches (par 0, then par 1) via the epoch counter.
#include "../moe/dispatch.h"
#include "moe_ref.h"
#include <algorithm>

constexpr int NTH = 256;

template <class P>
__global__ void __launch_bounds__(NTH, 1) k_dispatch(DispatchPeers<P::WS> p, const bf16_t* x, const float* logits, int M, unsigned* st) {
  __shared__ RouteSmem<P::NE, P::TOPK> sm;
  __shared__ unsigned s_tmp;
  const Epoch ep = epoch_begin(st, &s_tmp);
  const int r = blockIdx.x / M, b = blockIdx.x % M;
  constexpr int NCH = RouteQ<P::H, NTH>::NCH;
  uint4 q[NCH]; float sc[NCH];
  route_topk_quant<P::H, P::NE, P::TOPK, P::NLOC, NTH>(x + ((size_t)r * M + b) * P::H, logits + (r * M + b) * P::NE, sm, q, sc);
  dispatch_push<P::H, P::NE, P::TOPK, P::WS, P::MAXT, NTH>(p, r, b, ep.par, ep.tgt, sm, q, sc);
  epoch_end(st, ep.tgt);
}

template <class P>
static int run(const char* name, int M) {
  constexpr int H = P::H, NE = P::NE, K = P::TOPK, WS = P::WS, MT = P::MAXT, NKB = H / 128;
  const size_t nx = 2ull * WS * MT * H, ns = 2ull * WS * MT * NKB, nm = 2ull * WS * MT * 16;
  std::vector<uint16_t> x((size_t)WS * M * H);
  std::vector<float> lg((size_t)WS * M * NE);
  for (auto& v : x) v = f_to_bf(rndf(-2.f, 2.f));
  for (auto& v : lg) v = rndf(-4.f, 4.f);
  bf16_t* dx = (bf16_t*)dev_upload(x); float* dl = dev_upload(lg);
  DispatchPeers<WS> p;
  for (int d = 0; d < WS; d++) {
    HIPCHECK(hipMalloc(&p.recv_x[d], nx)); HIPCHECK(hipMemset(p.recv_x[d], 0xEE, nx));
    HIPCHECK(hipMalloc(&p.recv_s[d], ns * 4)); HIPCHECK(hipMemset(p.recv_s[d], 0, ns * 4));
    HIPCHECK(hipMalloc(&p.meta[d], nm * 4)); HIPCHECK(hipMemset(p.meta[d], 0, nm * 4));
    HIPCHECK(hipMalloc(&p.dflag[d], WS * MT * 4)); HIPCHECK(hipMemset(p.dflag[d], 0, WS * MT * 4));
  }
  unsigned* st; HIPCHECK(hipMalloc(&st, WS * M * 4)); HIPCHECK(hipMemset(st, 0, WS * M * 4));
  for (int it = 0; it < 2; it++) hipLaunchKernelGGL(k_dispatch<P>, dim3(WS * M), dim3(NTH), 0, 0, p, dx, dl, M, st);
  HIPCHECK(hipDeviceSynchronize());
  long bad = 0, tot = 0;
  for (int d = 0; d < WS; d++) {
    auto rx = dev_download(p.recv_x[d], nx); auto rs = dev_download(p.recv_s[d], ns);
    auto mt = dev_download(p.meta[d], nm); auto fl = dev_download(p.dflag[d], WS * MT);
    for (int r = 0; r < WS; r++)
      for (int b = 0; b < M; b++) {
        const float* l = &lg[((size_t)r * M + b) * NE];
        std::vector<int> ord(NE);
        for (int i = 0; i < NE; i++) ord[i] = i;
        std::stable_sort(ord.begin(), ord.end(), [&](int i, int j) { return l[i] > l[j]; });
        bool routed = false;
        for (int k = 0; k < K; k++) routed |= ord[k] / P::NLOC == d;
        bad += fl[r * MT + b] != 2; tot++;
        for (int par = 0; par < 2; par++) {
          const size_t slot = ((size_t)par * WS + r) * MT + b;
          for (int k = 0; k < K; k++) { bad += mt[slot * 16 + k] != ord[k]; tot++; }
          for (int c = 0; c < NKB; c++) {
            const float s = rs[slot * NKB + c];
            for (int i = 0; i < 128; i++) {
              const uint8_t qb = rx[slot * H + 128 * c + i];
              const float xv = bf_to_f(x[((size_t)r * M + b) * H + 128 * c + i]);
              bad += routed ? !(fabsf(fp8_to_f(qb) * s - xv) <= 0.0625f * fabsf(xv) + s * 0x1p-10f) : qb != 0xEE; tot++;
            }
          }
        }
      }
  }
  return report(name, bad, tot);
}

int main() { return run<ShapeEP8>("dispatch EP8 (WS 8)", 16) + run<ShapeEP4>("dispatch EP4 (WS 4)", 32); }
