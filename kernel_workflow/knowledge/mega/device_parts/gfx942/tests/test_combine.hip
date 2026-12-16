// test_combine.hip -- moe/combine.h: host fills TOPK int8 slots (+ per-16 scales) and raised flags per token; one block
// per token reduces them to bf16; compared with a host sum.
#include "../moe/combine.h"
#include "moe_ref.h"

constexpr int NTH = 256;

template <class P>
__global__ void __launch_bounds__(NTH, 1) k_comb(const uint8_t* comb, const int* cflag, unsigned par, unsigned tgt, bf16_t* out) {
  const int b = blockIdx.x;
  combine_reduce<P::H, P::TOPK, P::MAXT, NTH>(comb, cflag, b, par, tgt, out + (size_t)b * P::H);
}

template <class P>
static int run(const char* name, int M, unsigned par) {
  constexpr int H = P::H, K = P::TOPK, MT = P::MAXT;
  const unsigned tgt = 9;
  std::vector<uint8_t> comb(2ull * MT * K * 2 * H);
  for (int t = 0; t < M; t++)
    for (int k = 0; k < K; k++) {
      uint8_t* s = &comb[(((size_t)par * MT + t) * K + k) * 2 * H];
      for (int n = 0; n < H; n++) s[n] = (uint8_t)(rnd() & 0xff);
      for (int c = 0; c < H / 16; c++) { const float v = rndf(1e-3f, 1e-2f); memcpy(s + H + 4 * c, &v, 4); }
    }
  std::vector<int> fl(MT * K, (int)tgt);
  uint8_t* dc = dev_upload(comb); int* df = dev_upload(fl);
  bf16_t* dout; HIPCHECK(hipMalloc(&dout, (size_t)M * H * 2));
  hipLaunchKernelGGL(k_comb<P>, dim3(M), dim3(NTH), 0, 0, dc, df, par, tgt, dout);
  HIPCHECK(hipDeviceSynchronize());
  auto out = dev_download((uint16_t*)dout, (size_t)M * H);
  long bad = 0, tot = 0;
  for (int t = 0; t < M; t++)
    for (int n = 0; n < H; n++) {
      double ref = 0;
      for (int k = 0; k < K; k++) {
        const uint8_t* s = &comb[(((size_t)par * MT + t) * K + k) * 2 * H];
        float sc; memcpy(&sc, s + H + 4 * (n / 16), 4);
        ref += (double)(int8_t)s[n] * sc;
      }
      bad += !(fabs(bf_to_f(out[(size_t)t * H + n]) - ref) <= 0.005 * fabs(ref) + 1e-6); tot++;
    }
  return report(name, bad, tot);
}

int main() { return run<ShapeEP8>("combine EP8", 128, 0) + run<ShapeEP4>("combine EP4", 64, 1); }
