// test_gemm1.hip -- moe/gemm1_silu.h: NCTA CTAs run GEMM1+SiLU*up of one expert on rows read from simulated receive
// slots; the fp8 act (dequantised with its per-(row, 96) scale) is compared with a host fp32 reference.
#include "../moe/gemm1_silu.h"
#include "moe_ref.h"

template <class S>
__global__ void __launch_bounds__(GNTH, 1) k_g1(MoeGemmBufs<S> a, int e, int R, unsigned par, unsigned* cnt1, unsigned* sink) {
  __shared__ MoeGemmSmem<S> sm;
  wu4 wb[2][6], wc[2][4];
  const int s = blockIdx.x;
  gemm_load_scales(a, sm, e);
  g1_issue_first_w1(a, e, s, wb);
  __syncthreads();
  ws_g1(a, sm, e, s, R, par, wb, wc);
  g1_arrive(cnt1, R);
  if (R < 0) sink[threadIdx.x] = wc[0][0].x ^ wc[0][3].w;   // never taken: keeps the prologue loads
}

template <class P>
static int run(const char* name, int R) {
  using S = MoeGemmShape<P::H, P::INTER, P::WS, P::MAXT, P::MAXROWS, P::TOPK>;
  constexpr int H = S::H, I = S::INTER, E = 2, NKB = S::NKB1, MT = S::MAXT, NS = S::NSRC, NCTA = S::NCTA;
  const int e = 1; const unsigned par = 1;
  std::vector<uint8_t> w1((size_t)E * 2 * I * H), rx(2ull * NS * MT * H);
  std::vector<float> w1s((size_t)E * S::NWB1 * NKB), w2s((size_t)E * NKB * S::NWB2, 1.f), rs(2ull * NS * MT * NKB);
  for (auto& v : w1) v = rnd_fp8();
  for (auto& v : rx) v = rnd_fp8();
  for (auto& v : w1s) v = rndf(0.05f, 0.1f);
  for (auto& v : rs) v = rndf(0.05f, 0.1f);
  std::vector<int> list((size_t)E * S::MAXROWS, 0), used(NS * MT, 0);
  for (int i = 0; i < R; i++) {
    int s, t;
    do { s = rnd() % NS; t = rnd() % MT; } while (used[s * MT + t]);
    used[s * MT + t] = 1;
    list[e * S::MAXROWS + i] = (s << 16) | (t << 3) | (rnd() % 8);
  }
  MoeGemmBufs<S> a = {};
  a.w1 = dev_upload(shuffle_w1<H, I>(w1, E)); a.w2 = dev_upload(std::vector<uint8_t>((size_t)E * H * I, 0));
  a.w1s = dev_upload(w1s); a.w2s = dev_upload(w2s); a.recv_x = dev_upload(rx); a.recv_s = dev_upload(rs); a.list = dev_upload(list);
  uint8_t* act; float* acts; unsigned *cnt1, *sink;
  HIPCHECK(hipMalloc(&act, (size_t)E * S::MAXROWS * I)); HIPCHECK(hipMalloc(&acts, (size_t)E * S::MAXROWS * NCTA * 4));
  HIPCHECK(hipMalloc(&cnt1, 4)); HIPCHECK(hipMemset(cnt1, 0, 4)); HIPCHECK(hipMalloc(&sink, 1024));
  a.act = act; a.acts = acts;
  hipLaunchKernelGGL(k_g1<S>, dim3(NCTA), dim3(GNTH), 0, 0, a, e, R, par, cnt1, sink);
  HIPCHECK(hipDeviceSynchronize());
  auto hact = dev_download(act + (size_t)e * S::MAXROWS * I, (size_t)R * I);
  auto hacts = dev_download(acts + (size_t)e * S::MAXROWS * NCTA, (size_t)R * NCTA);
  long bad = 0, tot = 0;
  std::vector<float> wf((size_t)2 * I * H);
  for (size_t i = 0; i < wf.size(); i++) wf[i] = fp8_to_f(w1[(size_t)e * 2 * I * H + i]);
  for (int r = 0; r < R; r++) {
    const int cd = list[e * S::MAXROWS + r];
    const size_t slot = ((size_t)par * NS + (cd >> 16)) * MT + ((cd >> 3) & 255);
    std::vector<float> xf(H);
    for (int k = 0; k < H; k++) xf[k] = fp8_to_f(rx[slot * H + k]);
    std::vector<double> h(2 * I);
    for (int f = 0; f < 2 * I; f++) {
      double acc = 0;
      for (int kb = 0; kb < NKB; kb++) {
        double d = 0;
        for (int k = 0; k < 128; k++) d += (double)xf[kb * 128 + k] * wf[(size_t)f * H + kb * 128 + k];
        acc += d * rs[slot * NKB + kb] * w1s[((size_t)e * S::NWB1 + f / 128) * NKB + kb];
      }
      h[f] = acc;
    }
    for (int f = 0; f < I; f++) {
      const double g = h[f], ref = g / (1.0 + exp(-g)) * h[I + f];
      const float sc = hacts[r * NCTA + f / 96], dv = fp8_to_f(hact[(size_t)r * I + aperm_h(f)]) * sc;
      bad += !(fabs(dv - ref) <= 0.07 * fabs(ref) + sc * 0x1p-9 + 1e-5); tot++;
    }
  }
  bad += dev_download(cnt1, 1)[0] != (unsigned)NCTA; tot++;
  return report(name, bad, tot);
}

int main() { return run<ShapeEP8>("gemm1_silu EP8 R=77", 77) + run<ShapeEP8>("gemm1_silu EP8 R=150", 150) + run<ShapeEP4>("gemm1_silu EP4 R=40", 40); }
