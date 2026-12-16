// test_gemm2.hip -- moe/gemm2_push.h: NCTA CTAs run GEMM2 of one expert on a host-made fp8 act, push weighted int8 rows
// into WS simulated owners' combine slots and raise their flags; slots are decoded and compared with a host reference.
#include "../moe/gemm2_push.h"
#include "moe_ref.h"

template <class S>
__global__ void __launch_bounds__(GNTH, 1) k_g2(MoeGemmBufs<S> a, int e, int R, unsigned par, unsigned tgt, unsigned* cnt1, unsigned* cnt2) {
  __shared__ MoeGemmSmem<S> sm;
  wu4 wc[2][4];
  const int s = blockIdx.x;
  gemm_load_scales(a, sm, e);
  __syncthreads();
  g2_wait_join<S>(cnt1, tgt);
  ws_g2(a, sm, e, s, R, par, wc, true);
  g2_publish(a, sm, e, R, tgt, cnt2);
}

template <class P>
static int run(const char* name, int R) {
  using S = MoeGemmShape<P::H, P::INTER, P::WS, P::MAXT, P::MAXROWS, P::TOPK>;
  constexpr int H = S::H, I = S::INTER, E = 2, NKB = S::NKB1, MT = S::MAXT, NS = S::NSRC, NCTA = S::NCTA, K = S::TOPK, MR = S::MAXROWS;
  const int e = 1; const unsigned par = 1, tgt = 3;
  std::vector<uint8_t> w2((size_t)E * H * I), act((size_t)E * MR * I);
  std::vector<float> w2s((size_t)E * NKB * S::NWB2), w1s((size_t)E * S::NWB1 * NKB, 1.f), acts((size_t)E * MR * NCTA), lw((size_t)E * MR);
  for (auto& v : w2) v = rnd_fp8();
  for (auto& v : act) v = rnd_fp8();
  for (auto& v : w2s) v = rndf(0.05f, 0.1f);
  for (auto& v : acts) v = rndf(0.005f, 0.01f);
  for (auto& v : lw) v = rndf(0.1f, 1.f);
  std::vector<int> list((size_t)E * MR, 0), used(NS * MT * K, 0);
  for (int i = 0; i < R; i++) {
    int s, t, k;
    do { s = rnd() % NS; t = rnd() % MT; k = rnd() % K; } while (used[(s * MT + t) * K + k]);
    used[(s * MT + t) * K + k] = 1;
    list[e * MR + i] = (s << 16) | (t << 3) | k;
  }
  MoeGemmBufs<S> a = {};
  a.w1 = dev_upload(std::vector<uint8_t>(16, 0)); a.w2 = dev_upload(shuffle_w2<H, I>(w2, E));
  a.w1s = dev_upload(w1s); a.w2s = dev_upload(w2s); a.act = dev_upload(act); a.acts = dev_upload(acts);
  a.list = dev_upload(list); a.lw = dev_upload(lw);
  const size_t ncomb = 2ull * MT * K * 2 * H;
  for (int r = 0; r < NS; r++) {
    HIPCHECK(hipMalloc(&a.comb[r], ncomb)); HIPCHECK(hipMemset(a.comb[r], 0, ncomb));
    HIPCHECK(hipMalloc(&a.cflag[r], MT * K * 4)); HIPCHECK(hipMemset(a.cflag[r], 0, MT * K * 4));
  }
  unsigned *cnt1, *cnt2; const unsigned c1 = tgt * NCTA;
  HIPCHECK(hipMalloc(&cnt1, 4)); HIPCHECK(hipMemcpy(cnt1, &c1, 4, hipMemcpyHostToDevice));
  HIPCHECK(hipMalloc(&cnt2, 4)); { const unsigned c2 = (tgt - 1) * NCTA; HIPCHECK(hipMemcpy(cnt2, &c2, 4, hipMemcpyHostToDevice)); }
  hipLaunchKernelGGL(k_g2<S>, dim3(NCTA), dim3(GNTH), 0, 0, a, e, R, par, tgt, cnt1, cnt2);
  HIPCHECK(hipDeviceSynchronize());
  std::vector<std::vector<uint8_t>> comb(NS); std::vector<std::vector<int>> cfl(NS);
  for (int r = 0; r < NS; r++) { comb[r] = dev_download(a.comb[r], ncomb); cfl[r] = dev_download(a.cflag[r], MT * K); }
  long bad = 0, tot = 0;
  std::vector<float> w2f((size_t)H * I);
  for (size_t i = 0; i < w2f.size(); i++) w2f[i] = fp8_to_f(w2[(size_t)e * H * I + i]) * w2s[((size_t)e * NKB + (i / I) / 128) * S::NWB2 + (i % I) / 128];
  for (int r = 0; r < R; r++) {
    const int cd = list[e * MR + r], src = cd >> 16, t = (cd >> 3) & 255, k = cd & 7;
    std::vector<float> av(I);
    for (int f = 0; f < I; f++) av[f] = fp8_to_f(act[((size_t)e * MR + r) * I + aperm_h(f)]) * acts[((size_t)e * MR + r) * NCTA + f / 96];
    const uint8_t* slot = &comb[src][(((size_t)par * MT + t) * K + k) * 2 * H];
    std::vector<double> ref(H);
    for (int n = 0; n < H; n++) {
      double d = 0;
      for (int f = 0; f < I; f++) d += (double)av[f] * w2f[(size_t)n * I + f];
      ref[n] = d * lw[e * MR + r];
    }
    for (int n = 0; n < H; n++) {
      double am = 0; for (int i = 0; i < 16; i++) am = fmax(am, fabs(ref[n / 16 * 16 + i]));
      float sc; memcpy(&sc, slot + H + 4 * (n / 16), 4);
      const double dv = (double)(int8_t)slot[n] * sc;
      bad += !(fabs(dv - ref[n]) <= 0.01 * fabs(ref[n]) + 0.01 * am); tot++;
    }
    bad += cfl[src][t * K + k] != (int)tgt; tot++;
  }
  bad += dev_download(cnt2, 1)[0] != tgt * NCTA; tot++;
  return report(name, bad, tot);
}

int main() { return run<ShapeEP8>("gemm2_push EP8 R=150", 150) + run<ShapeEP4>("gemm2_push EP4 R=77", 77); }
