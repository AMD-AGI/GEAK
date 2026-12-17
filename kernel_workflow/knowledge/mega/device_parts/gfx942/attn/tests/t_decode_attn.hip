// t_decode_attn.hip -- decode_attn_item (fused q/k norm + rope + new k/v cache write, split-KV paged attention,
// in-kernel split combine) vs a CPU reference. Per rank both models have 16 q / 2 kv heads (G 8), head_dim 128,
// page 16, ctx 4096 (256 pages); hidden 2048 (30B TP=2) / 5120 (32B TP=4). Configs as launched by mk.hip:
// M 8: splits 16, DEPTH 4; M 64: splits 4, DEPTH 2; M 16 here for splits 1, DEPTH 1 (the M 256 config, smaller M
// to keep the CPU reference short). Extra: G 16 / 1 kv head (not in the sources; exercises the G parameter).
#include "../decode_attn.h"
#include "test_util.h"

using namespace mka;
constexpr int D = 128, PS = 16, NP = 256, CTX = NP * PS;

template <int G, int HKV, int H, int KSQ, int DEPTH>
__global__ __launch_bounds__(256, (G <= 8 ? 2 : 1)) void k_attn(DecodeAttnArgs a) {
  __shared__ u4v smem[(decode_attn_lds<G>() + 15) / 16];
  for (int it = blockIdx.x; it < a.m * HKV * a.splits; it += gridDim.x) decode_attn_item<G, HKV, H, KSQ, DEPTH>(a, it, (unsigned char*)smem);
}

template <int G, int HKV, int H, int KSQ, int DEPTH>
static int run(int M, int splits) {
  constexpr int HQ = G * HKV, NQKV = (HQ + 2 * HKV) * D;
  const float eps = 1e-6f, scale = 1.f / sqrtf((float)D);
  uint32_t sd = 7u + M + splits;
  std::vector<float> qpart((size_t)KSQ * M * NQKV), rss(M);
  for (auto& v : qpart) v = urand(sd, 8.f / KSQ);
  for (auto& v : rss) v = 0.3f * H * (1.f + urand(sd, 0.5f));
  auto qw = rand_bf16(D, 21, 0.5f, 1.f), kw = rand_bf16(D, 22, 0.5f, 1.f);
  std::vector<uint16_t> cs((size_t)CTX * 64), sn((size_t)CTX * 64);
  for (int p = 0; p < CTX; p++)
    for (int i = 0; i < 64; i++) {
      const double th = p * pow(1e6, -i / 64.0);
      cs[p * 64 + i] = hf2b((float)cos(th)); sn[p * 64 + i] = hf2b((float)sin(th));
    }
  const int npages = M * NP + 3;
  std::vector<int> bt((size_t)M * NP);
  for (int i = 0; i < M * NP; i++) bt[i] = (int)(((long long)i * 7919 + 3) % npages);  // scattered page ids
  std::vector<long long> pos(M, CTX - 1), slot(M);
  for (int b = 0; b < M; b++) slot[b] = (long long)bt[(size_t)b * NP + NP - 1] * PS + PS - 1;  // new token = last
  const size_t ncache = (size_t)npages * PS * HKV * D;
  auto kc = rand_bf16(ncache, 23, 1.f), vc = rand_bf16(ncache, 24, 1.f);
  DecodeAttnArgs a{};
  a.qpart = dput(qpart); a.rss = dput(rss); a.qw = dput(qw); a.kw = dput(kw); a.cosT = dput(cs); a.sinT = dput(sn);
  a.pos = dput(pos); a.slot = dput(slot); a.kc = dput(kc); a.vc = dput(vc); a.bt = dput(bt);
  a.part_o = dzero<float>((size_t)M * HKV * splits * G * D); a.part_ml = dzero<float>((size_t)M * HKV * splits * G * 2);
  a.cnt = dzero<int>((size_t)M * HKV); a.attn = dzero<bf16>((size_t)M * HQ * D);
  a.m = M; a.np = NP; a.splits = splits; a.pps = (NP + splits - 1) / splits;
  a.eps = eps; a.sl2 = scale * 1.4426950408889634f; a.uncp = false;
  for (int rep = 0; rep < 2; rep++) {  // second launch: counters must have reset themselves
    hipLaunchKernelGGL((k_attn<G, HKV, H, KSQ, DEPTH>), dim3(M * HKV * splits), dim3(256), 0, 0, a);
    HK(hipDeviceSynchronize());
  }
  auto at = dget(a.attn, (size_t)M * HQ * D), kg = dget(a.kc, ncache), vg = dget(a.vc, ncache);
  auto cn = dget(a.cnt, (size_t)M * HKV);
  double eo = 0, ekv = 0;
  for (int c : cn) if (c) eo = 1e9;
  auto nrope = [&](const float* x, const std::vector<uint16_t>& w, long long p, float* y) {
    double hs = 0;
    for (int d = 0; d < D; d++) hs += (double)x[d] * x[d];
    const float hr = 1.f / sqrtf((float)(hs / D) + eps);
    float n[D];
    for (int d = 0; d < D; d++) n[d] = hrb(x[d] * hr * hb2f(w[d]));
    for (int i = 0; i < 64; i++) {
      const float c = hb2f(cs[p * 64 + i]), s = hb2f(sn[p * 64 + i]);
      y[i] = hrb(n[i] * c - n[i + 64] * s); y[i + 64] = hrb(n[i + 64] * c + n[i] * s);
    }
  };
  for (int b = 0; b < M; b++) {
    const float rs = 1.f / sqrtf(rss[b] / H + eps);
    auto col = [&](int c) { float t = 0; for (int k = 0; k < KSQ; k++) t += qpart[((size_t)k * M + b) * NQKV + c]; return hrb(t * rs); };
    for (int kvh = 0; kvh < HKV; kvh++) {
      float kx[D], kn[D], vn[D];
      for (int d = 0; d < D; d++) { kx[d] = col((HQ + kvh) * D + d); vn[d] = col((HQ + HKV + kvh) * D + d); }
      nrope(kx, kw, pos[b], kn);
      for (int d = 0; d < D; d++) {  // the kernel's cache write
        const size_t o = ((size_t)slot[b] * HKV + kvh) * D + d;
        ekv = fmax(ekv, fabs(hb2f(kg[o]) - kn[d]) / (fabs(kn[d]) + 1e-2));
        ekv = fmax(ekv, fabs(hb2f(vg[o]) - vn[d]) / (fabs(vn[d]) + 1e-2));
        kc[o] = hf2b(kn[d]); vc[o] = hf2b(vn[d]);
      }
      for (int qq = 0; qq < G; qq++) {
        const int qh = kvh * G + qq;
        float qx[D], q[D];
        for (int d = 0; d < D; d++) qx[d] = col(qh * D + d);
        nrope(qx, qw, pos[b], q);
        std::vector<double> sc(CTX);
        double mx = -1e30, L = 0, o[D] = {0};
        for (int t = 0; t < CTX; t++) {
          const size_t base = ((size_t)bt[(size_t)b * NP + t / PS] * PS + t % PS) * HKV * D + kvh * D;
          double s = 0;
          for (int d = 0; d < D; d++) s += (double)q[d] * hb2f(kc[base + d]);
          sc[t] = s * scale; mx = fmax(mx, sc[t]);
        }
        for (int t = 0; t < CTX; t++) {
          const size_t base = ((size_t)bt[(size_t)b * NP + t / PS] * PS + t % PS) * HKV * D + kvh * D;
          const double p = exp(sc[t] - mx);
          L += p;
          for (int d = 0; d < D; d++) o[d] += p * hb2f(vc[base + d]);
        }
        for (int d = 0; d < D; d++) eo = fmax(eo, fabs(hb2f(at[((size_t)b * HQ + qh) * D + d]) - o[d] / L));
      }
    }
  }
  char nm[128];
  snprintf(nm, sizeof nm, "attn G=%d HKV=%d H=%d M=%d S=%d DEPTH=%d out", G, HKV, H, M, splits, DEPTH);
  int f = report(nm, eo, 4e-3);
  snprintf(nm, sizeof nm, "attn G=%d HKV=%d H=%d M=%d new k/v cache", G, HKV, H, M);
  return f + report(nm, ekv, 2e-2);
}

int main() {
  int f = 0;
  f += run<8, 2, 2048, 4, 4>(8, 16);  f += run<8, 2, 2048, 4, 2>(64, 4);  f += run<8, 2, 2048, 4, 1>(16, 1);
  f += run<8, 2, 5120, 8, 4>(8, 16);  f += run<8, 2, 5120, 10, 2>(64, 4); f += run<8, 2, 5120, 10, 1>(16, 1);
  f += run<16, 1, 4096, 4, 2>(8, 8);
  return f;
}
