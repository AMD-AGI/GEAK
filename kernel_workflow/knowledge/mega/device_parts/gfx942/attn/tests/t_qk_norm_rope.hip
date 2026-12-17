// t_qk_norm_rope.hip -- qkv_epilogue_wave (split-K sum, input rstd, q/k RMSNorm + NeoX RoPE, paged KV-cache write)
// vs a CPU reference for both model shapes per rank: hidden 2048 (30B TP=2) and 5120 (32B TP=4), 16 q / 2 kv heads,
// head_dim 128, page 16, 4 split-K slices, M 8.
#include "../qk_norm_rope.h"
#include "test_util.h"

using namespace mka;
constexpr int HQ = 16, HKV = 2, D = 128, NQKV = (HQ + 2 * HKV) * D, KS = 4, NPOS = 4096;

template <int H>
__global__ __launch_bounds__(256) void k_epi(int M, const float* qkvp, const float* ssp, const bf16* qw, const bf16* kw,
                                            const bf16* cs, const bf16* sn, const long long* pos, const long long* slot,
                                            bf16* qn, bf16* kc, bf16* vc, float eps) {
  const int w = threadIdx.x >> 6;
  for (int it = blockIdx.x * 4 + w; it < M * (HQ + 2 * HKV); it += gridDim.x * 4)
    qkv_epilogue_wave<H, HQ, HKV>(it / (HQ + 2 * HKV), it % (HQ + 2 * HKV), KS, M, qkvp, ssp, qw, kw, cs, sn, pos, slot,
                                  qn, kc, vc, eps);
}

template <int H>
static int run(int M) {
  const float eps = 1e-6f;
  uint32_t sd = 11;
  std::vector<float> qkvp((size_t)KS * M * NQKV), ssp((size_t)KS * M);
  for (auto& v : qkvp) v = urand(sd, 4.f);
  for (auto& v : ssp) v = 0.25f * H * (1.f + urand(sd, 0.5f)) / KS;
  auto qw = rand_bf16(D, 12, 0.5f, 1.f), kw = rand_bf16(D, 13, 0.5f, 1.f);
  std::vector<uint16_t> cs((size_t)NPOS * 64), sn((size_t)NPOS * 64);
  for (int p = 0; p < NPOS; p++)
    for (int i = 0; i < 64; i++) {
      const double th = p * pow(1e6, -i / 64.0);
      cs[p * 64 + i] = hf2b((float)cos(th)); sn[p * 64 + i] = hf2b((float)sin(th));
    }
  std::vector<long long> pos(M), slot(M);
  for (int b = 0; b < M; b++) { pos[b] = NPOS - 1 - 7 * b; slot[b] = (long long)(3 * b + 1) * 16 + (b % 16); }
  const size_t ncache = (size_t)(3 * M + 2) * 16 * HKV * D;
  float *dq = dput(qkvp), *ds = dput(ssp);
  bf16 *dqw = dput(qw), *dkw = dput(kw), *dcs = dput(cs), *dsn = dput(sn);
  long long *dpos = dput(pos), *dsl = dput(slot);
  bf16 *dqn = dzero<bf16>((size_t)M * HQ * D), *dkc = dzero<bf16>(ncache), *dvc = dzero<bf16>(ncache);
  hipLaunchKernelGGL((k_epi<H>), dim3(32), dim3(256), 0, 0, M, dq, ds, dqw, dkw, dcs, dsn, dpos, dsl, dqn, dkc, dvc, eps);
  HK(hipDeviceSynchronize());
  auto qn = dget(dqn, (size_t)M * HQ * D), kc = dget(dkc, ncache), vc = dget(dvc, ncache);
  double err = 0;
  for (int b = 0; b < M; b++) {
    double ss = 0;
    for (int k = 0; k < KS; k++) ss += ssp[(size_t)k * M + b];
    const float rstd = 1.f / sqrtf((float)(ss / H) + eps);
    for (int hd = 0; hd < HQ + 2 * HKV; hd++) {
      float v[D];
      for (int d = 0; d < D; d++) {
        float t = 0;
        for (int k = 0; k < KS; k++) t += qkvp[((size_t)k * M + b) * NQKV + hd * D + d];
        v[d] = hrb(t * rstd);
      }
      const uint16_t* got;
      float y[D];
      if (hd < HQ + HKV) {
        const auto& w = hd < HQ ? qw : kw;
        double hs = 0;
        for (int d = 0; d < D; d++) hs += (double)v[d] * v[d];
        const float hr = 1.f / sqrtf((float)(hs / D) + eps);
        float n[D];
        for (int d = 0; d < D; d++) n[d] = hrb(v[d] * hr * hb2f(w[d]));
        for (int i = 0; i < 64; i++) {
          const float c = hb2f(cs[pos[b] * 64 + i]), s = hb2f(sn[pos[b] * 64 + i]);
          y[i] = n[i] * c - n[i + 64] * s; y[i + 64] = n[i + 64] * c + n[i] * s;
        }
        got = hd < HQ ? &qn[((size_t)b * HQ + hd) * D] : &kc[((size_t)slot[b] * HKV + hd - HQ) * D];
      } else {
        for (int d = 0; d < D; d++) y[d] = v[d];
        got = &vc[((size_t)slot[b] * HKV + hd - HQ - HKV) * D];
      }
      for (int d = 0; d < D; d++) err = fmax(err, fabs(hb2f(got[d]) - y[d]) / (fabs(y[d]) + 1e-2));
    }
  }
  char nm[96];
  snprintf(nm, sizeof nm, "qkv epilogue (norm+rope+kv write) H=%d M=%d", H, M);
  return report(nm, err, 2e-2);
}

int main() { return run<2048>(8) + run<5120>(8); }
