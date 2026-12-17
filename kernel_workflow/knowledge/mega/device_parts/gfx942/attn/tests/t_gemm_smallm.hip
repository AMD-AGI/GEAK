// t_gemm_smallm.hip -- QKV (add+RMSNorm folded) and o_proj GEMM tiles vs a CPU reference, both model shapes:
//   30B TP=2: hidden 2048, qkv N 2560, o_proj K 2048 -> N 2048;  32B TP=4: hidden 5120, qkv N 2560, o_proj K 2048 -> N 5120.
// gemm_astage: QKV split-K KSQ (K chunk 512: NKB 16), MB 1 (KL 512) at M 8, MB 4 (KL 128) at M 64, MB 16 (KL 32) at
// M 256 as in mk.hip; o_proj split-K 4 (NKB 16). gemm_tile_ksplit: QKV NT 2, 4 K slices (30B M <= 16 path).
#include "../gemm_smallm.h"
#include "test_util.h"

using namespace mka;
constexpr int NQKV = 2560, KO = 2048;

template <int H, int MB, int KL>
__global__ __launch_bounds__(256, 2) void k_qkv(const bf16* x, const bf16* resid, const bf16* w_in, const bf16* wqkv,
                                               float* qpart, float* rss, int M) {
  constexpr int KSQ = H / 512, NKB = 16;
  __shared__ u4v smem[30720 / 16];
  static_assert(gemm_astage_lds<MB, KL, (MB <= 4)>() <= 30720, "lds");
  const int it = blockIdx.x, nt = it / KSQ, ks = it % KSQ;
  U16 wr[NKB];
  gemm_astage<MB, KL, NKB, (MB <= 4)>(wqkv, H, NQKV, nt * 64, ks * 512, M, qpart + (size_t)ks * M * NQKV, (bf16*)smem, wr,
                                      false, AOpAddNorm{x, resid, w_in, rss});
}

template <int H, int MB, int KL>
__global__ __launch_bounds__(256, 2) void k_oproj(const bf16* attn, const bf16* wo, float* opart, int M) {
  constexpr int KSO = KO / 512, NKB = 16;
  __shared__ u4v smem[30720 / 16];
  const int it = blockIdx.x, nt = it / KSO, ks = it % KSO;
  U16 wr[NKB];
  if (MB <= 4) wload_rows<NKB>(wo, KO, nt * 64, ks * 512, wr);  // preloaded W (as before the attention phase)
  else wload<NKB>(wo, KO, nt * 64, ks * 512, wr);
  gemm_astage<MB, KL, NKB, (MB <= 4)>(wo, KO, H, nt * 64, ks * 512, M, opart + (size_t)ks * M * H, (bf16*)smem, wr, true,
                                      AOpRows{attn});
}

template <int H>
__global__ __launch_bounds__(256) void k_ksplit(const bf16* x, const bf16* resid, const bf16* w_in, const bf16* wqkv,
                                               float* qkvp, int M) {  // item (row tile, col tile ct of 32, K slice kk of 4)
  constexpr int NT = 2, KS = 4, KSPAN = H / KS;
  __shared__ float lds[4 * 16 * NT * 16];
  const int kk = blockIdx.x % KS, ct = blockIdx.x / KS, r0 = blockIdx.y * 16;
  auto aload = [&](int rr, int k) -> uint4 {
    const int row = r0 + rr;
    if (row >= M) return make_uint4(0, 0, 0, 0);
    float ss = 0.f;
    return addnorm_a8(*(const uint4*)(x + (size_t)row * H + k), *(const uint4*)(resid + (size_t)row * H + k),
                      *(const uint4*)(w_in + k), ss, nullptr);
  };
  gemm_tile_ksplit<NT, H>(wqkv, ct * NT * 16, kk * KSPAN, (kk + 1) * KSPAN, aload, lds);
  for (int e = threadIdx.x; e < 16 * NT * 16; e += 256) {
    const int row = r0 + e / (NT * 16);
    if (row < M) qkvp[((size_t)kk * M + row) * NQKV + ct * NT * 16 + e % (NT * 16)] = lds[e];
  }
}

template <int H, int MB, int KL>
static int run(int M) {
  int fails = 0;
  auto x = rand_bf16((size_t)M * H, 1, 1.f), rs = rand_bf16((size_t)M * H, 2, 1.f), wi = rand_bf16(H, 3, 0.5f, 1.f);
  auto wq = rand_bf16((size_t)NQKV * H, 4, 0.05f), at = rand_bf16((size_t)M * KO, 5, 1.f), wo = rand_bf16((size_t)H * KO, 6, 0.05f);
  bf16 *dx = dput(x), *dr = dput(rs), *dwi = dput(wi), *dwq = dput(wq), *dat = dput(at), *dwo = dput(wo);
  constexpr int KSQ = H / 512;
  float* qp = dzero<float>((size_t)KSQ * M * NQKV);
  float* rss = dzero<float>(M);
  float* op = dzero<float>((size_t)4 * M * H);
  float* kp = dzero<float>((size_t)4 * M * NQKV);
  hipLaunchKernelGGL((k_qkv<H, MB, KL>), dim3(NQKV / 64 * KSQ), dim3(256), 0, 0, dx, dr, dwi, dwq, qp, rss, M);
  hipLaunchKernelGGL((k_oproj<H, MB, KL>), dim3(H / 64 * 4), dim3(256), 0, 0, dat, dwo, op, M);
  if (M <= 16) hipLaunchKernelGGL((k_ksplit<H>), dim3(NQKV / 32 * 4, (M + 15) / 16), dim3(256), 0, 0, dx, dr, dwi, dwq, kp, M);
  HK(hipDeviceSynchronize());
  auto hq = dget(qp, (size_t)KSQ * M * NQKV), hk = dget(kp, (size_t)4 * M * NQKV), ho = dget(op, (size_t)4 * M * H);
  auto hs = dget(rss, M);
  double eq = 0, ek = 0, eo = 0, es = 0;
  std::vector<float> a(H);
  for (int t = 0; t < M; t++) {
    double ss = 0;
    for (int k = 0; k < H; k++) {
      const float r1 = hrb(hb2f(x[(size_t)t * H + k]) + hb2f(rs[(size_t)t * H + k]));
      ss += (double)r1 * r1;
      a[k] = hrb(r1 * hb2f(wi[k]));
    }
    es = fmax(es, fabs(ss - hs[t]) / ss);
    for (int n = 0; n < NQKV; n++) {
      double ref = 0, got = 0, gk = 0;
      for (int k = 0; k < H; k++) ref += (double)a[k] * hb2f(wq[(size_t)n * H + k]);
      for (int s = 0; s < KSQ; s++) got += hq[((size_t)s * M + t) * NQKV + n];
      for (int s = 0; s < 4; s++) gk += hk[((size_t)s * M + t) * NQKV + n];
      eq = fmax(eq, fabs(got - ref));
      if (M <= 16) ek = fmax(ek, fabs(gk - ref));
    }
    for (int n = 0; n < H; n++) {
      double ref = 0, got = 0;
      for (int k = 0; k < KO; k++) ref += (double)hb2f(at[(size_t)t * KO + k]) * hb2f(wo[(size_t)n * KO + k]);
      for (int s = 0; s < 4; s++) got += ho[((size_t)s * M + t) * H + n];
      eo = fmax(eo, fabs(got - ref));
    }
  }
  char nm[96];
  snprintf(nm, sizeof nm, "qkv gemm_astage H=%d M=%d", H, M); fails += report(nm, eq, 2e-3);
  snprintf(nm, sizeof nm, "rss (add+norm sumsq) H=%d M=%d", H, M); fails += report(nm, es, 1e-5);
  snprintf(nm, sizeof nm, "o_proj gemm_astage N=%d M=%d", H, M); fails += report(nm, eo, 2e-3);
  if (M <= 16) { snprintf(nm, sizeof nm, "qkv gemm_tile_ksplit H=%d M=%d", H, M); fails += report(nm, ek, 2e-3); }
  return fails;
}

int main() {
  int f = 0;
  f += run<2048, 1, 512>(8);  f += run<2048, 4, 128>(64);  f += run<2048, 16, 32>(256);
  f += run<5120, 1, 512>(8);  f += run<5120, 4, 128>(64);  f += run<5120, 16, 32>(256);
  return f;
}
