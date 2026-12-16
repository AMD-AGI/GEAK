// t_add_rmsnorm_fp8.hip -- add_rmsnorm_fp8_row vs a CPU reference for hidden 2048 (30B) and 5120 (32B), M 64:
// rout = rb(ar + resid1) (exact), dequantized q8 * s vs rmsnorm(rout) * w_post, scale s = amax / 240.
#include "../add_rmsnorm_fp8.h"
#include "test_util.h"

using namespace mka;

template <int H>
__global__ __launch_bounds__(256) void k_post(int M, const bf16* ar, const bf16* resid1, const bf16* w_post, bf16* rout,
                                             uint8_t* q8, float* s, float eps) {
  constexpr int NC = RowChunks<H>::NC;
  __shared__ float red[8];
  for (int row = blockIdx.x; row < M; row += gridDim.x) {
    float av[NC][8];
    V16 rsv[NC], wpv[NC];
#pragma unroll
    for (int j = 0; j < NC; j++) {
      const int c = threadIdx.x + j * 256;
      if (c < H / 8) {
        V16 v;
        v.u = *(const u4v*)(ar + (size_t)row * H + c * 8);
        for (int e = 0; e < 8; e++) av[j][e] = b2f(v.e[e]);
        rsv[j].u = *(const u4v*)(resid1 + (size_t)row * H + c * 8);
        wpv[j].u = *(const u4v*)(w_post + c * 8);
      }
    }
    add_rmsnorm_fp8_row<H>(row, av, rsv, wpv, rout, q8, s, eps, red);
    __syncthreads();
  }
}

template <int H>
static int run(int M) {
  const float eps = 1e-6f;
  auto ar = rand_bf16((size_t)M * H, 31, 2.f), r1 = rand_bf16((size_t)M * H, 32, 2.f), wp = rand_bf16(H, 33, 0.5f, 1.f);
  bf16 *dar = dput(ar), *dr1 = dput(r1), *dwp = dput(wp), *dro = dzero<bf16>((size_t)M * H);
  uint8_t* dq = dzero<uint8_t>((size_t)M * H);
  float* ds = dzero<float>(M);
  hipLaunchKernelGGL((k_post<H>), dim3(M), dim3(256), 0, 0, M, dar, dr1, dwp, dro, dq, ds, eps);
  HK(hipDeviceSynchronize());
  auto ro = dget(dro, (size_t)M * H);
  auto q8 = dget(dq, (size_t)M * H);
  auto s = dget(ds, M);
  double er = 0, eq = 0;
  std::vector<float> y(H);
  for (int t = 0; t < M; t++) {
    double ss = 0, am = 0;
    for (int k = 0; k < H; k++) {
      y[k] = hrb(hb2f(ar[(size_t)t * H + k]) + hb2f(r1[(size_t)t * H + k]));
      er = fmax(er, fabs(hb2f(ro[(size_t)t * H + k]) - y[k]));
      ss += (double)y[k] * y[k];
    }
    const float rstd = 1.f / sqrtf((float)(ss / H) + eps);
    for (int k = 0; k < H; k++) { y[k] = y[k] * rstd * hb2f(wp[k]); am = fmax(am, fabs(y[k])); }
    for (int k = 0; k < H; k++) eq = fmax(eq, fabs(fp8fnuz2f(q8[(size_t)t * H + k]) * s[t] - y[k]) / am);
    eq = fmax(eq, fabs(s[t] - am / 240.0) / (am / 240.0));
  }
  char nm[96];
  snprintf(nm, sizeof nm, "add+rmsnorm rout H=%d M=%d", H, M); int f = report(nm, er, 0);
  snprintf(nm, sizeof nm, "add+rmsnorm fp8 (|err| / amax) H=%d M=%d", H, M);
  return f + report(nm, eq, 0.07);
}

int main() { return run<2048>(64) + run<5120>(64); }
