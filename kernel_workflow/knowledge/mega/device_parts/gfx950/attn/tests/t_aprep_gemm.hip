// t_aprep_gemm.hip -- attn/a_prep.h + attn/gemm_slice.h on gfx950, the attention-output shape (KD 2048 = 32 heads x
// 64, N 8192 = 256 CTAs x 32 columns), M = 8 (MT 1), 64 (MT 4), 256 (MT 16), two calls each (epochs):
//   every XCD's 32 CTAs build their own copy of A (a_prep tasks), meet at xcd_barrier, then each CTA computes its
//   32-column slice. Checks: A (read back from abuf, MFMA order) within 2 bf16 steps of a host model (the device
//   sums x^2 in a lane-shuffle tree and uses the exp2 / rcp approximations, then rounds twice; 2 steps seen at M 256); the slice equals
//   the host fp32 GEMM of that A and W to 2e-5 relative (accumulation order).
// Build: hipcc --offload-arch=gfx950 -O3 t_aprep_gemm.hip -o /tmp/t_ag && /tmp/t_ag
#include "../a_prep.h"
#include "../gemm_slice.h"
#include "../../tests/test_util.h"

constexpr int G = 256, NT = 256, KD = 2048, N = 8192, MAXM = 256, KS = KD / 32;

template <int MT>
__global__ void __launch_bounds__(NT, 1) k_ag(const __bf16* attn, const __bf16* gate, const __bf16* wp, __bf16* abuf,
                                              uint32_t* ep, uint32_t* xcnt, float* out, int M) {
  extern __shared__ __attribute__((aligned(16))) float smem[];
  __shared__ uint32_t s_e;
  constexpr int RG = MT < 8 ? MT : 8;
  const uint32_t e = epoch_begin(ep, &s_e);
  const int b = blockIdx.x, t = threadIdx.x, w = t >> 6, xcc = b & 7, li = b >> 3;
  if (t == 0) xcc_check();
  __bf16* ax = abuf + (size_t)xcc * MAXM * KD;   // this XCD's copy of A
  for (int tq = w; tq < MT; tq += 4) {           // CTA li: tasks li*MT .. li*MT+MT-1 of MT*32 (row tile, head)
    const int task = li * MT + tq;
    aprep_task<KD>(attn, gate, ax, M, task >> 5, task & 31);
  }
  xcd_barrier(xcnt + xcc * 32, e, G / 8);
  float* red = smem;
  float* obuf = smem + 4 * RG * 16 * 32;
  gemm_slice32<MT>(ax, wp, b, red, obuf);
  for (int idx = t; idx < M * 32; idx += NT) out[(size_t)(idx >> 5) * N + b * 32 + (idx & 31)] = obuf[idx];
  epoch_end(ep, e);
}

template <int MT>
static int run(int M, __bf16* da, __bf16* dg, __bf16* dwp, const std::vector<uint16_t>& ha,
               const std::vector<uint16_t>& hg, const std::vector<uint16_t>& hw) {
  constexpr int RG = MT < 8 ? MT : 8;
  const size_t lds = (size_t)(4 * RG * 16 * 32 + MT * 16 * 32) * 4;
  HK(hipFuncSetAttribute((const void*)k_ag<MT>, hipFuncAttributeMaxDynamicSharedMemorySize, (int)lds));
  __bf16* ab = dzero<__bf16>((size_t)8 * MAXM * KD);
  uint32_t *ep = dzero<uint32_t>(G), *xc = dzero<uint32_t>(8 * 32);
  float* out = dzero<float>((size_t)MAXM * N);
  int fail = 0;
  for (int call = 0; call < 2; ++call) {
    HK(hipMemset(ab, 0xff, (size_t)8 * MAXM * KD * 2));   // poison: a read before the barrier would show
    HK(hipMemset(out, 0, (size_t)MAXM * N * 4));
    k_ag<MT><<<G, NT, lds>>>(da, dg, dwp, ab, ep, xc, out, M);
    HK(hipDeviceSynchronize());
    // A of XCD 3, decoded from MFMA order, vs the host model
    const auto abh = dget((const uint16_t*)ab + (size_t)3 * MAXM * KD, (size_t)MAXM * KD);
    std::vector<float> A((size_t)M * KD);
    double aerr = 0;
    for (int m = 0; m < M; ++m)
      for (int h = 0; h < 32; ++h) {
        float ss = 0;
        for (int i = 0; i < 64; ++i) { const float x = hb2f(ha[(size_t)m * KD + h * 64 + i]); ss += x * x; }
        const float r = 1.f / sqrtf(ss / 64.f + 1e-5f);
        for (int i = 0; i < 64; ++i) {
          const int k = h * 64 + i, ks = k / 32, lane = ((k % 32) / 8) * 16 + (m % 16);
          const uint16_t db = abh[(((size_t)(m / 16) * KS + ks) * 64 + lane) * 8 + (k % 8)];
          const float dev = hb2f(db);
          const float x = hb2f(ha[(size_t)m * KD + k]), g = hb2f(hg[(size_t)m * KD + k]);
          const uint16_t rb = hf2b(hrb(x * r) * (1.f / (1.f + expf(-g))));
          // bf16 steps apart (same sign: the 15-bit magnitude codes differ by the step count)
          aerr = fmax(aerr, (db >> 15) == (rb >> 15) ? abs((int)(db & 0x7fff) - (int)(rb & 0x7fff)) : (db | rb) & 0x7fff ? 99 : 0);
          A[(size_t)m * KD + k] = dev;
        }
      }
    char nm[96];
    snprintf(nm, sizeof nm, "a_prep M %d call %d: bf16 steps from the host model", M, call + 1);
    fail |= report(nm, aerr, 2);
    const auto o = dget(out, (size_t)M * N);
    double gerr = 0;
    std::vector<float> wf(KD);
    for (int n = 0; n < N; n += (M == 256 ? 3 : 1)) {
      for (int k = 0; k < KD; ++k) wf[k] = hb2f(hw[(size_t)n * KD + k]);
      for (int m = 0; m < M; ++m) {
        double s = 0, sa = 0;
        const float* a = &A[(size_t)m * KD];
        for (int k = 0; k < KD; ++k) { s += (double)a[k] * wf[k]; sa += fabs((double)a[k] * wf[k]); }
        gerr = fmax(gerr, fabs(o[(size_t)m * N + n] - s) / (sa + 1e-30));
      }
    }
    snprintf(nm, sizeof nm, "gemm_slice32 MT %d (M %d) call %d vs fp64 of the same A, W", MT, M, call + 1);
    fail |= report(nm, gerr, 2e-5);
  }
  HK(hipFree(ab)); HK(hipFree(ep)); HK(hipFree(xc)); HK(hipFree(out));
  return fail;
}

int main() {
  const auto ha = rand_bf16((size_t)MAXM * KD, 1, 2.f), hg = rand_bf16((size_t)MAXM * KD, 2, 3.f);
  const auto hw = rand_bf16((size_t)N * KD, 3, 0.05f);
  std::vector<uint16_t> hwp((size_t)N * KD);
  wperm_host<KD>(hw.data(), N, hwp.data());
  __bf16 *da = (__bf16*)dput(ha), *dg = (__bf16*)dput(hg), *dwp = (__bf16*)dput(hwp);
  int fail = run<1>(8, da, dg, dwp, ha, hg, hw);
  fail |= run<4>(64, da, dg, dwp, ha, hg, hw);
  fail |= run<16>(256, da, dg, dwp, ha, hg, hw);
  printf(fail ? "FAIL\n" : "PASS\n");
  return fail;
}
