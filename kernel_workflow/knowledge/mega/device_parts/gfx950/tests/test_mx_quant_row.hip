// test_mx_quant_row.hip -- moe/mx_quant_row.h on gfx950, hidden 7168 (the MegaMoE shape), 64 rows (one wave each):
// fp8 bytes and E8M0 scale bytes must equal a host model of per_1x32_mx_quant (same scale math, e4m3fn round to
// nearest even) bit for bit; rows include an all-zero group (amax floor) and magnitudes 1e-4..1e4.
// Also probes v_cvt_pk_fp8_f32 itself (the format of fp8 on gfx950): 448, 464, 480, 1000, -1000, NaN, 2^-9, 2^-10.
// Build: hipcc --offload-arch=gfx950 -O3 test_mx_quant_row.hip -o /tmp/t_mxq && /tmp/t_mxq
#include "../moe/mx_quant_row.h"
#include "test_util.h"

constexpr int HID = 7168, ROWS = 64;

__global__ void __launch_bounds__(256) k_q(const __bf16* x, uint8_t* q, uint32_t* sc) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 6);
  if (row < ROWS) mx_quant_copy_row<HID>(x + (size_t)row * HID, q + (size_t)row * HID, sc + (size_t)row * (HID / 128));
}
__global__ void k_probe(const float* in, uint8_t* out, int n) {
  const int i = threadIdx.x;
  if (i < n) out[i] = (uint8_t)__builtin_amdgcn_cvt_pk_fp8_f32(in[i], 0.f, 0, false);
}

// host: e4m3fn (bias 7, max 448, no inf), round to nearest even, saturate finite values to +-448
static uint8_t f2e4m3fn(float f) {
  if (isnan(f)) return 0x7f;
  const uint8_t s = f < 0 ? 0x80 : 0;
  f = fabsf(f);
  if (f >= 448.f) return s | 0x7e;
  int best = 0;
  double bd = 1e30;
  for (int c = 0; c <= 0x7e; ++c) {   // nearest code, ties to even mantissa
    const double d = fabs((double)e4m3fn2f((uint8_t)c) - f);
    if (d < bd || (d == bd && (c & 1) == 0)) { bd = d; best = c; }
  }
  return s | (uint8_t)best;
}

int main() {
  std::vector<uint16_t> hx((size_t)ROWS * HID);
  uint32_t seed = 11;
  for (int r = 0; r < ROWS; ++r) {
    const float mag = powf(10.f, -4.f + 8.f * (r % 9) / 8.f);
    for (int k = 0; k < HID; ++k) hx[(size_t)r * HID + k] = hf2b((r == 3 && k < 32) ? 0.f : urand(seed, mag));
  }
  __bf16* dx = (__bf16*)dput(hx);
  uint8_t* dq = dzero<uint8_t>((size_t)ROWS * HID);
  uint32_t* ds = dzero<uint32_t>((size_t)ROWS * HID / 128);
  k_q<<<ROWS / 4, 256>>>(dx, dq, ds);
  HK(hipDeviceSynchronize());
  const auto q = dget(dq, (size_t)ROWS * HID);
  const auto sw = dget(ds, (size_t)ROWS * HID / 128);
  long bad_q = 0, bad_s = 0;
  for (int r = 0; r < ROWS; ++r)
    for (int g = 0; g < HID / 32; ++g) {
      float amax = 1e-10f;
      for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(hb2f(hx[(size_t)r * HID + g * 32 + i])));
      const uint32_t wk = f2u_h(amax * u2f_h(0x3B124925u));
      int e8 = (int)((wk >> 23) & 0xff) + ((wk & 0x7fffff) ? 1 : 0);
      e8 = e8 > 255 ? 255 : e8;
      const float qs = u2f_h((uint32_t)(254 - e8) << 23);
      const uint8_t got_s = (uint8_t)(sw[(size_t)r * (HID / 128) + g / 4] >> (8 * (g % 4)));
      bad_s += got_s != (uint8_t)e8;
      for (int i = 0; i < 32; ++i) {
        const size_t k = (size_t)r * HID + g * 32 + i;
        bad_q += q[k] != f2e4m3fn(hb2f(hx[k]) * qs);
      }
    }
  int fail = report("mx quant: fp8 bytes differing from the host model", (double)bad_q, 0);
  fail |= report("mx quant: e8m0 scale bytes differing from the host model", (double)bad_s, 0);

  const std::vector<float> pv = {448.f, 464.f, 480.f, 1000.f, -1000.f, NAN, ldexpf(1.f, -9), ldexpf(1.f, -10)};
  float* dp = dput(pv);
  uint8_t* dpo = dzero<uint8_t>(pv.size());
  k_probe<<<1, 64>>>(dp, dpo, (int)pv.size());
  HK(hipDeviceSynchronize());
  const auto po = dget(dpo, pv.size());
  printf("v_cvt_pk_fp8_f32:");
  for (size_t i = 0; i < pv.size(); ++i) printf(" %g->0x%02x(%g)", pv[i], po[i], e4m3fn2f(po[i]));
  printf("\n");
  fail |= check("fp8 is OCP e4m3fn: 448 -> 0x7e (max), 2^-9 -> 0x01 (min subnormal)", po[0] == 0x7e && po[6] == 0x01);
  printf(fail ? "FAIL\n" : "PASS\n");
  return fail;
}
