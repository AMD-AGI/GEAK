// test_link_format.hip -- common/link_format.h on gfx950: a [256][32] fp32 slice (row magnitudes 1e-3..1e3, one
// zero row) is encoded, stored, loaded back and decoded by 256 threads (8 lanes per row, 8 rows per thread), as the
// all-reduce does. F = 0 must equal bf16 rounding exactly; F = 1 / 2 must be within half a step (row amax / 127,
// / 63); F = 2 must touch exactly 32 B per row (the bytes past the block keep their poison).
// Build: hipcc --offload-arch=gfx950 -O3 test_link_format.hip -o /tmp/t_lx && /tmp/t_lx
#include "../common/link_format.h"
#include "test_util.h"

constexpr int NT = 256, ROWS = 256, RPT = ROWS / 32;

template <int F>
__global__ void __launch_bounds__(NT, 1) k_rt(const float* in, char* blk, float* out) {
  const int t = threadIdx.x, c4 = t & 7, r0 = t >> 3;
  const __amdgpu_buffer_rsrc_t r = mkr(blk);
#pragma unroll
  for (int i = 0; i < RPT; ++i) {
    const int m = r0 + 32 * i;
    const f32x4 v = *(const f32x4*)(in + m * 32 + c4 * 4);
    lx_st<F, CP_SYS>(lx_enc<F>(v, c4), r, m, c4);
  }
  vm_wait();
  __syncthreads();
#pragma unroll
  for (int i = 0; i < RPT; ++i) {
    const int m = r0 + 32 * i;
    *(f32x4*)(out + m * 32 + c4 * 4) = lx_dec<F>(lx_ld<F>(r, m, c4), c4);
  }
}

template <int F>
static int run(const std::vector<float>& h) {
  float* din = dput(h);
  const size_t bytes = 256 * 32 + ROWS * 4 + 4096;
  char* blk;
  HK(hipMalloc(&blk, bytes));
  HK(hipMemset(blk, 0xa5, bytes));
  float* dout = dzero<float>(ROWS * 32);
  k_rt<F><<<1, NT>>>(din, blk, dout);
  HK(hipDeviceSynchronize());
  const auto o = dget(dout, ROWS * 32);
  double worst = 0;   // error / allowed
  for (int m = 0; m < ROWS; ++m) {
    float amax = 0;
    for (int c = 0; c < 32; ++c) amax = fmaxf(amax, fabsf(h[m * 32 + c]));
    for (int c = 0; c < 32; ++c) {
      const float x = h[m * 32 + c], y = o[m * 32 + c];
      if (F == 0) worst = fmax(worst, y == hrb(x) ? 0.0 : 1e9);
      else {
        const double step = amax / (F == 1 ? 127.0 : 63.0);
        worst = fmax(worst, fabs((double)y - x) / (0.5 * step * (1 + 1e-5) + 1e-30));
      }
    }
  }
  int fail = report(F == 0 ? "lx F=0 (bf16): exact bf16 rounding" : F == 1 ? "lx F=1 (int8 + row scale): <= half step"
                                                                            : "lx F=2 (int7, scale in nibbles): <= half step",
                    F == 0 ? worst : (worst > 1 ? worst : 0), 0);
  if (F == 2) {
    const auto b = dget(blk, bytes);
    bool clean = true;
    for (size_t i = ROWS * 32; i < bytes; ++i) clean &= (uint8_t)b[i] == 0xa5;
    fail |= check("lx F=2: 32 B per row, nothing written past the block", clean);
  }
  HK(hipFree(din));
  HK(hipFree(blk));
  HK(hipFree(dout));
  return fail;
}

int main() {
  std::vector<float> h(ROWS * 32);
  uint32_t s = 7;
  for (int m = 0; m < ROWS; ++m) {
    const float mag = powf(10.f, -3.f + 6.f * (m % 17) / 16.f);
    for (int c = 0; c < 32; ++c) h[m * 32 + c] = m == 5 ? 0.f : urand(s, mag);
  }
  int fail = run<0>(h) | run<1>(h) | run<2>(h);
  printf(fail ? "FAIL\n" : "PASS\n");
  return fail;
}
