// moe_ref.h -- host-side helpers for the part tests: error check, fp8 e4m3fnuz / bf16 codecs, RNG, test shapes,
// and the host weight shuffles that gemm1_silu.h / gemm2_push.h expect (same index maps as the source region.py
// _shuffle_w1 / _shuffle_w2(lay=1), with 16 CTAs -> NCTA, 1536 -> INTER, 32 k-blocks -> H/128, 24 k-steps -> INTER/64).
#pragma once
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <stdint.h>

#define HIPCHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

// test shapes: Qwen3-235B-A22B MoE layer split EP8 (16 local experts) and EP4 (32 local experts)
struct ShapeEP8 { static constexpr int H = 4096, INTER = 1536, NE = 128, TOPK = 8, WS = 8, NLOC = 16, EPL = 2, MAXT = 128, MAXROWS = 1024; };
struct ShapeEP4 { static constexpr int H = 4096, INTER = 1536, NE = 128, TOPK = 8, WS = 4, NLOC = 32, EPL = 4, MAXT = 128, MAXROWS = 1024; };

static inline float fp8_to_f(uint8_t b) {   // e4m3fnuz: bias 8, no inf, 0x80 = NaN
  if (b == 0x80) return NAN;
  const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
  const float v = e ? ldexpf(1.f + m / 8.f, e - 8) : ldexpf(m / 8.f, -7);
  return s ? -v : v;
}
static inline float bf_to_f(uint16_t v) { uint32_t u = (uint32_t)v << 16; float f; memcpy(&f, &u, 4); return f; }
static inline uint16_t f_to_bf(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7fff + ((u >> 16) & 1); return (uint16_t)(u >> 16); }

static uint32_t g_rng = 12345u;
static inline uint32_t rnd() { g_rng ^= g_rng << 13; g_rng ^= g_rng >> 17; g_rng ^= g_rng << 5; return g_rng; }
static inline float rndf(float lo, float hi) { return lo + (hi - lo) * (rnd() & 0xffffff) / 16777216.f; }
static inline uint8_t rnd_fp8() { return (uint8_t)((rnd() & 0x80) | ((5 + rnd() % 5) << 3) | (rnd() & 7)); }   // |v| in [2^-3, 2^2)

// W1 [E][2*INTER][H] -> per (e, s, kb, w, t, v, q, i, b) 16 B chunks
template <int H, int INTER>
static std::vector<uint8_t> shuffle_w1(const std::vector<uint8_t>& w1, int E) {
  constexpr int NCTA = H / 256, NKB = H / 128;
  std::vector<uint8_t> o((size_t)E * 2 * INTER * H);
  size_t p = 0;
  for (int e = 0; e < E; e++) for (int s = 0; s < NCTA; s++) for (int kb = 0; kb < NKB; kb++) for (int w = 0; w < 4; w++)
    for (int t = 0; t < 3; t++) for (int v = 0; v < 2; v++) for (int q = 0; q < 4; q++) for (int i = 0; i < 16; i++) {
      const int fb = 96 * s + 24 * w;
      const int row = t == 0 ? fb + i : t == 1 ? INTER + fb + i : (i < 8 ? fb + 16 + i : INTER + fb + 16 + (i - 8));
      const uint8_t* src = &w1[((size_t)e * 2 * INTER + row) * H + kb * 128 + q * 32 + v * 16];
      for (int b = 0; b < 16; b++) o[p++] = src[b];
    }
  return o;
}
// W2 [E][H][INTER] -> per (e, s, ks, w, t, q, i, h, bb) 8 B chunks
template <int H, int INTER>
static std::vector<uint8_t> shuffle_w2(const std::vector<uint8_t>& w2, int E) {
  constexpr int NCTA = H / 256, NKS = INTER / 64;
  std::vector<uint8_t> o((size_t)E * H * INTER);
  size_t p = 0;
  for (int e = 0; e < E; e++) for (int s = 0; s < NCTA; s++) for (int ks = 0; ks < NKS; ks++) for (int w = 0; w < 4; w++)
    for (int t = 0; t < 4; t++) for (int q = 0; q < 4; q++) for (int i = 0; i < 16; i++) for (int h = 0; h < 2; h++) {
      const uint8_t* src = &w2[((size_t)e * H + 256 * s + 64 * w + 16 * t + i) * INTER + 64 * ks + 32 * h + 8 * q];
      for (int bb = 0; bb < 8; bb++) o[p++] = src[bb];
    }
  return o;
}
static inline int aperm_h(int f) { const int k = f & 63; return (f & ~63) | (((k & 31) >> 3) << 4) | ((k >> 5) << 3) | (k & 7); }

template <class T> static T* dev_upload(const std::vector<T>& h) {
  T* d; HIPCHECK(hipMalloc(&d, h.size() * sizeof(T) + 64));
  HIPCHECK(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
  return d;
}
template <class T> static std::vector<T> dev_download(const T* d, size_t n) {
  std::vector<T> h(n);
  HIPCHECK(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost));
  return h;
}
static inline int report(const char* name, long bad, long total) {
  printf("%-28s %s (%ld / %ld mismatches)\n", name, bad ? "FAIL" : "PASS", bad, total);
  return bad ? 1 : 0;
}
