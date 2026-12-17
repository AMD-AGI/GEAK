// test_util.h -- host helpers for the gfx950 part tests: HIP checks, bf16 / fp8 e4m3fn (OCP) conversion, random data,
// device buffers, PASS/FAIL lines. Every test prints one line per check and exits non-zero on any failure.
#pragma once
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#define HK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
  printf("HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); exit(2); } } while (0)

static inline float hb2f(uint16_t u) { uint32_t v = (uint32_t)u << 16; float f; memcpy(&f, &v, 4); return f; }
static inline uint16_t hf2b(float f) {   // round to nearest even (what (__bf16)x does on the device)
  uint32_t u; memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
static inline float hrb(float f) { return hb2f(hf2b(f)); }
static inline float u2f_h(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u_h(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

// fp8 e4m3fn (OCP): bias 7, no inf, 0x7f / 0xff = NaN, max 448
static inline float e4m3fn2f(uint8_t v) {
  const int s = v >> 7, e = (v >> 3) & 15, m = v & 7;
  if (e == 15 && m == 7) return NAN;
  const float f = e ? ldexpf(1.f + m / 8.f, e - 7) : ldexpf(m / 8.f, -6);
  return s ? -f : f;
}

static inline uint32_t lcg(uint32_t& s) { s = s * 1664525u + 1013904223u; return s >> 8; }
static inline float urand(uint32_t& s, float a) { return a * ((float)(lcg(s) & 0xffff) / 32768.f - 1.f); }
static inline std::vector<uint16_t> rand_bf16(size_t n, uint32_t seed, float a, float off = 0.f) {
  std::vector<uint16_t> v(n);
  for (auto& x : v) x = hf2b(off + urand(seed, a));
  return v;
}
static inline std::vector<float> rand_f32(size_t n, uint32_t seed, float a, float off = 0.f) {
  std::vector<float> v(n);
  for (auto& x : v) x = off + urand(seed, a);
  return v;
}
template <class T> static T* dput(const std::vector<T>& h) {
  T* d; HK(hipMalloc(&d, h.size() * sizeof(T) + 64));
  HK(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
  return d;
}
template <class T> static T* dzero(size_t n) {
  T* d; HK(hipMalloc(&d, n * sizeof(T) + 64)); HK(hipMemset(d, 0, n * sizeof(T) + 64)); return d;
}
template <class T> static std::vector<T> dget(const T* d, size_t n) {
  std::vector<T> h(n); HK(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost)); return h;
}
static int report(const char* name, double err, double tol) {
  const bool ok = err <= tol;
  printf("%-60s err %.3e tol %.1e %s\n", name, err, tol, ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
static int check(const char* name, bool ok) {
  printf("%-60s %s\n", name, ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
