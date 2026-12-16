// t_rowstat_router.hip -- attn/rowstat_finalize.h + attn/router_tile.h on gfx950, the attention-output tail at
// H 8192, 256 experts, 256 CTAs (CTA b owns columns 32b..+32), M = 8 / 64 / 256, three calls each (parity reuse):
//   row stats by lane-spread replica atomics, the grid-wide arrival-word sync, finalize (new stream, ffn_in, ffn_in in
//   MFMA order + a same-XCD slice flag), then the router tile on those slices, bf16 weights and hi/lo weights.
// Checks: new stream vs an fp64 host model to 1e-5 of the row RMS; ffn_in (bf16) within the bf16 rounding bound (2^-8 of the value); logits vs fp64 sums of the same
//   bf16 operands (bf16) or of bf16 ffn_in x fp32 weights (hi/lo) to 1e-5 of sum |x w|. Also prints how far bf16
//   weights alone land from fp32 weights (relL2 of the logits).
// Build: hipcc --offload-arch=gfx950 -O3 t_rowstat_router.hip -o /tmp/t_rr && /tmp/t_rr
#include "../rowstat_finalize.h"
#include "../router_tile.h"
#include "../gemm_slice.h"
#include "../../tests/test_util.h"

constexpr int G = 256, NT = 256, H = 8192, NE = 256, MAXM = 256, SR = 16;

struct In { const float *o, *stream, *alpha, *beta, *gw; const __bf16* wr; };
struct Out { float *ns, *logits, *stats; __bf16 *ffn, *rbuf; uint32_t *ep, *arr, *sflag; };

template <int MT, bool HILO>
__global__ void __launch_bounds__(NT, 1) k_tail(In in, Out out, int M) {
  __shared__ uint32_t s_e;
  constexpr int RPT = (MT * 16 + 31) / 32;
  const uint32_t e = epoch_begin(out.ep, &s_e);
  const int b = blockIdx.x, t = threadIdx.x, c4 = t & 7, r0 = t >> 3, n = b * 32 + c4 * 4;
  if (t < M) __hip_atomic_store(out.logits + b * M + t, 0.f, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  stats_zero_next<SR, MAXM, G>(out.stats, e, b);
  float* stp = out.stats + (size_t)(e & 1) * SR * MAXM * 4;
  const f32x4 al = *(const f32x4*)(in.alpha + n), be = *(const f32x4*)(in.beta + n), gw = *(const f32x4*)(in.gw + n);
  f32x4 as[RPT], bo[RPT];
#pragma unroll
  for (int i = 0; i < RPT; ++i) {
    const int m = min(r0 + 32 * i, M - 1);
    const f32x4 o = *(const f32x4*)(in.o + (size_t)m * H + n);
    as[i] = al * *(const f32x4*)(in.stream + (size_t)m * H + n);
    bo[i] = be * o;
    const float v = rowstat_lane(as[i], bo[i], o, c4);
    if (r0 + 32 * i < M) stat_add<SR, MAXM>(stp, b, r0 + 32 * i, c4, v);
  }
  grid_arrive<G>(out.arr, e);
#pragma unroll
  for (int i = 0; i < RPT; ++i) {
    const int m = r0 + 32 * i;
    const f32x4 st = rowstat_read<SR, MAXM>(stp, min(m, M - 1), c4);
    f32x4 ns, f;
    finalize_row<H>(st, as[i], bo[i], gw, ns, f);
    if (m < M) {
      *(f32x4*)(out.ns + (size_t)m * H + n) = ns;
      const u32x2 fb = {pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3])};
      *(u32x2*)(out.ffn + (size_t)m * H + n) = fb;
      *(u32x2*)(out.rbuf + rbuf_off<H>(m, n)) = fb;
    }
  }
  vm_wait();
  __syncthreads();
  if (t == 0) st_l2(out.sflag + b, e);
  router_tile<MT, HILO>(out.rbuf, in.wr, out.logits, M, out.sflag, e);
  epoch_end(out.ep, e);
}

template <int MT, bool HILO>
static int run(int M, const In& in, const Out& out, const std::vector<float>& ho, const std::vector<float>& hs,
               const std::vector<float>& ha, const std::vector<float>& hb, const std::vector<float>& hg,
               const std::vector<float>& hw) {
  int fail = 0;
  for (int call = 0; call < 3; ++call) {
    HK(hipMemset(out.rbuf, 0xff, (size_t)MAXM * H * 2));
    k_tail<MT, HILO><<<G, NT>>>(in, out, M);
    HK(hipDeviceSynchronize());
  }
  const auto ns = dget(out.ns, (size_t)M * H);
  const auto fb = dget((const uint16_t*)out.ffn, (size_t)M * H);
  const auto lg = dget(out.logits, (size_t)M * NE);
  double nerr = 0, ferr = 0, lerr = 0, d2 = 0, r2 = 0;
  for (int m = 0; m < M; ++m) {
    double soo = 0;
    for (int k = 0; k < H; ++k) soo += (double)ho[(size_t)m * H + k] * ho[(size_t)m * H + k];
    const double r1 = 1.0 / sqrt(soo / H + 1e-8);
    std::vector<double> nsr(H);
    double sns = 0;
    for (int k = 0; k < H; ++k) {
      nsr[k] = (double)ha[k] * hs[(size_t)m * H + k] + (double)hb[k] * ho[(size_t)m * H + k] * r1;
      sns += nsr[k] * nsr[k];
    }
    const double rr = 1.0 / sqrt(sns / H + 1e-5), rms = sqrt(sns / H);
    for (int k = 0; k < H; ++k) {   // errors in units of the row's RMS (sums of 8192 terms in another order)
      nerr = fmax(nerr, fabs(ns[(size_t)m * H + k] - nsr[k]) / rms);
      const double want = nsr[k] * rr * hg[k];
      // the bf16 rounding bound (half a step <= 2^-8 of the value) + 1e-5 of the row scale
      ferr = fmax(ferr, fabs(hb2f(fb[(size_t)m * H + k]) - want) / (fabs(want) / 256 + 1e-5 * rms * rr * fabs(hg[k])));
    }
    for (int x = 0; x < NE; ++x) {
      double s = 0, sa = 0, s32 = 0;
      for (int k = 0; k < H; ++k) {
        const double a = hb2f(fb[(size_t)m * H + k]), w32 = hw[(size_t)x * H + k];
        const double wb = hrb((float)w32);
        s += a * (HILO ? w32 : wb);
        s32 += a * w32;
        sa += fabs(a * w32);
      }
      lerr = fmax(lerr, fabs(lg[(size_t)m * NE + x] - s) / (sa + 1e-30));
      d2 += (lg[(size_t)m * NE + x] - s32) * (lg[(size_t)m * NE + x] - s32);
      r2 += s32 * s32;
    }
  }
  char nm[100];
  snprintf(nm, sizeof nm, "finalize MT %d (M %d): new stream vs fp64 (/ row RMS)", MT, M);
  fail |= report(nm, nerr, 1e-5);
  snprintf(nm, sizeof nm, "finalize MT %d (M %d): ffn_in vs fp64 (/ bf16 rounding bound)", MT, M);
  fail |= report(nm, ferr, 1);
  snprintf(nm, sizeof nm, "router %s MT %d (M %d) vs fp64 of its operands", HILO ? "hi/lo" : "bf16", MT, M);
  fail |= report(nm, lerr, 1e-5);
  printf("  router %s: logits relL2 vs fp32 weights %.2e\n", HILO ? "hi/lo" : "bf16 ", sqrt(d2 / (r2 + 1e-30)));
  return fail;
}

int main() {
  const auto ho = rand_f32((size_t)MAXM * H, 1, 3.f), hs = rand_f32((size_t)MAXM * H, 2, 4.f);
  const auto ha = rand_f32(H, 3, 0.5f, 1.f), hb = rand_f32(H, 4, 0.5f, 0.5f), hg = rand_f32(H, 5, 0.1f, 1.f);
  const auto hw = rand_f32((size_t)NE * H, 6, 1.f / 90.f);
  std::vector<uint16_t> whi((size_t)NE * H), wlo((size_t)NE * H), wp((size_t)2 * NE * H);
  for (size_t i = 0; i < whi.size(); ++i) { whi[i] = hf2b(hw[i]); wlo[i] = hf2b(hw[i] - hb2f(whi[i])); }
  wperm_host<H>(whi.data(), NE, wp.data());
  wperm_host<H>(wlo.data(), NE, wp.data() + (size_t)NE * H);
  In in{dput(ho), dput(hs), dput(ha), dput(hb), dput(hg), (const __bf16*)dput(wp)};
  Out out{dzero<float>((size_t)MAXM * H), dzero<float>((size_t)MAXM * NE), dzero<float>((size_t)2 * SR * MAXM * 4),
          dzero<__bf16>((size_t)MAXM * H), dzero<__bf16>((size_t)MAXM * H), dzero<uint32_t>(G), dzero<uint32_t>(G),
          dzero<uint32_t>(G)};
  int fail = run<1, false>(8, in, out, ho, hs, ha, hb, hg, hw);
  fail |= run<4, false>(64, in, out, ho, hs, ha, hb, hg, hw);
  fail |= run<4, true>(64, in, out, ho, hs, ha, hb, hg, hw);
  fail |= run<16, true>(256, in, out, ho, hs, ha, hb, hg, hw);
  printf(fail ? "FAIL\n" : "PASS\n");
  return fail;
}
