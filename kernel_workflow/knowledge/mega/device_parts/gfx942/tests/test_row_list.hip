// test_row_list.hip -- moe/row_list.h: host writes WS*M meta rows (random distinct top-k ids) + raised dispatch flags
// for one receiving rank; NLOC/EPL leader blocks build the lists; compare lists/weights/counts with a host scan.
#include "../moe/row_list.h"
#include "moe_ref.h"

constexpr int NTH = 256;

template <class P>
__global__ void __launch_bounds__(NTH, 1) k_rows(const int* dflag, const int* meta, unsigned par, int M, int rank, unsigned tgt,
                                                 int* list, float* lw, int* cnt, unsigned* xflag) {
  __shared__ int sc[8 * ((P::EPL + 1) / 2)];
  const int g = blockIdx.x, le0 = g * P::EPL;
  build_row_lists<P::EPL, P::WS, P::MAXT, P::MAXROWS, NTH>(dflag, meta, par, M, rank * P::NLOC + le0, le0, tgt, list, lw, cnt, sc, xflag + 32 * g);
}

template <class P>
static int run(const char* name, int M, int rank, unsigned par) {
  constexpr int WS = P::WS, MT = P::MAXT, K = P::TOPK, NLOC = P::NLOC, MR = P::MAXROWS;
  const unsigned tgt = 5;
  std::vector<int> meta(2ull * WS * MT * 16, -7), fl(WS * MT, 0);
  for (int s = 0; s < WS; s++)
    for (int t = 0; t < M; t++) {
      int* m = &meta[(((size_t)par * WS + s) * MT + t) * 16];
      for (int k = 0; k < K; k++) {
        int id; bool dup;
        do { id = rnd() % P::NE; dup = false; for (int j = 0; j < k; j++) dup |= m[j] == id; } while (dup);
        m[k] = id; float wv = rndf(0.f, 1.f); memcpy(&m[8 + k], &wv, 4);
      }
      fl[s * MT + t] = tgt;
    }
  int* dm = dev_upload(meta); int* df = dev_upload(fl);
  int *dlist, *dcnt; float* dlw; unsigned* xf;
  HIPCHECK(hipMalloc(&dlist, NLOC * MR * 4)); HIPCHECK(hipMalloc(&dlw, NLOC * MR * 4)); HIPCHECK(hipMalloc(&dcnt, NLOC * 4));
  HIPCHECK(hipMalloc(&xf, 32 * 4 * NLOC)); HIPCHECK(hipMemset(xf, 0, 32 * 4 * NLOC));
  hipLaunchKernelGGL(k_rows<P>, dim3(NLOC / P::EPL), dim3(NTH), 0, 0, df, dm, par, M, rank, tgt, dlist, dlw, dcnt, xf);
  HIPCHECK(hipDeviceSynchronize());
  auto list = dev_download(dlist, NLOC * MR); auto lw = dev_download(dlw, NLOC * MR); auto cnt = dev_download(dcnt, NLOC);
  auto xfl = dev_download(xf, 32 * NLOC);
  long bad = 0, tot = 0;
  for (int le = 0; le < NLOC; le++) {
    int n = 0;
    for (int s = 0; s < WS; s++)
      for (int t = 0; t < M; t++) {
        const int* m = &meta[(((size_t)par * WS + s) * MT + t) * 16];
        for (int k = 0; k < K; k++)
          if (m[k] == rank * NLOC + le) {
            float wv; memcpy(&wv, &m[8 + k], 4);
            bad += list[le * MR + n] != ((s << 16) | (t << 3) | k) || lw[le * MR + n] != wv; tot++;
            n++;
          }
      }
    bad += cnt[le] != n; tot++;
  }
  for (int g = 0; g < NLOC / P::EPL; g++) { bad += xfl[32 * g] != tgt; tot++; }
  return report(name, bad, tot);
}

int main() { return run<ShapeEP8>("row_list EP8 (EPL 2)", 128, 3, 1) + run<ShapeEP4>("row_list EP4 (EPL 4)", 128, 1, 0); }
