// t_allreduce_tile.hip -- common/allreduce_tile.h with all TP ranks simulated in ONE launch on one GPU (each rank's
// IPC buffers are separate uncached allocations; block b plays rank b % TP). Checks bit-exact rank-order sums and
// identical results on every rank, over 2 launches (epochs 1, 2):
//   one-shot push: TP 2 / hidden 2048 (30B), TP 4 / hidden 5120;   two-shot tiles: TP 4 / 5120 (32B, KSO 4), TP 2 / 2048.
#include "../../common/allreduce_tile.h"
#include "test_util.h"

using mkar::bf16;
constexpr int MAXM = 256, NB1 = 8;

template <int TP, int H>
__global__ __launch_bounds__(256) void k_oneshot(mkar::Ar1Ptrs<TP> P, const bf16* o, bf16* out, int M, unsigned E) {
  const int rank = blockIdx.x % TP, lb = blockIdx.x / TP, par = E & 1;
  for (int row = lb; row < M; row += NB1)
    for (int c = threadIdx.x; c < H / 8; c += 256)
      mkar::ar1_push16<TP, H, MAXM>(P, rank, par, row, c * 8, *(const uint4*)(o + ((size_t)rank * M + row) * H + c * 8));
  mkar::ar1_signal<TP, NB1>(P, rank, lb, E, true);
  mkar::ar1_wait<TP, NB1>(P.flag[rank], NB1, E);
  for (int row = lb; row < M; row += NB1)
    for (int c = threadIdx.x; c < H / 8; c += 256) {
      float y[8];
      mkar::ar1_row8<TP, H, MAXM>(P.recv[rank], par, row, c * 8, y);
      bf16* d = out + ((size_t)rank * M + row) * H + c * 8;
      for (int e = 0; e < 8; e++) d[e] = mkar::f2us(y[e]);
    }
}

template <int TP, int H, int KSO, int MB>
__global__ __launch_bounds__(256) void k_twoshot(mkar::Ar2Ptrs<TP> P, const float* opart, int* ocnt, bf16* out, int M, unsigned ep) {
  constexpr int NT = H / 64, NI = NT * KSO;
  __shared__ int last;
  const int rank = blockIdx.x % TP, i = blockIdx.x / TP;
  if (i < NI) {
    mkar::ar2_otile<TP, H, MAXM, KSO, MB>(P, rank, M, i / KSO, ep, opart + (size_t)rank * KSO * M * H, ocnt + rank * NT, false, &last);
  } else {
    const int row = i - NI;
    mkar::ar2_wait_all<TP, H>(P.flag[rank], ep);
    for (int c = threadIdx.x; c < H / 8; c += 256) {
      float y[8];
      mkar::ar2_row8<H>(P.ag[rank], row, c * 8, y);
      bf16* d = out + ((size_t)rank * M + row) * H + c * 8;
      for (int e = 0; e < 8; e++) d[e] = mkar::f2us(y[e]);
    }
  }
}

static void* unc(size_t bytes) {
  void* p;
  HK(hipExtMallocWithFlags(&p, bytes, hipDeviceMallocUncached));
  HK(hipMemset(p, 0, bytes));
  return p;
}
static int fits(const void* k, int grid) {
  int occ = 0, cus = 0;
  HK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k, 256, 0));
  HK(hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, 0));
  return grid <= occ * cus;
}
static int check(const char* nm, const std::vector<uint16_t>& got, const std::vector<float>& ref, int TP, size_t n) {
  double e = 0;
  for (int r = 0; r < TP; r++)
    for (size_t i = 0; i < n; i++) e = fmax(e, fabs(hb2f(got[r * n + i]) - ref[i]));
  return report(nm, e, 0);
}

template <int TP, int H>
static int run_oneshot(int M) {
  mkar::Ar1Ptrs<TP> P;
  for (int r = 0; r < TP; r++) { P.recv[r] = (bf16*)unc((size_t)2 * TP * MAXM * H * 2); P.flag[r] = (unsigned*)unc(TP * NB1 * 4); }
  auto o = rand_bf16((size_t)TP * M * H, 41, 3.f);
  bf16 *d_o = dput(o), *d_out = dzero<bf16>((size_t)TP * M * H);
  if (!fits((const void*)k_oneshot<TP, H>, TP * NB1)) { printf("grid not co-resident\n"); return 1; }
  for (unsigned E = 1; E <= 2; E++) {
    hipLaunchKernelGGL((k_oneshot<TP, H>), dim3(TP * NB1), dim3(256), 0, 0, P, d_o, d_out, M, E);
    HK(hipDeviceSynchronize());
  }
  const size_t n = (size_t)M * H;
  std::vector<float> ref(n);
  for (size_t i = 0; i < n; i++) { float a = 0; for (int r = 0; r < TP; r++) a += hb2f(o[r * n + i]); ref[i] = hrb(a); }
  char nm[96];
  snprintf(nm, sizeof nm, "one-shot all-reduce TP=%d H=%d M=%d", TP, H, M);
  return check(nm, dget(d_out, TP * n), ref, TP, n);
}

template <int TP, int H, int KSO, int MB>
static int run_twoshot(int M) {
  constexpr int NT = H / 64;
  mkar::Ar2Ptrs<TP> P;
  for (int r = 0; r < TP; r++) {
    P.flag[r] = (unsigned*)unc((1536 + (TP + 1) * NT) * 4);
    P.rs[r] = (bf16*)unc((size_t)TP * MAXM * H * 2);
    P.ag[r] = (bf16*)unc((size_t)MAXM * H * 2);
  }
  uint32_t sd = 43;
  std::vector<float> op((size_t)TP * KSO * M * H);
  for (auto& v : op) v = urand(sd, 2.f);
  float* d_op = dput(op);
  int* d_cnt = dzero<int>(TP * NT);
  bf16* d_out = dzero<bf16>((size_t)TP * M * H);
  const int grid = TP * (NT * KSO + M);
  if (!fits((const void*)k_twoshot<TP, H, KSO, MB>, grid)) { printf("grid not co-resident\n"); return 1; }
  for (unsigned ep = 1; ep <= 2; ep++) {
    hipLaunchKernelGGL((k_twoshot<TP, H, KSO, MB>), dim3(grid), dim3(256), 0, 0, P, d_op, d_cnt, d_out, M, ep);
    HK(hipDeviceSynchronize());
  }
  const size_t n = (size_t)M * H;
  std::vector<float> ref(n);
  for (size_t i = 0; i < n; i++) {
    float a = 0;
    for (int r = 0; r < TP; r++) {
      float s = 0;
      for (int k = 0; k < KSO; k++) s += op[((size_t)r * KSO + k) * n + i];
      a += hrb(s);
    }
    ref[i] = hrb(a);
  }
  char nm[96];
  snprintf(nm, sizeof nm, "two-shot tile all-reduce TP=%d H=%d M=%d", TP, H, M);
  return check(nm, dget(d_out, TP * n), ref, TP, n);
}

int main() {
  int f = 0;
  f += run_oneshot<2, 2048>(64);
  f += run_oneshot<4, 5120>(64);
  f += run_twoshot<4, 5120, 4, 4>(64);
  f += run_twoshot<2, 2048, 4, 4>(64);
  return f;
}
