// test_dispatch_plan.hip -- moe/entry_ticket.h + moe/dispatch_push.h + moe/dispatch_plan.h across 4 real GPUs, the
// MegaMoE EP4 decode shape (256 experts, 64 per rank, top-6, hidden 7168, 64 tokens per rank, 32 producer CTAs,
// tile 32). One launch per rank: CTAs take roles by arrival ticket -- owner (route push, then local plan), 32 producers
// (dedup push of fp8 rows), consumers (consumer c claims m-tile c: early tile plan, per-row producer waits, then reads
// the first 16 bytes of each of its rows). Two calls (parity slots 0 and 1, different routes and 64 / 48 tokens).
// Checks per destination rank, bit for bit against a host model: the fp8 rows and scales that arrived, the flags, the
// plan (tiles, row bases, srcmap, weights), every early tile record, and the bytes each consumer read after its wait.
// Needs 4 GPUs. Build: hipcc --offload-arch=gfx950 -O3 test_dispatch_plan.hip -o /tmp/t_dp && /tmp/t_dp
#include "../moe/entry_ticket.h"
#include "../moe/dispatch_plan.h"
#include "test_util.h"
#include <algorithm>

constexpr int NP = 4, EPR = 64, NE = NP * EPR, K = 6, MTPR = 64, HID = 7168, TM = 32, DB = 32, NC = 96;
constexpr int GRID = 1 + DB + NC, NROWS = 2 * (NP * MTPR + 1), MAXTILES = 160, MAXROWS = 4096;
using RL = RouteLayout<NP, MTPR, K>;

struct Sym { int* routes; uint32_t *rdone, *prows, *rows_done; uint8_t* tok; uint32_t* tsc; };
struct Args {
  int rank, cur_tok;
  const __bf16* x;
  const int *ids, *wbits;
  int* routes[NP];
  uint32_t *rdone[NP], *prows[NP], *rows_done[NP], *tsc[NP];
  uint8_t* tok[NP];
  unsigned long long* entry;
  uint32_t *rows_cnt, *plan_ready;
  PlanOut po;
  int* rec;         // [NC][36] tile records
  uint32_t* seen;   // [NC][32][4] first 16 bytes of each row the consumer read
};

__global__ void __launch_bounds__(256, 1) k_disp(Args a) {
  __shared__ unsigned long long s_c;
  __shared__ int lds[256 + 6 * 4 * 64];
  __shared__ int scratch[128], tile[36];
  const Ticket tk = entry_ticket(a.entry, GRID, &s_c);
  const int me = a.rank;
  if (tk.ticket == 0) {
    route_push<NP, MTPR, K>(me, a.ids, a.wbits, a.cur_tok, tk.slot, tk.epoch, a.routes, a.rdone);
    local_plan<NP, EPR, MTPR, K, TM>(me, a.routes[me] + (size_t)tk.slot * RL::RW, a.rdone[me], tk.slot, tk.epoch, a.po,
                                     a.plan_ready, 0, tk.epoch, lds);
  } else if (tk.ticket <= DB) {
    dedup_push<NP, EPR, MTPR, K, HID>(me, a.x, a.ids, a.cur_tok, DB, tk.ticket - 1, tk.slot, tk.epoch, a.tok, a.tsc,
                                      a.prows, a.rows_cnt, a.rows_done);
  } else {
    const int c = tk.ticket - 1 - DB;
    early_tile_plan<NP, EPR, MTPR, K, TM>(me, a.routes[me] + (size_t)tk.slot * RL::RW, a.rdone[me], tk.slot, tk.epoch, c,
                                          1, scratch, tile);
    early_tile_rows_wait<NP, MTPR>(me, tile, a.prows[me], tk.slot, tk.epoch, DB);
    if (threadIdx.x < 36) a.rec[c * 36 + threadIdx.x] = tile[threadIdx.x];
    if (threadIdx.x < tile[EARLY_VALID]) {
      const int enc = tile[threadIdx.x] & 0xffffff;
      const u32x4 v = __builtin_amdgcn_raw_buffer_load_b128(
          mkr(a.tok[me] + (size_t)(tk.slot * (NP * MTPR + 1) + enc) * HID), 0, 0, CP_SYS);
      for (int i = 0; i < 4; ++i) a.seen[(c * 32 + threadIdx.x) * 4 + i] = v[i];
    }
  }
}

// host model of mx_quant_copy_row (bit-exact: same scale math, e4m3fn RNE, no saturation needed after scaling)
static uint8_t f2e4m3fn(float f) {
  const uint8_t s = f < 0 ? 0x80 : 0;
  f = fabsf(f);
  int best = 0;
  double bd = 1e30;
  for (int c = 0; c <= 0x7e; ++c) {
    const double d = fabs((double)e4m3fn2f((uint8_t)c) - f);
    if (d < bd || (d == bd && (c & 1) == 0)) { bd = d; best = c; }
  }
  return s | (uint8_t)best;
}
static void hquant(const uint16_t* x, uint8_t* q, uint8_t* sc) {
  for (int g = 0; g < HID / 32; ++g) {
    float amax = 1e-10f;
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(hb2f(x[g * 32 + i])));
    const uint32_t wk = f2u_h(amax * u2f_h(0x3B124925u));
    int e8 = (int)((wk >> 23) & 0xff) + ((wk & 0x7fffff) ? 1 : 0);
    e8 = e8 > 255 ? 255 : e8;
    const float qs = u2f_h((uint32_t)(254 - e8) << 23);
    sc[g] = (uint8_t)e8;
    for (int i = 0; i < 32; ++i) q[g * 32 + i] = f2e4m3fn(hb2f(x[g * 32 + i]) * qs);
  }
}

int main() {
  int nd = 0;
  HK(hipGetDeviceCount(&nd));
  if (nd < NP) { printf("needs %d GPUs: FAIL\n", NP); return 1; }
  Sym sym[NP];
  Args base[NP];
  hipStream_t st[NP];
  std::vector<std::vector<uint16_t>> hx(NP);
  std::vector<std::vector<uint8_t>> hq(NP), hs(NP);
  for (int r = 0; r < NP; ++r) {
    HK(hipSetDevice(r));
    for (int q = 0; q < NP; ++q)
      if (q != r) { const hipError_t pe = hipDeviceEnablePeerAccess(q, 0); if (pe != hipSuccess && pe != hipErrorPeerAccessAlreadyEnabled) HK(pe); }
    auto um = [](size_t bytes) { void* p; HK(hipExtMallocWithFlags(&p, bytes, hipDeviceMallocUncached)); HK(hipMemset(p, 0, bytes)); return p; };
    sym[r] = Sym{(int*)um(2 * RL::RW * 4), (uint32_t*)um(2 * NP * 4), (uint32_t*)um(2 * NP * 64 * 4), (uint32_t*)um(2 * NP * 4),
                 (uint8_t*)um((size_t)NROWS * HID), (uint32_t*)um((size_t)NROWS * HID / 32)};
    hx[r] = rand_bf16((size_t)MTPR * HID, 100 + r, 3.f);
    hq[r].resize((size_t)MTPR * HID);
    hs[r].resize((size_t)MTPR * HID / 32);
    for (int t = 0; t < MTPR; ++t) hquant(&hx[r][(size_t)t * HID], &hq[r][(size_t)t * HID], &hs[r][(size_t)t * HID / 32]);
    Args& a = base[r];
    a.rank = r;
    a.x = (const __bf16*)dput(hx[r]);
    a.entry = dzero<unsigned long long>(1);
    a.rows_cnt = dzero<uint32_t>(1);
    a.plan_ready = dzero<uint32_t>(4);
    a.po = PlanOut{dzero<int>(MAXTILES), dzero<int>(MAXTILES), dzero<int>(MAXTILES), dzero<int>(EPR), dzero<int>(1),
                   dzero<int>(1), dzero<int>(MAXROWS), dzero<int>(MAXROWS)};
    a.rec = dzero<int>(NC * 36);
    a.seen = dzero<uint32_t>(NC * 32 * 4);
    HK(hipStreamCreate(&st[r]));
  }
  for (int r = 0; r < NP; ++r)
    for (int q = 0; q < NP; ++q) {
      base[r].routes[q] = sym[q].routes; base[r].rdone[q] = sym[q].rdone; base[r].prows[q] = sym[q].prows;
      base[r].rows_done[q] = sym[q].rows_done; base[r].tok[q] = sym[q].tok; base[r].tsc[q] = sym[q].tsc;
    }
  int fail = 0;
  uint32_t seed = 5;
  for (int call = 0; call < 2; ++call) {
    const int ct = call == 0 ? 64 : 48, slot = call & 1;
    const uint32_t ep = call + 1;
    std::vector<std::vector<int>> ids(NP, std::vector<int>(MTPR * K)), wb(NP, std::vector<int>(MTPR * K));
    for (int r = 0; r < NP; ++r) {
      for (int t = 0; t < MTPR; ++t) {
        std::vector<int> pick;
        while ((int)pick.size() < K) {   // distinct experts, skewed toward a few
          const int e = (lcg(seed) % 3 == 0) ? (int)(lcg(seed) % 16) * 16 : (int)(lcg(seed) % NE);
          if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
        }
        for (int k = 0; k < K; ++k) { ids[r][t * K + k] = pick[k]; wb[r][t * K + k] = (int)f2u_h(0.1f + 0.01f * k + 0.001f * t); }
      }
      HK(hipSetDevice(r));
      Args a = base[r];
      a.cur_tok = ct;
      a.ids = dput(ids[r]);
      a.wbits = dput(wb[r]);
      HK(hipMemset(sym[r].tok + (size_t)slot * (NP * MTPR + 1) * HID, 0xff, (size_t)(NP * MTPR + 1) * HID));
      HK(hipMemset(a.rec, 0xff, NC * 36 * 4));
      HK(hipDeviceSynchronize());
      base[r].cur_tok = ct;
      base[r].ids = a.ids;
      base[r].wbits = a.wbits;
    }
    for (int r = 0; r < NP; ++r) { HK(hipSetDevice(r)); k_disp<<<GRID, 256, 0, st[r]>>>(base[r]); }
    for (int r = 0; r < NP; ++r) { HK(hipSetDevice(r)); HK(hipStreamSynchronize(st[r])); }

    long bad_rows = 0, bad_flags = 0, bad_plan = 0, bad_early = 0, bad_seen = 0;
    for (int d = 0; d < NP; ++d) {
      HK(hipSetDevice(d));
      const auto tokb = dget(sym[d].tok + (size_t)slot * (NP * MTPR + 1) * HID, (size_t)NP * MTPR * HID);
      const auto tscb = dget((const uint8_t*)(sym[d].tsc + (size_t)slot * (NP * MTPR + 1) * HID / 128), (size_t)NP * MTPR * HID / 32);
      for (int s = 0; s < NP; ++s)
        for (int t = 0; t < ct; ++t) {
          bool to_d = false;
          for (int k = 0; k < K; ++k) to_d |= ids[s][t * K + k] / EPR == d;
          if (!to_d) continue;
          const size_t row = (size_t)s * MTPR + t;
          bad_rows += memcmp(&tokb[row * HID], &hq[s][(size_t)t * HID], HID) != 0;
          bad_rows += memcmp(&tscb[row * HID / 32], &hs[s][(size_t)t * HID / 32], HID / 32) != 0;
        }
      const auto pr = dget(sym[d].prows, 2 * NP * 64), rd = dget(sym[d].rows_done, 2 * NP), rt = dget(sym[d].rdone, 2 * NP);
      for (int s = 0; s < NP; ++s) {
        for (int p = 0; p < DB; ++p) bad_flags += pr[(slot * NP + s) * 64 + p] != ep;
        bad_flags += rd[slot * NP + s] != ep;
        bad_flags += rt[slot * NP + s] != ep;
      }
      bad_flags += dget(base[d].plan_ready, 1)[0] != ep;
      // host plan: local routes in entry order
      std::vector<std::vector<int>> ent(EPR);
      for (int s = 0; s < NP; ++s)
        for (int rte = 0; rte < ct * K; ++rte) {
          const int le = ids[s][rte] - d * EPR;
          if (le >= 0 && le < EPR) ent[le].push_back(s * RL::NR + rte);
        }
      std::vector<int> rbase(EPR), sm, sw, se, trb, te;
      int rows = 0;
      for (int le = 0; le < EPR; ++le) {
        rbase[le] = rows;
        const int tot = (int)ent[le].size(), nt = (tot + TM - 1) / TM;
        for (int t = 0; t < nt; ++t) { se.push_back(d * EPR + le); trb.push_back(rows + t * TM); te.push_back(std::min(tot - t * TM, TM)); }
        rows += nt * TM;
      }
      const auto gse = dget(base[d].po.sorted_expert, MAXTILES), gtrb = dget(base[d].po.tile_row_base, MAXTILES),
                 gte = dget(base[d].po.tile_expected, MAXTILES), gsm = dget(base[d].po.srcmap, MAXROWS),
                 gsw = dget(base[d].po.sweights, MAXROWS);
      bad_plan += dget(base[d].po.num_valid, 1)[0] != rows;
      for (size_t ti = 0; ti < se.size(); ++ti) bad_plan += gse[ti] != se[ti] || gtrb[ti] != trb[ti] || gte[ti] != te[ti];
      for (int le = 0; le < EPR; ++le)
        for (size_t i = 0; i < ent[le].size(); ++i) {
          const int e = ent[le][i], s = e / RL::NR, rte = e % RL::NR, tok = rte / K, ks = rte % K;
          const int row = rbase[le] + (int)i;
          bad_plan += gsm[row] != ((s * MTPR + tok) | (ks << 24));
          bad_plan += gsw[row] != wb[s][rte];
        }
      // every early tile record equals the plan's tile; the bytes read after the wait are the row's
      const auto rec = dget(base[d].rec, NC * 36);
      const auto seen = dget(base[d].seen, NC * 32 * 4);
      for (int c = 0; c < NC; ++c) {
        const int* r = &rec[c * 36];
        if (c < (int)se.size()) {
          bad_early += r[EARLY_EXPERT] != se[c] - d * EPR || r[EARLY_VALID] != te[c] || r[EARLY_MTILES] != (int)se.size();
          int mask = 0;
          for (int i = 0; i < TM; ++i) {
            const int want = i < te[c] ? gsm[trb[c] + i] : NP * MTPR;
            bad_early += r[i] != want;
            if (i < te[c]) {
              const int enc = want & 0xffffff, s = enc / MTPR, tok = enc % MTPR;
              mask |= 1 << s;
              bad_seen += memcmp(&seen[(c * 32 + i) * 4], &hq[s][(size_t)tok * HID], 16) != 0;
            }
          }
          bad_early += r[EARLY_SRCMASK] != mask;
        } else {
          bad_early += r[EARLY_EXPERT] != -1 || r[EARLY_VALID] != 0;
        }
      }
    }
    char nm[100];
    snprintf(nm, sizeof nm, "call %d (slot %d, %d tokens): fp8 rows + scales differing", call + 1, slot, ct);
    fail |= report(nm, (double)bad_rows, 0);
    snprintf(nm, sizeof nm, "call %d: ROUTES / PROWS / ROWS / plan-ready flags not at epoch", call + 1);
    fail |= report(nm, (double)bad_flags, 0);
    snprintf(nm, sizeof nm, "call %d: plan entries differing from the host model", call + 1);
    fail |= report(nm, (double)bad_plan, 0);
    snprintf(nm, sizeof nm, "call %d: early tile records differing from the plan", call + 1);
    fail |= report(nm, (double)bad_early, 0);
    snprintf(nm, sizeof nm, "call %d: row bytes a consumer read after its wait, wrong", call + 1);
    fail |= report(nm, (double)bad_seen, 0);
  }
  printf(fail ? "FAIL\n" : "PASS\n");
  return fail;
}
