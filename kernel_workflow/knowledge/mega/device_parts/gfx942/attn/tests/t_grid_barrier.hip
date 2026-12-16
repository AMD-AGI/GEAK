// t_grid_barrier.hip -- flag_barrier and bar_arrive/bar_wait: every block writes its phase value, passes the barrier,
// then reads its neighbour's value; repeated launches check monotone generations (graph-replay safety).
// Grids as in the sources: 608 = 2 x 304 CUs (30B: cus * occupancy, % 8 == 0; 32B: GRID 608) plus 300 (bar_sync only).
#include "../grid_barrier.h"
#include "test_util.h"

constexpr int PH = 6;

__global__ __launch_bounds__(256) void k_flag(unsigned* slots, int* data, int* err) {
  unsigned gen = mka::flag_barrier_init(slots);
  const int nb = gridDim.x;
  for (int ph = 0; ph < PH; ph++) {
    if (threadIdx.x == 0) data[ph * nb + blockIdx.x] = ph * 100000 + blockIdx.x;
    mka::flag_barrier(slots, gen);
    const int nbr = (blockIdx.x + 1 + 37 * ph) % nb;
    if (threadIdx.x == 0 && data[ph * nb + nbr] != ph * 100000 + nbr) atomicAdd(err, 1);
  }
}

__global__ __launch_bounds__(256) void k_bar(unsigned* bar, int* data, int* err) {
  const int nb = gridDim.x;
  for (int ph = 0; ph < PH; ph++) {
    if (threadIdx.x == 0) data[ph * nb + blockIdx.x] = ph * 100000 + blockIdx.x;
    if (ph & 1) {
      const unsigned g = mka::bar_arrive(bar + 1024 * (ph % 3));
      mka::bar_wait(bar + 1024 * (ph % 3), g);
    } else {
      mka::bar_sync(bar + 1024 * (ph % 3));
    }
    const int nbr = (blockIdx.x + 1 + 37 * ph) % nb;
    if (threadIdx.x == 0 && data[ph * nb + nbr] != ph * 100000 + nbr) atomicAdd(err, 1);
  }
}

int main() {
  int fails = 0;
  unsigned* slots = dzero<unsigned>(4096);
  unsigned* bars[2] = {dzero<unsigned>(3 * 1024), dzero<unsigned>(3 * 1024)};  // one counter set per grid size
  int* data = dzero<int>(PH * 1024);
  int* err = dzero<int>(1);
  for (int rep = 0; rep < 3; rep++) {
    HK(hipMemset(data, 0xff, PH * 1024 * sizeof(int)));
    hipLaunchKernelGGL(k_flag, dim3(608), dim3(256), 0, 0, slots, data, err);
    HK(hipDeviceSynchronize());
    for (int gi = 0; gi < 2; gi++) {
      HK(hipMemset(data, 0xff, PH * 1024 * sizeof(int)));
      hipLaunchKernelGGL(k_bar, dim3(gi ? 300 : 608), dim3(256), 0, 0, bars[gi], data, err);
      HK(hipDeviceSynchronize());
    }
  }
  const int e = dget(err, 1)[0];
  fails += report("grid barriers (flag 608, counter 608/300) x3", e, 0);
  return fails;
}
