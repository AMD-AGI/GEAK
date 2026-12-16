// entry_ticket.h -- roles by arrival order and the call's gate epoch, for a persistent multi-rank MoE kernel.
// What: thread 0 of every CTA adds 1 to a 64-bit entry counter (agent scope) at entry; c = old value,
//   ticket = c % grid (role: 0 = owner, 1..DB = producers, the rest consumers), generation = c / grid,
//   epoch = generation + 1 (the value every flag of this call carries), slot = generation & 1 (parity buffers).
//   Roles follow arrival, not blockIdx: the CTAs that arrive first are resident, so the producers everyone waits on
//   are always running (a role bound to a high blockIdx that is not yet resident deadlocks the grid).
// Why the parity slot needs no gate for pre-gate pushes: when a rank enters call N+1, every peer has passed call N's
//   gate, so call N-1's readers of slot (N+1) & 1 are done.
// Preconditions: counter zeroed once; every CTA of every call takes exactly one ticket; grid fixed across calls.
// Source: moe_ep4_1L (MegaMoE EP4 one-launch kernel, AITER FlyDSL, kernels/mega_moe/mega_moe_stage1.py
//   lines 330-346 and 357), re-expressed in HIP. The FlyDSL kernel ran on card.
// Verified in: that kernel, MegaMoE EP4, 1 launch, 1.35x at 64 tokens/rank, MI355X 12-10; this header in
//   test_dispatch_plan.hip (4 GPUs).
#pragma once
#include "../common/sync.h"

struct Ticket { int ticket; uint32_t epoch; int slot; };

__device__ __forceinline__ Ticket entry_ticket(unsigned long long* entry_count, int grid, unsigned long long* s_c) {
  if (threadIdx.x == 0) *s_c = __hip_atomic_fetch_add(entry_count, 1ull, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  __syncthreads();
  const unsigned long long c = *s_c;
  __syncthreads();
  const unsigned long long gen = c / (unsigned long long)grid;
  return Ticket{(int)(c - gen * grid), (uint32_t)(gen + 1), (int)(gen & 1)};
}
