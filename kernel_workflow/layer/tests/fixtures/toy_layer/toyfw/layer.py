"""A tensor-parallel layer tail: fused add + RMSNorm, row-parallel matmul, all-reduce.

Shaped like the post-attention half of a decoder layer so the harness exercises the same
seams a real layer task has: per-rank weight shards, a collective, and a class whose
``forward`` the candidate replaces.
"""

import torch
import torch.distributed as dist
from torch import nn


def reference_weights(hidden, seed):
    """Full (unsharded) fp32 weights; every rank derives the same tensors from ``seed``."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    norm_w = 1.0 + 0.1 * torch.randn(hidden, generator=g)
    w = torch.randn(hidden, hidden, generator=g) / hidden ** 0.5
    return norm_w, w


class ToyLayer(nn.Module):
    def __init__(self, hidden, *, seed=1234, eps=1e-6, dtype=torch.bfloat16, device="cuda"):
        super().__init__()
        self.hidden, self.eps = hidden, eps
        self.tp, self.rank = dist.get_world_size(), dist.get_rank()
        if hidden % self.tp:
            raise ValueError(f"hidden {hidden} not divisible by tp {self.tp}")
        k = hidden // self.tp
        self.lo, self.hi = self.rank * k, (self.rank + 1) * k
        norm_w, w = reference_weights(hidden, seed)
        self.norm_w = nn.Parameter(norm_w.to(device=device, dtype=dtype), requires_grad=False)
        self.w_shard = nn.Parameter(w[:, self.lo:self.hi].contiguous().to(device=device, dtype=dtype),
                                    requires_grad=False)

    def partial(self, x, residual):
        """(this rank's un-reduced output, new residual)."""
        h = x.float() + residual.float()
        res = h.to(x.dtype)
        y = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps) * self.norm_w.float()
        part = y.to(x.dtype)[:, self.lo:self.hi] @ self.w_shard.t()
        return part.contiguous(), res

    def forward(self, x, residual):
        part, res = self.partial(x, residual)
        dist.all_reduce(part)
        return part, res
