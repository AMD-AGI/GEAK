"""Candidate for the toy layer: same layer class, all-reduce on the mk_runtime peer path.

Installed by the overlay as ``toyfw.layer.ToyLayer = MkToyLayer``; the overlay copies this
file next to its sitecustomize, so the vendored runtime is found via <task>/kernel_src.
"""

import os
import sys

_KS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kernel_src")
if _KS not in sys.path:
    sys.path.insert(0, _KS)

import torch  # noqa: E402

from toyfw.layer import ToyLayer as _Base  # noqa: E402

MAX_TOKENS = 64
TIMEOUT_US = 2_000_000


class MkToyLayer(_Base):
    _group = None
    _kernels = {}

    def _peer_group(self, device):
        if MkToyLayer._group is None:
            from mk_runtime import host
            cap = MAX_TOKENS * self.hidden
            MkToyLayer._group = host.PeerGroup(rank=self.rank, world_size=self.tp, device=device,
                                               buffers={"partial": 2 * cap * 2})
        return MkToyLayer._group

    def _kernel(self, n_elems):
        run = MkToyLayer._kernels.get(n_elems)
        if run is None:
            from mk_runtime import selftest_kernels as sk
            run = sk.build_allreduce(n_ranks=self.tp, n_elems=n_elems, dtype="bf16",
                                     slot_elems=MAX_TOKENS * self.hidden)
            MkToyLayer._kernels[n_elems] = run
        return run

    def forward(self, x, residual):
        # The shape test must give the same answer on every rank: all ranks take one path.
        if self.tp == 1 or x.dtype != torch.bfloat16 or x.shape[0] > MAX_TOKENS:
            return super().forward(x, residual)
        from flydsl.expr.typing import Int32, Int64
        from mk_runtime import device as d
        part, res = self.partial(x, residual)
        g = self._peer_group(part.device)
        out = torch.empty_like(part)
        self._kernel(part.numel())(
            Int32(self.rank), Int64(g.region), Int64(g.region_ptrs_dev.data_ptr()),
            Int64(g.buffer_ptrs_dev["partial"].data_ptr()), Int64(g.buffers["partial"].data_ptr()),
            Int64(part.data_ptr()), Int64(out.data_ptr()), Int64(d.ticks_for_us(TIMEOUT_US)),
            stream=torch.cuda.current_stream())
        return out, res

    @classmethod
    def mk_close(cls):
        if cls._group is not None:
            cls._group.raise_if_error()
            cls._group.close()
            cls._group = None
