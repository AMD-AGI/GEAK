"""L4 MonoKernel adapter — the ONLY file the implementer edits (plus anything new under kernel_src/).

candidate_bind (meta.json): sglang.srt.models.deepseek_v4:DeepseekV4PlatformDecoderLayer
                            -> kernel_src/mk_adapter.py:MkDeepseekV4PlatformDecoderLayer
As shipped: the native forward unchanged (selfcheck stub_vs_native).

Contract (KF MonoKernel UT interface spec §4.3):
  * forward signature and return value identical to the native one;
  * inside the range declared in support.json run the MonoKernel, otherwise call super().forward
    (prefill / extend, width > supported, other TP, the DSpark draft layers);
  * CUDA/HIP-graph capturable (no host sync, no allocation inside capture);
  * KV writes bit-exact (meta.acceptance.exact_outputs).
"""
from typing import Optional, Tuple

import torch

from sglang.srt.models.deepseek_v4 import DeepseekV4PlatformDecoderLayer


class MkDeepseekV4PlatformDecoderLayer(DeepseekV4PlatformDecoderLayer):
    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        forward_batch,
        input_ids_global: torch.Tensor,
        prev_residual: Optional[torch.Tensor] = None,
        prev_post: Optional[torch.Tensor] = None,
        prev_comb: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        # if forward_batch.forward_mode.is_target_verify() and _supported(self, forward_batch):
        #     return _monokernel_forward(self, positions, hidden_states, input_ids, forward_batch,
        #                                input_ids_global, prev_residual, prev_post, prev_comb)
        return super().forward(positions, hidden_states, input_ids, forward_batch, input_ids_global,
                               prev_residual, prev_post, prev_comb)
