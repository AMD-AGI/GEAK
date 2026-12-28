# WRITTEN FOR: SGLang 5d9c956f8e (0.0.0+g5d9c956f8e) / ca4bedfffa, DeepSeek-V4 DeepseekV4PlatformDecoderLayer on ROCm
# (gfx942); ../support.json = the KF example values it pairs with (DSpark target_verify, Q 6, TP 2). EXAMPLE, not a
# template (MKSLIM3-T3): the handback template (knowledge/handback_template/) is framework-neutral; copy this file
# only for that build and re-read every framework name below at the installed source after a bump
# (skills/layer-direct/references/adapter.md "After a framework bump").
"""L4 MonoKernel adapter — the ONLY file the implementer edits (plus anything new under kernel_src/).

candidate_bind (meta.json): sglang.srt.models.deepseek_v4:DeepseekV4PlatformDecoderLayer
                            -> kernel_src/mk_adapter.py:MkDeepseekV4PlatformDecoderLayer
As shipped: the native forward unchanged (selfcheck stub_vs_native): MK_CASES is empty, nothing else is imported.

Contract (KF MonoKernel UT interface spec §4.3):
  * forward signature and return value identical to the native one;
  * inside the range declared in support.json run the MonoKernel, otherwise call super().forward
    (prefill / extend, width > supported, other TP, the DSpark draft layers);
  * CUDA/HIP-graph capturable (no host sync, no allocation inside capture);
  * KV writes bit-exact (meta.acceptance.exact_outputs).

Which calls run the MonoKernel (GEAK layer workflow): ``MK_CASES``, the ``(phase, T, Q)`` triples of support.json
``cases`` (decode: Q 1, T = R requests; target_verify: Q speculative tokens per request, T = R x Q rows; chain verify
only), checked by ``handback.py check`` (a triple outside support.json is a problem). Per call the step view reader
``kernel_src/mk_step_view.py`` (a copy of ``knowledge/framework_views/sglang_v0_5_23/step_view.py`` adapted to the
installed SGLang: forward_mode, out_cache_loc / seq_lens rows, spec_info draft_token_num / num_tokens_per_req / topk /
ragged_verify_layout; metadata only, capture-safe) turns the ForwardBatch into a ``mk.step_view/1`` dict, the neutral
``mk_runtime.step`` classifies it and ``admit`` refuses anything else:
tree verify, ragged verify, T != R x Q, another Q or T, prefill / extend / draft. The KF example support.json
(``phases: ["target_verify"]``, widths 6..48: DSpark, Q 6) would be
``MK_CASES = tuple(("target_verify", w, 6) for w in (6, 12, 18, 24, 30, 36, 42, 48))`` as a literal.
A decode R 12 and a verify R 4 x Q 3 step share T 12: key launch / state caches by ``mk_step.key(step)``.
Draft layers and draft steps are excluded first, before ``step_of`` / ``admit`` (the kernel was frozen and checked for
the target model's layer only; SGLang draft forwards are NOT told apart by ``forward_mode`` alone):
  * a draft LAYER runs native on every call: ``_draft_layer`` (``is_nextn`` True on the layer, its ``mlp`` or its
    ``self_attn``). SGLang 5d9c956f8e / ca4bedfffa build the DSv4 MTP decoder (deepseek_v4_nextn) and the DSpark
    stages with ``is_nextn=True`` through the same DeepseekV4PlatformDecoderLayer class on ROCm; that class does not
    keep the flag, its ``mlp`` (DeepseekV2MoE) does (DeepseekV2DecoderLayer keeps it on the layer). DSpark / DFlash
    draft blocks run as TARGET_VERIFY with a DFlashVerifyInput, so only this layer check excludes them;
  * a draft STEP runs native: a DECODE batch whose ``spec_info`` is set and is not a verify input
    (``mk_step.draft_step``: EAGLE / MTP ``EagleDraftInput``, ``FrozenKVMTPDraftInput``, ...; the EAGLE / frozen-KV
    MTP draft workers and draft CUDA-graph runners run DECODE). ``step_of`` refuses it as well. Plain decode and the
    target model's decode carry no spec_info (with speculative decoding the target only runs TARGET_VERIFY);
  * a model whose draft decoder records no ``is_nextn`` (e.g. Glm4MoeDecoderLayer) is covered by the step rule for
    EAGLE / MTP only: such an adapter must add its own draft-layer test before binding a class the draft model shares.
Then the phase, from ``forward_mode``, before any width: only a DECODE step, or a TARGET_VERIFY step when MK_CASES
lists a target_verify triple, goes on; every other step (prefill / extend / mixed, draft_extend, idle, a verify step
of a decode-only MK_CASES) runs native without reaching a width check, so a verify step of R x Q rows never reaches a
decode width-T path (``mk_runtime.guard.admit`` checks the width only).
"""
from typing import Optional, Tuple

import torch

from sglang.srt.models.deepseek_v4 import DeepseekV4PlatformDecoderLayer

MK_CASES = ()      # ((phase, T, Q), ...) == support.json "cases"; empty: every call runs native


def _monokernel_forward(layer, step, positions, hidden_states, input_ids, forward_batch, input_ids_global,
                        prev_residual, prev_post, prev_comb):
    """The fused layer for one admitted ``step`` (``(phase, T, R, Q)``): the implementer's kernel call (behind
    ``mk_runtime.guard.admit`` / ``guard.call``, docs/handback.md)."""
    raise NotImplementedError


def _draft_layer(layer):
    """True for an SGLang draft decoder (nextn / MTP / DSpark): ``is_nextn`` on the layer, its mlp or its self_attn
    (module doc). Metadata only (python attributes), capture-safe."""
    return any(getattr(o, "is_nextn", False) is True
               for o in (layer, getattr(layer, "mlp", None), getattr(layer, "self_attn", None)))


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
        # 0. a draft layer (nextn / MTP / DSpark) never reaches the kernel (module doc)
        if MK_CASES and not _draft_layer(self):
            # 1. the phase, from forward_mode, before any width (module doc): decode, or target_verify only when
            #    MK_CASES lists it; anything else (extend, draft_extend, a verify step of a decode-only MK_CASES, ...)
            #    is None
            fm = forward_batch.forward_mode
            phase = ("decode" if fm.is_decode() else "target_verify" if fm.is_target_verify() else None)
            if phase is not None and any(c[0] == phase for c in MK_CASES):
                from mk_runtime import step as mk_step      # kernel_src/mk_runtime/step.py (the shared runtime)
                from mk_step_view import view_of            # kernel_src/mk_step_view.py (the adapted reader)
                view = view_of(forward_batch)
                # 2. a draft step (DECODE carrying a draft spec_info): native, before step_of / admit
                if mk_step.draft_step(view):
                    return super().forward(positions, hidden_states, input_ids, forward_batch, input_ids_global,
                                           prev_residual, prev_post, prev_comb)
                # 3. the (phase, T, Q) triple: exactly MK_CASES (decode T = R, verify T = R x Q, chain, static Q)
                st = mk_step.step_of(view)
                ok, why = mk_step.admit(MK_CASES, st)
                if ok and st[0] == phase:
                    # a decode width-T path (guard.admit) goes inside, behind this phase check
                    return _monokernel_forward(self, st, positions, hidden_states, input_ids, forward_batch,
                                               input_ids_global, prev_residual, prev_post, prev_comb)
                mk_step.skip_once(self, st, why or f"step phase {st[0]} != forward_mode {phase}")  # one line per shape
        # every step outside MK_CASES (all of them when it is empty): native
        return super().forward(positions, hidden_states, input_ids, forward_batch, input_ids_global,
                               prev_residual, prev_post, prev_comb)
