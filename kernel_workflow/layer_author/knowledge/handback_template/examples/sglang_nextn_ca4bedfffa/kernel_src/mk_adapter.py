# WRITTEN FOR: SGLang ca4bedfffa (ca4bedfffae1fb248bbb55aaf9177c37f95d7d19, container w3-glm53), the NextN / MTP draft
# model entry DeepseekModelNextN (python/sglang/srt/models/deepseek_nextn.py) on ROCm (gfx942), EAGLE / NEXTN chain
# drafts (topk 1, speculative_num_draft_tokens 6, num_steps 5); ../support.json = the drafter values it pairs with
# (draft_extend R x 6 / draft_decode R x 1, R 1 / 4, TP 2). EXAMPLE, not a template, written by session mkdraft2
# (MKDRAFT-4, DRAFTER_DESIGN 5 / 11): the ADMISSION and TAIL skeleton of a drafter adapter. The kernel call
# (_monokernel_forward, _guard_tensors, _build_slot) is the implementer's. Re-read every framework name below at the
# installed source after a bump (skills/layer-direct/references/adapter.md "After a framework bump").
"""L4 MonoKernel DRAFTER adapter (SGLang): the draft model entry, routed per call, the native tail after the kernel.

candidate_bind (meta.json): sglang.srt.models.deepseek_nextn:DeepseekModelNextN
                            -> kernel_src/mk_adapter.py:MkDeepseekModelNextN
As shipped: the native forward unchanged (MK_CASES empty; MK_FROZEN's attention_backend unset refuses anyway).

Why this class (DRAFTER_DESIGN 5, 11.1): in ca4 ``DeepseekModelNextN.forward(input_ids, positions, forward_batch,
input_embeds=None)`` [deepseek_nextn.py:163] is the whole draft step: embedding (:140), the entry
``eh_proj(cat(enorm(e), hnorm(h)))`` (ROCm: ``_is_cuda`` False -> the cat path, :203-222), the decoder layer with the
reused seed (``IndexTopKShareState.from_mtp_carry`` -> ``prev_topk_indices``, :226-233), then ``complete_output`` and
``final_norm(..., shared_head.norm)`` (:234-238) and the seed publish (:240-241). The draft model is its own owner: a
target adapter rebinds the decoder layer class and excludes ``is_nextn`` layers, so the two adapters never meet.

Per call (``mk_runtime.step_draft.DraftGate.decide``, capture safe -- python attributes and tensor shapes only):
  0. ``rot_weight`` (an NPU-only rotation of h, :106-111) not None, a speculative algorithm other than the frozen
     one, another TP size / MTP layer count, or a SERVER the drafter was not frozen for -- speculative_num_draft_tokens
     != the frozen Q, speculative_num_steps - 1 != the frozen chain, a context length above support.json max_context
     (these are per server, not per call: under graph replay no python runs per step, so a decode step cannot know
     its Q / chain position / context; the hand-back's q_per_req / chain / context fallback legs check exactly
     this): native for every draft call (logged once);
  1. the view (``kernel_src/mk_draft_view.py``: DRAFT_EXTEND_V2 -> draft_extend R x Q, DECODE with a draft spec_info
     -> draft_decode R x 1; anything else -- the draft extend after a prefill (EXTEND), idle, a target step -- is not
     a draft view) admitted by ``MK_CASES`` (the drafter's (phase, T, Q) triples == support.json ``cases``);
  2. ``draft_route`` (DRAFTER_DESIGN 5): R in the frozen set, T == R x frozen Q / T == R, the reused seed int32 2-D
     >= T rows of the frozen width, the extend's capture buffer, a rejection-sampled batch that is not all greedy ->
     native;
  3. the draft attention backend once per mode; the first call of each (phase, T, Q) eager (ca4 runs two eager
     warmups per captured shape, full_cuda_graph_backend.capture_one, so it is; a first call under capture is refused
     for good and logged ``[mk_step] {"event": "skipped", "reason": "first draft call under graph capture", ...}``);
  4. ``mk_runtime.guard.admit(model, <this kernel_src>, ..., group=<TP cpu group>)``: the drafter's own kernel_src,
     mk_guard.json (eh_proj / enorm / hnorm / decoder.* weights) and mk_kv_layout.json (the DRAFT KV pool); one rank
     refusing makes every rank native.
The kernel path (``_draft_forward``): the native embedding (v1), the kernel (entry + decoder layer: ``(hidden,
residual[, seed_out])`` + the draft KV writes), the residual pair handed back to SGLang's residual stream as the
decoder leaves it (``import_replay_handoff`` of a plain-add pair), then the NATIVE ``complete_output`` +
``final_norm(shared_head.norm)`` (the tail is native and not counted by the census), then the seed published through
SGLang's own ``IndexTopKShareState.update`` / ``publish`` (the extend's top-k goes through ``write_mtp_seed``: the
selected rows, the backend's ``prepare_mtp_seed_indices``). Per (phase, T, Q): one runtime slot (scratch, PeerGroup,
launcher: ``_build_slot``) and its epoch (``DraftGate.slot`` / ``next_epoch``).
"""
import os
import sys

MK_CASES = ()      # ((phase, T, Q), ...) == support.json "cases" (draft_extend / draft_decode); empty: native
# the frozen drafter declaration (meta.mt.draft + facts/draft.json), as literals: mk_runtime.step_draft.frozen_problems
MK_FROZEN = {"q_per_req": 6, "num_reqs": [1, 4], "seed": {"reuse": True, "width": 2048},
             "attention_backend": None}      # facts/draft.json attention backend; None refuses every call
MK_ALGORITHMS = ("EAGLE", "NEXTN")           # the frozen speculative algorithm (NEXTN aliases EAGLE in ca4)
MK_TP = 2                                    # support.json "tp" (another TP size: native)
MK_MTP_LAYERS = 1                            # the frozen number of MTP layers (config num_nextn_predict_layers)
MK_CHAIN = 4                                 # meta.mt.draft.chain (speculative_num_steps - 1)
MK_MAX_CONTEXT = 8192                        # support.json "max_context" (a longer server context: native)

_KS = os.path.dirname(os.path.abspath(__file__))
_GATE = []

from sglang.srt.models.deepseek_nextn import DeepseekModelNextN  # noqa: E402


def _gate():
    if not _GATE:
        from mk_runtime import step_draft as mk_step   # kernel_src/mk_runtime/step_draft.py (the shared runtime)
        _GATE.append(mk_step.DraftGate(MK_CASES, MK_FROZEN))
    return _GATE[0]


def _spec():
    from sglang.srt.runtime_context import get_spec
    return get_spec()


def _capturing():
    torch = sys.modules.get("torch")
    try:
        return bool(torch is not None and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001 -- no device runtime: nothing is being captured
        return False


def _attention_backend():
    from sglang.srt.model_executor.forward_context import get_attn_backend
    try:
        return getattr(get_attn_backend(), "decode_attention_backend_str", None)
    except Exception:  # noqa: BLE001 -- unknown: DraftGate refuses it
        return None


def _tp_group():
    from sglang.srt.distributed import get_tp_group
    return get_tp_group().cpu_group


def _tp_size():
    from sglang.srt.distributed import get_tp_group
    return getattr(get_tp_group(), "world_size", None)


def _mtp_layers():
    """``num_nextn_predict_layers`` of the served checkpoint's config.json (None: unreadable -> refused)."""
    import json
    from sglang.srt.runtime_context import get_model
    try:
        with open(os.path.join(get_model().model_path, "config.json")) as fh:
            return int(json.load(fh)["num_nextn_predict_layers"])
    except Exception:  # noqa: BLE001 -- unknown: refused
        return None


def _context_length():
    """The server's context length (ca4 ``get_model().context_length``; None: unreadable -> refused)."""
    from sglang.srt.runtime_context import get_model
    try:
        return getattr(get_model(), "context_length", None)
    except Exception:  # noqa: BLE001 -- unknown: refused
        return None


def _static_refusal(model):
    """Why this draft model never runs the kernel (constant per instance / server), or None."""
    if getattr(model, "rot_weight", None) is not None:
        return "rot_weight is set (an NPU-only rotation of the hidden states): not frozen"
    tp = _tp_size()
    if tp != MK_TP:
        return f"tp {tp!r} != the frozen {MK_TP}"
    n = _mtp_layers()
    if n != MK_MTP_LAYERS:
        return f"num_nextn_predict_layers {n!r} != the frozen {MK_MTP_LAYERS} (several MTP layers / unreadable)"
    alg = getattr(getattr(_spec(), "speculative_algorithm", None), "name", None) or \
        str(getattr(_spec(), "speculative_algorithm", "")).split(".")[-1]
    if alg.upper() not in MK_ALGORITHMS:
        return f"speculative algorithm {alg!r} is not the frozen {MK_ALGORITHMS}"
    q = getattr(_spec(), "speculative_num_draft_tokens", None)
    if q != MK_FROZEN["q_per_req"]:
        return f"speculative_num_draft_tokens {q!r} != the frozen q_per_req {MK_FROZEN['q_per_req']}"
    steps = getattr(_spec(), "speculative_num_steps", None)
    if not isinstance(steps, int) or steps - 1 != MK_CHAIN:
        return f"speculative_num_steps {steps!r}: chain != the frozen {MK_CHAIN}"
    ctx = _context_length()
    if not isinstance(ctx, int) or ctx > MK_MAX_CONTEXT:
        return f"context_length {ctx!r} > the frozen max_context {MK_MAX_CONTEXT} (or unreadable)"
    return None


def _guard_tensors(model, forward_batch):
    """``{name: tensor}`` of the DRAFT KV pool / block tables the kernel gets, keyed as kernel_src/mk_guard.json
    ``tensors`` (the implementer's: e.g. the draft runner's token_to_kv_pool buffers)."""
    raise NotImplementedError


def _admit(model, forward_batch):
    from mk_runtime import guard
    return guard.admit(model, _KS, lambda: _guard_tensors(model, forward_batch), group=_tp_group)


def _build_slot(model, step):
    """The runtime state of one (phase, T, Q): scratch, PeerGroup, launcher (the implementer's; built on the
    admitting eager call)."""
    raise NotImplementedError


def _monokernel_forward(model, step, e, h, positions, forward_batch, seed, slot, epoch):
    """The fused entry + decoder layer for one admitted draft ``step``: returns ``(hidden, residual, seed_out)``
    (``seed_out``: the step's top-k, draft_extend only, else None) and writes the draft KV rows (the implementer's)."""
    raise NotImplementedError


def _draft_forward(model, step, input_ids, positions, forward_batch, input_embeds):
    from mk_runtime import step_draft as mk_step
    from sglang.srt.layers.attention.index_topk_share import IndexTopKShareState
    from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
    from sglang.srt.layers.layer_boundary.residual.add_norm import PLAIN_ADD
    g = _gate()
    e = input_embeds if input_embeds is not None else model.embed_input_ids(input_ids, forward_batch)   # native (v1)
    h = forward_batch.spec_info.hidden_states
    share = IndexTopKShareState.from_mtp_carry(forward_batch)
    slot = g.slot(model, step, lambda: _build_slot(model, step))
    hidden, residual, seed_out = _monokernel_forward(model, step, e, h, positions, forward_batch, share.topk_indices,
                                                     slot, g.next_epoch(model, step))
    # the decoder's output pair back into SGLang's residual stream, then the NATIVE tail (DRAFTER_DESIGN 11.1)
    hidden = residual_batch.import_replay_handoff(residual_batch.ReplayHandoff(hidden, residual, PLAIN_ADD, False),
                                                  forward_batch)
    hidden = residual_batch.complete_output(hidden, forward_batch)
    if not forward_batch.forward_mode.is_idle():
        hidden = residual_batch.final_norm(hidden, forward_batch, model.shared_head.norm)
    # the seed through SGLang's own path: the extend's top-k (selected rows, backend transform), else the reused one
    share.update(seed_out if step[0] == mk_step.DRAFT_EXTEND else share.topk_indices)
    share.publish()
    return hidden


class MkDeepseekModelNextN(DeepseekModelNextN):
    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        if MK_CASES:
            from mk_runtime import guard
            from mk_runtime import step_draft as mk_step
            from mk_draft_view import call_of, view_of      # kernel_src/mk_draft_view.py (the adapted reader)
            why = _static_refusal(self)
            if why is not None:
                mk_step.skip_once(self, None, why)
            else:
                spec = _spec()
                view = view_of(forward_batch, getattr(spec, "speculative_eagle_topk", None))
                call = call_of(forward_batch, getattr(spec, "speculative_use_rejection_sampling", None),
                               _attention_backend())
                ok, st = _gate().decide(self, view, call, _capturing(), lambda: _admit(self, forward_batch))
                if ok:
                    return guard.call(
                        self, _KS, lambda: _draft_forward(self, st, input_ids, positions, forward_batch, input_embeds),
                        lambda: super(MkDeepseekModelNextN, self).forward(input_ids, positions, forward_batch,
                                                                          input_embeds))
        return super().forward(input_ids, positions, forward_batch, input_embeds)
