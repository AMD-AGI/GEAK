# WRITTEN FOR: vLLM 0.32.1rc1.dev602 (5d35ce393), GLM-5.1-FP8 / DeepSeek-V3.2 DeepseekV32DecoderLayer
# (vllm/models/deepseek_v32/amd/model.py) on ROCm (gfx942), MTP speculative decoding (num_speculative_tokens 3, Q 4);
# ../support.json = the T26-shaped values it pairs with (dense layers 1, 2, decode + target_verify, TP 2). EXAMPLE, not a
# template (MKSLIM3-T3), written by session mktv1 (DECISIONS MKTV-2): the ADMISSION skeleton of a vLLM adapter whose
# decoder class is shared with a draft block. The kernel call (_monokernel_forward, guard.admit / guard.call) is the
# implementer's. Re-read every framework name below at the installed source after a bump
# (skills/layer-direct/references/adapter.md "After a framework bump").
"""L4 MonoKernel adapter (vLLM): admission order -- IDENTITY first, then the step, then the guard.

candidate_bind (meta.json): vllm.models.deepseek_v32.amd.model:DeepseekV32DecoderLayer
                            -> kernel_src/mk_adapter.py:MkDeepseekV32DecoderLayer
As shipped: the native forward unchanged (MK_CASES / MK_LAYERS empty, MK_NUM_HIDDEN_LAYERS None).

0. The layer's identity (``_target_layer``), before anything else, decided once per instance:
   the kernel was frozen and checked for the TARGET model's layers in support.json ``layers`` only. vLLM 0.32 builds
   the MTP draft block from the SAME class: ``DeepseekV32MultiTokenPredictorLayer.mtp_block =
   DeepseekV32DecoderLayer(vllm_config, prefix, config=draft hf_config, ...)`` [vllm@5d35ce393
   models/deepseek_v32/amd/mtp.py:48,69], with the MTP layer's prefix ``model.layers.78`` (``f"{prefix}.layers.{idx}"``
   from ``mtp_start_layer_idx = config.num_hidden_layers``, mtp.py:107-116) -> ``layer_idx`` 78 (amd/model.py:63:
   ``layer_idx = int(prefix.split(".")[-1])``). vLLM
   numbers every draft decoder layer from ``num_hidden_layers`` (MTP; EAGLE ``start_layer_id``), so a target layer
   is ``layer_idx < num_hidden_layers``. The vLLM step view has NO draft flag (framework_views/vllm_v0_32/
   step_view.py: ``draft`` None) and a draft step is decode-shaped (T == R): without this check a decode-shaped
   draft call passes ``mk_step.admit`` and runs the target kernel on the draft block's weights / KV.
   Admitted iff: the index is known (``layer_idx``; a ``prefix`` ending ``layers.<i>`` must agree), it is in
   ``MK_LAYERS`` (== support.json ``layers``) AND it is below ``MK_NUM_HIDDEN_LAYERS`` (the target config's
   ``num_hidden_layers``, frozen; never read from the draft block's own config). Anything else: native, one
   ``[mk_step] skipped`` line (reason names the index) per instance.
   Do NOT rely on the call's shape (today's MTP passes ``residual=None`` [mtp.py:95]; a framework change can pass
   one) nor on the overlay's rebind order (a sitecustomize ``setattr`` after ``deepseek_v32/__init__`` imported
   ``amd.mtp`` leaves ``mtp_block`` the native class; a forward patch or a class swap does not).
1. The step: this layer's attention metadata (forward context ``attn_metadata[self.self_attn.layer_name]``) ->
   ``kernel_src/mk_step_view.py`` (copy of knowledge/framework_views/vllm_v0_32/step_view.py) -> ``mk_runtime.step``
   ``step_of`` / ``admit(MK_CASES, st)``: decode (T = R) and chain target_verify (T = R x Q) of the frozen triples;
   prefill / mixed / ragged / another Q: native (``skip_once``). Key launch / state caches by ``mk_step.key(st)``.
2. ``guard.admit`` / ``guard.call`` (references/adapter.md "Guard"), inside ``_monokernel_forward``.
Metadata only (python ints / attributes), rank-identical, CUDA-graph capturable.
"""
import os
import re
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_KS = (_HERE if os.path.isfile(os.path.join(_HERE, "mk_runtime", "__init__.py"))
       else os.path.join(os.environ.get("MK_TASK_DIR") or os.path.dirname(_HERE), "kernel_src"))
if _KS not in sys.path:
    sys.path.insert(0, _KS)

from vllm.models.deepseek_v32.amd.model import DeepseekV32DecoderLayer  # noqa: E402

MK_CASES = ()                  # ((phase, T, Q), ...) == support.json "cases"; empty: every call runs native
MK_LAYERS = ()                 # == support.json "layers" (target layer indices); empty: every call runs native
MK_NUM_HIDDEN_LAYERS = None    # the TARGET config's num_hidden_layers (78 for GLM-5.1); None: every call runs native
_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)$")


_NAME_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def _layer_index(layer):
    """The decoder layer's index: ``layer_idx`` (vLLM sets it from the prefix, amd/model.py:63). Cross-checked with the
    index in ``self_attn.layer_name`` (``model.layers.<i>.self_attn...``, the name the forward context keys this
    layer's attention metadata by) and a ``prefix`` attribute ending ``layers.<i>`` when the class keeps one (vLLM 0.32
    DeepseekV32DecoderLayer keeps none): every index present must agree; None when unknown or disagreeing."""
    idx = getattr(layer, "layer_idx", None)
    if isinstance(idx, bool) or not isinstance(idx, int):
        idx = None
    seen = [] if idx is None else [idx]
    m = _IDX_RE.search(str(getattr(layer, "prefix", "") or ""))
    if m:
        seen.append(int(m.group(1)))
    m = _NAME_RE.search(str(getattr(getattr(layer, "self_attn", None), "layer_name", "") or ""))
    if m:
        seen.append(int(m.group(1)))
    if not seen or len(set(seen)) != 1:
        return None
    return seen[0]


def _target_layer(layer):
    """``(ok, why)``: the instance is one of the target layers the kernel covers (module doc, step 0). Cached on the
    instance (python ints only; capture-safe)."""
    hit = layer.__dict__.get("_mk_target")
    if hit is not None:
        return hit
    idx = _layer_index(layer)
    n = MK_NUM_HIDDEN_LAYERS
    if idx is None:
        res = (False, "layer index unknown (no layer_idx / prefix layers.<i>, or they disagree)")
    elif not isinstance(n, int) or isinstance(n, bool) or n < 1:
        res = (False, "MK_NUM_HIDDEN_LAYERS not set (the target config's num_hidden_layers)")
    elif idx >= n:
        res = (False, f"layer {idx} >= num_hidden_layers {n}: a draft (MTP / EAGLE) decoder layer")
    elif idx not in tuple(MK_LAYERS):
        res = (False, f"layer {idx} is not in support.json layers {list(MK_LAYERS)[:8]}")
    else:
        res = (True, "")
    layer.__dict__["_mk_target"] = res
    return res


def _attn_metadata(layer):
    """This layer's attention metadata entry of the current forward context (None outside one / not found)."""
    from vllm.forward_context import get_forward_context
    md = get_forward_context().attn_metadata
    if isinstance(md, list):
        md = md[0] if md else None
    if isinstance(md, dict):
        name = getattr(getattr(layer, "self_attn", None), "layer_name", None)
        return md.get(name) if name is not None else None
    return md


def _monokernel_forward(layer, step, positions, hidden_states, residual):
    """The fused layer for one admitted ``step`` (``(phase, T, R, Q)``): the implementer's kernel call behind
    ``mk_runtime.guard.admit`` / ``guard.call`` (references/adapter.md "Guard")."""
    raise NotImplementedError


class MkDeepseekV32DecoderLayer(DeepseekV32DecoderLayer):
    def forward(self, positions, hidden_states, residual):
        if not MK_CASES:
            return super().forward(positions, hidden_states, residual)
        from mk_runtime import step as mk_step      # kernel_src/mk_runtime/step.py (the shared runtime)
        # 0. identity: only the target layers in MK_LAYERS (never a draft block of the same class)
        ok, why = _target_layer(self)
        if not ok:
            mk_step.skip_once(self, None, why)
            return super().forward(positions, hidden_states, residual)
        # 1. the step of THIS layer's attention metadata, exactly one of MK_CASES
        from mk_step_view import view_of            # kernel_src/mk_step_view.py (the adapted reader)
        md = _attn_metadata(self)
        if md is None:
            mk_step.skip_once(self, None, "no attention metadata for this layer in the forward context")
            return super().forward(positions, hidden_states, residual)
        st = mk_step.step_of(view_of(md))
        ok, why = mk_step.admit(MK_CASES, st)
        if not ok:
            mk_step.skip_once(self, st, why)
            return super().forward(positions, hidden_states, residual)
        # 2. the kernel (guard.admit / guard.call inside)
        return _monokernel_forward(self, st, positions, hidden_states, residual)
