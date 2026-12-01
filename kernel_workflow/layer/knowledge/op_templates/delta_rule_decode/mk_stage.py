"""op template ``delta_rule_decode`` -- the thin host launcher (``kernel_src/mk_stage.py``).

Copy into ``kernel_src/mk_stage.py`` and change the marked lines: the import of the stage module,
the names of the stage's own ports, where the layer keeps ``A_log`` / ``dt_bias`` / the norm weight,
and where the recurrent state and its per-row slot indices live on the backend's state object (the
attribute names are the backend's, not ours).

``run`` allocates the output and launches; it does no host arithmetic, no ``.item()`` and no
data-dependent allocation, so the unittest can replay it inside a CUDA graph. The state is updated
in place. ``slot_args`` hands Fuse the stage arguments that are not ports.
"""

from __future__ import annotations

import os
import sys

import torch

# kernel_src finds itself (K2): this file's own dir when it holds ``mk_runtime/`` (a stage, fused or delivered
# kernel_src under any name; no env needed). The candidate overlay copies THIS file alone next to its
# sitecustomize (no ``mk_runtime/`` there): then the live workspace is ``MK_TASK_DIR``/kernel_src when the
# harness leg exports it, else ../kernel_src. ``_kernel_src`` is the same path.
_HERE = os.path.dirname(os.path.abspath(__file__))
_KS = (_HERE if os.path.isfile(os.path.join(_HERE, "mk_runtime", "__init__.py"))
       else os.path.join(os.environ.get("MK_TASK_DIR") or os.path.dirname(_HERE), "kernel_src"))
_kernel_src = _KS
if _kernel_src not in sys.path:
    sys.path.insert(0, _kernel_src)

# (1) the stage module, renamed with the stage: kernel_src/stage_<id>.py. (2) The stage's port names
# come from its parameter block (params.py renders them from op_spec.json).
from stage_delta_rule_decode import (A_PORT, B_PORT, DT_BIAS_FMT, K_PORT, N_V_HEADS,  # noqa: E402
                                     NORM_WEIGHT_FMT, OUT_RANK, Q_PORT, STATE_FMT, STATE_VEC, TASKS, V_DIM,
                                     V_PORT,
                                     Z_PORT, delta_rule_decode_launcher, stage_delta_rule_decode,  # noqa: F401
                                     ws_bytes)

# (3) where the delta-rule module sits on the layer, and its parameters' attribute names.
MOD_ATTRS = ("linear_attn", "self_attn", "attn")
A_LOG_ATTRS = ("A_log",)
DT_BIAS_ATTRS = ("dt_bias",)
NORM_ATTRS = ("norm", "o_norm")
# (4) the recurrent state on the state object (``kv``) and the per-row slot indices on its metadata.
STATE_ATTRS = ("ssm_state", "recurrent_state", "state")
INDEX_ATTRS = ("non_spec_state_indices_tensor", "state_indices", "ssm_state_indices")

_FMT = {"fp32": torch.float32, "bf16": torch.bfloat16}
_BLOCKS_ENV = "MK_STAGE_BLOCKS"
_DEFAULT_BLOCKS = 304                   # one task per CU on MI300X-class parts; see n_blocks below
_SLOTS: dict = {}


def _typed(t, what, dtype):
    """``t``, which must already be ``dtype``: the kernel reads the tensor's bytes, and converting here
    would be host arithmetic (which the gate rejects, and which a CUDA graph could not replay)."""
    if t.dtype != dtype:
        raise RuntimeError(f"{what} is {t.dtype}, the kernel reads {dtype}; set the matching format in "
                           f"stage_<id>.py")
    return t


def _first(obj, names, what, dtype):
    for n in names:
        t = getattr(obj, n, None)
        if t is not None:
            return _typed(t, f"{what} ({type(obj).__name__}.{n})", dtype)
    raise RuntimeError(f"{what}: none of {names} on {type(obj).__name__}; point mk_stage.py at the "
                       f"attribute the backend uses")


def _module(layer):
    for n in MOD_ATTRS:
        m = getattr(layer, n, None)
        if m is not None and any(getattr(m, a, None) is not None for a in A_LOG_ATTRS):
            return m
    if any(getattr(layer, a, None) is not None for a in A_LOG_ATTRS):
        return layer
    raise RuntimeError(f"no delta-rule module with {A_LOG_ATTRS} on the layer (looked at {MOD_ATTRS})")


def _n_blocks(tasks):
    """Workgroups to launch: ``MK_STAGE_BLOCKS`` when set (the gate re-runs with 1 and 7), else one
    per task up to the default."""
    env = os.environ.get(_BLOCKS_ENV)
    if env:
        return max(1, int(env))
    return max(1, min(int(tasks), _DEFAULT_BLOCKS))


_WS: dict = {}


def _workspace(device, width):
    """The stage's workspace (o, partial sums of squares, per-head arrival counters) for ``width`` rows on
    ``device``: zeroed once here, and every call leaves it zeroed again. Calls on one stream share it,
    so they must not overlap; the first call per width must not be inside a graph capture (the zeroing
    would not run)."""
    key = (str(device), int(width))
    if key not in _WS:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("delta_rule_decode: the first call per width must run eagerly (it zeroes the "
                               "workspace)")
        _WS[key] = torch.zeros(ws_bytes(width) // 4, dtype=torch.int32, device=device)
    return _WS[key]


def _weights(layer):
    m = _module(layer)
    norm = next((getattr(m, n) for n in NORM_ATTRS if getattr(m, n, None) is not None), None)
    if norm is None:
        raise RuntimeError(f"no gated norm module ({NORM_ATTRS}) on {type(m).__name__}")
    return {"a_log": _first(m, A_LOG_ATTRS, "A_log", torch.float32).detach(),
            "dt_bias": _first(m, DT_BIAS_ATTRS, "dt_bias", _FMT[DT_BIAS_FMT]).detach(),
            "norm_weight": _typed(norm.weight, "norm weight", _FMT[NORM_WEIGHT_FMT]).detach()}


def _args(layer, kv, width):
    """The stage arguments, cached per (width, state address): the same tensors every call, so graph
    capture records one set of addresses."""
    st = _first(kv, STATE_ATTRS, "recurrent state", _FMT[STATE_FMT])
    if st.data_ptr() % (STATE_VEC * st.element_size()):
        raise RuntimeError(f"the recurrent state's base address is not {STATE_VEC * st.element_size()}-byte aligned "
                           f"(STATE_VEC {STATE_VEC}); render the stage with STATE_VEC 1")
    idx = _first(getattr(kv, "md", kv), INDEX_ATTRS, "state indices", torch.int32)
    key = (int(width), st.data_ptr())
    got = _SLOTS.get(key)
    if got is None:
        got = _SLOTS[key] = _weights(layer)
    got.update(state=st, idx=idx)
    return got


def run(layer, **inputs):
    """``(out,)`` for this rank's decode rows; the state is updated in place. ``inputs``: the stage's
    ports plus ``kv`` (the state object)."""
    v = inputs[V_PORT]
    width = int(v.shape[0])
    a = _args(layer, inputs["kv"], width)
    shape = (width, N_V_HEADS, V_DIM) if OUT_RANK == 3 else (width, N_V_HEADS * V_DIM)
    out = torch.empty(shape, dtype=v.dtype, device=v.device)
    ws = _workspace(v.device, width)
    launch = delta_rule_decode_launcher(width, _n_blocks(TASKS))
    launch(inputs[Q_PORT].data_ptr(), inputs[K_PORT].data_ptr(), v.data_ptr(), inputs[A_PORT].data_ptr(),
           inputs[B_PORT].data_ptr(), inputs[Z_PORT].data_ptr(), out.data_ptr(), a["state"].data_ptr(),
           a["idx"].data_ptr(), a["a_log"].data_ptr(), a["dt_bias"].data_ptr(), a["norm_weight"].data_ptr(),
           ws.data_ptr(), stream=torch.cuda.current_stream().cuda_stream)
    return (out,)


def slot_args(layer, width, **ctx):
    """The non-port parameters of the device function, for Fuse's generated layer kernel."""
    a = _args(layer, ctx["kv"], width)
    return {"state": a["state"], "state_indices": a["idx"], "a_log": a["a_log"], "dt_bias": a["dt_bias"],
            "norm_weight": a["norm_weight"], "ws": _workspace(a["state"].device, width)}
