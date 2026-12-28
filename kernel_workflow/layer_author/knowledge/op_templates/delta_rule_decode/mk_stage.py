"""op template ``delta_rule_decode`` -- the thin host launcher (``kernel_src/mk_stage.py``).

Copy into ``kernel_src/mk_stage.py``; the import of the stage module is renamed with the stage and the port names
come from its parameter block. Where the layer keeps ``A_log`` / ``dt_bias`` / the norm, and where the recurrent
state and its per-row slot indices live, are roles the step's state handle declares (``kv.mk_fields``; see (3)
below).

``run`` allocates the output and launches; it does no host arithmetic, no ``.item()`` and no
data-dependent allocation, so the unittest can replay it inside a CUDA graph. The state is updated
in place. ``slot_args`` hands Fuse the stage arguments that are not ports.
"""

from __future__ import annotations

import json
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

# (3) the roles: the state handle (``kv``) declares each in ``kv.mk_fields = {role: dotted path}``, the
# framework-neutral interface (kernel-ut layer/interface/README.md §6): ``module`` from the layer (the delta-rule
# module; undeclared: the layer itself), ``a_log`` / ``dt_bias`` / ``norm`` from that module, ``state`` /
# ``state_indices`` from the handle (``metadata`` optional). A role the launch needs and the handle does not declare is
# refused; a workspace prepared with --legacy-fields (deprecated: a task frozen before mk_fields) tries the old names of
# knowledge/op_templates/legacy_fields.json instead (the module: the first holding an ``a_log``, else the layer
# itself; the state indices: on the handle's metadata, else the handle itself).
ROLES = ("module", "a_log", "dt_bias", "norm", "state", "metadata", "state_indices")
_OP = "delta_rule_decode"
_FIELDS: dict = {}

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


def _path(obj, dotted):
    for n in dotted.split("."):
        obj = getattr(obj, n, None)
        if obj is None:
            return None
    return obj


def _ws_fields():
    """``kernel_src/mk_fields.json`` (``{}`` without it), read once."""
    if "doc" not in _FIELDS:
        p, doc = os.path.join(_KS, "mk_fields.json"), {}
        if os.path.isfile(p):
            with open(p) as fh:
                doc = json.load(fh)
        _FIELDS["doc"] = doc
    return _FIELDS["doc"]


def _decl(kv):
    """The handle's role declaration: ``kv.mk_fields``, else its class's in ``mk_fields.json`` ``classes``."""
    d = getattr(kv, "mk_fields", None)
    if not isinstance(d, dict):
        d = (_ws_fields().get("classes") or {}).get(type(kv).__name__)
    return d if isinstance(d, dict) else {}


def _cands(kv, role, roots, base=None, need=True):
    """``[(object, dotted path)]`` to try for ``role``: the declared path(s) from ``base`` (the handle, else the object
    the role's doc names); undeclared: the legacy names on each of ``roots`` (a --legacy-fields workspace only), else
    refused when the launch ``need``s the role (else none: the role is absent)."""
    decl = _decl(kv)
    if role in decl:
        ps = decl[role]
        ps = () if ps is None else (ps,) if isinstance(ps, str) else tuple(ps)
        return [(kv if base is None else base, p) for p in ps]
    legacy = (_ws_fields().get("legacy") or {}).get(_OP)
    if isinstance(legacy, dict):
        return [(r, p) for r in roots if r is not None for p in legacy.get(role, ())]
    if need:
        raise RuntimeError(f"{_OP}: the KV handle {type(kv).__name__} does not declare role {role!r} (declared: "
                           f"{sorted(decl)}; this launcher reads {ROLES}): set kv.mk_fields = {{role: dotted path}} "
                           f"where the handle is built (task hooks / adapter; no handle: kv=SimpleNamespace("
                           f"mk_fields=...); layer-direct references/op_templates.md 'Roles'); a task frozen before "
                           f"mk_fields: prepare_direct --legacy-fields (deprecated)")
    return []


def _val(kv, role, roots=None, base=None, need=True):
    """The first non-None candidate of ``role`` (None when there is none)."""
    for obj, p in _cands(kv, role, (kv,) if roots is None else roots, base, need):
        t = _path(obj, p)
        if t is not None:
            return t
    return None


def _first(cands, what, dtype):
    for obj, n in cands:
        t = _path(obj, n)
        if t is not None:
            return _typed(t, f"{what} ({type(obj).__name__}.{n})", dtype)
    raise RuntimeError(f"{what}: none of {[p for _, p in cands]} found; name the role in the state handle's "
                       f"mk_fields")


def _module(layer, kv):
    """The delta-rule module: the handle's ``module`` (from the layer); undeclared, the first legacy module holding an
    ``a_log`` (a --legacy-fields workspace), else the layer itself when it holds one."""
    if "module" in _decl(kv):
        m = _val(kv, "module", base=layer)
        if m is None:
            raise RuntimeError(f"no delta-rule module at {_decl(kv)['module']!r} on the layer (mk_fields)")
        return m
    for obj, n in _cands(kv, "module", (layer,), need=False):
        m = _path(obj, n)
        if m is not None and _val(kv, "a_log", (m,), m) is not None:
            return m
    if _val(kv, "a_log", (layer,), layer) is not None:
        return layer
    raise RuntimeError(f"no delta-rule module with role a_log on the layer (declare module / a_log in mk_fields)")


def _md_or_handle(kv):
    """Where the legacy names look for the state indices: the handle's ``metadata``, else the handle itself."""
    if "metadata" in _decl(kv):
        return _val(kv, "metadata")
    for _obj, n in _cands(kv, "metadata", (kv,), need=False):
        if hasattr(kv, n):
            return getattr(kv, n)
    return kv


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


def _weights(layer, kv):
    m = _module(layer, kv)
    norm = _val(kv, "norm", (m,), m)
    if norm is None:
        raise RuntimeError(f"no gated norm module ({[p for _, p in _cands(kv, 'norm', (m,), m)]}) on "
                           f"{type(m).__name__}")
    return {"a_log": _first(_cands(kv, "a_log", (m,), m), "A_log", torch.float32).detach(),
            "dt_bias": _first(_cands(kv, "dt_bias", (m,), m), "dt_bias", _FMT[DT_BIAS_FMT]).detach(),
            "norm_weight": _typed(norm.weight, "norm weight", _FMT[NORM_WEIGHT_FMT]).detach()}


def _args(layer, kv, width):
    """The stage arguments, cached per (width, state address): the same tensors every call, so graph
    capture records one set of addresses."""
    st = _first(_cands(kv, "state", (kv,)), "recurrent state", _FMT[STATE_FMT])
    if st.data_ptr() % (STATE_VEC * st.element_size()):
        raise RuntimeError(f"the recurrent state's base address is not {STATE_VEC * st.element_size()}-byte aligned "
                           f"(STATE_VEC {STATE_VEC}); render the stage with STATE_VEC 1")
    idx = _first(_cands(kv, "state_indices", (_md_or_handle(kv),)), "state indices", torch.int32)
    key = (int(width), st.data_ptr())
    got = _SLOTS.get(key)
    if got is None:
        got = _SLOTS[key] = _weights(layer, kv)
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
