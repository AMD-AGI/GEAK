"""op template ``mla_decode`` -- the thin host launcher (``kernel_src/mk_stage.py``).

Copy into ``kernel_src/mk_stage.py``; the import of the stage module is renamed with the stage. The paged-cache
arguments are roles the step's KV handle declares (``kv.mk_fields``; see (2) below). The port
names, the weight / scale paths and the layouts are parameters of the stage module (``params.py``
renders them from ``op_spec.json``), so nothing else here names the model.

``run`` allocates the output and launches; it does no host arithmetic, no ``.item()`` and no
data-dependent allocation, so the unittest can replay it inside a CUDA graph. The current token's
latent + rope key is written into the cache in place. The stage's workspace (flags, counters, the
absorbed queries and the chunk partials; ``ws_bytes(width)``) is zeroed once per (device, width) here and
left zero by every call. ``slot_args`` hands Fuse the stage arguments that are not ports (the workspace
included).

With ``KV_SELECT`` "index_list" the stage reads one more input: the int32 ``[rows, N_SEL]`` index list,
a port (``IDX_PORT``) like the query -- ``run`` takes it from ``inputs``, and in the fused kernel the slot
passes it by its port name, so ``slot_args`` has nothing to add for it (never from the backend's metadata:
the index list is the indexer stage's hand-off).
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

# (1) the stage module, renamed with the stage: kernel_src/stage_<id>.py
from stage_mla_decode import (AB_VEC, ABSORB_OUT, IDX, IDX_PORT, K_PE_PORT, KSCALE_PATH, KV_ALIGN,  # noqa: E402
                              KV_C_PORT, KV_FMT, KV_SCALE, LATENT, N_HEADS, N_SEL, NOPE, OUT_PORT, Q_NOPE_PORT,
                              Q_PE_PORT, TASKS, V_DIM,
                              VEC_WUV, WUV_VROW, WUK_HEAD_STRIDE, WUK_LAT_STRIDE, WUK_NOPE_STRIDE, WUK_PATH,
                              WUV_HEAD_STRIDE, WUV_LAT_STRIDE, WUV_PATH, WUV_V_STRIDE, mla_decode_launcher,
                              stage_mla_decode, ws_bytes)  # noqa: F401

# (2) the KV handle's roles (the cache, the block table, the lengths, the slot mapping; ``metadata`` optional): the
# handle declares each in ``kv.mk_fields = {role: dotted path from the handle}`` (the framework-neutral interface,
# kernel-ut layer/interface/README.md §6). A role the launch needs and the handle does not declare is refused; a
# workspace prepared with --legacy-fields (deprecated: a task frozen before mk_fields) tries the old names of
# knowledge/op_templates/legacy_fields.json instead, on the handle then on its ``metadata``.
ROLES = ("cache", "metadata", "block_table", "seq_lens", "slot_mapping")
_OP = "mla_decode"
_FIELDS: dict = {}

_BLOCKS_ENV = "MK_STAGE_BLOCKS"
_DEFAULT_BLOCKS = 304                   # one task per CU on MI300X-class parts; see n_blocks below
_ESIZE = 1 if KV_FMT.startswith("fp8") else 2
_IN_KERNEL = ABSORB_OUT == "in_kernel"
_SLOTS: dict = {}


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


def _find(cands, what, dtype):
    """The first tensor of ``cands`` (``[(object, dotted path)]``), which must already be ``dtype``: the kernel
    indexes the tensor's bytes, and converting here would be host arithmetic (which the gate rejects, and which a
    CUDA graph could not replay)."""
    for r, p in cands:
        if r is None:
            continue
        t = _path(r, p)
        if torch.is_tensor(t):
            if t.dtype != dtype:
                raise RuntimeError(f"{what}: {p} is {t.dtype}, the kernel reads {dtype}")
            return t
    raise RuntimeError(f"{what}: none of {[p for _, p in cands]} found; name the role in the KV handle's mk_fields")


def _aligned(t, what, nbytes):
    """With the ``nbytes``-wide vector loads the stage was rendered for, the tensor's base address must be
    ``nbytes``-aligned (the strides already are: the stage derives the load width from them)."""
    if nbytes > 1 and t.data_ptr() % nbytes:
        raise RuntimeError(f"{what} starts at an address that is not {nbytes}-byte aligned; the stage reads it "
                           f"with {nbytes}-byte loads")
    return t


def _weight(layer, path, shape, strides, vec):
    """``path`` on the layer, which must be the bf16 tensor with the shape and strides the parameter
    block was rendered for (re-derive the parameters from the tensor the backend holds otherwise)."""
    t = _path(layer, path)
    if not torch.is_tensor(t):
        raise RuntimeError(f"the layer has no {path}; point the path (op_spec.weights) at the tensor")
    if t.dtype != torch.bfloat16 or tuple(t.shape) != tuple(shape) or tuple(t.stride()) != tuple(strides):
        raise RuntimeError(f"{path} is {t.dtype} {tuple(t.shape)} strides {tuple(t.stride())}; the kernel was "
                           f"rendered for bf16 {tuple(shape)} strides {tuple(strides)}")
    return _aligned(t, path, vec)


def _n_blocks(tasks):
    """Workgroups to launch: ``MK_STAGE_BLOCKS`` when set (the gate re-runs with 1 and 7), else one
    per task up to the default."""
    env = os.environ.get(_BLOCKS_ENV)
    if env:
        return max(1, int(env))
    return max(1, min(int(tasks), _DEFAULT_BLOCKS))


def _args(layer, kv, width):
    """The non-port stage arguments, cached per (width, cache address): the same tensors every call,
    so graph capture records one set of addresses."""
    cache = _val(kv, "cache")
    if cache is None:
        raise RuntimeError(f"KV cache: none of {[p for _, p in _cands(kv, 'cache', (kv,))]} on the KV handle")
    if cache.element_size() != _ESIZE:
        raise RuntimeError(f"the cache has {cache.element_size()}-byte elements, the kernel reads {KV_FMT}")
    _aligned(cache, "the KV cache", KV_ALIGN)
    key = (int(width), cache.data_ptr())
    got = _SLOTS.get(key)
    if got is None:
        got = {"wk": _weight(layer, WUK_PATH, (N_HEADS, NOPE, LATENT),
                             (WUK_HEAD_STRIDE, WUK_NOPE_STRIDE, WUK_LAT_STRIDE), 16 if AB_VEC else 2)}
        if _IN_KERNEL:
            got["wv"] = _weight(layer, WUV_PATH, (N_HEADS, LATENT, V_DIM),
                                (WUV_HEAD_STRIDE, WUV_LAT_STRIDE, WUV_V_STRIDE),
                                16 if WUV_VROW else 8 if VEC_WUV else 2)
        if KV_SCALE:
            got["ks"] = _find(((layer, KSCALE_PATH),), "cache scale", torch.float32)
        _SLOTS[key] = got
    md = _val(kv, "metadata", need=False)
    got.update(cache=cache, bt=_find(_cands(kv, "block_table", (kv, md)), "block table", torch.int32),
               seq=_find(_cands(kv, "seq_lens", (kv, md)), "sequence lengths", torch.int32),
               slot=_find(_cands(kv, "slot_mapping", (kv, md)), "slot mapping", torch.int64))
    return got


def _index_list(inputs, width):
    """The index-list port: int32 ``[width, N_SEL]``, contiguous rows (the kernel reads entry ``j`` of row
    ``r`` at element ``r * N_SEL + j``); it is not converted here (that would be host arithmetic)."""
    t = inputs[IDX_PORT]
    if t.dtype != torch.int32 or tuple(t.shape) != (width, N_SEL) or (width > 1 and t.stride(0) != N_SEL) \
            or t.stride(1) != 1:
        raise RuntimeError(f"{IDX_PORT} is {t.dtype} {tuple(t.shape)} strides {tuple(t.stride())}; the kernel was "
                           f"rendered for contiguous int32 ({width}, {N_SEL})")
    return t


def run(layer, **inputs):
    """``(out,)`` for this rank's decode rows; writes the current token's latent + rope key into the
    cache. ``inputs``: the stage's ports plus ``kv``."""
    qn, qp, kc, kp = inputs[Q_NOPE_PORT], inputs[Q_PE_PORT], inputs[KV_C_PORT], inputs[K_PE_PORT]
    kv = inputs["kv"]
    width = int(qn.shape[0])
    ix = _index_list(inputs, width) if IDX else None
    a = _args(layer, kv, width)
    shape = (width, N_HEADS * V_DIM) if _IN_KERNEL else (width, N_HEADS, LATENT)
    out = torch.empty(shape, dtype=qn.dtype, device=qn.device)
    ws = _workspace(qn.device, width)
    launch = mla_decode_launcher(width, _n_blocks(TASKS))
    launch(qn.data_ptr(), qp.data_ptr(), kc.data_ptr(), kp.data_ptr(), out.data_ptr(), a["wk"].data_ptr(),
           a["wv"].data_ptr() if _IN_KERNEL else 0, a["cache"].data_ptr(), a["bt"].data_ptr(),
           a["seq"].data_ptr(), a["slot"].data_ptr(), a["ks"].data_ptr() if KV_SCALE else 0, ws.data_ptr(),
           ix.data_ptr() if IDX else 0, stream=torch.cuda.current_stream().cuda_stream)
    return (out,)


_WS: dict = {}


def _workspace(device, width):
    """The stage's scratch (flags, counters, absorbed queries, chunk partials) for ``width`` rows on
    ``device``: zeroed once here, and every call leaves its flags and counters zero again. Calls on one
    stream share it, so they must not overlap; the first call must not be inside a graph capture (the
    zeroing would not run)."""
    key = (str(device), int(width))
    if key not in _WS:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("mla_decode: the first call per width must run eagerly (it zeroes the workspace)")
        _WS[key] = torch.zeros(ws_bytes(width) // 4, dtype=torch.int32, device=device)
    return _WS[key]


def slot_args(layer, width, **ctx):
    """The non-port parameters of the device function, for Fuse's generated layer kernel. (The index list
    of ``KV_SELECT`` "index_list" is a port: the slot passes it by name, it is not returned here.)"""
    a = _args(layer, ctx["kv"], width)
    got = {"w_uk": a["wk"], "kv_cache": a["cache"], "block_table": a["bt"], "seq_lens": a["seq"],
           "slot_mapping": a["slot"], "ws": _workspace(a["cache"].device, width)}
    if _IN_KERNEL:
        got["w_uv"] = a["wv"]
    if KV_SCALE:
        got["k_scale"] = a["ks"]
    return got
