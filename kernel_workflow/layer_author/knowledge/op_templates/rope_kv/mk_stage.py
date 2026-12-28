"""op template ``rope_kv`` -- the thin host launcher (``kernel_src/mk_stage.py``).

Copy into ``kernel_src/mk_stage.py``; the import of the stage module is renamed with the stage. The
port names come from the stage module's parameter block (``params.py`` renders them from the stage's
``op_spec.json``). Where the slot mapping, the cos/sin table and the KV scales live are roles the step's KV
handle declares (``kv.mk_fields``; see (2) below).

``run`` allocates the outputs and launches; it does no host arithmetic, no ``.item()`` and no
data-dependent allocation, so the unittest can replay it inside a CUDA graph. With the cache write
(``KV_WRITE == "paged"``) the KV cache is written in place; without it the stage never touches the
cache. ``slot_args`` hands Fuse the stage arguments that are not ports.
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
from stage_rope_kv import (COS_SIN_FMT, COS_SIN_SRC, HEAD_DIM, K_NORM_PATH, K_OUT,  # noqa: E402
                           K_PORT, KV_SCALE, KV_WRITE, N_KV_HEADS, N_Q_HEADS, PACKED, POS_PORT,
                           PRE_NORM_W, Q_NORM_PATH, Q_PORT, QKV_PORT, ROT_DIM, TASKS, V_DIM,
                           V_OUT, V_PORT, rope_kv_launcher, stage_rope_kv)  # noqa: F401

# (2) what the stage reads besides its ports, by role: the step's KV handle declares each in ``kv.mk_fields =
# {role: dotted path}`` (handle roles ``cache`` / ``slot_mapping`` from the handle, ``metadata`` optional; layer roles
# ``cos_sin_cache`` / ``k_scale`` / ``v_scale`` from the layer), the framework-neutral interface (kernel-ut
# layer/interface/README.md §6). A role the launch needs and the handle does not declare is refused; a workspace
# prepared with --legacy-fields (deprecated: a task frozen before mk_fields) tries the old names of
# knowledge/op_templates/legacy_fields.json instead (the slot mapping on the handle, else on its metadata).
ROLES = ("cache", "metadata", "slot_mapping", "cos_sin_cache", "k_scale", "v_scale")
_OP = "rope_kv"
_FIELDS: dict = {}

_BLOCKS_ENV = "MK_STAGE_BLOCKS"
_DEFAULT_BLOCKS = 304                   # one task per CU on MI300X-class parts; see n_blocks below
_SLOTS: dict = {}
_DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32, "": None}
# The layer's table dtype: COS_SIN_SRC when the kernel reads a cast of it (v5: an fp32 table rounded to
# bf16 on load, SGLang's cos_sin_cache), else COS_SIN_FMT. None: a NoPE stage reads no table.
_CS_DTYPE = _DTYPES[COS_SIN_SRC or COS_SIN_FMT]
_WRITE = KV_WRITE == "paged"


def _check(t, what, dtype):
    """``t`` must already be ``dtype``: the kernel indexes the tensor's bytes, and converting here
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


def _find(cands, what):
    for r, p in cands:
        t = _path(r, p)
        if torch.is_tensor(t):
            return t
    raise RuntimeError(f"{what}: none of {[p for _, p in cands]} found; name the role in the KV handle's "
                       f"mk_fields")


def _cache(kv):
    t = _val(kv, "cache")
    if t is None:
        raise RuntimeError(f"KV cache: none of {[p for _, p in _cands(kv, 'cache', (kv,))]} on the KV handle")
    return t


def _n_blocks(tasks):
    """Workgroups to launch: ``MK_STAGE_BLOCKS`` when set (the gate re-runs with 1 and 7), else one
    per task up to the default."""
    env = os.environ.get(_BLOCKS_ENV)
    if env:
        return max(1, int(env))
    return max(1, min(int(tasks), _DEFAULT_BLOCKS))


def _args(layer, kv, width):
    """The non-port stage arguments, cached per (width, cache address): the same tensors every
    call, so graph capture records one set of addresses. Without the cache write only the table (none
    for a NoPE stage) and the q / k norm weights (op_spec.weights paths, with a weighted pre-norm)."""
    key = (int(width), _cache(kv).data_ptr() if _WRITE else 0)
    got = _SLOTS.get(key)
    if got is None:
        got = _SLOTS[key] = {}
        if ROT_DIM:
            got["cs"] = _check(_find(_cands(kv, "cos_sin_cache", (layer,), layer), "cos/sin table").detach(),
                               "cos/sin table", _CS_DTYPE)
        for name, path in (("qw", Q_NORM_PATH), ("kw", K_NORM_PATH)):
            if path:
                t = _path(layer, path)
                if not torch.is_tensor(t):
                    raise RuntimeError(f"the layer has no {path}; point the norm weight path (op_spec.weights) at it")
                t = _check(t.detach(), path, _DTYPES[PRE_NORM_W])
                if not t.is_contiguous() or t.numel() != HEAD_DIM:
                    raise RuntimeError(f"{path} is {tuple(t.shape)}, the kernel reads {HEAD_DIM} contiguous elements")
                got[name] = t
        if _WRITE and KV_SCALE:
            for name, role in (("ks", "k_scale"), ("vs", "v_scale")):
                got[name] = _check(_find(_cands(kv, role, (layer,), layer), f"KV scale {role}").detach(),
                                   f"KV scale {role}", torch.float32)
    if _WRITE:
        md = _val(kv, "metadata", need=False)
        slot = _check(_find(_cands(kv, "slot_mapping", (kv, md)), "slot mapping"), "slot mapping", torch.int64)
        got.update(cache=_cache(kv), slot=slot)
    return got


def _ptr(t):
    return t.data_ptr() if t is not None else 0


def run(layer, **inputs):
    """``(q_rot[, k_rot][, v])`` for this rank's decode rows (the stage's outputs in that order); with
    the cache write, writes the current token's K / V into the cache. ``inputs``: the stage's ports
    plus ``kv``."""
    # a NoPE stage reads no positions (and its op_spec may have none)
    pos = _check(inputs[POS_PORT], "positions", torch.int64) if POS_PORT and ROT_DIM else None
    if PACKED:
        x = _check(inputs[QKV_PORT], "packed qkv", torch.bfloat16)
        q = k = v = None
    else:
        x = None
        q = _check(inputs[Q_PORT], "q", torch.bfloat16)
        k = _check(inputs[K_PORT], "k", torch.bfloat16)
        v = _check(inputs[V_PORT], "v", torch.bfloat16) if V_PORT else None
    src = x if PACKED else q
    width = int(src.shape[0])
    a = _args(layer, inputs.get("kv"), width)
    q_rot = torch.empty((width, N_Q_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=src.device)
    k_rot = torch.empty((width, N_KV_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=src.device) if K_OUT else None
    v_out = torch.empty((width, N_KV_HEADS, V_DIM), dtype=torch.bfloat16, device=src.device) if V_OUT else None
    launch = rope_kv_launcher(width, _n_blocks(TASKS))
    launch(_ptr(q), _ptr(k), _ptr(v), _ptr(x), q_rot.data_ptr(), _ptr(k_rot), _ptr(v_out), _ptr(pos),
           _ptr(a.get("cache")), _ptr(a.get("slot")), _ptr(a.get("cs")), _ptr(a.get("ks")), _ptr(a.get("vs")),
           _ptr(a.get("qw")), _ptr(a.get("kw")), stream=torch.cuda.current_stream().cuda_stream)
    return (q_rot,) + ((k_rot,) if K_OUT else ()) + ((v_out,) if V_OUT else ())


def slot_args(layer, width, **ctx):
    """The non-port parameters of the device function, for Fuse's generated layer kernel."""
    a = _args(layer, ctx.get("kv"), width)
    got = {"cos_sin_cache": a["cs"]} if ROT_DIM else {}
    if "qw" in a:
        got["q_norm_weight"] = a["qw"]
    if "kw" in a:
        got["k_norm_weight"] = a["kw"]
    if _WRITE:
        got.update(kv_cache=a["cache"], slot_mapping=a["slot"])
        if KV_SCALE:
            got.update(k_scale=a["ks"], v_scale=a["vs"])
    return got
