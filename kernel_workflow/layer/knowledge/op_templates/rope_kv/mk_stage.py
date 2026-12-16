"""op template ``rope_kv`` -- the thin host launcher (``kernel_src/mk_stage.py``).

Copy into ``kernel_src/mk_stage.py``; the import of the stage module is renamed with the stage. The
port names come from the stage module's parameter block (``params.py`` renders them from the stage's
``op_spec.json``); change only the marked lines saying where the slot mapping, the cos/sin table and
the KV scales live (those attribute names are the framework's, not ours).

``run`` allocates the outputs and launches; it does no host arithmetic, no ``.item()`` and no
data-dependent allocation, so the unittest can replay it inside a CUDA graph. With the cache write
(``KV_WRITE == "paged"``) the KV cache is written in place; without it the stage never touches the
cache. ``slot_args`` hands Fuse the stage arguments that are not ports.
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

# (1) the stage module, renamed with the stage: kernel_src/stage_<id>.py
from stage_rope_kv import (COS_SIN_FMT, COS_SIN_SRC, HEAD_DIM, K_NORM_PATH, K_OUT,  # noqa: E402
                           K_PORT, KV_SCALE, KV_WRITE, N_KV_HEADS, N_Q_HEADS, PACKED, POS_PORT,
                           PRE_NORM_W, Q_NORM_PATH, Q_PORT, QKV_PORT, ROT_DIM, TASKS, V_DIM,
                           V_OUT, V_PORT, rope_kv_launcher, stage_rope_kv)  # noqa: F401

# (2) where the framework keeps what the stage reads besides its ports, in preference order:
# the slot mapping (on the decode KV handle, else on its metadata), the rotary module holding the
# cos | sin table, and the attention module holding the fp32 KV scales.
SLOT_ATTRS = ("slots", "slot_mapping")
ROPE_PATHS = ("self_attn.rotary_emb", "rotary_emb", "attn.rotary_emb")
CS_ATTRS = ("cos_sin_cache",)
ATTN_PATHS = ("self_attn.attn", "attn", "self_attn")
SCALE_ATTRS = (("_k_scale", "k_scale"), ("_v_scale", "v_scale"))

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


def _find(roots, attrs, what):
    for r in roots:
        if r is None:
            continue
        for n in attrs:
            t = getattr(r, n, None)
            if torch.is_tensor(t):
                return t
    raise RuntimeError(f"{what}: none of {attrs} found; point mk_stage.py at the attribute the "
                       f"framework uses")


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
    key = (int(width), kv.cache.data_ptr() if _WRITE else 0)
    got = _SLOTS.get(key)
    if got is None:
        got = _SLOTS[key] = {}
        if ROT_DIM:
            rope = [_path(layer, p) for p in ROPE_PATHS]
            got["cs"] = _check(_find(rope, CS_ATTRS, "cos/sin table").detach(), "cos/sin table", _CS_DTYPE)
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
            attn = [_path(layer, p) for p in ATTN_PATHS]
            for name, attrs in zip(("ks", "vs"), SCALE_ATTRS):
                got[name] = _check(_find(attn, attrs, f"KV scale {attrs[0]}").detach(), f"KV scale {attrs[0]}",
                                   torch.float32)
    if _WRITE:
        slot = _check(_find((kv, getattr(kv, "md", None)), SLOT_ATTRS, "slot mapping"), "slot mapping",
                      torch.int64)
        got.update(cache=kv.cache, slot=slot)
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
