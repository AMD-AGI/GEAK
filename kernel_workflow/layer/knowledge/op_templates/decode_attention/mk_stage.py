"""op template ``decode_attention`` -- the thin host launcher (``kernel_src/mk_stage.py``).

Copy into ``kernel_src/mk_stage.py`` and change the marked lines: the import of the stage module,
and where the paged-KV arguments, the slot mapping, the sinks and the KV scales live (those
attribute names are the framework's, not ours). The port names come from the filled stage module.

``run`` allocates the output and launches; it does no host arithmetic, no ``.item()`` and no
data-dependent allocation, so the unittest can replay it inside a CUDA graph. With
``KV_WRITE = "fold"`` the kernel also writes the current token into the KV cache in place.
With ``O_GATE`` the gate is one more port (``G_PORT``), passed like the query.
``slot_args`` hands Fuse the stage arguments that are not ports, allocated once per width.
With ``SPLIT > 1`` the launch also gets the stage scratch (``SCRATCH_ELEMS`` u32) and a launch-epoch
control block, allocated (zeroed) once per (device, width) on the first call -- which must not be under
graph capture -- and reused by every call after it; in the layer kernel the skeleton allocates the scratch
(``scratch:<sid>.split``), so ``slot_args`` does not return it.

SGLang's token-addressed KV (version 7): with ``BT_ROWS = "req_pool"`` every paged-KV argument comes off the
KV handle itself (``cases_sglang.DecodeKV`` / the SGLang adapter; its ``md`` is SGLang's backend metadata and is
not read): the K buffer ``k_cache``, the table ``req_to_token`` (int32), its rows ``req_pool_indices`` (int64),
the lengths ``seq_lens_i32`` (int32) and, with fold, the rows the current token goes to (``slots``, int64). With
``KV_SPLIT`` the V buffer is ``v_cache`` (passed as ``v_cache``). The strides of those tensors are checked
against the rendered ones (a table or buffer of another layout is refused, not misread).

Block-sparse selection (version 8): with ``KV_SELECT = "block_list"`` the selection is one more port (``SEL_PORT``,
int32 logical block ids, contiguous), passed like the query as the launcher's last pointer.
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

# (1) the stage module, renamed with the stage: kernel_src/stage_<id>.py. Its parameter block names
# the stage's own ports (Q_PORT / K_PORT / V_PORT / OUT_PORT).
from stage_decode_attention import (G_PORT, K_PORT, KV_SCALE, KV_WRITE, N_Q_HEADS, O_GATE,  # noqa: E402
                                    OUT_FLAT, OUT_PORT, Q_PORT, SCRATCH_ELEMS, SINK_FMT, SINK_PATH, SINKS,
                                    SPLITTING, TASKS, V_DIM, V_PORT, WIDTH, decode_attention_launcher,
                                    stage_decode_attention)  # noqa: F401
from stage_decode_attention import (BT_ROWS, BT_STRIDE, ESIZE, KV_FMT, KV_PAGE_STRIDE, KV_SPLIT,  # noqa: E402
                                    KV_V_PAGE_STRIDE)
from stage_decode_attention import KV_SELECT, SEL_PORT  # noqa: E402
from mk_runtime import scratch as _scratch  # noqa: E402

FOLD = KV_WRITE == "fold"
BLOCK_LIST = KV_SELECT == "block_list"
# (2) where the paged-KV arguments live on the backend's decode metadata, in preference order.
BT_ATTRS = ("block_table", "block_tables", "block_table_tensor")
SEQ_ATTRS = ("seq_lens", "seq_lens_tensor", "context_lens")
# (3) fold: the current token's cache slot (on the decode KV handle, else on its metadata; int64,
# -1 for a padding row), and the attention module holding the fp32 KV scales.
SLOT_ATTRS = ("slots", "slot_mapping")
ATTN_PATHS = ("self_attn.attn", "attn", "self_attn")
SCALE_ATTRS = (("_k_scale", "k_scale"), ("_v_scale", "v_scale"))
# The per-head sink logits: at SINK_PATH (the stage's sink weight in op_spec.weights) when the
# stage lists one, else the first of these attributes on the attention module / the layer. Their
# element type is SINK_FMT (the model's parameter as the backend passes it; the kernel widens it).
SINK_ATTRS = ("sinks", "attn_sinks")
_SINK_DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}
# (5) SGLang (version 7): BT_ROWS "req_pool" reads the K buffer, the table, its rows and the int32 lengths off
# the KV handle itself; KV_SPLIT reads the V buffer there too.
K_ATTRS = ("k_cache", "cache")
V_ATTRS = ("v_cache",)
TABLE_ATTRS = ("req_to_token",)
ROW_ATTRS = ("req_pool_indices",)
SEQ_I32_ATTRS = ("seq_lens_i32",)

_BLOCKS_ENV = "MK_STAGE_BLOCKS"
_DEFAULT_BLOCKS = 304                   # one task per CU on MI300X-class parts; see n_blocks below
_SLOTS: dict = {}
_SCRATCH: dict = {}


def _first(obj, names, what, dtype):
    """The first of ``names`` on ``obj``, which must already be ``dtype``: the kernel indexes the
    tensor's bytes, and converting here would be host arithmetic (which the gate rejects, and which
    a CUDA graph could not replay)."""
    for n in names:
        t = getattr(obj, n, None)
        if t is None:
            continue
        if t.dtype != dtype:
            raise RuntimeError(f"{what}: {type(obj).__name__}.{n} is {t.dtype}, the kernel reads "
                               f"{dtype}; set the matching element size in stage_<id>.py")
        return t
    raise RuntimeError(f"{what}: none of {names} on {type(obj).__name__}; point mk_stage.py at the "
                       f"attribute the backend's metadata uses")


def _path(obj, dotted):
    for n in dotted.split("."):
        obj = getattr(obj, n, None)
        if obj is None:
            return None
    return obj


def _scale(layer, attrs):
    for p in ATTN_PATHS:
        mod = _path(layer, p)
        if mod is None:
            continue
        for n in attrs:
            t = getattr(mod, n, None)
            if torch.is_tensor(t):
                return _first(mod, (n,), f"KV scale {attrs[0]}", torch.float32).detach()
    raise RuntimeError(f"KV_SCALE is set but none of {ATTN_PATHS} has {attrs}")


def _n_blocks(tasks):
    """Workgroups to launch: ``MK_STAGE_BLOCKS`` when set (the gate re-runs with 1 and 7), else one
    per task up to the default."""
    env = os.environ.get(_BLOCKS_ENV)
    if env:
        return max(1, int(env))
    return max(1, min(int(tasks), _DEFAULT_BLOCKS))


def _sinks(layer):
    if not SINKS:
        return None
    dtype = _SINK_DTYPES[SINK_FMT]
    if SINK_PATH:
        t = _path(layer, SINK_PATH)
        if not torch.is_tensor(t):
            raise RuntimeError(f"SINKS is set but the layer has no tensor {SINK_PATH}; point the sink weight "
                               f"(op_spec.weights) at it")
        t = t.detach()
    else:
        t = None
        for mod in (getattr(layer, "self_attn", None), layer):
            if mod is None:
                continue
            for n in SINK_ATTRS:
                if getattr(mod, n, None) is not None:
                    t = _first(mod, (n,), "sink logits", dtype).detach()
                    break
            if t is not None:
                break
        if t is None:
            raise RuntimeError(f"SINKS is set but the layer has none of {SINK_ATTRS}; list the sink tensor "
                               f"in op_spec.weights")
    if t.dtype != dtype:
        raise RuntimeError(f"sink logits {SINK_PATH or 'attribute'} are {t.dtype}, the kernel reads {dtype}; "
                           f"set sink_fmt to the tensor's format")
    if not t.is_contiguous() or t.numel() != N_Q_HEADS:
        raise RuntimeError(f"sink logits are {tuple(t.shape)}, the kernel reads {N_Q_HEADS} contiguous "
                           f"elements (one per query head on this rank)")
    return t


def _slot_mapping(kv):
    for obj in (kv, getattr(kv, "md", None)):
        if obj is None:
            continue
        for n in SLOT_ATTRS:
            if torch.is_tensor(getattr(obj, n, None)):
                return _first(obj, (n,), "slot mapping", torch.int64)
    raise RuntimeError(f"slot mapping: none of {SLOT_ATTRS} on the KV handle or its metadata")


def _buffer(kv, names, what):
    """The first non-None of ``names`` on the KV handle (a K / V buffer), 16-byte aligned, with the
    rendered element size."""
    for n in names:
        t = getattr(kv, n, None)
        if t is None:
            continue
        if t.element_size() != ESIZE:
            raise RuntimeError(f"{what}: {type(kv).__name__}.{n} has {t.element_size()}-byte elements, the kernel "
                               f"reads {KV_FMT} ({ESIZE} bytes)")
        if t.data_ptr() % 16:
            raise RuntimeError(f"{what} base {t.data_ptr():#x} is not 16-byte aligned; the kernel's wide cache loads "
                               f"need it (pass the allocation, not an offset view)")
        return t
    raise RuntimeError(f"{what}: none of {names} on the KV handle {type(kv).__name__}")


def _row_stride(t, want, what):
    """``t``'s leading stride (elements) must be the rendered one: the kernel addresses rows by it."""
    if t.dim() < 1 or t.stride(0) != int(want):
        raise RuntimeError(f"{what} {tuple(t.shape)} has row stride {t.stride(0) if t.dim() else None}, the stage "
                           f"was rendered for {want}")


def _sglang_args(kv):
    """(K buffer, table, table rows, int32 lengths) of an SGLang KV handle (BT_ROWS "req_pool")."""
    cache = _buffer(kv, K_ATTRS, "K cache")
    _row_stride(cache, KV_PAGE_STRIDE, "K cache")
    bt = _first(kv, TABLE_ATTRS, "req_to_token", torch.int32)
    _row_stride(bt, BT_STRIDE, "req_to_token")
    rows = _first(kv, ROW_ATTRS, "req_pool_indices", torch.int64)
    seq = _first(kv, SEQ_I32_ATTRS, "int32 sequence lengths", torch.int32)
    return cache, bt, rows, seq


def _args(layer, kv, width):
    """The paged-KV stage arguments, cached per (width, cache address): the same tensors every call,
    so graph capture records one set of addresses."""
    rows = vcache = None
    if BT_ROWS:
        cache, bt, rows, seq = _sglang_args(kv)
    else:
        cache = kv.cache if getattr(kv, "cache", None) is not None or not KV_SPLIT else _buffer(kv, K_ATTRS, "K cache")
        if cache.data_ptr() % 16:
            # the kernel reads K rows / V dims in loads as wide as the strides allow (up to 16 bytes)
            raise RuntimeError(f"the KV cache base {cache.data_ptr():#x} is not 16-byte aligned; the kernel's wide "
                               f"cache loads need it (pass the allocation, not an offset view)")
        bt = _first(kv.md, BT_ATTRS, "block table", torch.int32)
        seq = _first(kv.md, SEQ_ATTRS, "sequence lengths", torch.int32)
    if KV_SPLIT:
        vcache = _buffer(kv, V_ATTRS, "V cache")
        _row_stride(vcache, KV_V_PAGE_STRIDE, "V cache")
    key = (int(width), cache.data_ptr())
    got = _SLOTS.get(key)
    if got is None:
        got = _SLOTS[key] = {"sinks": _sinks(layer)}
        if FOLD and KV_SCALE:
            got["ks"], got["vs"] = (_scale(layer, a) for a in SCALE_ATTRS)
    got.update(cache=cache, bt=bt, seq=seq, vcache=vcache, rows=rows)
    if FOLD:
        got["slot"] = _slot_mapping(kv)
    return got


def _ptr(t):
    return t.data_ptr() if t is not None else 0


def _split_scratch(device, width):
    """(scratch, epoch control block) of the standalone launch, zeroed once per (device, width)."""
    key = (str(device), int(width))
    if key not in _SCRATCH:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("decode_attention SPLIT > 1: the first call of a width allocates the stage scratch "
                               "and must run eagerly, before graph capture")
        _SCRATCH[key] = (torch.zeros(SCRATCH_ELEMS, dtype=torch.int32, device=device),
                         torch.zeros(_scratch.CTL_BYTES // 4, dtype=torch.int32, device=device))
    return _SCRATCH[key]


def _selection(inputs):
    """The selection port (version 8): int32 logical block ids, contiguous (the kernel indexes its rows)."""
    if not BLOCK_LIST:
        return None
    s = inputs[SEL_PORT]
    if s.dtype != torch.int32 or not s.is_contiguous():
        raise RuntimeError(f"selection {SEL_PORT}: {s.dtype}, contiguous {s.is_contiguous()}; the kernel reads "
                           f"contiguous int32 block ids")
    return s


def run(layer, **inputs):
    """``(out,)`` for this rank's decode rows. ``inputs``: the stage's ports plus ``kv``."""
    q = inputs[Q_PORT]
    kv = inputs["kv"]
    width = int(q.shape[0])
    a = _args(layer, kv, width)
    shape = (width, q.shape[1] * V_DIM) if OUT_FLAT else (width, q.shape[1], V_DIM)
    out = torch.empty(shape, dtype=q.dtype, device=q.device)
    launch = decode_attention_launcher(width, _n_blocks(TASKS))
    k = inputs[K_PORT] if FOLD else None
    v = inputs[V_PORT] if FOLD else None
    g = inputs[G_PORT] if O_GATE else None
    s = _selection(inputs)
    split, ctl = _split_scratch(q.device, width) if SPLITTING else (None, None)
    launch(q.data_ptr(), _ptr(k), _ptr(v), out.data_ptr(), a["cache"].data_ptr(), a["bt"].data_ptr(),
           a["seq"].data_ptr(), _ptr(a["sinks"]), _ptr(a.get("slot")), _ptr(a.get("ks")), _ptr(a.get("vs")),
           _ptr(g), _ptr(split), _ptr(ctl), _ptr(a["vcache"]), _ptr(a["rows"]), _ptr(s),
           stream=torch.cuda.current_stream().cuda_stream)
    return (out,)


def slot_args(layer, width, **ctx):
    """The non-port parameters of the device function, for Fuse's generated layer kernel."""
    a = _args(layer, ctx["kv"], width)
    got = {"kv_cache": a["cache"], "block_table": a["bt"], "seq_lens": a["seq"]}
    if KV_SPLIT:
        got["v_cache"] = a["vcache"]
    if BT_ROWS:
        got["bt_rows"] = a["rows"]
    if SINKS:
        got["sinks"] = a["sinks"]
    if FOLD:
        got["slot_mapping"] = a["slot"]
        if KV_SCALE:
            got.update(k_scale=a["ks"], v_scale=a["vs"])
    return got
