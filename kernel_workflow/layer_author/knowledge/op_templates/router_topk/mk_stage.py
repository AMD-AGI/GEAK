"""op template ``router_topk`` -- the thin host launcher (``kernel_src/mk_stage.py``).

Copy into ``kernel_src/mk_stage.py`` and change the marked line: the import of the stage module. The
port names and the weights' attribute paths are parameters of the stage module (``params.py`` renders
them from ``op_spec.json``), so nothing else here names the model.

``run`` allocates the outputs and launches; it does no host arithmetic, no ``.item()`` and no
data-dependent allocation, so the unittest can replay it inside a CUDA graph. ``slot_args`` hands
Fuse the stage arguments that are not ports (the gate weight, the bias and the workspace).

The workspace (``ws_bytes(width)``: the logits and the per-row arrival counters, v4) is zeroed once per
(device, width) on the first call, which must therefore run eagerly (not inside a graph capture); every
call leaves it zeroed again. Calls on one stream share it, so they must not overlap.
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
from stage_router_topk import (BIAS_FMT, BIAS_PATH, GATE_PATH, HIDDEN, IDS_FIRST, N_EXPERTS, SLICES,  # noqa: E402
                               TABLE, TABLE_FMT, TABLE_PATH, TID_FMT, TID_PORT, TOPK, W_OUT_FMT, WEIGHT_FMT,
                               X_PORT, router_topk_launcher, stage_router_topk, ws_bytes)  # noqa: F401

_BLOCKS_ENV = "MK_STAGE_BLOCKS"
_DEFAULT_BLOCKS = 304                   # one task per CU on MI300X-class parts; see n_blocks below
_DTYPE = {"bf16": torch.bfloat16, "fp32": torch.float32, "int32": torch.int32, "int64": torch.int64}


def _n_blocks(tasks):
    """Workgroups to launch: ``MK_STAGE_BLOCKS`` when set (the gate re-runs with 1, 7 and 304), else one
    per task up to the default."""
    env = os.environ.get(_BLOCKS_ENV)
    if env:
        return max(1, int(env))
    return max(1, min(int(tasks), _DEFAULT_BLOCKS))


def _tensor(layer, path, fmt, numel, what):
    """The tensor at ``path``, which must already be ``fmt``, contiguous and ``numel`` long: the kernel
    indexes its bytes, and converting here would be host arithmetic (which the gate rejects, and which
    a CUDA graph could not replay)."""
    t = layer
    for part in path.split("."):
        t = getattr(t, part, None)
        if t is None:
            raise RuntimeError(f"the layer has no {path}; point the {what} path (op_spec.weights) at it")
    if t.dtype != _DTYPE[fmt] or not t.is_contiguous() or t.numel() != numel:
        raise RuntimeError(f"{path} is {t.dtype} {tuple(t.shape)}, the kernel reads {numel} contiguous "
                           f"{_DTYPE[fmt]}; set the {what} format to the tensor's own type")
    return t


def _gate(layer):
    return _tensor(layer, GATE_PATH, WEIGHT_FMT, N_EXPERTS * HIDDEN, "gate weight")


def _bias(layer):
    return _tensor(layer, BIAS_PATH, BIAS_FMT, N_EXPERTS, "bias")


def _table(layer):
    """The token-id table ``[vocab, TOPK]`` of TABLE_FMT, contiguous (its row count is the vocabulary,
    which the stage does not know: only the row length is checked)."""
    t = layer
    for part in TABLE_PATH.split("."):
        t = getattr(t, part, None)
        if t is None:
            raise RuntimeError(f"the layer has no {TABLE_PATH}; point the table path (op_spec.weights) at it")
    if t.dtype != _DTYPE[TABLE_FMT] or not t.is_contiguous() or t.dim() != 2 or t.shape[1] != TOPK:
        raise RuntimeError(f"{TABLE_PATH} is {t.dtype} {tuple(t.shape)}, the kernel reads a contiguous "
                           f"[vocab, {TOPK}] {_DTYPE[TABLE_FMT]} table; set table_fmt to the tensor's own type")
    return t


_WS = {}


def _workspace(device, width):
    """The stage's scratch (the logits and the per-row arrival counters) for ``width`` rows on ``device``:
    zeroed once here, and every call leaves its counters zeroed again."""
    key = (str(device), int(width))
    if key not in _WS:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("router_topk: the first call per width must run eagerly (it zeroes the workspace)")
        _WS[key] = torch.zeros(ws_bytes(width) // 4, dtype=torch.int32, device=device)
    return _WS[key]


def run(layer, **inputs):
    """``(topk_weights [rows, TOPK] of W_OUT_FMT, topk_ids int32 [rows, TOPK])`` for this rank's rows, in
    the stage's own output order (``IDS_FIRST``: ids first). ``inputs``: the stage's ports (and ``kv``,
    unused)."""
    x = inputs[X_PORT]
    width = int(x.shape[0])
    g = _gate(layer)
    ws = _workspace(x.device, width)
    wts = torch.empty((width, TOPK), dtype=_DTYPE[W_OUT_FMT], device=x.device)
    ids = torch.empty((width, TOPK), dtype=torch.int32, device=x.device)
    launch = router_topk_launcher(width, _n_blocks(width * SLICES))
    stream = torch.cuda.current_stream().cuda_stream
    if TABLE:
        tok = inputs[TID_PORT]
        if tok.dtype != _DTYPE[TID_FMT] or not tok.is_contiguous() or tok.numel() != width:
            raise RuntimeError(f"{TID_PORT} is {tok.dtype} {tuple(tok.shape)}, the kernel reads {width} "
                               f"contiguous {_DTYPE[TID_FMT]} token ids")
        launch(x.data_ptr(), tok.data_ptr(), g.data_ptr(), _table(layer).data_ptr(), ws.data_ptr(), wts.data_ptr(),
               ids.data_ptr(), stream=stream)
    elif BIAS_FMT:
        launch(x.data_ptr(), g.data_ptr(), _bias(layer).data_ptr(), ws.data_ptr(), wts.data_ptr(), ids.data_ptr(),
               stream=stream)
    else:
        launch(x.data_ptr(), g.data_ptr(), ws.data_ptr(), wts.data_ptr(), ids.data_ptr(), stream=stream)
    return (ids, wts) if IDS_FIRST else (wts, ids)


def slot_args(layer, width, **ctx):
    """The non-port parameters of the device function, for Fuse's generated layer kernel."""
    g = _gate(layer)
    out = {"gate_weight": g, "ws": _workspace(g.device, width)}
    if BIAS_FMT:
        out["bias"] = _bias(layer)
    if TABLE:
        out["table"] = _table(layer)
    return out
