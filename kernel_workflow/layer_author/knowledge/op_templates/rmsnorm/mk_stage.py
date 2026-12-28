"""op template ``rmsnorm`` -- the thin host launcher (``kernel_src/mk_stage.py``).

Copy into ``kernel_src/mk_stage.py`` and change the marked line: the import of the stage module. The
port names and the attribute paths of the layer tensors it reads are parameters of the stage module
(``params.py`` renders them from ``op_spec.json``), so nothing else here names the model.

``run`` allocates the outputs and launches; it does no host arithmetic, no ``.item()`` and no
data-dependent allocation, so the unittest can replay it inside a CUDA graph. ``slot_args`` hands
Fuse the stage arguments that are not ports (the norm weight(s) and the gate tensors).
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
from stage_rmsnorm import (ALPHA_PATH, BETA_PATH, GATE_CHANNEL, GATED, HAS_NORMED, HEAD_DIM,  # noqa: E402
                           HEADS, HIDDEN, NEXT_WEIGHT_FMT, NEXT_WEIGHT_PATH, OUT_F32, OUT_FMT, PER_HEAD,
                           RES_F32, RES_PORT, RESIDUAL, SCALE_COLS, SEG, TASKS, WEIGHT_FMT, WEIGHT_PATH,
                           X_PORT, rmsnorm_launcher, stage_rmsnorm)  # noqa: F401

_BLOCKS_ENV = "MK_STAGE_BLOCKS"
_DEFAULT_BLOCKS = 304                   # one task per CU on MI300X-class parts; see n_blocks below
_DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}
_OUT_DTYPE = ({"": torch.bfloat16, "fp8_e4m3fnuz": torch.float8_e4m3fnuz,
               "fp8_e4m3": torch.float8_e4m3fn}[OUT_FMT] if not OUT_F32 else torch.float32)
_RES_DTYPE = torch.float32 if RES_F32 else torch.bfloat16


def _n_blocks(tasks):
    """Workgroups to launch: ``MK_STAGE_BLOCKS`` when set (the gate re-runs with 1 and 7), else one
    per task up to the default."""
    env = os.environ.get(_BLOCKS_ENV)
    if env:
        return max(1, int(env))
    return max(1, min(int(tasks), _DEFAULT_BLOCKS))


def _tensor(layer, path, dtype, numels, what):
    """The tensor at ``path`` on the layer, which must already be ``dtype``, contiguous and have one of
    ``numels`` elements: the kernel indexes its bytes, and converting here would be host arithmetic
    (which the gate rejects, and which a CUDA graph could not replay)."""
    t = layer
    for part in path.split("."):
        t = getattr(t, part, None)
        if t is None:
            raise RuntimeError(f"the layer has no {path}; point the {what} path (op_spec.weights) at it")
    if t.dtype != dtype or not t.is_contiguous() or t.numel() not in numels:
        raise RuntimeError(f"{path} is {t.dtype} {tuple(t.shape)}, the kernel reads {numels} contiguous "
                           f"{dtype} as the {what}; set the stage's format to the tensor's own type")
    return t


def _weight(layer):
    """The norm weight at ``WEIGHT_PATH`` (``SEG`` elements of ``WEIGHT_FMT``: the row, or one head)."""
    return _tensor(layer, WEIGHT_PATH, _DTYPES[WEIGHT_FMT], (SEG,), "norm weight")


def _slots(layer):
    """``{device-function argument: tensor}`` of the layer tensors this stage reads."""
    out = {}
    if WEIGHT_PATH:
        out["weight"] = _weight(layer)
    if NEXT_WEIGHT_PATH:
        out["next_weight"] = _tensor(layer, NEXT_WEIGHT_PATH, _DTYPES[NEXT_WEIGHT_FMT], (HIDDEN,),
                                     "next norm weight")
    gate = (HIDDEN,) if GATE_CHANNEL else (1,)
    if GATED and ALPHA_PATH:
        out["gate_alpha"] = _tensor(layer, ALPHA_PATH, torch.float32, gate, "gate alpha")
    if GATED:
        out["gate_beta"] = _tensor(layer, BETA_PATH, torch.float32, gate, "gate beta")
    return out


def run(layer, **inputs):
    """``([normed,] [new_residual,] [scale])`` for this rank's rows: ``normed`` unless the stage is a
    gated residual returning only the stream, ``new_residual`` with ``RESIDUAL``, ``scale`` with an fp8
    ``OUT_FMT``. ``inputs``: the stage's ports (and ``kv``, unused)."""
    x = inputs[X_PORT]
    if not x.is_contiguous():
        raise RuntimeError(f"{X_PORT} is not contiguous: the kernel indexes its rows")
    width = int(x.shape[0])
    slots = _slots(layer)
    shape = (width, HEADS, HEAD_DIM) if PER_HEAD else (width, HIDDEN)
    launch = rmsnorm_launcher(width, _n_blocks(TASKS))
    stream = torch.cuda.current_stream().cuda_stream
    outs = []
    normed = new_res = scale = None
    if HAS_NORMED:
        normed = torch.empty(shape, dtype=_OUT_DTYPE, device=x.device)
        outs.append(normed)
    if RESIDUAL:
        res = inputs[RES_PORT]
        if not res.is_contiguous():
            raise RuntimeError(f"{RES_PORT} is not contiguous: the kernel indexes its rows")
        new_res = torch.empty((width, HIDDEN), dtype=_RES_DTYPE, device=x.device)
        outs.append(new_res)
    if OUT_FMT:
        scale = torch.empty((width, SCALE_COLS), dtype=torch.float32, device=x.device)
        outs.append(scale)

    def ptr(t):
        return 0 if t is None else t.data_ptr()

    launch(x.data_ptr(), ptr(inputs[RES_PORT]) if RESIDUAL else 0, ptr(slots.get("weight")), ptr(normed),
           ptr(new_res), ptr(scale), ptr(slots.get("next_weight")), ptr(slots.get("gate_alpha")),
           ptr(slots.get("gate_beta")), stream=stream)
    return tuple(outs)


def slot_args(layer, width, **ctx):
    """The non-port parameters of the device function, for Fuse's generated layer kernel."""
    return _slots(layer)
