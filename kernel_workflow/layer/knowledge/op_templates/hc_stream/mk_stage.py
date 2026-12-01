"""op template ``hc_stream`` -- the thin host launcher (``kernel_src/mk_stage.py``).

Copy into ``kernel_src/mk_stage.py`` and change the marked line: the import of the stage module. The port
names and the attribute paths of the layer tensors it reads are parameters of the stage module
(``params.py`` renders them from ``op_spec.json``), so nothing else here names the model.

``run`` allocates the outputs and launches; it does no host arithmetic, no ``.item()`` and no data-dependent
allocation, so the unittest can replay it inside a CUDA graph. The stage scratch (the column tasks' partial
mixes and the flags, ``scratch_elems(width)`` u32) and the launch-epoch control block are allocated, zeroed,
by the first call of a width -- which must run eagerly, before graph capture -- and reused by every call after
it; in the layer kernel the skeleton allocates the scratch (``scratch:<sid>.mix_part``), so ``slot_args``
does not return it. ``slot_args`` hands Fuse the layer tensors (fn, base, scale, the norm weight).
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
from stage_hc_stream import (BASE_PATH, COMB_PORT, FN_PATH, FN_ROW_STRIDE, FUSED_NORM, HC, HIDDEN,  # noqa: E402
                             MIXES, NORM_PATH, NORM_WEIGHT_FMT, POST_PORT, RES_PORT, SCALE_PATH, TASKS,
                             X_PORT, hc_stream_launcher, scratch_elems, stage_hc_stream)  # noqa: F401
from mk_runtime import scratch as _scratch  # noqa: E402

_BLOCKS_ENV = "MK_STAGE_BLOCKS"
_DEFAULT_BLOCKS = 304                   # one task per CU on MI300X-class parts; see _n_blocks
_DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}
_SCRATCH = {}


def _n_blocks(tasks):
    """Workgroups to launch: ``MK_STAGE_BLOCKS`` when set (the gate re-runs with 1 and 7), else one per
    task up to the default."""
    env = os.environ.get(_BLOCKS_ENV)
    if env:
        return max(1, int(env))
    return max(1, min(int(tasks), _DEFAULT_BLOCKS))


def _tensor(layer, path, dtype, shape, stride, what):
    """The tensor at ``path`` on the layer, which must already be ``dtype`` with ``shape`` and ``stride``
    (elements): the kernel indexes its bytes, and converting here would be host arithmetic (which the gate
    rejects, and which a CUDA graph could not replay)."""
    t = layer
    for part in path.split("."):
        t = getattr(t, part, None)
        if t is None:
            raise RuntimeError(f"the layer has no {path}; point the {what} path (op_spec.weights) at it")
    if t.dtype != dtype or tuple(t.shape) != tuple(shape) or tuple(t.stride()) != tuple(stride):
        raise RuntimeError(f"{path} is {t.dtype} {tuple(t.shape)} stride {tuple(t.stride())}, the kernel reads "
                           f"{dtype} {tuple(shape)} stride {tuple(stride)} as the {what}; state the backend's "
                           f"format / strides in op_params")
    return t


def _slots(layer):
    """``{device-function argument: tensor}`` of the layer tensors this stage reads."""
    out = {"mix_fn": _tensor(layer, FN_PATH, torch.float32, (MIXES, HC * HIDDEN), (FN_ROW_STRIDE, 1),
                             "mixing projection fn"),
           "mix_base": _tensor(layer, BASE_PATH, torch.float32, (MIXES,), (1,), "mix base"),
           "mix_scale": _tensor(layer, SCALE_PATH, torch.float32, (3,), (1,), "mix scales")}
    if FUSED_NORM:
        out["norm_weight"] = _tensor(layer, NORM_PATH, _DTYPES[NORM_WEIGHT_FMT], (HIDDEN,), (1,), "norm weight")
    return out


def _stage_scratch(device, width, n_blocks):
    """(scratch, epoch control block) of the standalone launch, zeroed once per (device, width, n_blocks): the
    control block's retire count assumes every launch on it has the same number of blocks
    (``mk_runtime.device.launch_end``), so a launch with another ``MK_STAGE_BLOCKS`` gets its own."""
    key = (str(device), int(width), int(n_blocks))
    if key not in _SCRATCH:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("hc_stream: the first call of a width allocates the stage scratch and must run "
                               "eagerly, before graph capture")
        _SCRATCH[key] = (torch.zeros(scratch_elems(width), dtype=torch.int32, device=device),
                         torch.zeros(_scratch.CTL_BYTES // 4, dtype=torch.int32, device=device))
    return _SCRATCH[key]


def _port(inputs, name, dtype, shape):
    t = inputs[name]
    if t.dtype != dtype or tuple(t.shape) != tuple(shape) or not t.is_contiguous():
        raise RuntimeError(f"{name} is {t.dtype} {tuple(t.shape)} (contiguous: {t.is_contiguous()}), the kernel "
                           f"reads a contiguous {dtype} {tuple(shape)}")
    return t


def run(layer, **inputs):
    """``(new_residual, new_post_mix, new_res_mix, out)`` for this rank's rows, in the stage's output order.
    ``inputs``: the stage's ports (and ``kv``, unused)."""
    width = int(inputs[X_PORT].shape[0])
    x = _port(inputs, X_PORT, torch.bfloat16, (width, HIDDEN))
    res = _port(inputs, RES_PORT, torch.bfloat16, (width, HC, HIDDEN))
    post = _port(inputs, POST_PORT, torch.float32, (width, HC, 1))
    comb = _port(inputs, COMB_PORT, torch.float32, (width, HC, HC))
    slots = _slots(layer)
    dev = x.device
    nres = torch.empty((width, HC, HIDDEN), dtype=torch.bfloat16, device=dev)
    npost = torch.empty((width, HC, 1), dtype=torch.float32, device=dev)
    ncomb = torch.empty((width, HC, HC), dtype=torch.float32, device=dev)
    out = torch.empty((width, HIDDEN), dtype=torch.bfloat16, device=dev)
    nb = _n_blocks(TASKS)
    part, ctl = _stage_scratch(dev, width, nb)
    launch = hc_stream_launcher(width, nb)
    nw = slots.get("norm_weight")
    launch(x.data_ptr(), res.data_ptr(), post.data_ptr(), comb.data_ptr(), nres.data_ptr(), npost.data_ptr(),
           ncomb.data_ptr(), out.data_ptr(), slots["mix_fn"].data_ptr(), slots["mix_base"].data_ptr(),
           slots["mix_scale"].data_ptr(), nw.data_ptr() if nw is not None else 0, part.data_ptr(), ctl.data_ptr(),
           stream=torch.cuda.current_stream().cuda_stream)
    return (nres, npost, ncomb, out)


def slot_args(layer, width, **ctx):
    """The non-port parameters of the device function, for Fuse's generated layer kernel (the stage scratch
    is the skeleton's)."""
    return _slots(layer)
