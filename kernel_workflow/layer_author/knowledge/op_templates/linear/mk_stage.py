"""op template ``linear`` -- the thin host launcher (``kernel_src/mk_stage.py``).

Copy into ``kernel_src/mk_stage.py`` and change the marked line: the import of the stage module. The
port names, the weight / scale / bias attribute paths and the layouts are parameters of the stage
module (``params.py`` renders them from ``op_spec.json``), so nothing else here names the model.

``run`` allocates the output and launches; it does no host arithmetic, no ``.item()`` and no
data-dependent allocation, so the unittest can replay it inside a CUDA graph. ``slot_args`` hands
Fuse the stage arguments that are not ports (weight, block scale, bias).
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
from stage_linear import (AR, AR_ROUND, BIAS, BIAS_PATH, BLOCK_K, BLOCK_N, FP8, K, MAX_OUTPUTS, PORTS,  # noqa: E402
                          S_COL_STRIDE, S_ROW_STRIDE, SCALE_PATH, SPLIT_K, TASKS, W_FMT, W_ROW_STRIDE, W_ROWS,
                          WEIGHT_PATH, X_PORT, linear_launcher, stage_linear, ws_words)  # noqa: F401

import stage_linear as _stage_module  # noqa: E402  (W8: the optional AR_ORDER, rendered only when stated)

# W8: the fp32 order of the all-reduce sum (op_spec allreduce.order, resolved by params.derive for this WIDTH);
# absent = rank_asc, the launcher every stage had before (built exactly as before: ``order`` is not passed).
AR_ORDER = getattr(_stage_module, "AR_ORDER", "rank_asc")

if AR:
    # tp > 1: this rank's partial, then the ranks' sum through mk_runtime's IPC all-reduce (the
    # standalone stage task needs the full output; in the fused kernel the skeleton sums instead).
    from mk_runtime.host import PeerGroup  # noqa: E402
    from mk_runtime.selftest_kernels import build_allreduce  # noqa: E402

_AR_BLOCKS, _AR_THREADS = 4, 256        # the all-reduce launch (grid-barriered)
_AR_TIMEOUT_TICKS = 200_000_000         # s_memrealtime runs at 100 MHz: a 2 s deadline per wait
_PEER = None                            # one PeerGroup per process (this TP group)
_AR_CACHE: dict = {}

_BLOCKS_ENV = "MK_STAGE_BLOCKS"
_DEFAULT_BLOCKS = 304                   # one task per CU on MI300X-class parts; see n_blocks below
_W_DTYPE = {"bf16": torch.bfloat16, "fp8_e4m3fnuz": torch.float8_e4m3fnuz,
            "fp8_e4m3": torch.float8_e4m3fn}[W_FMT]


_WS: dict = {}


def _ws(width, device):
    """The split-K scratch for ``width`` rows (partials + per-tile arrival counters), zeroed once; every call
    leaves its counters zero again. None without a split."""
    if SPLIT_K <= 1:
        return None
    key = (int(width), str(device))
    if key not in _WS:
        _WS[key] = torch.zeros(ws_words(width), dtype=torch.int32, device=device)
    return _WS[key]


def _n_blocks(tasks):
    """Workgroups to launch: ``MK_STAGE_BLOCKS`` when set (the gate re-runs with 1 and 7), else one
    per task up to the default."""
    env = os.environ.get(_BLOCKS_ENV)
    if env:
        return max(1, int(env))
    return max(1, min(int(tasks), _DEFAULT_BLOCKS))


def _attr(layer, path):
    t = layer
    for part in path.split("."):
        t = getattr(t, part, None)
        if t is None:
            raise RuntimeError(f"the layer has no {path}; point the path (op_spec.weights) at the tensor")
    return t


def _check(t, path, dtype, shape, strides):
    """``t`` must already have the dtype, shape and strides the parameter block was rendered for: the
    kernel indexes its bytes, and converting here would be host arithmetic (which the gate rejects,
    and which a CUDA graph could not replay)."""
    if t.dtype != dtype or tuple(t.shape) != tuple(shape) or tuple(t.stride()) != tuple(strides):
        raise RuntimeError(f"{path} is {t.dtype} {tuple(t.shape)} strides {tuple(t.stride())}; the kernel "
                           f"was rendered for {dtype} {tuple(shape)} strides {tuple(strides)}: re-derive the "
                           f"parameters from the tensor the backend actually holds")
    return t


def _args(layer):
    """The weight (``W_ROWS`` rows: with an epilogue, the gate and up rows), its block scale, its bias."""
    w = _check(_attr(layer, WEIGHT_PATH), WEIGHT_PATH, _W_DTYPE, (W_ROWS, K), (W_ROW_STRIDE, 1))
    got = {"weight": w}
    if FP8:
        nb, kb = -(-W_ROWS // BLOCK_N), -(-K // BLOCK_K)
        got["weight_scale"] = _check(_attr(layer, SCALE_PATH), SCALE_PATH, torch.float32, (nb, kb),
                                     (S_ROW_STRIDE, S_COL_STRIDE))
    if BIAS:
        got["bias"] = _check(_attr(layer, BIAS_PATH), BIAS_PATH, torch.bfloat16, (W_ROWS,), (1,))
    return got


def _out_shape(o, width):
    """``[rows, n]``, or ``[rows, heads, dim]`` for a port tiled by heads."""
    cols = o["n1"] - o["n0"]
    return (width, cols // o["head"], o["head"]) if o["head"] else (width, cols)


def _peer_group(device, n):
    """The TP group's PeerGroup, built once (a collective) on the first, non-capturing call; its partial
    buffer is double-buffered (two halves of ``n`` bf16 elements)."""
    global _PEER
    if _PEER is not None:
        return _PEER
    import torch.distributed as dist
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    # all_gather_object of the IPC handles needs a CPU (gloo) group; the default group is nccl.
    group = dist.new_group(backend="gloo") if world > 1 else None
    _PEER = PeerGroup(rank=rank, world_size=world, device=device, buffers={"partials": 2 * n * 2}, group=group)
    return _PEER


def _allreduce(n):
    key = (_PEER.world_size, n)
    if key not in _AR_CACHE:
        _AR_CACHE[key] = build_allreduce(n_ranks=_PEER.world_size, n_elems=n, dtype="bf16", n_blocks=_AR_BLOCKS,
                                         threads=_AR_THREADS, rounding=AR_ROUND,
                                         **({"order": AR_ORDER} if AR_ORDER != "rank_asc" else {}))
    return _AR_CACHE[key]


def run(layer, **inputs):
    """The output ports (in ``PORTS`` order) for this rank's rows. ``inputs``: the stage's port (and
    ``kv``, unused). With ``AR`` the one output is the sum over the TP group of the ranks' bf16
    partials, rounded as the deployed all-reduce rounds (``AR_ROUND``)."""
    x = inputs[X_PORT]
    width = int(x.shape[0])
    a = _args(layer)
    stream = torch.cuda.current_stream().cuda_stream
    outs = tuple(torch.empty(_out_shape(o, width), dtype=x.dtype, device=x.device) for o in PORTS)
    dst = (torch.empty_like(outs[0]),) if AR else outs          # AR: the GEMV writes this rank's partial
    addrs = [t.data_ptr() for t in dst] + [0] * (MAX_OUTPUTS - len(dst))
    launch = linear_launcher(width, _n_blocks(TASKS * max(1, SPLIT_K)))
    ws = _ws(width, x.device)
    launch(x.data_ptr(), a["weight"].data_ptr(), a["weight_scale"].data_ptr() if FP8 else 0,
           a["bias"].data_ptr() if BIAS else 0, *addrs, ws.data_ptr() if ws is not None else 0, stream=stream)
    if AR:
        n = int(outs[0].numel())
        pg = _peer_group(x.device, n)
        buf = pg.buffers["partials"]
        if buf.numel() * buf.element_size() < 4 * n:
            raise RuntimeError(f"the all-reduce partial buffer was sized for fewer rows than {width}: build one "
                               f"stage task per width")
        _allreduce(n)(pg.rank, pg.region, pg.region_ptrs_dev.data_ptr(), pg.buffer_ptrs_dev["partials"].data_ptr(),
                      pg.buffers["partials"].data_ptr(), dst[0].data_ptr(), outs[0].data_ptr(), _AR_TIMEOUT_TICKS,
                      stream=stream)
    return outs


def slot_args(layer, width, **ctx):
    """The non-port parameters of the device function, for Fuse's generated layer kernel (with a split,
    the scratch too)."""
    got = _args(layer)
    if SPLIT_K > 1:
        got["ws"] = _ws(width, got["weight"].device)
    return got
