"""op template ``moe_experts`` -- the thin host launcher (``kernel_src/mk_stage.py``).

Copy into ``kernel_src/mk_stage.py`` and change the marked line: the import of the stage module. The
port names, the weights' attribute paths and their strides are parameters of the stage module
(``params.py`` renders them from ``op_spec.json``), so nothing else here names the model.

``run`` allocates the output and launches; it does no host arithmetic, no ``.item()`` and no
data-dependent allocation, so the unittest can replay it inside a CUDA graph. ``slot_args`` hands
Fuse the stage arguments that are not ports (the four weight tensors and the biases).
With ``AR`` (a tp > 1 stage) the kernel writes this rank's bf16 partial and ``run`` sums the TP group's
partials with mk_runtime's all-reduce (as the linear template does); in the fused kernel the skeleton sums.
Weight paths may be layer_capture deep paths (``module.path|attr.chain``): both parts are attribute walks.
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
from stage_moe_experts import (B2_PATH, B13_PATH, BIAS_FMT, HIDDEN, INTER, N_EXPERTS, NPICK, SLICE,  # noqa: E402
                               W2_PATH, W2_SCALE_STRIDES, W2_STRIDES, W2S_PATH, W13_PATH, W13_SCALE_STRIDES,
                               W13_STRIDES, W13S_PATH, W_BLOCK_K, W_BLOCK_N, W_FMT, X_PORT, ID_PORT, WT_PORT,
                               ADD_PORT, ADDEND, POST_NORM, POST_NORM_PATH, POST_NORM_W_FMT, PRE_NORM,
                               PRE_NORM_PATH, PRE_NORM_W_FMT, AR, AR_ROUND, SCALE_SWIZZLE,
                               moe_experts_launcher, stage_moe_experts, ws_bytes)  # noqa: F401

import stage_moe_experts as _stage_module  # noqa: E402  (W8: the optional AR_ORDER, rendered only when stated)

# W8: the fp32 order of the all-reduce sum (op_spec allreduce.order, resolved by params.derive for this WIDTH);
# absent = rank_asc, the launcher every stage had before (built exactly as before: ``order`` is not passed).
AR_ORDER = getattr(_stage_module, "AR_ORDER", "rank_asc")

if AR:
    # tp > 1: this rank's partial, then the ranks' sum through mk_runtime's IPC all-reduce (the standalone
    # stage task needs the full output; in the fused kernel the skeleton sums instead).
    from mk_runtime.host import PeerGroup  # noqa: E402
    from mk_runtime.selftest_kernels import build_allreduce  # noqa: E402

_AR_BLOCKS, _AR_THREADS = 4, 256        # the all-reduce launch (grid-barriered)
_AR_TIMEOUT_TICKS = 200_000_000         # s_memrealtime runs at 100 MHz: a 2 s deadline per wait
_PEER = None                            # one PeerGroup per process (this TP group)
_AR_CACHE: dict = {}

_BLOCKS_ENV = "MK_STAGE_BLOCKS"
_DEFAULT_BLOCKS = 304                   # one task per CU on MI300X-class parts; see n_blocks below


def _n_blocks(tasks):
    """Workgroups to launch: ``MK_STAGE_BLOCKS`` when set (the gate re-runs with 1, 7 and 304), else one
    per task up to the default."""
    env = os.environ.get(_BLOCKS_ENV)
    if env:
        return max(1, int(env))
    return max(1, min(int(tasks), _DEFAULT_BLOCKS))


def _get(layer, path, what):
    """The tensor at ``path`` on the layer: a dotted attribute path, or layer_capture's deep path
    ``module.path|attr.chain`` (a module, then attributes of it, e.g. a quant config's storage)."""
    t = layer
    for part in path.replace("|", ".").split("."):
        t = getattr(t, part, None)
        if t is None:
            raise RuntimeError(f"the layer has no {path}; point the {what} path (op_spec.weights) at it")
    return t


# OT-B1: byte tensors the mxfp4 path reads (a backend may view the packed fp4 / e8m0 bytes as their torch dtypes)
_BYTES = tuple(t for t in (torch.uint8, getattr(torch, "float4_e2m1fn_x2", None),
                           getattr(torch, "float8_e8m0fnu", None)) if t is not None)


def _strided(layer, path, size, strides, what, dtype=torch.uint8):
    """The ``dtype`` tensor at ``path``, which must have ``size`` and exactly the ``strides`` the kernel
    was built with: it addresses the elements through them, and re-laying the tensor out here would be
    host work (which the gate rejects, and which a CUDA graph could not replay). An mxfp4 byte tensor
    (``dtype`` uint8) may be any one-byte dtype and may be held as ``[E, N, K]`` instead of ``[E, K, N]``
    (the same memory: the last two sizes and strides swapped)."""
    t = _get(layer, path, what)
    if dtype == torch.uint8 and t.dtype in _BYTES and len(size) == 3 and \
            tuple(t.shape) == (size[0], size[2], size[1]) and \
            tuple(t.stride()) == (strides[0], strides[2], strides[1]):
        return t
    ok_dtype = t.dtype in _BYTES if dtype == torch.uint8 else t.dtype == dtype
    if not ok_dtype or tuple(t.shape) != tuple(size) or tuple(t.stride()) != tuple(strides):
        raise RuntimeError(f"{path} is {t.dtype} {tuple(t.shape)} strides {tuple(t.stride())}; the kernel reads "
                           f"{dtype} {tuple(size)} strides {tuple(strides)}: set the {what} strides to the tensor's own")
    return t


# The weight element type the kernel decodes (fp8: the arch's format, which the backend loaded).
_WDTYPE = {"fp8_e4m3fnuz": getattr(torch, "float8_e4m3fnuz", None), "fp8_e4m3": getattr(torch, "float8_e4m3fn", None),
           "bf16": torch.bfloat16}.get(W_FMT)


def _cdiv(a, b):
    return -(-a // b)


def _bias(layer, path, n, what):
    t = _get(layer, path, what)
    if t.dtype != torch.float32 or not t.is_contiguous() or t.numel() != n:
        raise RuntimeError(f"{path} is {t.dtype} {tuple(t.shape)}, the kernel reads {n} contiguous fp32")
    return t


def _ekn(s):
    """(expert, k, n) strides -> torch order of an [E, N, K] tensor."""
    return (s[0], s[2], s[1])


def _weights(layer):
    """[w13, w13 scale, w2, w2 scale] (bf16 weights: [w13, w2]), then the biases with BIAS_FMT."""
    E, H, I = N_EXPERTS, HIDDEN, INTER
    if W_FMT == "mxfp4":
        # OT-B1: swizzled scales are an [E, N, Kp] byte storage (Kp: the n stride, K / 32 padded), held as such
        k13, k2 = (W13_SCALE_STRIDES[2], W2_SCALE_STRIDES[2]) if SCALE_SWIZZLE else (H // 32, I // 32)
        out = [_strided(layer, W13_PATH, (E, H // 2, 2 * I), W13_STRIDES, "w13"),
               _strided(layer, W13S_PATH, (E, k13, 2 * I), W13_SCALE_STRIDES, "w13 scale"),
               _strided(layer, W2_PATH, (E, I // 2, H), W2_STRIDES, "w2"),
               _strided(layer, W2S_PATH, (E, k2, H), W2_SCALE_STRIDES, "w2 scale")]
    elif W_FMT == "bf16":
        out = [_strided(layer, W13_PATH, (E, 2 * I, H), _ekn(W13_STRIDES), "w13", _WDTYPE),
               _strided(layer, W2_PATH, (E, H, I), _ekn(W2_STRIDES), "w2", _WDTYPE)]
    else:
        bn, bk = W_BLOCK_N, W_BLOCK_K
        out = [_strided(layer, W13_PATH, (E, 2 * I, H), _ekn(W13_STRIDES), "w13", _WDTYPE),
               _strided(layer, W13S_PATH, (E, _cdiv(2 * I, bn), _cdiv(H, bk)), _ekn(W13_SCALE_STRIDES),
                        "w13 scale", torch.float32),
               _strided(layer, W2_PATH, (E, H, I), _ekn(W2_STRIDES), "w2", _WDTYPE),
               _strided(layer, W2S_PATH, (E, _cdiv(H, bn), _cdiv(I, bk)), _ekn(W2_SCALE_STRIDES),
                        "w2 scale", torch.float32)]
    if BIAS_FMT:
        out += [_bias(layer, B13_PATH, E * 2 * I, "w13 bias"), _bias(layer, B2_PATH, E * H, "w2 bias")]
    return out


_NORM_DTYPE = {"bf16": torch.bfloat16, "fp32": torch.float32}


def _norm_weight(layer, path, fmt, what):
    """A norm weight: ``HIDDEN`` contiguous elements of the type the kernel reads."""
    t = _get(layer, path, what)
    if t.dtype != _NORM_DTYPE[fmt] or not t.is_contiguous() or t.numel() != HIDDEN:
        raise RuntimeError(f"{path} is {t.dtype} {tuple(t.shape)}, the kernel reads {HIDDEN} contiguous {fmt}")
    return t


def _norm_weights(layer):
    """{name: tensor} of the pre / post norm weights the stage reads."""
    out = {}
    if PRE_NORM:
        out["pre_norm_w"] = _norm_weight(layer, PRE_NORM_PATH, PRE_NORM_W_FMT, "pre-expert norm weight")
    if POST_NORM:
        out["post_norm_w"] = _norm_weight(layer, POST_NORM_PATH, POST_NORM_W_FMT, "post-expert norm weight")
    return out


def _launch_weights(ws):
    """The launcher's (w13, w13 scale, w2, w2 scale, [biases]) addresses; bf16 weights have no scales,
    so their slots carry the weight's own address (the kernel does not read them)."""
    if W_FMT == "bf16":
        return [ws[0], ws[0], ws[1], ws[1]] + ws[2:]
    return ws


_WS = {}


def _workspace(device, width):
    """The stage's scratch (accumulators and arrival counters) for ``width`` rows on ``device``: zeroed
    once here, and every call leaves it zeroed again. Calls on one stream share it, so they must not
    overlap; the first call must not be inside a graph capture (the zeroing would not run)."""
    key = (str(device), int(width))
    if key not in _WS:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("moe_experts: the first call per width must run eagerly (it zeroes the workspace)")
        _WS[key] = torch.zeros(ws_bytes(width) // 4, dtype=torch.int32, device=device)
    return _WS[key]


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
    """``out`` (bf16 [rows, HIDDEN]) for this rank's rows. ``inputs``: the stage's ports (and ``kv``,
    unused)."""
    x, ids, wts = inputs[X_PORT], inputs[ID_PORT], inputs[WT_PORT]
    width = int(x.shape[0])
    ws = _weights(layer)
    scratch = _workspace(x.device, width)
    out = torch.empty((width, HIDDEN), dtype=torch.bfloat16, device=x.device)
    dst = torch.empty_like(out) if AR else out          # AR: the kernel writes this rank's partial
    launch = moe_experts_launcher(width, _n_blocks(width * NPICK * (INTER // SLICE)))
    stream = torch.cuda.current_stream().cuda_stream
    lw = [t.data_ptr() for t in _launch_weights(ws)]
    if PRE_NORM or POST_NORM or ADDEND:
        # One argument list for every optional slot; a slot the stage does not read carries x's address.
        nw = _norm_weights(layer)
        any_ = x.data_ptr()
        lw = lw[:4] + (lw[4:6] if BIAS_FMT else [any_, any_])
        lw += [nw["pre_norm_w"].data_ptr() if PRE_NORM else any_,
               nw["post_norm_w"].data_ptr() if POST_NORM else any_,
               inputs[ADD_PORT].data_ptr() if ADDEND else any_]
    launch(x.data_ptr(), ids.data_ptr(), wts.data_ptr(), *lw, scratch.data_ptr(), dst.data_ptr(), stream=stream)
    if AR:
        n = int(out.numel())
        pg = _peer_group(x.device, n)
        buf = pg.buffers["partials"]
        if buf.numel() * buf.element_size() < 4 * n:
            raise RuntimeError(f"the all-reduce partial buffer was sized for fewer rows than {width}: build one "
                               f"stage task per width")
        _allreduce(n)(pg.rank, pg.region, pg.region_ptrs_dev.data_ptr(), pg.buffer_ptrs_dev["partials"].data_ptr(),
                      pg.buffers["partials"].data_ptr(), dst.data_ptr(), out.data_ptr(), _AR_TIMEOUT_TICKS,
                      stream=stream)
    return (out,)


def slot_args(layer, width, **ctx):
    """The non-port parameters of the device function, for Fuse's generated layer kernel."""
    ws = _weights(layer)
    names = (["w13", "w2"] if W_FMT == "bf16" else ["w13", "w13_scale", "w2", "w2_scale"]) + (
        ["w13_bias", "w2_bias"] if BIAS_FMT else [])
    out = dict(zip(names, ws))
    out.update(_norm_weights(layer))
    out["ws"] = _workspace(ws[0].device, width)
    return out
