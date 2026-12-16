"""op template ``sparse_latent_attn`` -- the thin host launcher (``kernel_src/mk_stage.py``).

Copy into ``kernel_src/mk_stage.py``; the import of the stage module is the one line ``stage_templates.py fill``
renames. The port names, weight / cache attribute paths and every size are parameters of the stage module
(``params.py`` renders them from ``op_spec.json`` and the backend facts), so nothing here names the model.

``run`` reads the weight and cache addresses off ``layer`` and the step's KV handle (``kv``: the caches' block
tables by registry name), allocates the output, launches the stage kernel and, with ``AR``, the all-reduce of
the ranks' partials. No host arithmetic, no ``.item()``, no data-dependent allocation: the unittest replays it
in a CUDA graph. The stage scratch (``ws``, ``flags``) and the control block are allocated and zeroed once.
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
import stage_sparse_latent_attn as _stage_module  # noqa: E402
from stage_sparse_latent_attn import (AR, AR_ROUND, ARG_NAMES, CMAIN, CIDX, HAS_CMP, HAS_IDX, IK_EPB,  # noqa: E402
                                      HEAD_DIM, HIDDEN, INDEX_DIM, INDEX_HEADS, MAX_BLOCKS, N_HEADS, O_GROUPS,
                                      O_LORA, OUT_PORT, POS_PORT, Q_LORA, QKV_ROWS, X_PORT, flags_bytes,
                                      sparse_latent_attn_launcher, stage_sparse_latent_attn, ws_bytes)  # noqa: F401

from mk_runtime import scratch as _scratch  # noqa: E402

if AR:
    from mk_runtime.host import PeerGroup  # noqa: E402
    from mk_runtime.selftest_kernels import build_allreduce  # noqa: E402

_AR_BLOCKS, _AR_THREADS = 4, 256
_AR_TIMEOUT_TICKS = 200_000_000         # s_memrealtime at 100 MHz: a 2 s deadline per wait
_PEER = None
_AR_CACHE: dict = {}
_BLOCKS_ENV = "MK_STAGE_BLOCKS"
_STATE: dict = {}

_F8 = torch.float8_e4m3fnuz
_BF = torch.bfloat16
_F32 = torch.float32
_U8 = torch.uint8


def _n_blocks(device):
    """Workgroups: ``MK_STAGE_BLOCKS`` when set (the gate re-runs with 1 and 7), else one per CU."""
    env = os.environ.get(_BLOCKS_ENV)
    if env:
        return max(1, min(int(env), MAX_BLOCKS))
    return max(1, min(int(torch.cuda.get_device_properties(device).multi_processor_count), MAX_BLOCKS))


def _attr(obj, path):
    t = obj
    for part in path.split("."):
        t = getattr(t, part, None)
        if t is None:
            raise RuntimeError(f"the layer has no {path}; point the path (op_params) at the tensor / module")
    return t


def _check(t, path, dtype, shape=None, row_stride=None):
    """``t`` must already have the dtype / shape / strides the parameter block was rendered for (rows
    ``row_stride`` elements apart, else contiguous): the kernel indexes its bytes and converting here would be
    host arithmetic."""
    want = None if shape is None else ((row_stride, 1) if row_stride else None)
    ok = t.dtype == dtype and (shape is None or tuple(t.shape) == tuple(shape))
    ok = ok and (tuple(t.stride()) == want if want is not None else t.is_contiguous())
    if not ok:
        raise RuntimeError(f"{path} is {t.dtype} {tuple(t.shape)} strides {tuple(t.stride())}; the kernel was "
                           f"rendered for {dtype} {shape} row stride {row_stride}: re-derive the parameters")
    return t


def _w(layer, name, dtype, shape=None, row_stride=None):
    path = getattr(_stage_module, name)
    return _check(_attr(layer, path), path, dtype, shape, row_stride)


def _weights(layer):
    """{argument: tensor} of the weights the variant reads."""
    g = {
        "w_qkv": _w(layer, "W_QKV", _F8, (QKV_ROWS, HIDDEN), _stage_module.W_QKV_RS),
        "w_qkv_s": _w(layer, "W_QKV_S", _F32),
        "w_qnorm": _w(layer, "W_Q_NORM", _BF, (Q_LORA,)),
        "w_kvnorm": _w(layer, "W_KV_NORM", _BF, (HEAD_DIM,)),
        "w_qb": _w(layer, "W_QB", _F8, (N_HEADS * HEAD_DIM, Q_LORA), _stage_module.W_QB_RS),
        "w_qb_s": _w(layer, "W_QB_S", _F32),
        "w_oa": _w(layer, "W_OA", _F8, (O_GROUPS * O_LORA, N_HEADS * HEAD_DIM // O_GROUPS), _stage_module.W_OA_RS),
        "w_oa_s": _w(layer, "W_OA_S", _F32),
        "w_ob": _w(layer, "W_OB", _F8, (HIDDEN, O_GROUPS * O_LORA), _stage_module.W_OB_RS),
        "w_ob_s": _w(layer, "W_OB_S", _F32),
        "w_sink": _attr(layer, _stage_module.W_SINK),
        "w_cs": _w(layer, "W_ROTARY", _F32),
    }
    if g["w_sink"].dtype != _F32 or g["w_sink"].numel() < N_HEADS:
        raise RuntimeError(f"{_stage_module.W_SINK}: expected fp32 with >= {N_HEADS} heads")
    if HAS_CMP:
        g.update(w_cmp=_w(layer, "W_CMP", _BF, (CMAIN, HIDDEN)), w_cape=_w(layer, "W_CMP_APE", _F32),
                 w_cnorm=_w(layer, "W_CMP_NORM", _BF, (HEAD_DIM,)))
    if HAS_IDX:
        g.update(w_icmp=_w(layer, "W_IDX_CMP", _BF, (CIDX, HIDDEN)), w_iape=_w(layer, "W_IDX_CMP_APE", _F32),
                 w_inorm=_w(layer, "W_IDX_CMP_NORM", _BF, (INDEX_DIM,)),
                 w_iqb=_w(layer, "W_IDX_QB", _F8, (INDEX_HEADS * INDEX_DIM, Q_LORA), _stage_module.W_IQB_RS),
                 w_iqb_s=_w(layer, "W_IDX_QB_S", _F32), w_iw=_w(layer, "W_IDX_W", _BF, (INDEX_HEADS, HIDDEN)))
    return g


def _cache(layer, kv, path, dtype):
    """(cache tensor, int32 block table, page stride in bytes) of the cache module at ``path``: the step's KV
    handle's table under the module's registry name (``prefix``), else the entry whose bound tensor is the
    module's cache."""
    mod = _attr(layer, path)
    t = getattr(mod, "kv_cache", None)
    tables = getattr(kv, "tables", None) or {}
    name = getattr(mod, "prefix", None)
    if name not in tables:
        name = None
        for n, b in (getattr(kv, "bufs", None) or {}).items():
            if t is not None and b[1].data_ptr() == t.data_ptr():
                name = n
        if name is None:
            raise RuntimeError(f"no block table for the cache {path} in the KV handle ({sorted(tables)})")
    if t is None or (t.data_ptr() != kv.bufs[name][1].data_ptr()):
        t = kv.bufs[name][1]
    if t.dtype != dtype:
        raise RuntimeError(f"cache {path} is {t.dtype}, the kernel reads {dtype}")
    bt = tables[name]
    if bt.dtype != torch.int32 or bt.stride(-1) != 1:
        raise RuntimeError(f"block table of {path}: {bt.dtype} strides {tuple(bt.stride())}, expected int32 rows")
    return t, bt, int(t.stride(0)) * int(t.element_size())


def _caches(layer, kv):
    g = {}
    specs = [("swa", "C_SWA", _U8)]
    if HAS_CMP:
        specs += [("cmp", "C_CMP", _U8), ("cst", "C_CMP_STATE", _F32)]
    if HAS_IDX:
        specs += [("ik", "C_IDX_KEY", _U8), ("ist", "C_IDX_STATE", _F32)]
    for k, name, dt in specs:
        t, bt, st = _cache(layer, kv, getattr(_stage_module, name), dt)
        g["c_" + k], g["c_" + k + "_bt"], g["c_" + k + "_st"] = t, bt, st
    return g


def _scratch_for(device, max_entries):
    key = (str(device), int(max_entries))
    if key not in _STATE:
        _STATE[key] = {"ws": torch.zeros(ws_bytes(max_entries) // 4 + 1, dtype=torch.int32, device=device),
                       "flags": torch.zeros(flags_bytes() // 8, dtype=torch.int64, device=device),
                       "ctl": torch.zeros(_scratch.CTL_BYTES // 8 + 1, dtype=torch.int64, device=device)}
    return _STATE[key]


def _peer_group(device, n):
    global _PEER
    if _PEER is not None:
        return _PEER
    import torch.distributed as dist
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    group = dist.new_group(backend="gloo") if world > 1 else None
    _PEER = PeerGroup(rank=rank, world_size=world, device=device, buffers={"partials": 2 * n * 2}, group=group)
    return _PEER


def _allreduce(n):
    key = (_PEER.world_size, n)
    if key not in _AR_CACHE:
        _AR_CACHE[key] = build_allreduce(n_ranks=_PEER.world_size, n_elems=n, dtype="bf16", n_blocks=_AR_BLOCKS,
                                         threads=_AR_THREADS, rounding=AR_ROUND)
    return _AR_CACHE[key]


def _addr(v):
    if v is None:
        return 0
    if isinstance(v, int):
        return v
    return int(v.data_ptr())


def run(layer, **inputs):
    """``(out,)`` for this rank's decode row: ``inputs`` holds the ports (``X_PORT``, ``POS_PORT``) and ``kv``
    (the step's KV handle: block tables by cache name). With ``AR`` the output is the sum over the TP group of
    the ranks' bf16 partials, rounded as the deployed all-reduce rounds (``AR_ROUND``)."""
    x, positions, kv = inputs[X_PORT], inputs[POS_PORT], inputs.get("kv")
    width = int(x.shape[0])
    if x.dtype != _BF or tuple(x.shape[1:]) != (HIDDEN,) or not x.is_contiguous():
        raise RuntimeError(f"{X_PORT}: {x.dtype} {tuple(x.shape)}, expected bf16 [w, {HIDDEN}] contiguous")
    if positions.dtype != torch.int64:
        raise RuntimeError(f"{POS_PORT}: {positions.dtype}, expected int64")
    if kv is None:
        raise RuntimeError("sparse_latent_attn reads the step's caches: run needs the kv handle")
    g = dict(_weights(layer))
    g.update(_caches(layer, kv))
    # one u32 indexer key per compressed entry: at most the index-key cache's addressable entries
    max_entries = int(g["c_ik_bt"].shape[-1]) * IK_EPB if HAS_IDX else 1
    sc = _scratch_for(x.device, max_entries)
    out = torch.empty((width, HIDDEN), dtype=_BF, device=x.device)
    dst = torch.empty_like(out) if AR else out
    g.update(x=x, positions=positions, out=dst, ws=sc["ws"], flags=sc["flags"])
    args = [_addr(g.get(k)) for k in ARG_NAMES] + [sc["ctl"].data_ptr()]
    stream = torch.cuda.current_stream().cuda_stream
    sparse_latent_attn_launcher(width, _n_blocks(x.device))(*args, stream=stream)
    if AR:
        n = int(out.numel())
        pg = _peer_group(x.device, n)
        _allreduce(n)(pg.rank, pg.region, pg.region_ptrs_dev.data_ptr(), pg.buffer_ptrs_dev["partials"].data_ptr(),
                      pg.buffers["partials"].data_ptr(), dst.data_ptr(), out.data_ptr(), _AR_TIMEOUT_TICKS,
                      stream=stream)
    return (out,)


def slot_args(layer, width, **ctx):
    """The non-port weight arguments of the device function for Fuse's generated layer kernel. The caches, their
    block tables and the scratch are per-step / per-launch and come from the skeleton (``ctx``)."""
    return _weights(layer)
