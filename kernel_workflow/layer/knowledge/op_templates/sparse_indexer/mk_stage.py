"""op template ``sparse_indexer`` -- the thin host launcher (``kernel_src/mk_stage.py``).

Copy into ``kernel_src/mk_stage.py``; the stage module's import is renamed with the stage by
``stage_templates.write_kernel_src``. The port names come from the filled stage module.

``run`` allocates the outputs and launches; it does no host arithmetic, no ``.item()`` and no data-dependent
allocation, so the unittest can replay it inside a CUDA graph. The stage scratch (``idx_keys`` u32 and
``idx_flags`` u64, ``scratch_elems(width)``) and a launch-epoch control block are allocated (zeroed) once per
(device, width) on the first call -- which must not be under graph capture -- and reused by every call after
it; in the layer kernel the skeleton allocates the scratch (``scratch:<sid>.idx_keys`` / ``.idx_flags``), so
``slot_args`` does not return it. With ``KV_WRITE = "fold"`` the kernel also writes the current token's key
into the cache in place.

The KV handle: ``kv.cache`` (the index-key cache, uint8 bytes of a packed layout or bf16 rows), the block
table / sequence lengths on ``kv.md`` (or the handle itself), the int64 slot mapping (fold). A handle with
several caches (``bufs`` / ``tables`` / ``slots`` keyed by cache name, ``cases_vllm.MultiKV``) is read at the
cache whose name ends with ``CACHE_KEY``. The kernel addresses block-table rows by ``BT_STRIDE`` and cache
pages by ``K_PAGE_BYTES`` (rows layout: positions by ``K_POS_BYTES``), so a table or cache whose strides are not
the rendered ones is refused here instead of being read wrongly.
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

from stage_sparse_indexer import (BT_STRIDE, CACHE_KEY, H_SEL, IDX_3D, IDX_PORT, K_FMT, K_LAYOUT,  # noqa: E402
                                  K_PAGE_BYTES, K_POS_BYTES, KN_PORT, KV_WRITE, N_HEADS, Q_PORT, SC_PORT,
                                  SCORES_FIRST, TOPK, W_PORT, n_tasks, scratch_elems, sparse_indexer_launcher,
                                  stage_sparse_indexer)  # noqa: F401
from mk_runtime import scratch as _scratch  # noqa: E402

FOLD = KV_WRITE == "fold"
BT_ATTRS = ("block_table", "block_tables", "block_table_tensor")
SEQ_ATTRS = ("seq_lens", "seq_lens_tensor", "context_lens")
SLOT_ATTRS = ("slots", "slot_mapping")
CACHE_ESIZE = 2 if K_FMT == "bf16" else 1

_BLOCKS_ENV = "MK_STAGE_BLOCKS"
_DEFAULT_BLOCKS = 304                   # one task per CU on MI300X-class parts
_SCRATCH: dict = {}
_ARGS: dict = {}


def _typed(t, what, dtype):
    if t.dtype != dtype:
        raise RuntimeError(f"{what} is {t.dtype}, the kernel reads {dtype}")
    return t


def _first(objs, names, what, dtype):
    for obj in objs:
        if obj is None:
            continue
        for n in names:
            t = getattr(obj, n, None)
            if torch.is_tensor(t):
                return _typed(t, f"{what} ({type(obj).__name__}.{n})", dtype)
    raise RuntimeError(f"{what}: none of {names} on the KV handle or its metadata")


def _named(d, what):
    """The entry of ``d`` (a {cache name: x} dict) whose name ends with CACHE_KEY (the only one without)."""
    keys = [k for k in d if not CACHE_KEY or str(k).endswith(CACHE_KEY)]
    if len(keys) != 1:
        raise RuntimeError(f"{what}: cache {CACHE_KEY!r} matches {keys} of {list(d)}")
    return d[keys[0]]


def _kv_args(kv):
    """(cache, block_table int32, seq_lens int32, slot_mapping int64 or None)."""
    if hasattr(kv, "bufs") and isinstance(getattr(kv, "bufs"), dict):
        b = _named(kv.bufs, "cache")
        cache = b[1] if isinstance(b, (tuple, list)) else b
        bt = _typed(_named(kv.tables, "block table"), "block table", torch.int32)
        seq = _typed(kv.seq_lens, "sequence lengths", torch.int32)
        slots = _typed(_named(kv.slots, "slot mapping"), "slot mapping", torch.int64) if FOLD else None
    else:
        cache = kv.cache
        md = getattr(kv, "md", None)
        bt = _first((md, kv), BT_ATTRS, "block table", torch.int32)
        seq = _first((md, kv), SEQ_ATTRS, "sequence lengths", torch.int32)
        slots = _first((kv, md), SLOT_ATTRS, "slot mapping", torch.int64) if FOLD else None
    if cache.element_size() != CACHE_ESIZE and cache.dtype != torch.uint8:
        raise RuntimeError(f"index-key cache is {cache.dtype}, the kernel reads {K_FMT} elements")
    if cache.data_ptr() % 16:
        raise RuntimeError(f"index-key cache base {cache.data_ptr():#x} is not 16-byte aligned (16-byte key loads)")
    _strides(cache, bt)
    return cache, bt, seq, slots


def _strides(cache, bt):
    """The rendered strides must be the tensors' own: block-table rows ``BT_STRIDE`` int32 apart (columns
    contiguous), cache pages ``K_PAGE_BYTES`` apart (and, rows layout with a [pages, cb, ...] view, positions
    ``K_POS_BYTES`` apart)."""
    if bt.dim() != 2 or bt.stride(1) != 1 or (bt.shape[0] > 1 and bt.stride(0) != BT_STRIDE):
        raise RuntimeError(f"block table {tuple(bt.shape)} strides {tuple(bt.stride())}: the stage reads rows "
                           f"{BT_STRIDE} int32 apart with contiguous columns (op_params bt_stride)")
    es = cache.element_size()
    if cache.dim() >= 2 and cache.stride(0) * es != K_PAGE_BYTES:
        raise RuntimeError(f"index-key cache {tuple(cache.shape)} {cache.dtype} has page stride "
                           f"{cache.stride(0) * es} B, the stage reads pages {K_PAGE_BYTES} B apart (op_params "
                           f"k_strides)")
    if K_LAYOUT == "rows" and cache.dim() >= 3:
        pos = [cache.stride(i) * es for i in range(1, cache.dim() - 1) if cache.shape[i] > 1]
        if pos and pos[-1] != K_POS_BYTES:
            raise RuntimeError(f"index-key cache {tuple(cache.shape)} has position stride {pos[-1]} B, the stage "
                               f"reads positions {K_POS_BYTES} B apart (op_params k_strides pos)")


def _n_blocks(tasks):
    """Workgroups to launch: ``MK_STAGE_BLOCKS`` when set (the gate re-runs with 1 and 7), else one per task up
    to the default."""
    env = os.environ.get(_BLOCKS_ENV)
    if env:
        return max(1, int(env))
    return max(1, min(int(tasks), _DEFAULT_BLOCKS))


def _stage_scratch(device, width):
    """(idx_keys, idx_flags, idx_lkeys, idx_lidx (None without the filter lists), epoch control block) of the
    standalone launch, zeroed once per (device, width)."""
    key = (str(device), int(width))
    if key not in _SCRATCH:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("sparse_indexer: the first call of a width allocates the stage scratch and must run "
                               "eagerly, before graph capture")
        ns, nf, nl = scratch_elems(width)
        _SCRATCH[key] = (torch.zeros(ns, dtype=torch.int32, device=device),
                         torch.zeros(nf, dtype=torch.int64, device=device),
                         torch.zeros(nl, dtype=torch.int32, device=device) if nl else None,
                         torch.zeros(nl, dtype=torch.int32, device=device) if nl else None,
                         torch.zeros(_scratch.CTL_BYTES // 4, dtype=torch.int32, device=device))
    return _SCRATCH[key]


def _ptr(t):
    return t.data_ptr() if t is not None else 0


def run(layer, **inputs):
    """``(idx,)`` / ``(idx, scores)`` (``(scores, idx)`` when the stage lists the scores first) for this rank's
    decode rows. ``inputs``: the stage's ports plus ``kv``."""
    q = inputs[Q_PORT]
    width = int(q.shape[0])
    cache, bt, seq, slots = _kv_args(inputs["kv"])
    w = inputs[W_PORT] if W_PORT else None
    kn = inputs[KN_PORT] if KN_PORT else None
    shape = (width, N_HEADS, TOPK) if IDX_3D and H_SEL > 1 else ((width, 1, TOPK) if IDX_3D else (width, TOPK))
    idx = torch.empty(shape, dtype=torch.int32, device=q.device)
    sc = torch.empty(shape, dtype=torch.float32, device=q.device) if SC_PORT else None
    ss, sf, lk, li, ctl = _stage_scratch(q.device, width)
    launch = sparse_indexer_launcher(width, _n_blocks(n_tasks(width)))
    launch(q.data_ptr(), _ptr(w), _ptr(kn), idx.data_ptr(), _ptr(sc), cache.data_ptr(), bt.data_ptr(),
           seq.data_ptr(), _ptr(slots), ss.data_ptr(), sf.data_ptr(), _ptr(lk), _ptr(li), ctl.data_ptr(),
           stream=torch.cuda.current_stream().cuda_stream)
    if not SC_PORT:
        return (idx,)
    return (sc, idx) if SCORES_FIRST else (idx, sc)


def slot_args(layer, width, **ctx):
    """The non-port parameters of the device function, for Fuse's generated layer kernel (the stage scratch is
    the skeleton's)."""
    cache, bt, seq, slots = _kv_args(ctx["kv"])
    got = {"k_cache": cache, "block_table": bt, "seq_lens": seq}
    if FOLD:
        got["slot_mapping"] = slots
    return got
