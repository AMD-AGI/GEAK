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

The KV handle, by role (the handle declares each in ``kv.mk_fields = {role: dotted path from the handle}``, the
framework-neutral interface, kernel-ut ``layer/interface/README.md`` §6; ``ROLES`` below): ``cache`` (the index-key
cache, uint8 bytes of a packed layout or bf16 rows), ``block_table`` / ``seq_lens``, the int64 ``slot_mapping``
(fold). A handle with several caches (``cache_bufs`` / ``cache_tables`` / ``cache_slots`` keyed by
cache name + ``cache_seq_lens``, ``cases_vllm.MultiKV``) is read at the cache whose name ends with ``CACHE_KEY``.
The kernel addresses block-table rows by ``BT_STRIDE`` and cache pages by ``K_PAGE_BYTES`` (rows layout: positions
by ``K_POS_BYTES``), so a table or cache whose strides are not the rendered ones is refused here instead of being
read wrongly.

Chain speculative verify (a KV handle with ``q_per_req`` Q > 1; the stage rendered with ``KV_WRITE = "none"``): the
step's T = R x Q query rows are expanded into T independent rows -- row i (token j = i % Q of request r = i // Q)
scores the candidates of length ``P_r + j + 1`` (the handle's lengths are the prefix P_r when it has role
``verify_seq_lens``, SGLang's; else P_r + Q, vLLM's) through request r's block-table row. The expansion is a gather
/ add on the device into buffers allocated once per (device, T, Q) on the first call (not under graph capture); the
step's keys are already in the cache, so each row selects exactly what a decode step at its position selects. A
handle without ``q_per_req`` (or 1) launches exactly as before.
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

from stage_sparse_indexer import (BT_STRIDE, CACHE_KEY, H_SEL, IDX_3D, IDX_PORT, K_FMT, K_LAYOUT,  # noqa: E402
                                  K_PAGE_BYTES, K_POS_BYTES, KN_PORT, KV_WRITE, N_HEADS, Q_PORT, SC_PORT,
                                  SCORES_FIRST, TOPK, W_PORT, n_tasks, scratch_elems, sparse_indexer_launcher,
                                  stage_sparse_indexer)  # noqa: F401
from mk_runtime import scratch as _scratch  # noqa: E402

FOLD = KV_WRITE == "fold"
# The roles (module doc). Optional (absent when undeclared): ``cache_bufs`` (declared: the several-cache form),
# ``metadata``, ``q_per_req``, ``verify_seq_lens``. A role the launch needs and the handle does not declare is refused;
# a workspace prepared with --legacy-fields (deprecated: a task frozen before mk_fields) tries the old names of
# knowledge/op_templates/legacy_fields.json instead.
ROLES = ("cache", "metadata", "block_table", "seq_lens", "slot_mapping", "cache_bufs", "cache_tables", "cache_slots",
         "cache_seq_lens", "q_per_req", "verify_seq_lens")
_OP = "sparse_indexer"
_FIELDS: dict = {}
CACHE_ESIZE = 2 if K_FMT == "bf16" else 1

_BLOCKS_ENV = "MK_STAGE_BLOCKS"
_DEFAULT_BLOCKS = 304                   # one task per CU on MI300X-class parts
_SCRATCH: dict = {}
_ARGS: dict = {}
_VERIFY: dict = {}


def _typed(t, what, dtype):
    if t.dtype != dtype:
        raise RuntimeError(f"{what} is {t.dtype}, the kernel reads {dtype}")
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


def _first(cands, what, dtype):
    for obj, n in cands:
        t = _path(obj, n)
        if torch.is_tensor(t):
            return _typed(t, f"{what} ({type(obj).__name__}.{n})", dtype)
    raise RuntimeError(f"{what}: none of {[p for _, p in cands]} on the KV handle or its metadata; name the role in "
                       f"its mk_fields")


def _must(kv, role):
    t = _val(kv, role)
    if t is None:
        raise RuntimeError(f"{role}: none of {[p for _, p in _cands(kv, role, (kv,))]} on the KV handle")
    return t


def _named(d, what):
    """The entry of ``d`` (a {cache name: x} dict) whose name ends with CACHE_KEY (the only one without)."""
    keys = [k for k in d if not CACHE_KEY or str(k).endswith(CACHE_KEY)]
    if len(keys) != 1:
        raise RuntimeError(f"{what}: cache {CACHE_KEY!r} matches {keys} of {list(d)}")
    return d[keys[0]]


def _kv_args(kv):
    """(cache, block_table int32, seq_lens int32, slot_mapping int64 or None)."""
    bufs = _val(kv, "cache_bufs", need=False)
    if isinstance(bufs, dict):
        b = _named(bufs, "cache")
        cache = b[1] if isinstance(b, (tuple, list)) else b
        bt = _typed(_named(_must(kv, "cache_tables"), "block table"), "block table", torch.int32)
        seq = _typed(_must(kv, "cache_seq_lens"), "sequence lengths", torch.int32)
        slots = _typed(_named(_must(kv, "cache_slots"), "slot mapping"), "slot mapping", torch.int64) if FOLD else None
    else:
        cache = _must(kv, "cache")
        md = _val(kv, "metadata", need=False)
        bt = _first(_cands(kv, "block_table", (md, kv)), "block table", torch.int32)
        seq = _first(_cands(kv, "seq_lens", (md, kv)), "sequence lengths", torch.int32)
        slots = _first(_cands(kv, "slot_mapping", (kv, md)), "slot mapping", torch.int64) if FOLD else None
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


def _q_per_req(kv, width):
    """The step's query rows per request: the KV handle's role ``q_per_req`` (a verify step), else 1 (decode)."""
    q = _val(kv, "q_per_req", need=False)
    q = 1 if q is None else q
    if isinstance(q, bool) or not isinstance(q, int) or q < 1 or width % q:
        raise RuntimeError(f"the KV handle's q_per_req {q!r} must be an int >= 1 dividing the {width} query rows "
                           f"(R requests x Q tokens)")
    if q > 1 and FOLD:
        raise RuntimeError("a verify step (q_per_req > 1) needs the stage rendered with kv_write 'none': with the "
                           "fold, the in-block keys are written by other rows' score tasks of this launch")
    return q


def _verify_rows(kv, bt, seq, width, q):
    """(block table [T, BT_STRIDE], lengths [T]) of the T = ``width`` rows of a verify step (see the module doc)."""
    R = width // q
    if seq.dim() != 1 or int(seq.shape[0]) < R or bt.dim() != 2 or int(bt.shape[0]) < R:
        raise RuntimeError(f"verify step of {R} requests x {q} rows: sequence lengths {tuple(seq.shape)} / block "
                           f"table {tuple(bt.shape)} have no entry per request")
    ncol = int(bt.shape[1])
    if ncol > BT_STRIDE:
        raise RuntimeError(f"block table {tuple(bt.shape)}: wider than the rendered row stride {BT_STRIDE}")
    # the lengths are the prefix P (SGLang's; vLLM's P + Q)
    prefix = _val(kv, "verify_seq_lens", need=False) is not None
    key = (str(seq.device), width, q, ncol, prefix)
    buf = _VERIFY.get(key)
    if buf is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("sparse_indexer verify: the first call of a (width, q) allocates the expansion buffers "
                               "and must run eagerly, before graph capture")
        dev = seq.device
        idx = torch.arange(width, dtype=torch.int64, device=dev) // q
        j = torch.arange(width, dtype=torch.int32, device=dev) % q
        buf = _VERIFY[key] = {"idx": idx, "off": j + 1 if prefix else j + 1 - q,
                              "seq": torch.empty(width, dtype=torch.int32, device=dev),
                              "bt": torch.zeros((width, BT_STRIDE), dtype=torch.int32, device=dev)}
    torch.index_select(seq, 0, buf["idx"], out=buf["seq"])
    buf["seq"].add_(buf["off"])
    buf["bt"][:, :ncol].copy_(bt.index_select(0, buf["idx"]))
    return buf["bt"], buf["seq"]


def run(layer, **inputs):
    """``(idx,)`` / ``(idx, scores)`` (``(scores, idx)`` when the stage lists the scores first) for this rank's
    decode rows (a verify step: its query rows, see the module doc). ``inputs``: the stage's ports plus ``kv``."""
    q = inputs[Q_PORT]
    width = int(q.shape[0])
    cache, bt, seq, slots = _kv_args(inputs["kv"])
    qpr = _q_per_req(inputs["kv"], width)
    if qpr > 1:
        bt, seq = _verify_rows(inputs["kv"], bt, seq, width, qpr)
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
    the skeleton's; a verify step: the expanded per-row table / lengths, recomputed by every call)."""
    cache, bt, seq, slots = _kv_args(ctx["kv"])
    qpr = _q_per_req(ctx["kv"], width)
    if qpr > 1:
        bt, seq = _verify_rows(ctx["kv"], bt, seq, width, qpr)
    got = {"k_cache": cache, "block_table": bt, "seq_lens": seq}
    if FOLD:
        got["slot_mapping"] = slots
    return got
