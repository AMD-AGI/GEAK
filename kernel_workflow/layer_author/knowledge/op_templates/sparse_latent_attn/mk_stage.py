"""op template ``sparse_latent_attn`` -- the thin host launcher (``kernel_src/mk_stage.py``).

Copy into ``kernel_src/mk_stage.py``; the import of the stage module is the one line ``stage_templates.py fill``
renames. The port names, weight / cache attribute paths and every size are parameters of the stage module
(``params.py`` renders them from ``op_spec.json`` and the backend facts), so nothing here names the model.

``run`` reads the weight and cache addresses off ``layer`` and the step's KV handle (``kv``: the caches' block
tables by registry name), allocates the output, launches the stage kernel and, with ``AR``, the all-reduce of
the ranks' partials. No host arithmetic, no ``.item()``, no data-dependent allocation: the unittest replays it
in a CUDA graph. The stage scratch (``ws``, ``flags``) and the control block are allocated and zeroed once (per
width: a width-R launch has a flags region per row). At width R > 1 decode row r is request r: it reads row r
of every block table ([>= R, n] int32, the row strides are built into the kernel) and ``positions[r]``.

Speculative verify: a KV handle with ``q_per_req`` Q > 1 (``cases_sglang_mt.VerifyKV``, the bench's verify
``KVRows``) is a chain target_verify step of R = width / Q requests x Q token rows (request-major): token row i
reads row i // Q of every block table ([>= R, n]) and ``positions[i]``; the kernel runs the rows in order (each
token after the writes of the tokens before it). A handle without ``q_per_req`` (or 1) is a decode step, launched
exactly as before.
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

# (1) the stage module, renamed with the stage: kernel_src/stage_<id>.py
import stage_sparse_latent_attn as _stage_module  # noqa: E402
from stage_sparse_latent_attn import (AR, AR_ROUND, ARG_NAMES, BT_ARGS, CMAIN, CIDX, HAS_CMP,  # noqa: E402
                                      HAS_IDX, IK_EPB, HEAD_DIM, HIDDEN, INDEX_DIM, INDEX_HEADS, MAX_BLOCKS, N_HEADS, O_GROUPS,
                                      O_LORA, OUT_PORT, POS_PORT, Q_LORA, QKV_ROWS, X_PORT, flags_bytes,
                                      sparse_latent_attn_launcher, stage_sparse_latent_attn, ws_bytes)  # noqa: F401

from mk_runtime import scratch as _scratch  # noqa: E402

if AR:
    from mk_runtime.host import PeerGroup  # noqa: E402
    from mk_runtime.selftest_kernels import build_allreduce  # noqa: E402

_AR_BLOCKS, _AR_THREADS = 4, 256
_AR_TIMEOUT_TICKS = 200_000_000         # s_memrealtime at 100 MHz: a 2 s deadline per wait
# the widest launch one filled copy serves (= params.MAX_WIDTH): the IPC partials buffer is sized ONCE for it, so
# every width (1, 4, ... share the copy) fits the same buffer; each all-reduce reads n <= _AR_SLOT_ELEMS elements
# of a slot of _AR_SLOT_ELEMS (the slot stride is the same for every n)
_AR_MAX_WIDTH = 64
_AR_SLOT_ELEMS = _AR_MAX_WIDTH * HIDDEN
_PEER = None
_AR_CACHE: dict = {}
_BLOCKS_ENV = "MK_STAGE_BLOCKS"
_STATE: dict = {}

# The KV handle's roles: the handle declares each in ``kv.mk_fields = {role: dotted path}`` (the framework-neutral
# interface, kernel-ut layer/interface/README.md §6): ``cache_tables`` / ``cache_bufs`` (dicts by cache registry
# name) and ``q_per_req`` from the handle, ``module_cache`` (the tensor the cache module is bound to) and
# ``module_name`` (its registry name) from the cache module at C_SWA / C_CMP / ... (op_params). ``cache_bufs`` is
# required; the others are optional (absent when undeclared: the cache is found by its bound tensor, decode). A
# workspace prepared with --legacy-fields (deprecated: a task frozen before mk_fields) tries the old names of
# knowledge/op_templates/legacy_fields.json for an undeclared role instead.
ROLES = ("cache_tables", "cache_bufs", "q_per_req", "module_cache", "module_name")
_OP = "sparse_latent_attn"
_FIELDS: dict = {}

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
    t = _val(kv, "module_cache", (mod,), mod, need=False)
    tables = _val(kv, "cache_tables", need=False) or {}
    bufs = _val(kv, "cache_bufs")
    name = _val(kv, "module_name", (mod,), mod, need=False)
    if name not in tables:
        name = None
        for n, b in (bufs or {}).items():
            if t is not None and b[1].data_ptr() == t.data_ptr():
                name = n
        if name is None:
            raise RuntimeError(f"no block table for the cache {path} in the KV handle ({sorted(tables)})")
    if bufs is None:
        raise RuntimeError(f"cache_bufs: none of {[p for _, p in _cands(kv, 'cache_bufs', (kv,))]} on the KV handle")
    if t is None or (t.data_ptr() != bufs[name][1].data_ptr()):
        t = bufs[name][1]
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


def _scratch_for(device, max_entries, width=1):
    """The stage scratch + control block, zeroed once per (device, max_entries) at width 1 and per (device,
    max_entries, width) above: a row's flags region counts that row's launches (its arrival counters expect
    one add per launch), so a width-R launch never shares its flags with a launch of another width."""
    key = (str(device), int(max_entries)) if int(width) == 1 else (str(device), int(max_entries), int(width))
    if key not in _STATE:
        _STATE[key] = {"ws": torch.zeros(ws_bytes(max_entries) // 4 + 1, dtype=torch.int32, device=device),
                       "flags": torch.zeros(flags_bytes(width) // 8, dtype=torch.int64, device=device),
                       "ctl": torch.zeros(_scratch.CTL_BYTES // 8 + 1, dtype=torch.int64, device=device)}
    return _STATE[key]


def _row_strides(g, width, positions, q=1):
    """Width > 1: {block-table argument: its row stride in int32 elements} -- every table 2-D with a row per
    request (decode: per row; verify: ``width // q`` requests); positions one int64 per row, contiguous."""
    if positions.dim() != 1 or int(positions.shape[0]) != width or not positions.is_contiguous():
        raise RuntimeError(f"{POS_PORT}: shape {tuple(positions.shape)} strides {tuple(positions.stride())}, "
                           f"expected a contiguous int64 [{width}] (one position per decode row)")
    out = {}
    need = width // q
    for k in BT_ARGS:
        bt = g[k]
        if bt.dim() != 2 or int(bt.shape[0]) < need or int(bt.stride(0)) < 1:
            if q > 1:
                raise RuntimeError(f"{k}: block table {tuple(bt.shape)} strides {tuple(bt.stride())}: a verify step "
                                   f"of {need} requests x {q} tokens reads row i // {q} for token row i (an int32 "
                                   f"[>= {need}, n] table)")
            raise RuntimeError(f"{k}: block table {tuple(bt.shape)} strides {tuple(bt.stride())}: width {width} "
                               f"reads row r for decode row r (an int32 [>= {width}, n] table)")
        out[k] = int(bt.stride(0))
    return out


def _q_per_req(kv, width):
    """The step's query tokens per request: the KV handle's role ``q_per_req`` (a verify step), else 1 (decode)."""
    q = _val(kv, "q_per_req", need=False)
    q = 1 if q is None else q
    if isinstance(q, bool) or not isinstance(q, int) or q < 1 or width % q:
        raise RuntimeError(f"the KV handle's q_per_req {q!r} must be an int >= 1 dividing the {width} token rows "
                           f"(R requests x Q tokens)")
    return q


def _ar_check(n):
    if n < 1 or n > _AR_SLOT_ELEMS:
        raise RuntimeError(f"all-reduce of {n} elements: the partials buffer holds {_AR_SLOT_ELEMS} per slot "
                           f"({_AR_MAX_WIDTH} rows x {HIDDEN}); width above {_AR_MAX_WIDTH} is refused")
    return n


def _peer_group(device, n):
    global _PEER
    _ar_check(n)
    if _PEER is not None:
        return _PEER
    import torch.distributed as dist
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    group = dist.new_group(backend="gloo") if world > 1 else None
    _PEER = PeerGroup(rank=rank, world_size=world, device=device, buffers={"partials": 2 * _AR_SLOT_ELEMS * 2},
                      group=group)
    return _PEER


def _allreduce(n):
    key = (_PEER.world_size, _ar_check(n))
    if key not in _AR_CACHE:
        _AR_CACHE[key] = build_allreduce(n_ranks=_PEER.world_size, n_elems=n, dtype="bf16", n_blocks=_AR_BLOCKS,
                                         threads=_AR_THREADS, slot_elems=_AR_SLOT_ELEMS, rounding=AR_ROUND)
    return _AR_CACHE[key]


def _addr(v):
    if v is None:
        return 0
    if isinstance(v, int):
        return v
    return int(v.data_ptr())


def run(layer, **inputs):
    """``(out,)`` for this rank's decode rows: ``inputs`` holds the ports (``X_PORT``, ``POS_PORT``) and ``kv``
    (the step's KV handle: block tables by cache name, row r = decode row r's request). With ``AR`` the output is
    the sum over the TP group of the ranks' bf16 partials, rounded as the deployed all-reduce rounds
    (``AR_ROUND``)."""
    x, positions, kv = inputs[X_PORT], inputs[POS_PORT], inputs.get("kv")
    width = int(x.shape[0])
    if x.dtype != _BF or tuple(x.shape[1:]) != (HIDDEN,) or not x.is_contiguous():
        raise RuntimeError(f"{X_PORT}: {x.dtype} {tuple(x.shape)}, expected bf16 [w, {HIDDEN}] contiguous")
    if positions.dtype != torch.int64:
        raise RuntimeError(f"{POS_PORT}: {positions.dtype}, expected int64")
    if kv is None:
        raise RuntimeError("sparse_latent_attn reads the step's caches: run needs the kv handle")
    if AR:
        _ar_check(width * HIDDEN)          # before any launch: the all-reduce could not take this width
    g = dict(_weights(layer))
    g.update(_caches(layer, kv))
    # one u32 indexer key per compressed entry: at most the index-key cache's addressable entries
    max_entries = int(g["c_ik_bt"].shape[-1]) * IK_EPB if HAS_IDX else 1
    q = _q_per_req(kv, width)
    rs = _row_strides(g, width, positions, q) if width > 1 else None
    sc = _scratch_for(x.device, max_entries, width)
    out = torch.empty((width, HIDDEN), dtype=_BF, device=x.device)
    dst = torch.empty_like(out) if AR else out
    g.update(x=x, positions=positions, out=dst, ws=sc["ws"], flags=sc["flags"])
    args = [_addr(g.get(k)) for k in ARG_NAMES] + [sc["ctl"].data_ptr()]
    stream = torch.cuda.current_stream().cuda_stream
    if rs is None:
        sparse_latent_attn_launcher(width, _n_blocks(x.device))(*args, stream=stream)
    elif q == 1:
        sparse_latent_attn_launcher(width, _n_blocks(x.device), bt_row_strides=rs)(*args, stream=stream)
    else:
        sparse_latent_attn_launcher(width, _n_blocks(x.device), bt_row_strides=rs, q_per_req=q)(*args, stream=stream)
    if AR:
        n = int(out.numel())
        pg = _peer_group(x.device, n)
        _allreduce(n)(pg.rank, pg.region, pg.region_ptrs_dev.data_ptr(), pg.buffer_ptrs_dev["partials"].data_ptr(),
                      pg.buffers["partials"].data_ptr(), dst.data_ptr(), out.data_ptr(), _AR_TIMEOUT_TICKS,
                      stream=stream)
    return (out,)


def slot_args(layer, width, **ctx):
    """The non-port weight arguments of the device function for Fuse's generated layer kernel. The caches, their
    block tables and the scratch are per-step / per-launch and come from the skeleton (``ctx``); at width > 1 the
    skeleton also passes ``width`` and ``bt_row_strides`` ({``BT_ARGS``: row stride in int32 elements}) and a
    flags scratch of ``flags_bytes(width)`` that no launch of another width shares; for a verify step (Q > 1) it
    also passes ``q_per_req=Q`` (width = R * Q token rows, tables with a row per request)."""
    return _weights(layer)
