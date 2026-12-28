"""op template ``decode_attention`` -- the thin host launcher (``kernel_src/mk_stage.py``).

Copy into ``kernel_src/mk_stage.py``; the import of the stage module is renamed with the stage. The port names come
from the filled stage module. Everything else the stage reads is a ROLE (``block_table``, ``seq_lens``,
``slot_mapping``, ``k_scale``, ...): the step's KV handle declares where each role lives, ``kv.mk_fields = {role:
dotted path}`` (from the handle; from the layer for the layer roles ``k_scale`` / ``v_scale`` / ``sinks``), the
framework-neutral interface (kernel-ut ``layer/interface/README.md`` §6). A role the launch needs and the handle does
not declare is refused (see ``ROLES`` below); this file names no framework field.

``run`` allocates the output and launches; it does no host arithmetic, no ``.item()`` and no
data-dependent allocation, so the unittest can replay it inside a CUDA graph. With
``KV_WRITE = "fold"`` the kernel also writes the current token into the KV cache in place.
With ``O_GATE`` the gate is one more port (``G_PORT``), passed like the query.
``slot_args`` hands Fuse the stage arguments that are not ports, allocated once per width.
With ``SPLIT > 1`` the launch also gets the stage scratch (``SCRATCH_ELEMS`` u32) and a launch-epoch
control block, allocated (zeroed) once per (device, width) on the first call -- which must not be under
graph capture -- and reused by every call after it; in the layer kernel the skeleton allocates the scratch
(``scratch:<sid>.split``), so ``slot_args`` does not return it.

Token-addressed KV (version 7, SGLang's): with ``BT_ROWS = "req_pool"`` every paged-KV argument comes off the KV
handle itself (its ``metadata`` is not read): the K buffer (role ``k_cache``), the token table (``token_table``,
int32), its rows (``table_rows``, int64), the lengths (``seq_lens_i32``, int32) and, with fold, the rows the current
token goes to (``slot_mapping``, int64). With ``KV_SPLIT`` the V buffer is role ``v_cache`` (passed as ``v_cache``).
The strides of those tensors are checked against the rendered ones (a table or buffer of another layout is refused,
not misread).

Block-sparse selection (version 8): with ``KV_SELECT = "block_list"`` the selection is one more port (``SEL_PORT``,
int32 logical block ids, contiguous), passed like the query as the launcher's last pointer.

Chain speculative verify (a KV handle with ``q_per_req`` Q > 1, e.g. ``cases_sglang_mt.VerifyKV``; the stage
rendered with ``KV_WRITE = "none"``): the step's T = R x Q query rows are expanded into T independent decode rows --
token row i (token j = i % Q of request r = i // Q) attends positions 0 .. P_r + j of request r: its length
``P_r + j + 1`` (the handle's lengths are the prefix P_r when it has role ``verify_seq_lens``, SGLang's; else
P_r + Q, vLLM's) and request r's block-table row (``table_rows[r]`` for ``BT_ROWS``). The expansion is two gathers
and an add on the device into buffers allocated once per (device, T, Q) on the first call (which must not be under
graph capture); the step's K / V are already in the cache (written before the stage), so each row reads exactly
what a decode step at its position reads. A handle without role ``q_per_req`` (or 1) launches exactly as before.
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
# The roles (``ROLES``), each declared by the KV handle (module doc): handle roles from the handle (``block_table`` /
# ``seq_lens``: the paged table and lengths; ``slot_mapping``: int64, -1 for a padding row; ``metadata``: optional).
# Layer roles from the layer (``k_scale`` / ``v_scale``: the fp32 KV scales of the fold; ``sinks``: the per-head sink
# logits when the stage lists no sink weight, SINK_PATH, whose element type is SINK_FMT: the model's parameter as the
# backend passes it, the kernel widens it). Token-addressed KV (BT_ROWS "req_pool"): ``k_cache``, ``token_table``,
# ``table_rows``, ``seq_lens_i32`` (and ``v_cache`` with KV_SPLIT) on the handle. Optional (absent when undeclared):
# ``metadata``, ``q_per_req``, ``verify_seq_lens``, and ``cache`` with KV_SPLIT (then ``k_cache``).
# A role the launch needs and the handle does not declare is refused; a workspace prepared with --legacy-fields
# (deprecated: a task frozen before mk_fields) tries the old names of knowledge/op_templates/legacy_fields.json instead.
ROLES = ("metadata", "cache", "block_table", "seq_lens", "slot_mapping", "k_scale", "v_scale", "sinks", "k_cache",
         "v_cache", "token_table", "table_rows", "seq_lens_i32", "q_per_req", "verify_seq_lens")
_OP = "decode_attention"
_FIELDS: dict = {}
_SINK_DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}

_BLOCKS_ENV = "MK_STAGE_BLOCKS"
_DEFAULT_BLOCKS = 304                   # one task per CU on MI300X-class parts; see n_blocks below
_SLOTS: dict = {}
_SCRATCH: dict = {}
_VERIFY: dict = {}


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


def _first(cands, what, dtype, tensor=False):
    """The first non-None (``tensor``: the first tensor) of ``cands``, which must already be ``dtype``: the kernel
    indexes the tensor's bytes, and converting here would be host arithmetic (which the gate rejects, and which a
    CUDA graph could not replay)."""
    for obj, p in cands:
        t = _path(obj, p)
        if t is None or (tensor and not torch.is_tensor(t)):
            continue
        if t.dtype != dtype:
            raise RuntimeError(f"{what}: {type(obj).__name__}.{p} is {t.dtype}, the kernel reads "
                               f"{dtype}; set the matching element size in stage_<id>.py")
        return t
    raise RuntimeError(f"{what}: none of {[p for _, p in cands]} found; name the role in the KV handle's "
                       f"mk_fields")


def _md(kv):
    return _val(kv, "metadata", need=False)


def _scale(layer, kv, role):
    try:
        return _first(_cands(kv, role, (layer,), layer), f"KV scale {role}", torch.float32, tensor=True).detach()
    except RuntimeError as e:
        raise RuntimeError(f"KV_SCALE is set but {e}") from None


def _n_blocks(tasks):
    """Workgroups to launch: ``MK_STAGE_BLOCKS`` when set (the gate re-runs with 1 and 7), else one
    per task up to the default."""
    env = os.environ.get(_BLOCKS_ENV)
    if env:
        return max(1, int(env))
    return max(1, min(int(tasks), _DEFAULT_BLOCKS))


def _sinks(layer, kv):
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
        try:
            t = _first(_cands(kv, "sinks", (layer,), layer), "sink logits", dtype).detach()
        except RuntimeError as e:
            raise RuntimeError(f"SINKS is set but {e}; or list the sink tensor in op_spec.weights") from None
    if t.dtype != dtype:
        raise RuntimeError(f"sink logits {SINK_PATH or 'attribute'} are {t.dtype}, the kernel reads {dtype}; "
                           f"set sink_fmt to the tensor's format")
    if not t.is_contiguous() or t.numel() != N_Q_HEADS:
        raise RuntimeError(f"sink logits are {tuple(t.shape)}, the kernel reads {N_Q_HEADS} contiguous "
                           f"elements (one per query head on this rank)")
    return t


def _slot_mapping(kv):
    return _first(_cands(kv, "slot_mapping", (kv, _md(kv))), "slot mapping", torch.int64, tensor=True)


def _buffer(kv, role, what):
    """The first non-None candidate of ``role`` on the KV handle (a K / V buffer), 16-byte aligned, with the
    rendered element size."""
    cands = _cands(kv, role, (kv,))
    for obj, n in cands:
        t = _path(obj, n)
        if t is None:
            continue
        if t.element_size() != ESIZE:
            raise RuntimeError(f"{what}: {type(kv).__name__}.{n} has {t.element_size()}-byte elements, the kernel "
                               f"reads {KV_FMT} ({ESIZE} bytes)")
        if t.data_ptr() % 16:
            raise RuntimeError(f"{what} base {t.data_ptr():#x} is not 16-byte aligned; the kernel's wide cache loads "
                               f"need it (pass the allocation, not an offset view)")
        return t
    raise RuntimeError(f"{what}: none of {[p for _, p in cands]} on the KV handle {type(kv).__name__}")


def _row_stride(t, want, what):
    """``t``'s leading stride (elements) must be the rendered one: the kernel addresses rows by it."""
    if t.dim() < 1 or t.stride(0) != int(want):
        raise RuntimeError(f"{what} {tuple(t.shape)} has row stride {t.stride(0) if t.dim() else None}, the stage "
                           f"was rendered for {want}")


def _token_pool_args(kv):
    """(K buffer, token table, table rows, int32 lengths) of a token-addressed KV handle (BT_ROWS "req_pool")."""
    cache = _buffer(kv, "k_cache", "K cache")
    _row_stride(cache, KV_PAGE_STRIDE, "K cache")
    bt = _first(_cands(kv, "token_table", (kv,)), "token table", torch.int32)
    _row_stride(bt, BT_STRIDE, "token table")
    rows = _first(_cands(kv, "table_rows", (kv,)), "token table rows", torch.int64)
    seq = _first(_cands(kv, "seq_lens_i32", (kv,)), "int32 sequence lengths", torch.int32)
    return cache, bt, rows, seq


def _args(layer, kv, width):
    """The paged-KV stage arguments, cached per (width, cache address): the same tensors every call,
    so graph capture records one set of addresses."""
    rows = vcache = None
    if BT_ROWS:
        cache, bt, rows, seq = _token_pool_args(kv)
    else:
        cache = _val(kv, "cache", need=not KV_SPLIT)
        if cache is None and KV_SPLIT:
            cache = _buffer(kv, "k_cache", "K cache")
        if cache is None:
            raise RuntimeError(f"KV cache: none of {[p for _, p in _cands(kv, 'cache', (kv,), need=False)]} on the KV "
                               f"handle")
        if cache.data_ptr() % 16:
            # the kernel reads K rows / V dims in loads as wide as the strides allow (up to 16 bytes)
            raise RuntimeError(f"the KV cache base {cache.data_ptr():#x} is not 16-byte aligned; the kernel's wide "
                               f"cache loads need it (pass the allocation, not an offset view)")
        md = _md(kv)
        bt = _first(_cands(kv, "block_table", (md,)), "block table", torch.int32)
        seq = _first(_cands(kv, "seq_lens", (md,)), "sequence lengths", torch.int32)
    if KV_SPLIT:
        vcache = _buffer(kv, "v_cache", "V cache")
        _row_stride(vcache, KV_V_PAGE_STRIDE, "V cache")
    key = (int(width), cache.data_ptr())
    got = _SLOTS.get(key)
    if got is None:
        got = _SLOTS[key] = {"sinks": _sinks(layer, kv)}
        if FOLD and KV_SCALE:
            got["ks"], got["vs"] = (_scale(layer, kv, r) for r in ("k_scale", "v_scale"))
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


def _q_per_req(kv, width):
    """The step's query tokens per request: the KV handle's role ``q_per_req`` (a verify step), else 1 (decode)."""
    q = _val(kv, "q_per_req", need=False)
    q = 1 if q is None else q
    if isinstance(q, bool) or not isinstance(q, int) or q < 1 or width % q:
        raise RuntimeError(f"the KV handle's q_per_req {q!r} must be an int >= 1 dividing the {width} query rows "
                           f"(R requests x Q tokens)")
    if q > 1 and FOLD:
        raise RuntimeError("a verify step (q_per_req > 1) needs the stage rendered with kv_write 'none': with the "
                           "fold, the in-block positions are written by other rows' tasks of this launch")
    return q


def _verify_rows(kv, a, width, q):
    """``a`` with ``seq`` / ``bt`` (or ``rows``) expanded to the T = ``width`` token rows of a verify step (see the
    module doc): gathers into buffers allocated once per (device, T, Q, table width)."""
    seq, bt, rows = a["seq"], a["bt"], a["rows"]
    R = width // q
    if seq.dim() != 1 or int(seq.shape[0]) < R or (rows is not None and int(rows.shape[0]) < R):
        raise RuntimeError(f"verify step of {R} requests x {q} tokens: sequence lengths {tuple(seq.shape)} / rows "
                           f"{None if rows is None else tuple(rows.shape)} have no entry per request")
    # the lengths are the prefix P (SGLang's; vLLM's P + Q)
    prefix = _val(kv, "verify_seq_lens", need=False) is not None
    ncol = 0 if rows is not None else int(bt.shape[-1])
    key = (str(seq.device), width, q, ncol, prefix)
    buf = _VERIFY.get(key)
    if buf is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("decode_attention verify: the first call of a (width, q) allocates the expansion "
                               "buffers and must run eagerly, before graph capture")
        dev = seq.device
        idx = torch.arange(width, dtype=torch.int64, device=dev) // q
        j = torch.arange(width, dtype=torch.int32, device=dev) % q
        buf = _VERIFY[key] = {"idx": idx, "off": j + 1 if prefix else j + 1 - q,
                              "seq": torch.empty(width, dtype=torch.int32, device=dev),
                              "rows": torch.empty(width, dtype=torch.int64, device=dev) if rows is not None else None,
                              "bt": None if rows is not None else
                              torch.zeros((width, BT_STRIDE), dtype=torch.int32, device=dev)}
        if rows is None and ncol > BT_STRIDE:
            raise RuntimeError(f"block table {tuple(bt.shape)}: wider than the rendered row stride {BT_STRIDE}")
    torch.index_select(seq, 0, buf["idx"], out=buf["seq"])
    buf["seq"].add_(buf["off"])
    out = dict(a, seq=buf["seq"])
    if rows is not None:
        torch.index_select(rows, 0, buf["idx"], out=buf["rows"])
        out["rows"] = buf["rows"]
    else:
        buf["bt"][:, :ncol].copy_(bt.index_select(0, buf["idx"]))
        out["bt"] = buf["bt"]
    return out


def run(layer, **inputs):
    """``(out,)`` for this rank's decode rows (a verify step: its token rows, see the module doc). ``inputs``: the
    stage's ports plus ``kv``."""
    q = inputs[Q_PORT]
    kv = inputs["kv"]
    width = int(q.shape[0])
    a = _args(layer, kv, width)
    qpr = _q_per_req(kv, width)
    if qpr > 1:
        a = _verify_rows(kv, a, width, qpr)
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
    """The non-port parameters of the device function, for Fuse's generated layer kernel (a verify step: the
    expanded per-token lengths / table rows, recomputed by every call)."""
    a = _args(layer, ctx["kv"], width)
    qpr = _q_per_req(ctx["kv"], width)
    if qpr > 1:
        a = _verify_rows(ctx["kv"], a, width, qpr)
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
