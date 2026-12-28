#!/usr/bin/env python3
# ported from: kernel_workflow/layer/scripts/layer_capture_sglang.py @044c6464; changes: none (header only). Otherwise byte-identical method code (layer/examples, NOT judge: the judge never imports it).
"""In-process recorder of an SGLang decoder layer (the SGLang half of ``layer_capture.py``; prefix_live_sglang).

``layer_capture.py`` (vendored, pinned, unchanged) records a layer's call as it is made. An SGLang decoder
layer is called as ``layer(positions, hidden_states, forward_batch)``: the residual lives in
``forward_batch.residual_stream``, and from layer 1 on ``hidden_states`` is an ``OwedOutput`` around the
previous layer's *un-all-reduced* FFN partial; the layer returns its own FFN partial the same way (the
all-reduce is deferred to the next layer). None of that is a tensor, so the stock recorder would store it
as ``{"_unrecorded": ...}``. This module records every step in the normalized form

    args = [positions, partial_in, residual_in]      kwargs = {}
    out  = (branch_partial, residual_out)

where ``partial_in`` / ``branch_partial`` are this rank's un-reduced partial sums (rank-local values, the
same collectives on every rank) and ``residual_in`` / ``residual_out`` the residual stream before and after
the layer. ``cases_sglang.LayerEnv.forward`` rebuilds the SGLang call from exactly these tensors, so a
recorded step and a replayed step are the same function of the same inputs. The payload also carries
``call_names`` (``["positions", "hidden_states", "residual"]``, the parameter names of the normalized call,
read by ``freeze_layer.compare_spec``) and ``framework`` (the non-tensor layer state the forward reads, e.g.
``self_attn.v_scale_folded``, which ``dump_layer_weights`` cannot hold).

``kv_window_extra``: per step, this layer's K / V rows the decode reads, from
SGLang's token pool (separate K ``[rows, H, qk]`` and V ``[rows, H, v]`` uint8 buffers, page size 1,
token-addressed through ``req_to_token``; a sliding-window layer translates ids through
``full_to_swa_index_mapping``). They are stored as vLLM-shaped pages (``[n, H, 1, qk + v]``, block size 1, K
then V per token) so every consumer of ``kv_window`` (verify_freeze, ref_stage_lib.gather_paged_kv,
cases_vllm.steps_near) reads them unchanged. Recorded after the layer ran: the current token's row holds
this step's own write.
"""

from __future__ import annotations

import importlib.util
import os
import sys

_D = os.path.dirname(os.path.abspath(__file__))

# Internal SGLang names read here (tests/test_frameworks_sglang_image.py asserts each exists).
SGLANG_READS = {
    "sglang.srt.model_executor.forward_context": ["get_token_to_kv_pool", "get_req_to_token_pool",
                                                  "get_attn_backend", "has_forward_context"],
    "sglang.srt.layers.layer_boundary.residual.stream": ["OwedOutput", "ResidualStream", "Contribution"],
    "sglang.srt.layers.layer_boundary.output": ["UnreducedOutput"],
    # instance attributes full_to_swa_index_mapping / layers_mapping are checked where they are read (capture)
    "sglang.srt.mem_cache.swa_memory_pool": ["SWAKVPool.get_key_buffer", "SWAKVPool.get_value_buffer"],
    "sglang.srt.layers.radix_attention": ["RadixAttention"],
    # the residual stream of a model that carries one (optional probe: without it the residual is None)
    "sglang.srt.model_executor.forward_batch_info": [("ForwardBatch.residual_stream", None)],
}

CALL_NAMES = ["positions", "hidden_states", "residual"]
# Non-tensor layer state a rebuilt layer must get back (set by the model's load_weights / the KV quant
# method after loading, so a layer built from dummy weights does not have them).
LAYER_FLAGS = ("self_attn.v_scale_folded", "self_attn.attn.k_scale_float", "self_attn.attn.v_scale_float")


def _load_lc():
    """``layer_capture`` (pinned): the installed module when the overlay put it on sys.path, else by path."""
    m = sys.modules.get("layer_capture")
    if m is not None:
        return m
    try:
        import layer_capture as m  # noqa: F401  (the capture overlay dir is on sys.path)
        return m
    except ImportError:
        spec = importlib.util.spec_from_file_location("layer_capture", os.path.join(_D, "layer_capture.py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules["layer_capture"] = m
        spec.loader.exec_module(m)
        return m


lc = _load_lc()

# Objects never walked for layer tensors: SGLang's process-group / communicator machinery that layers keep
# references to (e.g. ``qkv_proj.kv_tp_group.ca_comm``: the custom all-reduce's IPC buffers, ~1 GB). They are
# not weights; restoring them into another process would overwrite its live communication buffers. Applied
# to the shared ``layer_capture`` module, so the payload (prefix_live_sglang) and the harness (restore) walk the same tree.
SKIP_MODULE_PREFIXES = ("sglang.srt.distributed", "aiter.dist")
SKIP_TYPE_NAMES = frozenset(("GroupCoordinator", "CustomAllreduce", "PyNcclCommunicator", "QuickAllReduce"))


def _skip_object(obj):
    t = type(obj)
    return t.__name__ in SKIP_TYPE_NAMES or (t.__module__ or "").startswith(SKIP_MODULE_PREFIXES)


if not getattr(lc, "_sglang_deep_filter", False):
    _deep_walk_unfiltered = lc._deep_walk

    def _deep_walk(obj, path, depth, seen, emit):
        if _skip_object(obj):
            return
        return _deep_walk_unfiltered(obj, path, depth, seen, emit)

    lc._deep_walk = _deep_walk           # layer_tensors and the recursion resolve it through the module
    lc._sglang_deep_filter = True


def _get(obj, path):
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def layer_flags(layer):
    out = {}
    for p in LAYER_FLAGS:
        try:
            v = _get(layer, p)
        except AttributeError:
            continue
        if isinstance(v, (bool, int, float)) or v is None:
            out[p] = v
    return out


def apply_layer_flags(layer, flags):
    for p, v in (flags or {}).items():
        mod_path, _, attr = p.rpartition(".")
        setattr(_get(layer, mod_path) if mod_path else layer, attr, v)


def split_call(args, kwargs):
    """(positions, hidden, forward_batch) of an SGLang decoder-layer call."""
    a = list(args)
    pos = a[0] if a else kwargs.get("positions")
    hidden = a[1] if len(a) > 1 else kwargs.get("hidden_states")
    fb = a[2] if len(a) > 2 else kwargs.get("forward_batch")
    return pos, hidden, fb


def owed_partial(hidden):
    """(rank-local tensor, descriptor) of a layer input / output: an ``OwedOutput``'s contribution value
    (un-reduced partial) or a plain tensor."""
    c = getattr(hidden, "contribution", None)
    if c is None:
        return hidden, {"type": type(hidden).__name__}
    owed = c.owed
    desc = {"type": type(hidden).__name__, "owed": type(owed).__name__ if owed is not None else None,
            "update": type(c.update).__name__ if c.update is not None else None}
    if owed is not None:
        g = getattr(owed, "group", None)
        desc.update(group=getattr(g, "unique_name", None) if g is not None else None,
                    complete_sum=getattr(owed, "complete_sum", None) is not None,
                    reduce_to_dp_local=getattr(owed, "reduce_to_dp_local", None) is not None)
    return c.value, desc


TOPK_OUT = "SGLang layer returns its own top-k"     # marker of the refusal below (capture)
PREV_TOPK_NAME = "prev_topk_indices"


def split_out(out):
    """(main output, returned top-k or None) of an SGLang decoder-layer call: a DSA layer (DeepseekV2DecoderLayer in
    a build with index-topk sharing) returns ``(hidden_states, topk_indices)``; an older layer the hidden output
    alone. Capability probe on the value, never a version check."""
    if isinstance(out, tuple) and len(out) == 2 and getattr(out[0], "contribution", None) is not None:
        return out[0], out[1]
    if isinstance(out, tuple) and len(out) == 2 and (out[1] is None or _is_int_tensor(out[1])) \
            and not isinstance(out[0], tuple):
        return out[0], out[1]
    return out, None


def _is_int_tensor(x):
    try:
        import torch
    except ImportError:
        return False
    return torch.is_tensor(x) and not x.is_floating_point() and x.dtype != torch.bool


def forward_param_names(cls):
    """Parameter names (without ``self``) of the decoder-layer ``forward`` a call of ``cls`` ends in: the first
    ``forward`` along the MRO that declares named parameters. A wrapper subclass (an ``Mk*`` adapter / negative control:
    ``forward(self, *args, **kwargs)`` calling ``super().forward``) passes everything through to its base, so its own
    signature says nothing about what the call needs. None when no ``forward`` declares any."""
    import inspect
    for k in getattr(cls, "__mro__", (cls,)):
        f = vars(k).get("forward")
        if f is None:
            continue
        try:
            ps = list(inspect.signature(f).parameters.values())[1:]
        except (TypeError, ValueError):
            continue
        named = [p.name for p in ps if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
        if named:
            return named
    return None


def prev_topk_arg(args, kwargs, names=None):
    """The ``prev_topk_indices`` a DSA decoder layer was called with (keyword, else positional by the forward's
    parameter ``names``), or None."""
    if PREV_TOPK_NAME in (kwargs or {}):
        return kwargs[PREV_TOPK_NAME]
    if names and PREV_TOPK_NAME in names:
        i = list(names).index(PREV_TOPK_NAME)
        if i < len(args):
            return args[i]
    return None


def topk_to_positions(topk, fb, req_to_token):
    """A paged DSA top-k (``[rows, k]`` physical KV token locations, negative = unused; one row per decode
    sequence) as sequence POSITIONS (the rows of ``req_to_token`` of each sequence), so a replay on other KV rows
    can map them back (``positions_to_topk``). A location outside the sequence's ``req_to_token[:seq_len]`` raises
    (fail closed: the capture cannot express it)."""
    import torch
    t = topk.detach().to(torch.int64)
    sl = fb.seq_lens.detach().to(torch.int64).cpu()
    rpi = fb.req_pool_indices.detach().to(torch.int64).cpu()
    if t.dim() != 2 or t.shape[0] != sl.shape[0]:
        raise RuntimeError(f"{PREV_TOPK_NAME}: shape {list(t.shape)} is not [one row per decode sequence "
                           f"({int(sl.shape[0])}), k]")
    out = torch.full_like(t, -1)
    for i in range(int(sl.shape[0])):
        ids = req_to_token[int(rpi[i]), :int(sl[i])].to(device=t.device, dtype=torch.int64)
        lut = torch.full((int(max(int(ids.max()) if ids.numel() else 0, int(t[i].max()) if t.shape[1] else 0)) + 1,),
                         -1, dtype=torch.int64, device=t.device)
        lut[ids] = torch.arange(ids.shape[0], device=t.device, dtype=torch.int64)
        row = t[i]
        valid = row >= 0
        pos = torch.where(valid, lut[row.clamp(min=0)], torch.full_like(row, -1))
        if bool((valid & (pos < 0)).any()):
            raise RuntimeError(f"{PREV_TOPK_NAME}: sequence {i} selects KV locations outside its own "
                               f"req_to_token[:{int(sl[i])}] (not a paged per-sequence top-k)")
        out[i] = pos
    return out.to(topk.dtype)


def positions_to_topk(pos, token_ids, seq_lens):
    """Inverse of ``topk_to_positions`` on a replay's rows: sequence i's positions -> ``token_ids[i]`` (the KV
    locations of its positions), negative stays -1. A position at or past the sequence's length (a captured
    selection replayed on a shorter, fresh sequence) is dropped to -1: with seq_len <= k the native indexer
    selects every valid position, which is what remains. Device ops only (graph capturable)."""
    import torch
    rows = []
    for i, ids in enumerate(token_ids):
        p = pos[i].to(torch.int64)
        L = int(seq_lens[i])
        ok = (p >= 0) & (p < L)
        loc = ids.to(device=p.device, dtype=torch.int64)[p.clamp(min=0, max=max(L - 1, 0))]
        rows.append(torch.where(ok, loc, torch.full_like(loc, -1)))
    return torch.stack(rows).to(pos.dtype)


def _is_tensor(x):
    try:
        import torch
    except ImportError:
        return False
    return torch.is_tensor(x)


def is_decode(fb):
    fm = getattr(fb, "forward_mode", None)
    try:
        return bool(fm.is_decode())
    except Exception:
        return False


def merge_index_sets(rec, cur, ev, i):
    """``BoundaryRecorder._post``'s index-set merge (layer_capture, pinned): the tracker's evidence of step ``i``
    into ``cur["extra"]["index_sets"]``, the canonical ``ids`` through the recorder's byte budget (``_snap``).
    Every recorded step of a layer with candidates carries it (``index_set_problems``)."""
    for nm, e in (ev or {}).items():
        if isinstance(e, dict) and e.get("ids") is not None:
            e["ids"] = rec._snap(e["ids"], f"step{i}.extra.index_sets.{nm}.ids")   # byte budget
    if ev:
        ex = cur.get("extra")
        if isinstance(ex, dict):
            ex["index_sets"] = ev
        else:
            cur["extra"] = {"index_sets": ev}


class SglRecorder(lc.BoundaryRecorder):
    """``BoundaryRecorder`` that records an SGLang decoder-layer call in the normalized form. Index sets as the
    base recorder: the constructor-supplied integer ``[rows, k]`` buffers (``IndexSetTracker``, built by the base
    ``__init__`` and hooked by ``install``) are canonicalised after their writer between ``begin`` (here, once the
    step is selected) and ``end`` (before the output is snapshotted), evidence in ``extra["index_sets"]``."""

    def __init__(self, layer, **kw):
        super().__init__(layer, **kw)
        self.framework = {"name": "sglang", "layer_flags": layer_flags(layer)}
        self._fb = None
        self._prev, self._has_prev = None, None
        self._fwd_names = forward_param_names(type(layer))

    def _pre(self, _mod, args, kwargs):
        with self._lock:
            if self._cur is not None or len(self.steps) >= self.max_steps:
                return
            pos, hidden, fb = split_call(args, kwargs)
            if fb is None or not is_decode(fb):
                return
            if self.select is not None and not self.select(args, kwargs):
                return
            i = len(self.steps)
            partial, desc = owed_partial(hidden)
            stream = getattr(fb, "residual_stream", None)
            residual = getattr(stream, "residual", None) if stream is not None else None
            self._fb = fb
            call = [pos, partial, residual]
            prev = prev_topk_arg(args, kwargs, self._fwd_names)
            self._prev = prev
            has_prev = prev is not None
            if self._has_prev is None:
                self._has_prev = has_prev
            elif self._has_prev != has_prev:
                raise RuntimeError(f"{PREV_TOPK_NAME}: given in some recorded steps and not in others")
            if has_prev:
                # the previous layer's paged top-k, as sequence positions (replayed on other KV rows)
                from sglang.srt.model_executor import forward_context as F
                call.append(topk_to_positions(prev, fb, F.get_req_to_token_pool().req_to_token))
            self._cur = {"args": self._snap(call, f"step{i}.args"), "kwargs": {},
                         "stream_in": desc, "boundaries": {n: [] for n in self.names}}
            if self._iset is not None:
                # the raw call: call_num_tokens -> positions.shape[0], as the replay's index_set_hooks computes it
                self._iset.begin(args, kwargs)

    def _post(self, _mod, args, kwargs, out):
        with self._lock:
            if self._cur is None:
                return
            i = len(self.steps)
            ev = self._iset.end() if self._iset is not None else None     # before any snapshot of the output
            fb = self._fb
            main, topk = split_out(out)
            topk_out = None
            if topk is not None:
                if self._prev is not None and topk is self._prev:
                    topk_out = "passthrough"        # a shared-indexer layer hands the previous top-k on
                else:
                    raise NotImplementedError(
                        f"{TOPK_OUT} ({type(topk).__name__} {list(getattr(topk, 'shape', []))}) for the next "
                        "layer: the SGLang layer UT compares (branch, residual) only and has no index-set judgment "
                        "of a layer output, so this layer is refused rather than frozen with that output unchecked")
            branch, desc = owed_partial(main)
            if not _is_tensor(branch):
                raise RuntimeError(f"SGLang layer output not recorded: {type(main).__name__} -> "
                                   f"{type(branch).__name__} (expected the branch tensor; refused, not stored as "
                                   "_unrecorded)")
            stream = getattr(fb, "residual_stream", None)
            residual = getattr(stream, "residual", None) if stream is not None else None
            self._cur["out"] = self._snap((branch, residual), f"step{i}.out")
            self._cur["stream_out"] = desc
            if self.extra is not None:
                self._cur["extra"] = self._snap(self.extra(self.layer, args, kwargs, out), f"step{i}.extra")
            if topk_out is not None:
                ex = self._cur.get("extra")
                if not isinstance(ex, dict):
                    ex = self._cur["extra"] = {}
                ex["topk_out"] = topk_out
            merge_index_sets(self, self._cur, ev, i)
            self.steps.append(self._cur)
            self._cur, self._fb, self._prev = None, None, None
            full = self.done
        if full and self.on_full is not None:
            self.on_full(self)

    def payload(self):
        p = super().payload()
        p["call_names"] = list(CALL_NAMES) + ([PREV_TOPK_NAME] if self._has_prev else [])
        p["framework"] = dict(self.framework)
        return p


MULTI_KV = "SGLang multi-KV-cache layer"     # marker of the refusal below (capture _error, replay check)


def is_kv_attention(m):
    """SGLang's ``RadixAttention`` (or a module shaped like it): ``layer_id`` (keys the token pool),
    ``tp_k_head_num``, ``qk_head_dim``."""
    return hasattr(m, "tp_k_head_num") and isinstance(getattr(m, "layer_id", None), int) and hasattr(m, "qk_head_dim")


def attention_modules(layer):
    """[(name, module)] of every KV attention module of ``layer`` (``is_kv_attention``), nested duplicates removed:
    when a match contains another match only the innermost one is kept (the module whose ``layer_id`` keys the
    pool); the same module object reached by two paths is one entry (``named_modules`` de-duplicates)."""
    found = [(n, m) for n, m in layer.named_modules() if is_kv_attention(m)]
    names = [n for n, _ in found]
    return [(n, m) for n, m in found if not any(o != n and (n == "" or o.startswith(n + ".")) for o in names)]


def _kv_key(m, pool):
    lid = int(m.layer_id)
    if pool is None:
        return (lid,)
    try:
        return (lid, int(pool.get_key_buffer(lid).data_ptr()), int(pool.get_value_buffer(lid).data_ptr()))
    except Exception:  # noqa: BLE001 (a pool without this layer: the layer id alone)
        return (lid,)


def find_attention(layer, pool=None):
    """(name, module) of the layer's KV-cache attention (``attention_modules``); (None, None) without one.

    More than one DISTINCT KV attention -- different ``layer_id``s, or (with ``pool``, SGLang's token-to-KV pool)
    the same ``layer_id`` with different K / V buffers -- raises ``NotImplementedError``: the SGLang capture
    records, and the SGLang replay rebuilds, one KV cache per layer (no SGLang model needs more today), so such a
    layer is refused rather than frozen with only one of its caches (fail closed). The same cache reached by two
    modules (e.g. a wrapper sharing the inner attention's ``layer_id`` and buffers) is one cache."""
    mods = attention_modules(layer)
    if not mods:
        return None, None
    distinct = {}
    for n, m in mods:
        distinct.setdefault(_kv_key(m, pool), (n, m))
    if len(distinct) > 1:
        raise NotImplementedError(
            f"{MULTI_KV}: {len(distinct)} distinct KV attention modules "
            f"{[(n, int(m.layer_id)) for n, m in mods]}; the SGLang capture / replay handles one KV cache per layer "
            "(multi-cache support is not implemented for SGLang: refused, not frozen with one of its caches)")
    return mods[0]


# -- constructor arguments (F2) ------------------------------------------------------------------------------

# id(layer) -> {argument name: the object the parent passed} (in-process only, never written). Kept on the shared
# ``layer_capture`` module (one per process, like its ``_CTOR``): this file may be loaded twice (by path under another
# name, e.g. cases_sglang's), and the wrapper is installed once per class.
_CTOR_ARGS = lc.__dict__.setdefault("_sglang_ctor_args", {})


def wrap_init_args(cls):
    """``layer_capture.wrap_init(cls)`` (the pinned recorder: ``_CTOR`` descriptors + constructor tensors) plus the
    raw arguments of every construction in ``_CTOR_ARGS`` -- what a replay needs to build another layer class with
    the SAME objects the parent model passed (config, quant_config, shared tensors, ``alt_stream``), which the
    descriptors of ``_CTOR`` cannot rebuild. Idempotent; never breaks construction."""
    import functools
    import inspect
    lc.wrap_init(cls)
    cur = cls.__init__
    if getattr(cur, "_mk_sgl_args_wrapped", False):
        return

    @functools.wraps(cur)
    def __init__(self, *args, **kwargs):
        try:
            sig = inspect.signature(cur)          # follows __wrapped__ to the original __init__
            bound = sig.bind(self, *args, **kwargs)
            got = {}
            for name, v in bound.arguments.items():
                kind = sig.parameters[name].kind
                if v is self:
                    continue
                if kind is inspect.Parameter.VAR_KEYWORD:
                    got.update(v)
                elif kind is inspect.Parameter.VAR_POSITIONAL:
                    if v:
                        got["_error"] = f"positional *{name} arguments {len(v)}"
                else:
                    got[name] = v
        except Exception as exc:  # noqa: BLE001
            got = {"_error": repr(exc)}
        cur(self, *args, **kwargs)
        _CTOR_ARGS[id(self)] = got

    __init__._mk_sgl_args_wrapped = True
    cls.__init__ = __init__


def ctor_args(layer):
    """The raw constructor arguments of ``layer`` (``wrap_init_args``), None when it was not built under it."""
    return _CTOR_ARGS.get(id(layer))


def _plain_json(x):
    import json
    return json.loads(json.dumps(x, default=str))


def ctor_problems(recorded, replay, *, ignore=("prefix",)):
    """Differences between the capture's ``layer_weights/ctor.json`` ``extras`` (``recorded``) and the replay
    layer's own record (``layer_capture._CTOR[id(layer)]["extras"]``, ``replay``), one message per argument
    (named): a recording error, the name sets, a tensor's shape / dtype / share_id, an ``unsupported`` object's
    type, any other descriptor or literal. [] when they agree."""
    rec, rep = _plain_json(recorded or {}), _plain_json(replay or {})
    out = []
    for side, d in (("capture", rec), ("replay", rep)):
        if "_error" in d:
            out.append(f"the {side} could not record the constructor arguments: {d['_error']}")
    if out:
        return out
    a, b = set(rec) - set(ignore), set(rep) - set(ignore)
    if a - b:
        out.append(f"arguments only in the capture: {sorted(a - b)}")
    if b - a:
        out.append(f"arguments only in the replay: {sorted(b - a)}")
    for name in sorted(a & b):
        x, y = rec[name], rep[name]
        if isinstance(x, dict) and {"shape", "dtype", "share_id"} <= set(x):
            if not (isinstance(y, dict) and {"shape", "dtype", "share_id"} <= set(y)):
                out.append(f"argument {name!r}: a tensor {x} in the capture, {y!r} in the replay")
                continue
            for f in ("shape", "dtype", "share_id"):
                if x[f] != y[f]:
                    out.append(f"argument {name!r}: tensor {f} {x[f]!r} in the capture, {y[f]!r} in the replay")
        elif x != y:
            out.append(f"argument {name!r}: {x!r} in the capture, {y!r} in the replay")
    return out


# The constructor arguments the fallback build (``cases_sglang._build_layer`` without recorded raw arguments) can
# supply itself: the model's config / quant config, the layer id, the prefix, and a side stream.
FALLBACK_CTOR_ARGS = ("config", "layer_id", "quant_config", "prefix", "alt_stream")


def _window(attn):
    w = getattr(attn, "sliding_window_size", None)
    if isinstance(w, int) and w > 0:
        return int(w)
    return None


# Decode-probe extras (fw_port, DESIGN §0 "decode probe"): with MK_FW_PROBE_DUMP=<dir> the first recorded decode call
# also writes <dir>/decode_extra.rank<r>.json (fw_sglang.dump_decode_extra: forward signature, call binding,
# ForwardBatch fields / mode, req_to_token and K / V buffer strides, residual stream type, TP group). Unset: no call.
PROBE_DUMP_ENV = "MK_FW_PROBE_DUMP"


def _shim():
    """``fw_sglang.py`` next to this file, by path (``ut_contract.load_sibling``; loaded only for the probe dump)."""
    path = os.path.realpath(os.path.join(_D, "ut_contract.py"))
    uc = sys.modules.get("ut_contract@" + path)   # one instance per file and process (ut_contract.alias)
    if uc is None:
        uc = sys.modules.get("ut_contract")
        if uc is None or os.path.realpath(getattr(uc, "__file__", "") or "") != path:
            spec = importlib.util.spec_from_file_location("ut_contract", path)
            uc = importlib.util.module_from_spec(spec)
            sys.modules["ut_contract@" + path] = uc
            try:
                spec.loader.exec_module(uc)
            except BaseException:
                sys.modules.pop("ut_contract@" + path, None)
                raise
            sys.modules.setdefault("ut_contract", uc)
        sys.modules.setdefault("ut_contract@" + path, uc)
    return uc.load_sibling("fw_sglang", __file__)


def _probe_dump(layer, args, kwargs):
    try:
        _shim().dump_decode_extra(layer, args, kwargs, fb=split_call(args, kwargs)[2], find_attention=find_attention,
                                  rank=lc._rank())   # same rank as the capture's files (RANK is unset in SGLang workers)
    except Exception:  # noqa: BLE001  (a probe record never fails the capture)
        pass


INDEX_K = "SGLang DSA index-K cache"    # marker of the index-K refusals (capture _error, replay check)


def layer_indexer(layer):
    """(name, module) of the layer's DSA indexer that writes an index-K cache (a submodule named ``indexer`` with
    an int ``layer_id``), or (None, None)."""
    for n, m in layer.named_modules():
        if n.rsplit(".", 1)[-1] == "indexer" and isinstance(getattr(m, "layer_id", None), int):
            return n, m
    return None, None


def indexer_topk(layer):
    """The layer's DSA indexer top-k (``Indexer.index_topk``), or None (no indexer / no such attribute)."""
    _, ind = layer_indexer(layer)
    k = getattr(ind, "index_topk", None) if ind is not None else None
    return int(k) if isinstance(k, int) else None


def canonical_indexer_hooks(module, log=None):
    """The index-set canonicalisation rule (``layer_capture.INDEX_SET_RULE``: rows sorted ascending over their
    non-negative entries, -1 last) applied to the top-k a DSA indexer RETURNS (SGLang ``Indexer.forward`` ->
    ``topk_indices``, physical KV slots): a forward hook on every ``indexer`` submodule of ``module`` (``layer_indexer``'s
    test) canonicalises its output in place. SGLang's top-k kernel (``topk_transform_paged_v2``) returns the same set
    in a run-dependent order for long rows; the sparse attention then sums in another order, and the fp8 re-quant
    of its output turns that into ~1e-2 differences between two runs of the same native layer. The set is unchanged
    (only its order), sync-free, graph-capturable. A layer that fuses its indexer away must emit this order itself
    (as for ``cases_vllm.index_set_hooks``). Returns the hook handles."""
    import torch

    def canon(x):
        if torch.is_tensor(x) and x.dim() == 2 and not x.is_floating_point() and x.dtype != torch.bool:
            lc.canonical_index_rows_(x, x.shape[0])
            return True
        return False

    def hook(_mod, _args, out):
        if not canon(out) and isinstance(out, (tuple, list)):
            for o in out:
                if canon(o):
                    break
        return None

    handles = []
    for n, m in module.named_modules():
        if n.rsplit(".", 1)[-1] == "indexer" and isinstance(getattr(m, "layer_id", None), int):
            handles.append(m.register_forward_hook(hook))
    return handles


def index_k_buffer(layer, pool):
    """(buffer ``[pages, page_bytes]`` uint8, index page size, layer id) of the layer's own index-K cache in an SGLang
    DSA pool (``get_index_k_with_scale_buffer``), None when the layer writes none (no indexer: a shared-top-k layer,
    or a pool without index-K), or a refusal string (fail closed) when it has an indexer the capture cannot read."""
    _, ind = layer_indexer(layer)
    if ind is None:
        return None
    get = getattr(pool, "get_index_k_with_scale_buffer", None)
    if get is None:
        return (f"{INDEX_K}: layer has an indexer ({type(ind).__name__}) but the token pool "
                f"{type(pool).__name__} has no get_index_k_with_scale_buffer; refused")
    lid = int(ind.layer_id) - int(getattr(pool, "start_layer", 0) or 0)
    skip = getattr(pool, "skip_topk_layers", None)
    if skip is not None and lid < len(skip) and bool(skip[lid]):
        return f"{INDEX_K}: layer has an indexer but the pool marks layer {lid} as skip_topk; refused"
    try:
        buf = get(lid)
    except Exception as exc:  # noqa: BLE001
        return f"{INDEX_K}: get_index_k_with_scale_buffer({lid}) failed: {exc!r}; refused"
    if buf is None or buf.dim() != 2 or int(buf.shape[0]) == 0:
        return f"{INDEX_K}: index-K buffer of layer {lid} is {None if buf is None else list(buf.shape)}; refused"
    ips = int(getattr(pool, "index_page_size", 0) or getattr(pool, "page_size", 0) or 0)
    if ips <= 0:
        return f"{INDEX_K}: pool has no index_page_size; refused"
    return buf, ips, lid


def _same_storage(a, b):
    """Whether two buffers share storage (an MLA latent pool's V is a view of its K latent)."""
    try:
        return int(a.untyped_storage().data_ptr()) == int(b.untyped_storage().data_ptr())
    except Exception:  # noqa: BLE001
        return False


def index_k_pages_of(ids, page_size):
    """The index-K page of each ``page_size`` positions of a sequence whose KV token locations are ``ids``
    (positions 0..L-1): position j must sit at offset j % page_size of its page (page-aligned allocation),
    else ValueError (the pages could not be moved to other rows)."""
    import torch
    ids = ids.to(torch.int64)
    L = int(ids.shape[0])
    if L == 0:
        return ids
    pos = torch.arange(L, dtype=torch.int64, device=ids.device)
    if bool(((ids % page_size) != (pos % page_size)).any()):
        raise ValueError(f"KV locations are not page-aligned (index page size {page_size})")
    pages = ids // page_size
    first = pages[::page_size]
    if bool((pages != first.repeat_interleave(page_size)[:L]).any()):
        raise ValueError(f"positions of one index page are spread over several pages (page size {page_size})")
    return first


def kv_window_extra(window=None):
    """``extra`` callback recording this layer's KV rows one decode step reads (see the module doc).
    Errors are recorded under ``_error`` rather than raised inside a server worker."""

    def extra(layer, args, kwargs, out):
        if os.environ.get(PROBE_DUMP_ENV):
            _probe_dump(layer, args, kwargs)
        rec = {}
        try:
            import torch
            from sglang.srt.model_executor import forward_context as F
            _, _, fb = split_call(args, kwargs)
            pool = F.get_token_to_kv_pool()
            name, attn = find_attention(layer, pool)      # several distinct KV caches: refused (_error below)
            if attn is None:
                return {"_error": "no RadixAttention-like submodule"}
            lid = int(attn.layer_id)
            r2t = F.get_req_to_token_pool().req_to_token
            mapping = getattr(pool, "layers_mapping", None) or {}
            is_swa = bool(mapping.get(lid, (None, False))[1]) if lid in mapping else bool(_window(attn))
            k = pool.get_key_buffer(lid)
            v = pool.get_value_buffer(lid)
            kb, vb = k.view(torch.uint8), v.view(torch.uint8)    # bytes per token row (fp8: 1 per element)
            w = window or _window(attn)
            sl = fb.seq_lens.detach().cpu().to(torch.int64)
            rpi = fb.req_pool_indices.detach().cpu().to(torch.int64)
            rec.update(framework="sglang", layer_id=lid, attn_module=name, is_swa=is_swa, window=w,
                       page_size=1, block_size=1, kv_block_dim=0,
                       seq_lens=sl.clone(), positions=split_call(args, kwargs)[0].detach().cpu().clone(),
                       out_cache_loc=fb.out_cache_loc.detach().cpu().to(torch.int64).clone(),
                       req_pool_indices=rpi.clone(),
                       slot_mapping=fb.out_cache_loc.detach().cpu().to(torch.int64).clone(),
                       k_buffer_shape=list(k.shape), v_buffer_shape=list(v.shape),
                       kv_cache_shape=[int(k.shape[0]), int(k.shape[1]), 1,
                                       int(k.shape[-1] * k.element_size() + v.shape[-1] * v.element_size())],
                       kv_cache_dtype=str(k.dtype), kv_store_dtype="torch.uint8",
                       v_aliases_k=_same_storage(k, v),
                       head_dim=int(k.shape[-1]), v_head_dim=int(v.shape[-1]), kv_heads=int(k.shape[1]),
                       req_to_token_stride=int(r2t.stride(0)))
            for s in ("k_scale", "v_scale"):
                t = getattr(attn, s, None)
                if torch.is_tensor(t):
                    rec[s] = t.detach().cpu().clone()
            for s in ("k_scale_float", "v_scale_float"):
                if isinstance(getattr(attn, s, None), (int, float)):
                    rec[s] = float(getattr(attn, s))
            try:
                be = F.get_attn_backend()
                rec["attn_backend"] = type(be).__name__
                rec["max_kv_splits"] = getattr(be, "max_kv_splits", None)
                md = getattr(be, "forward_metadata", None)
                nks = getattr(md, "num_kv_splits", None)
                if torch.is_tensor(nks):
                    rec["num_kv_splits"] = nks.detach().cpu().clone()
            except Exception as exc:  # noqa: BLE001
                rec["_backend_error"] = repr(exc)
            pages = []
            for i in range(int(sl.shape[0])):
                L = int(sl[i])
                p0 = max(0, L - w) if w else 0
                ids = r2t[int(rpi[i]), p0:L].to(torch.int64)
                rows = pool.full_to_swa_index_mapping[ids].to(torch.int64) if is_swa else ids
                if is_swa and bool((rows <= 0).any()):
                    rec["_error"] = f"seq {i}: window rows not mapped to the SWA pool"
                    return rec
                kr = kb.index_select(0, rows.to(kb.device))
                vr = vb.index_select(0, rows.to(vb.device))
                pg = torch.cat([kr.reshape(kr.shape[0], kr.shape[1], -1), vr.reshape(vr.shape[0], vr.shape[1], -1)], -1)
                pages.append({"seq_len": L, "first_block": p0, "block_ids": ids.detach().cpu().clone(),
                              "rows": rows.detach().cpu().clone(),
                              "pages": pg.unsqueeze(2).detach().cpu().clone()})
            ik = index_k_buffer(layer, pool)
            if ik is not None:
                if isinstance(ik, str):
                    rec["_error"] = ik
                    return rec
                buf, ips, ilid = ik
                rec["index_k"] = {"layer_id": ilid, "page_size": ips, "page_bytes": int(buf.shape[1]),
                                  "dtype": str(buf.dtype)}
                for i, pg in enumerate(pages):
                    ids = pg["block_ids"]
                    if int(pg["first_block"]) != 0:
                        rec["_error"] = f"{INDEX_K}: seq {i} has a windowed KV ({pg['first_block']}..), not supported"
                        return rec
                    try:
                        idx = index_k_pages_of(ids, ips)
                    except ValueError as exc:
                        rec["_error"] = f"{INDEX_K}: seq {i}: {exc}"
                        return rec
                    pg["index_k_pages"] = buf.index_select(0, idx.to(buf.device)).detach().cpu().clone()
            rec["kv_window"] = pages
        except Exception as exc:  # recorded, never raised inside a server worker
            rec["_error"] = repr(exc)
        return rec

    return extra

