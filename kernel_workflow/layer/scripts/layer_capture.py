#!/usr/bin/env python3
"""Record a decoder layer's real decode steps: layer inputs/outputs plus every submodule boundary.

``capture_shapes.py`` records one callable's (args, kwargs) -> output. A layer task also needs the
intermediates at the layer's internal seams (input norm out, qkv out, attention out, router logits,
expert out, ...), because Contract cuts the layer into stages at those seams and each stage's golden
comes from them. This module hooks the layer instance and its submodules with forward hooks and writes,
per rank, ``<out_dir>/reference_io/rank{r}.pt``:

    {"layer": "<module:Class>", "layer_index": i, "boundaries": [names],
     "steps": [{"args": [...], "kwargs": {...}, "out": ..., "extra": {...},
                "boundaries": {name: [{"args": [...], "kwargs": {...}, "out": ...}, ...]}}],
     "skipped": {"<where>": {"shape", "dtype", "nbytes"}},
     "framework": {"ir_op_priority": {op: [provider, ...]}, "ir_torch_wrap": bool}}   (vLLM only)

Two ways in:
  * in-process:  rec = BoundaryRecorder(layer, max_steps=4).install(); ...; rec.save(out_dir)
  * live server: overlay installer (``overlay_setup.py add-installer --module layer_capture
    --callable install_from_env``) driven by env vars, see ``install_from_env``. The hook is
    deferred until the framework imports the layer's module, so sitecustomize never imports a
    GPU library itself.

Tensors larger than ``CAPTURE_CASE_BYTE_LIMIT`` (or past ``CAPTURE_BYTE_BUDGET`` in total) are
replaced by a {shape, dtype, nbytes} descriptor and listed under ``skipped``.

Built-in extras for the live-server path (env, see ``install_from_env``):
  * ``kv_window_extra`` (vLLM): per step, the layer's attention metadata (seq_lens, slot_mapping,
    block_table trimmed to the used blocks, scales) and the KV pages its decode reads, under
    ``steps[i]["extra"]`` (a layer with several KV caches: one record per cache under
    ``extra["kv_caches"]``; read either format with ``kv_entries``). Recorded after the layer ran, so the pages already hold this step's write
    at ``slot_mapping``; a candidate is given the pages and must reproduce that write.
  * ``dump_layer_weights``: the layer's loaded, post-processed tensors of this rank (parameters,
    buffers and plain tensor attributes, i.e. what the framework's weight processing left behind)
    to ``<out>/layer_weights/rank{r}.pt``; ``restore_layer_weights`` puts them back into a freshly
    built layer, so a task never has to re-read the checkpoint.
  * unordered index sets: a constructor-supplied integer [rows, k] buffer that a submodule writes with
    set-like rows is put in canonical order right after that writer, evidence under
    ``steps[i]["extra"]["index_sets"]`` (``IndexSetTracker``; replayed by cases_vllm.index_set_hooks from
    ``index_set_declaration``). Each step whose writer wrote a set also keeps the canonical rows
    (``extra["index_sets"][name]["ids"]``, [n, k]: the native selection a Contract reference may adopt;
    read with ``index_rows``). Layers without such a constructor argument record exactly as before.
  * a flush file: when ``MK_CAPTURE_FLUSH_FILE`` appears, every recorder is saved even if it is not
    full. Server workers are usually killed, not exited, so atexit alone loses short captures.
"""

from __future__ import annotations

import atexit
import importlib
import importlib.abc
import importlib.util
import json
import os
import re
import sys
import threading

_INDEX_ATTRS = ("layer_idx", "layer_id", "layer_number", "idx", "layer_index")


def _parse_bytes(value, default):
    """Same syntax as capture_shapes.parse_byte_budget: bytes, or 8GiB / 512M / 64KiB; 0 = unlimited."""
    s = str(value).strip().lower().replace(" ", "")
    if not s:
        return default
    for suf, mul in (("gib", 1 << 30), ("mib", 1 << 20), ("kib", 1 << 10),
                     ("gb", 1 << 30), ("mb", 1 << 20), ("kb", 1 << 10),
                     ("g", 1 << 30), ("m", 1 << 20), ("k", 1 << 10)):
        if s.endswith(suf):
            return int(float(s[: -len(suf)]) * mul)
    return int(float(s))


def _rank():
    for key in ("RANK", "LOCAL_RANK", "SLURM_PROCID"):
        if key in os.environ:
            return int(os.environ[key])
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank()
    except Exception:
        pass
    return 0


def layer_index(module, prefix=""):
    """The layer's index from a known attribute or a ``...layers.<i>...`` module prefix.

    Some decoder classes keep neither an index nor their prefix (vLLM's ``make_layers`` passes the
    prefix only to ``__init__``, e.g. Qwen3MoeDecoderLayer); their attention child still carries
    ``layer_name = "<...>.layers.<i>.self_attn.attn"``, so the submodules' ``layer_name`` /
    ``prefix`` are the fallback."""
    for attr in _INDEX_ATTRS:
        v = getattr(module, attr, None)
        if isinstance(v, int) and not isinstance(v, bool):
            return v
    for attr in ("prefix", "_prefix"):
        p = getattr(module, attr, None)
        if isinstance(p, str):
            prefix = prefix or p
    idx = _index_in(prefix)
    if idx is None and hasattr(module, "named_modules"):
        for _, sub in module.named_modules():
            if sub is module:
                continue
            for attr in ("layer_name", "prefix", "_prefix"):
                idx = _index_in(getattr(sub, attr, None))
                if idx is not None:
                    return idx
    return idx


def _index_in(prefix):
    if not isinstance(prefix, str):
        return None
    parts = prefix.split(".")
    for a, b in zip(parts, parts[1:]):
        if a in ("layers", "h", "blocks") and b.isdigit():
            return int(b)
    return None


def select_max_tokens(n):
    """A step selector: record only calls whose first tensor argument has <= n rows (decode)."""
    def sel(args, kwargs):
        for x in list(args) + list(kwargs.values()):
            shape = getattr(x, "shape", None)
            if shape is not None and len(shape) >= 1:
                return int(shape[0]) <= n
        return True
    return sel


# vLLM internals read below ({module: [dotted names]}; a tuple = alternatives, newest API first, at least one
# must resolve). framework_reads.py collects every VLLM_READS* dict; tests/test_vllm_reads.py resolves them in the
# installed vLLM.
VLLM_READS_IR = {
    "vllm.ir.op": ["IrOp.registry", "_ENABLE_TORCH_WRAP"],
}


def framework_state():
    """Process-wide dispatch state that changes a layer's numerics without being part of the layer:
    vLLM's IR op priorities (which RMSNorm implementation runs) and its torch-wrap flag. They follow
    the server's compilation and CUDA-graph settings, so a rebuilt layer replays them from here."""
    try:
        from vllm.ir import op as ir_op
    except ImportError:
        return {}
    return {"ir_op_priority": {n: list(o.get_priority()) for n, o in ir_op.IrOp.registry.items()},
            "ir_torch_wrap": bool(ir_op._ENABLE_TORCH_WRAP)}


class BoundaryRecorder:
    def __init__(self, layer, *, boundaries=None, max_steps=4, select=None, extra=None,
                 byte_budget=None, case_byte_limit=None, name="", index=None, on_full=None, index_sets=None):
        self.on_full = on_full
        self.layer = layer
        self.names = list(boundaries) if boundaries is not None else [n for n, _ in layer.named_children()]
        mods = dict(layer.named_modules())
        missing = [n for n in self.names if n not in mods]
        if missing:
            raise KeyError(f"no submodule(s) {missing} in {type(layer).__name__}; have {sorted(mods)[:40]}")
        self.mods = {n: mods[n] for n in self.names}
        self.max_steps = int(max_steps)
        self.select = select
        self.extra = extra
        self.budget = _parse_bytes(byte_budget if byte_budget is not None
                                   else os.environ.get("CAPTURE_BYTE_BUDGET", "8GiB"), 8 << 30)
        self.case_limit = _parse_bytes(case_byte_limit if case_byte_limit is not None
                                       else os.environ.get("CAPTURE_CASE_BYTE_LIMIT", "2GiB"), 2 << 30)
        self.name = name or f"{type(layer).__module__}:{type(layer).__qualname__}"
        self.framework = framework_state()
        self.index = index if index is not None else layer_index(layer)
        self.steps, self.skipped = [], {}
        self.used = 0
        self._cur = None
        self._pending = {}
        self._handles = []
        self._lock = threading.Lock()
        # Constructor-supplied integer [rows, k] buffers (default: the ones ``install``'s __init__ wrapper
        # saw, plus the per-token scratch buffers the layer's submodules own): written index sets are
        # canonicalised after their writer, evidence in extra["index_sets"].
        owned = ()
        if index_sets is not None:
            cands = index_sets
        else:
            cands, owned = index_set_candidates(layer, (_CTOR.get(id(layer)) or {}).get("tensors"))
        self._iset = IndexSetTracker(layer, cands, owned=owned) if cands else None
        if self._iset is not None and not self._iset:
            self._iset = None

    # -- snapshot ---------------------------------------------------------
    def _snap(self, x, where):
        if isinstance(x, (list, tuple)):
            return type(x)(self._snap(v, f"{where}[{i}]") for i, v in enumerate(x))
        if isinstance(x, dict):
            return {k: self._snap(v, f"{where}.{k}") for k, v in x.items()}
        if hasattr(x, "detach") and hasattr(x, "element_size"):
            nbytes = x.numel() * x.element_size()
            if (self.case_limit and nbytes > self.case_limit) or (self.budget and self.used + nbytes > self.budget):
                desc = {"shape": list(x.shape), "dtype": str(x.dtype), "nbytes": nbytes}
                self.skipped[where] = desc
                return {"_skipped": desc}
            self.used += nbytes
            return x.detach().clone().cpu()
        if isinstance(x, (int, float, bool, str, type(None))):
            return x
        return {"_unrecorded": type(x).__name__}

    # -- hooks ------------------------------------------------------------
    def _pre(self, _mod, args, kwargs):
        with self._lock:
            if self._cur is not None or len(self.steps) >= self.max_steps:
                return
            if self.select is not None and not self.select(args, kwargs):
                return
            i = len(self.steps)
            self._cur = {"args": self._snap(list(args), f"step{i}.args"),
                         "kwargs": self._snap(dict(kwargs), f"step{i}.kwargs"),
                         "boundaries": {n: [] for n in self.names}}
            if self._iset is not None:
                self._iset.begin(args, kwargs)

    def _post(self, _mod, args, kwargs, out):
        with self._lock:
            if self._cur is None:
                return
            i = len(self.steps)
            ev = self._iset.end() if self._iset is not None else None
            self._cur["out"] = self._snap(out, f"step{i}.out")
            if self.extra is not None:
                self._cur["extra"] = self._snap(self.extra(self.layer, args, kwargs, out), f"step{i}.extra")
            for nm, e in (ev or {}).items():
                if isinstance(e, dict) and e.get("ids") is not None:
                    e["ids"] = self._snap(e["ids"], f"step{i}.extra.index_sets.{nm}.ids")   # byte budget
            if ev:
                ex = self._cur.get("extra")
                if isinstance(ex, dict):
                    ex["index_sets"] = ev
                else:
                    self._cur["extra"] = {"index_sets": ev}
            self.steps.append(self._cur)
            self._cur = None
            full = self.done
        if full and self.on_full is not None:
            self.on_full(self)

    def _sub_pre(self, name):
        # Inputs are taken before the call: in-place ops (vLLM's fused add + RMSNorm) overwrite them.
        def hook(_mod, args, kwargs):
            with self._lock:
                if self._cur is None:
                    return
                i, j = len(self.steps), len(self._cur["boundaries"][name])
                where = f"step{i}.{name}[{j}]"
                self._pending[name] = {"args": self._snap(list(args), where + ".args"),
                                       "kwargs": self._snap(dict(kwargs), where + ".kwargs")}
        return hook

    def _sub_post(self, name):
        def hook(_mod, args, kwargs, out):
            with self._lock:
                rec = self._pending.pop(name, None)
                if self._cur is None or rec is None:
                    return
                i, j = len(self.steps), len(self._cur["boundaries"][name])
                rec["out"] = self._snap(out, f"step{i}.{name}[{j}].out")
                self._cur["boundaries"][name].append(rec)
        return hook

    def install(self):
        if self._iset is not None:  # first: a writer's post-hook canonicalises before any boundary snapshot
            self._handles += self._iset.install()
        self._handles.append(self.layer.register_forward_pre_hook(self._pre, with_kwargs=True))
        self._handles.append(self.layer.register_forward_hook(self._post, with_kwargs=True))
        for n, m in self.mods.items():
            self._handles.append(m.register_forward_pre_hook(self._sub_pre(n), with_kwargs=True))
            self._handles.append(m.register_forward_hook(self._sub_post(n), with_kwargs=True))
        return self

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    @property
    def done(self):
        return len(self.steps) >= self.max_steps

    def payload(self):
        return {"layer": self.name, "layer_index": self.index, "boundaries": self.names,
                "steps": self.steps, "skipped": self.skipped, "framework": self.framework}

    def save(self, out_dir, rank=None):
        import torch
        r = _rank() if rank is None else int(rank)
        d = os.path.join(out_dir, "reference_io")
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, f"rank{r}.pt")
        tmp = f"{path}.tmp-{os.getpid()}"
        torch.save(self.payload(), tmp)
        os.replace(tmp, path)
        with open(os.path.join(d, f"rank{r}.json"), "w") as fh:
            json.dump(summarize(self.payload()), fh, indent=1)
        return path


# ---------------------------------------------------------------------------
# Unordered index sets (constructor-supplied integer buffers a submodule fills with a SET of indices)
# ---------------------------------------------------------------------------
# Some kernels write the same set of indices in a run-dependent order (a parallel top-k). A consumer that
# accumulates in index order then gives a run-dependent result, and an oracle captured from one run is one
# random ordering. The rule: a constructor-supplied integer [rows, k] buffer that a submodule of the layer
# writes with set-like rows (non-negative entries distinct, padding -1) is an unordered index set; right
# after the module that writes it, its rows [:n] (n = the layer call's tokens) are put in one canonical
# order, the same way in the capture (``IndexSetTracker``, evidence in ``extra["index_sets"]``) and in
# every replay leg (cases_vllm.LayerEnv, from ``index_set_declaration``). Found from the capture alone.
# Per step the capture also keeps the canonical rows the consumers read (``ids``, [n, k], int, -1 =
# unused): the native SELECTION, which a float64 reference cannot always reproduce (NaN-scored or tied
# keys) and may adopt (``ref_stage_lib.topk_ties(native_ids=...)``). Only the set matters, never the order.

INDEX_SET_RULE = "sorted_rows_negative_last"


def canonical_index_rows_(buf, n):
    """Rows ``buf[:n]`` of an integer rank-2 tensor sorted ascending over their non-negative entries, every
    negative entry (padding) moved to the end as -1; in place, returns ``buf``. Sync-free (no ``.item()``,
    no tensor truth value): safe inside a CUDA-graph capture. The identity on rows already canonical, e.g.
    ``[0, 1, ..., m-1, -1, ..., -1]``."""
    import torch
    n = min(int(n), int(buf.shape[0]))
    if n <= 0:
        return buf
    rows = buf[:n]
    big = torch.iinfo(rows.dtype).max
    s = torch.where(rows < 0, big, rows).sort(dim=-1).values
    rows.copy_(torch.where(s == big, -1, s))
    return buf


def index_rows_set_like(rows):
    """True when every row of the (host) integer tensor ``rows`` is a set: non-negative entries distinct,
    negative entries all -1, no entry at the dtype's max (the canonical form's padding key). Canonicalising
    such rows keeps every row's multiset of values."""
    import torch
    if rows.numel() == 0:
        return True
    big = torch.iinfo(rows.dtype).max
    neg = rows < 0
    if bool((neg & (rows != -1)).any()) or bool((rows == big).any()):
        return False
    s = torch.where(neg, big, rows).sort(dim=-1).values
    return not bool(((s[..., 1:] == s[..., :-1]) & (s[..., 1:] != big)).any())


def is_index_buffer(t):
    """A candidate for an index set: an integer (not bool) rank-2 tensor."""
    import torch
    return (torch.is_tensor(t) and t.dim() == 2 and t.dtype != torch.bool
            and not t.dtype.is_floating_point and not t.dtype.is_complex)


def _same_storage(a, b):
    try:
        return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr() and a.device == b.device
    except Exception:
        return a is b


def buffer_holders(layer, buf):
    """Names of the submodules of ``layer`` (nested, the layer itself excluded) holding a tensor attribute
    or buffer that shares ``buf``'s storage."""
    import torch
    out = []
    for name, m in layer.named_modules():
        if not name:
            continue
        vals = list(vars(m).values()) + list(getattr(m, "_buffers", {}).values())
        if any(torch.is_tensor(v) and _same_storage(v, buf) for v in vals):
            out.append(name)
    return out


def owned_index_buffers(layer):
    """{"<module path>.<buffer name>": tensor} of the integer rank-2 buffers the submodules of ``layer``
    (nested, the layer itself excluded) register themselves as non-persistent: per-token scratch such as
    vLLM QSA's ``self_attn.topk_indices_buffer``, which a child module fills through a view passed to its
    forward. Whether one is an index set is decided by the capture, as for the constructor-supplied ones."""
    out = {}
    for path, m in layer.named_modules():
        if not path:
            continue
        nonpersistent = getattr(m, "_non_persistent_buffers_set", ())
        for b, t in getattr(m, "_buffers", {}).items():
            if b in nonpersistent and is_index_buffer(t):
                out[f"{path}.{b}"] = t
    return out


def index_set_candidates(layer, ctor_tensors=None):
    """(candidates, owned names): the constructor-supplied integer rank-2 tensors (``ctor_tensors``) plus
    :func:`owned_index_buffers` sharing no storage with an earlier candidate (a buffer the parent supplies
    and a submodule also holds keeps its constructor name)."""
    cands = {k: v for k, v in (ctor_tensors or {}).items() if is_index_buffer(v)}
    owned = set()
    for k, v in owned_index_buffers(layer).items():
        if not any(_same_storage(v, c) for c in cands.values()):
            cands[k] = v
            owned.add(k)
    return cands, owned


def _shares_storage(x, buf):
    """True when ``x`` (a tensor, or list / tuple / dict nesting them) holds a tensor sharing ``buf``'s storage.
    Host-only: no sync, no copy."""
    import torch
    if torch.is_tensor(x):
        return _same_storage(x, buf)
    if isinstance(x, (list, tuple)):
        return any(_shares_storage(v, buf) for v in x)
    if isinstance(x, dict):
        return any(_shares_storage(v, buf) for v in x.values())
    return False


# The per-platform forward methods of a dispatching module (vLLM's ``CustomOp``: ``forward`` calls the one
# chosen at construction). A parent may call one of them directly (``self.op.forward_hip(...)``), which
# bypasses ``nn.Module`` hooks; :func:`hook_direct_forwards` gives such a call the same pre / post events.
DIRECT_FORWARDS = ("forward_native", "forward_cuda", "forward_hip", "forward_xpu", "forward_cpu", "forward_tpu",
                   "forward_oot")


class _DirectForwardHandle:
    """Removes the instance-level wrappers :func:`hook_direct_forwards` installed (``.remove()``, like a hook
    handle)."""

    def __init__(self, mod, names):
        self.mod, self.names = mod, list(names)

    def remove(self):
        d = vars(self.mod)
        for n in self.names:
            d.pop(n, None)
        self.names = []


def hook_direct_forwards(mod, pre=None, post=None):
    """Wrap, on the instance ``mod``, every :data:`DIRECT_FORWARDS` method its class defines (other than
    ``forward`` itself) so that a DIRECT call runs ``pre(mod, args, kwargs)`` before and ``post(mod, args,
    kwargs, out)`` after it, the signatures of ``register_forward_pre_hook`` / ``register_forward_hook`` with
    ``with_kwargs=True``. A call through ``mod(...)`` is not affected: the dispatcher bound its method at
    construction (vLLM ``CustomOp._forward_method``), so it fires the module hooks only. Returns a handle with
    ``.remove()`` (None when the class defines none of them)."""
    cls = type(mod)
    names = [n for n in DIRECT_FORWARDS if callable(getattr(cls, n, None)) and n not in vars(mod)]
    if not names:
        return None
    for n in names:
        orig = getattr(mod, n)

        def wrapper(*args, _orig=orig, **kwargs):
            if pre is not None:
                pre(mod, args, kwargs)
            out = _orig(*args, **kwargs)
            if post is not None:
                post(mod, args, kwargs, out)
            return out

        setattr(mod, n, wrapper)
    return _DirectForwardHandle(mod, names)


def call_num_tokens(args, kwargs):
    """Tokens of one layer call: the first tensor argument's leading dim (None without one)."""
    for x in list(args) + list(kwargs.values()):
        shape = getattr(x, "shape", None)
        if shape is not None and len(shape) >= 1:
            return int(shape[0])
    return None


class IndexSetTracker:
    """Capture side of the index-set rule, for one layer's constructor-supplied integer rank-2 buffers.

    Hooks every holder (``buffer_holders``) of each candidate. Between ``begin(args, kwargs)`` and ``end()``
    (one recorded layer call; the recorder drives both) it compares the buffer's rows [:n] at every hook
    event with the state seen at the previous one and attributes a change to the innermost holder open at
    that moment (none open: ``unattributed``). After a holder that wrote: rows set-like -> canonicalised
    (``canonical_index_rows_``); otherwise left as written. Nothing is read or written outside a recorded
    call, and a buffer the holder did not write is never touched (in a server it is shared by all layers).
    Host syncs here are fine (eager capture), bounded to rows [:n].

    Every other submodule is an argument holder of a candidate in a call that passes it a tensor sharing the
    candidate's storage (a view, possibly nested in a list / tuple / dict): opened like a holder for that call,
    so a child filling its parent's buffer through an argument is the innermost writer (host-only check, no
    sync, when nothing matches). ``owned``: names of candidates (``index_set_candidates``) taking part only in
    calls of at most as many tokens as they have rows."""

    def __init__(self, layer, candidates, owned=()):
        self.layer = layer
        self.bufs = {k: v for k, v in (candidates or {}).items() if is_index_buffer(v)}
        self.owned = set(owned) & set(self.bufs)
        self.holders = {k: buffer_holders(layer, v) for k, v in self.bufs.items()}
        self.active = False
        self.n = 0
        self._live = set()
        self._last, self._stack, self._ev = {}, {}, {}

    def __bool__(self):
        return bool(self.bufs)

    def _rows(self, name):
        import torch
        b = self.bufs[name]
        if b.is_cuda:
            torch.cuda.synchronize(b.device)
        return b[: self.n].detach().to("cpu", copy=True)

    def _observe(self, name):
        """Attribute a change since the last observation to the innermost open holder."""
        cur = self._rows(name)
        if not self.n or bool(torch_equal(cur, self._last[name])):
            return
        self._last[name] = cur
        st = self._stack[name]
        if st:
            st[-1][1] = True
        else:
            self._ev[name]["unattributed"] = True
            self._ev[name]["written"] = True

    def begin(self, args, kwargs):
        if not self.bufs:
            return
        n = call_num_tokens(args, kwargs)
        n = n if n is not None else 1
        self._live = {k for k, b in self.bufs.items() if k not in self.owned or int(b.shape[0]) >= n}
        if not self._live:
            return
        rows = {int(self.bufs[k].shape[0]) for k in self._live}
        self.n = max(0, min(n, min(rows)))
        self.active = True
        for name, b in self.bufs.items():
            if name not in self._live:
                continue
            self._stack[name] = []
            self._last[name] = self._rows(name)
            self._ev[name] = {"holders": [], "written": False, "set_like": None, "was_canonical": None,
                              "rows": self.n, "width": int(b.shape[1])}

    def end(self):
        """Evidence of the call: {buffer name: {holders (writer modules), written, set_like, was_canonical,
        rows, width[, unattributed][, ids]}}; {} without candidates. ``ids``: only for a buffer written
        set-like in this call, the canonical rows [:n] right after its (last) writer as a CPU tensor of the
        buffer's dtype [n, width] -- the native selection the consumers read (per-step data: the declaration
        and the consistency checks ignore it)."""
        if not self.active:
            return {}
        for name in self.bufs:
            if name in self._live:
                self._observe(name)
        self.active = False
        ev, self._ev = self._ev, {}
        for e in ev.values():
            e["holders"] = sorted(set(e["holders"]))
            if e.get("set_like") is not True:
                e.pop("ids", None)
        return ev

    def _pre(self, mod_name, names, arg_names=()):
        def hook(_mod, args, kwargs):
            if not self.active:
                return
            for name in names:
                if name not in self._live:
                    continue
                self._observe(name)
                self._stack[name].append([mod_name, False])
            for name in arg_names:
                if name not in self._live or not _shares_storage((args, kwargs), self.bufs[name]):
                    continue
                self._observe(name)
                self._stack[name].append([mod_name, False])
        return hook

    def _post(self, mod_name, names, arg_names=()):
        def hook(_mod, _args, _kwargs, _out):
            if not self.active:
                return
            for name in names:
                if name not in self._live:
                    continue
                self._observe(name)
                self._close(name, mod_name)
            for name in arg_names:
                if name not in self._live:
                    continue
                st = self._stack[name]
                if not st or st[-1][0] != mod_name:
                    continue
                self._observe(name)
                self._close(name, mod_name)
        return hook

    def _close(self, name, mod_name):
        st = self._stack[name]
        if not st or st[-1][0] != mod_name:
            return
        _, wrote = st.pop()
        if not wrote:
            return
        rows = self._last[name]
        e = self._ev[name]
        e["written"] = True
        e["holders"].append(mod_name)
        like = index_rows_set_like(rows)
        canon = like and bool(torch_equal(canonical_index_rows_(rows.clone(), self.n), rows))
        e["set_like"] = like if e["set_like"] is None else (e["set_like"] and like)
        if like:
            e["was_canonical"] = canon if e["was_canonical"] is None else (e["was_canonical"] and canon)
            if not canon:
                canonical_index_rows_(self.bufs[name], self.n)
                self._last[name] = self._rows(name)
            # the rows the consumers read (canonical): the native selection, for the Contract
            e["ids"] = self._last[name].clone()
        else:
            e.pop("ids", None)

    def install(self):
        """Register the holder and argument-holder hooks; returns the handles."""
        handles = []
        for h, m in self.layer.named_modules():
            if not h:
                continue
            names = [k for k in self.bufs if h in self.holders[k]]
            arg_names = [k for k in self.bufs if h not in self.holders[k]]
            if not names and not arg_names:
                continue
            handles.append(m.register_forward_pre_hook(self._pre(h, names, arg_names), with_kwargs=True))
            handles.append(m.register_forward_hook(self._post(h, names, arg_names), with_kwargs=True))
            # a module whose per-platform forward its parent calls directly (bypassing the hooks above)
            direct = hook_direct_forwards(m, self._pre(h, names, arg_names), self._post(h, names, arg_names))
            if direct is not None:
                handles.append(direct)
        return handles


def torch_equal(a, b):
    import torch
    return a.shape == b.shape and torch.equal(a, b)


def _index_set_steps(x):
    if isinstance(x, dict):
        return x.get("steps") or []
    return list(x or [])


def index_set_evidence(steps_or_ref):
    """[(step index, extra["index_sets"])] of the steps that carry index-set evidence."""
    out = []
    for i, s in enumerate(_index_set_steps(steps_or_ref)):
        ev = (s.get("extra") or {}).get("index_sets") if isinstance(s, dict) else None
        if isinstance(ev, dict):
            out.append((i, ev))
    return out


def index_set_declaration(steps_or_ref):
    """The index sets a capture canonicalised: {buffer name: {"rule": INDEX_SET_RULE, "writers": [module
    names], "width": k}} for every buffer written by a hookable submodule in at least one recorded step and
    set-like in every step it was written in. {} when the capture carries no such evidence (a layer
    without constructor-supplied integer buffers, or one nobody writes)."""
    acc = {}
    for _, ev in index_set_evidence(steps_or_ref):
        for name, e in ev.items():
            if not isinstance(e, dict):
                continue
            a = acc.setdefault(name, {"writers": set(), "ok": True, "width": e.get("width")})
            if e.get("written"):
                a["writers"].update(h for h in e.get("holders") or [] if h)
                if e.get("set_like") is not True:
                    a["ok"] = False
    return {name: {"rule": INDEX_SET_RULE, "writers": sorted(a["writers"]), "width": a["width"]}
            for name, a in sorted(acc.items()) if a["ok"] and a["writers"]}


def _index_ids_problem(e):
    """Why the per-step ``ids`` of one buffer's evidence are unusable (None when absent, skipped by the
    byte budget, or fine): only on a set-like write, shape [rows, width], canonical set-like rows."""
    import torch
    ids = e.get("ids")
    if ids is None or not torch.is_tensor(ids):
        return None
    if not (e.get("written") and e.get("set_like") is True):
        return "present although the buffer was not written as an index set"
    if list(ids.shape) != [e.get("rows"), e.get("width")]:
        return f"shape {list(ids.shape)} != [rows, width] {[e.get('rows'), e.get('width')]}"
    if not index_rows_set_like(ids) or not bool(torch_equal(canonical_index_rows_(ids.clone(), ids.shape[0]), ids)):
        return "not in the canonical set form (sorted, -1 last)"
    return None


def index_rows(extra, name):
    """The native selection a capture recorded for index-set buffer ``name`` in one step:
    ``extra["index_sets"][name]["ids"]`` ([n, width] int, canonical, -1 = unused), or None (no
    index sets, buffer not written as a set in this step, an older capture, or skipped by the byte
    budget)."""
    import torch
    e = ((extra or {}).get("index_sets") or {}).get(name) if isinstance(extra, dict) else None
    ids = e.get("ids") if isinstance(e, dict) else None
    return ids if torch.is_tensor(ids) else None


def index_set_problems(refs):
    """Consistency of the index-set evidence of a capture: ``refs`` = the per-rank payloads (or step lists).
    Returns (errors, notes, declaration of the first rank). Errors: some steps carry evidence and others
    not, or other buffer names; a buffer canonicalised in some step but not declared (written but not
    set-like elsewhere, so the replay would not canonicalise it); ranks whose declarations differ. Notes:
    a buffer written but not set-like (left in captured order), a write outside any holder module."""
    errors, notes, decls = [], [], []
    for r, ref in enumerate(refs):
        steps = _index_set_steps(ref)
        ev = index_set_evidence(steps)
        decl = index_set_declaration(steps)
        decls.append(decl)
        if not ev:
            continue
        if len(ev) != len(steps):
            have = {i for i, _ in ev}
            errors.append(f"rank{r}: index-set evidence in steps {sorted(have)} but not in "
                          f"{[i for i in range(len(steps)) if i not in have]}")
        names0 = sorted(ev[0][1])
        for i, e in ev:
            if sorted(e) != names0:
                errors.append(f"rank{r} step {i}: index-set buffers {sorted(e)} != step {ev[0][0]}'s {names0}")
        for name in names0:
            canon_steps = [i for i, e in ev if (e.get(name) or {}).get("written")
                           and (e.get(name) or {}).get("set_like") is True]
            for i, e in ev:
                x = e.get(name) or {}
                if x.get("written") and x.get("set_like") is not True:
                    notes.append(f"rank{r} step {i}: buffer {name!r} written by {x.get('holders')} is not an "
                                 "index set (duplicate or non -1 negative entries): left in captured order")
                if x.get("unattributed"):
                    notes.append(f"rank{r} step {i}: buffer {name!r} written outside every module holding it "
                                 "(no hookable writer for that write)")
                bad = _index_ids_problem(x)
                if bad:
                    errors.append(f"rank{r} step {i}: buffer {name!r} recorded ids {bad}")
            if canon_steps and name not in decl:
                errors.append(f"rank{r}: buffer {name!r} canonicalised as an index set in steps {canon_steps} "
                              "but not declared (written but not set-like in another step): the replay would "
                              "not canonicalise it")
    for r, d in enumerate(decls[1:], 1):
        if d != decls[0]:
            errors.append(f"rank{r}: index-set declaration {d} != rank0's {decls[0]}")
    return errors, notes, (decls[0] if decls else {})


# ---------------------------------------------------------------------------
# Live-server installer
# ---------------------------------------------------------------------------

class _AfterImport(importlib.abc.MetaPathFinder):
    """Run ``fn(module)`` right after ``name`` is first executed."""

    def __init__(self, name, fn):
        self.name, self.fn = name, fn

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self.name:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return spec
        loader, fn = spec.loader, self.fn

        class _Wrapped(importlib.abc.Loader):
            def create_module(self, s):
                return loader.create_module(s)

            def exec_module(self, module):
                loader.exec_module(module)
                fn(module)

        spec.loader = _Wrapped()
        sys.meta_path.remove(self)
        return spec


def after_import(name, fn):
    if name in sys.modules:
        fn(sys.modules[name])
    else:
        sys.meta_path.insert(0, _AfterImport(name, fn))


_RECORDERS = []


# ---------------------------------------------------------------------------
# KV window (vLLM) and layer weights
# ---------------------------------------------------------------------------

# vLLM internals read below (see VLLM_READS_IR): the forward context / config registry of KV-cache layers.
VLLM_READS_CONTEXT = {
    "vllm.forward_context": ["get_forward_context", "is_forward_context_available", "ForwardContext.no_compile_layers",
                             "ForwardContext.attn_metadata"],
    "vllm.config": ["get_current_vllm_config", "get_current_vllm_config_or_none", "VllmConfig.compilation_config",
                    "CompilationConfig.static_forward_context", "VllmConfig.cache_config", "CacheConfig.block_size"],
}


def _registry():
    """vLLM's {name: module} registry of attention / KV-cache layers (``static_forward_context``): the
    forward context's ``no_compile_layers`` inside a forward, else the current config's; None outside vLLM."""
    try:
        from vllm.forward_context import get_forward_context, is_forward_context_available
        if is_forward_context_available():
            return getattr(get_forward_context(), "no_compile_layers", None)
    except Exception:
        pass
    cfg = _vllm_config_or_none()
    return getattr(getattr(cfg, "compilation_config", None), "static_forward_context", None)


def _vllm_config_or_none():
    try:
        from vllm.config import get_current_vllm_config_or_none
        return get_current_vllm_config_or_none()
    except Exception:
        return None


def _kv_tensor(kvc):
    # GLM-5.3: a Mamba-style state cache (``MambaBase.bind_kv_cache`` unpacks the raw [B, 1, 1, C]
    # int8 page view into a tuple of per-state views) is bound by ``cases_vllm.bind_cache`` as a ``StateTuple``
    # holding that raw page view: the raw pages are the cache's paged tensor (one block = one sequence's states).
    raw = getattr(kvc, "_mk_raw", None)
    if raw is not None:
        return raw
    if isinstance(kvc, (list, tuple)):
        kvc = kvc[0] if kvc else None  # one per virtual engine
    return kvc


def _allocated(kvc):
    kvc = _kv_tensor(kvc)
    try:
        return kvc.numel() > 0
    except Exception:
        return False


def state_layout(states):
    """== mk_runtime.guard.state_layout: ``[{dtype, shape (past dim 0), offset (bytes from the first state's page
    start), bytes}]`` of a state module's per-state views (``MambaBase.bind_kv_cache``'s tuple); None when they are
    not a tuple of tensors."""
    try:
        views = list(states)
        base = int(views[0].data_ptr())
        out = []
        for v in views:
            n = 1
            for x in list(v.shape)[1:]:
                n *= int(x)
            out.append({"dtype": str(v.dtype), "shape": [int(x) for x in list(v.shape)[1:]],
                        "offset": int(v.data_ptr()) - base, "bytes": n * int(v.element_size())})
        return out
    except Exception:  # noqa: BLE001 -- not a tuple of tensors: no record
        return None


def is_state_cache_module(m):
    """GLM-5.3: a Mamba-style module (``MambaBase``: ``get_state_shape`` + ``bind_kv_cache``) whose
    cache is a tuple of state tensors unpacked from one raw page per block. It is a KV cache of the layer (its pages
    are the per-sequence states), handled through the raw page view ``cases_vllm.bind_cache`` keeps."""
    return (callable(getattr(m, "get_state_shape", None)) and callable(getattr(m, "bind_kv_cache", None))
            and isinstance(getattr(m, "kv_cache", ()), (list, tuple)))


def kv_cache_layers(layer, registry=None, names=None, keep_empty=False):
    """``[(cache_name, path, module)]`` of the layer's KV-cache modules, in module-tree order.

    vLLM registers every attention / KV-cache module in ``static_forward_context`` under the name its
    KV-cache spec, attention metadata and forward context use: ``Attention.layer_name``, or the module's
    prefix for cache modules without one. So the registry, not a ``layer_name`` attribute, names a
    cache. A registered module counts when its ``kv_cache`` is a paged tensor (a tuple of state tensors,
    e.g. a Mamba-style layer, does not). Without a registry hit: the submodules with ``kv_cache`` + a
    ``layer_name`` string, as before. ``names``: keep the caches with these names (the ones with a
    KV-cache spec, when the layer is rebuilt); else, when some caches are allocated (a live server),
    keep those (a registered module whose cache stays empty has no spec) unless ``keep_empty``."""
    reg = registry if registry is not None else _registry()
    keys = {id(m): k for k, m in (reg or {}).items()}
    found = [(keys[id(m)], p, m) for p, m in layer.named_modules()
             if id(m) in keys and (hasattr(getattr(m, "kv_cache", None), "dim") or is_state_cache_module(m))]
    if not found:
        found = [(m.layer_name, p, m) for p, m in layer.named_modules()
                 if hasattr(m, "kv_cache") and isinstance(getattr(m, "layer_name", None), str)]
    if names is not None:
        names = set(names)
        return [f for f in found if f[0] in names]
    if keep_empty:
        return found
    live = [f for f in found if _allocated(getattr(f[2], "kv_cache", None))]
    return live or found


def find_kv_cache(layer, registry=None, names=None):
    """``(cache_name, path, module)`` of the layer's one KV cache, ``(None, None, None)`` without one.
    ValueError when the layer has several: their capture is ``kv_window_extra``'s ``kv_caches``, a
    single-cache caller (replay, the skip_kv_write control) does not cover them yet (T6b)."""
    found = kv_cache_layers(layer, registry, names)
    if len(found) > 1:
        raise ValueError(f"layer has {len(found)} KV caches {[f[0] for f in found]}: this caller handles one "
                         "KV cache per layer (multi-cache replay is not implemented yet)")
    return found[0] if found else (None, None, None)


def find_attention(layer, registry=None, names=None):
    """(path, module) of the layer's KV-cache module (``find_kv_cache``; its name is the registry's)."""
    _, path, m = find_kv_cache(layer, registry, names)
    return path, m


def _window_of(attn):
    for obj in (attn, getattr(attn, "impl", None)):
        w = getattr(obj, "sliding_window", None)
        if w is None:
            w = getattr(obj, "window_size", None)
        if isinstance(w, (tuple, list)) and w and max(w) > 0:
            return int(max(w)) + 1  # flash-attn style (left, right) = (window - 1, 0)
        if isinstance(w, int) and not isinstance(w, bool) and w > 0:
            return w
    return None


def _block_size(kvc, attn):
    """Tokens per KV block of THIS layer's cache, read from its layout: ``[nb, 2|h, bs, ...]`` or
    ``[2, nb, bs, ...]`` -> dim 2, MLA ``[nb, bs, d]`` -> dim 1. Not ``cache_config.block_size``:
    a hybrid model gives each KV-cache group its own block size (e.g. 16 for sliding-window layers
    and 32 for full-attention ones). Single-cache (legacy) record only; see ``cache_geometry``."""
    env = os.environ.get("MK_CAPTURE_KV_BLOCK_SIZE", "")
    if env:
        return int(env)
    if kvc.dim() == 3:
        return int(kvc.shape[1])
    if kvc.dim() >= 4:
        return int(kvc.shape[2])
    from vllm.config import get_current_vllm_config
    return int(get_current_vllm_config().cache_config.block_size)


def _state_block_size(attn):
    """Tokens per block of a Mamba-style state cache = its spec's block size (the cache_config's
    mamba_block_size: max_model_len without prefix caching, the attention block size with it)."""
    env = os.environ.get("MK_CAPTURE_KV_BLOCK_SIZE", "")
    if env:
        return int(env)
    from vllm.config import get_current_vllm_config
    cfg = get_current_vllm_config()
    try:
        return int(attn.get_kv_cache_config(cfg).spec.block_size)
    except Exception:
        return int(cfg.cache_config.mamba_block_size)


def _block_dim(kvc):
    env = os.environ.get("MK_CAPTURE_KV_BLOCK_DIM", "")
    if env:
        return int(env)
    return 1 if kvc.dim() == 5 and kvc.shape[0] == 2 else 0  # [2, nb, ...] vs [nb, ...]


def _plain(v):
    """A JSON / torch.save friendly scalar: ints stay, integral Fractions become ints, dtypes strings."""
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    try:
        from fractions import Fraction
        if isinstance(v, Fraction):
            return int(v) if v.denominator == 1 else str(v)
    except Exception:
        pass
    return str(v)


SPEC_FIELDS = ("block_size", "tokens_per_state", "sliding_window", "dtype", "cache_dtype_str",
               "page_size_bytes", "num_kv_heads", "head_size")


def spec_summary(spec):
    """{cls, block_size, tokens_per_state, sliding_window, dtype, cache_dtype_str, page_size_bytes, ...} of
    a vLLM KVCacheSpec (fields it lacks or cannot compute are left out); None for None."""
    if spec is None:
        return None
    out = {"cls": type(spec).__name__}
    for f in SPEC_FIELDS:
        try:
            v = getattr(spec, f)
        except Exception:
            continue
        if v is not None:
            out[f] = _plain(v)
    return out


def kv_specs(layer, vllm_config):
    """{cache_name: spec_summary | None | {"_error"}} of the layer's KV-cache modules, as vLLM's
    ``attn_utils`` computes them (``module_kv_spec``: the module's spec, then the backend's customisation).
    Failures are recorded per cache, never raised."""
    reg = getattr(getattr(vllm_config, "compilation_config", None), "static_forward_context", None)
    out = {}
    for key, _path, m in kv_cache_layers(layer, reg or {}, keep_empty=True):
        try:
            spec, cfg = module_kv_spec(m, vllm_config, key)
        except Exception as exc:
            out[key] = {"_error": f"get_kv_cache_spec: {exc!r}"}
            continue
        out[key] = spec_summary(spec)
        w = manager_sliding_window(cfg)
        if out[key] is not None and w and "sliding_window" not in out[key]:
            out[key]["sliding_window"] = w      # a vLLM with layer configs keeps the window in the manager's policy
    return out


# -- vLLM KV-cache API compatibility -----------------------------------------------------------------------
# vLLM (upstream 43c1db8c9, RFC #42449 part 2) describes a layer's KV cache by a ``KVCacheLayerConfig`` instead of a
# bare ``KVCacheSpec``. The code that knows both APIs lives in the vLLM shim ``fw_vllm.py`` (vendored next to this
# file, loaded by path; fw_port B): each branch there is decided by a capability (``fw_vllm.CAPS``: attributes /
# signatures of the installed vLLM, never a version string). The names below are one-line delegations, so cases_vllm,
# prefix_live, generated cases.py files and the tests keep calling ``layer_capture.<name>``.

# The KV-cache API the shim reads (VLLM_READS_IR explains the format). Each tuple lists the API this
# tree accepts, newest first; the LAST alternative is the one the code read before the 43c1db8c9 shims (8dabd1e6):
# ``framework_reads.oldest`` collapses the tuples to it. A new-API-only name is paired with the old API it replaces
# (``..., "vllm.v1.worker.gpu.attn_utils:get_kv_cache_spec"``): it must exist wherever the layer-config branch runs.
# A tuple ending in None is an optional probe: the helper degrades to the older behaviour without it.
VLLM_READS_KV = {
    "vllm.v1.worker.gpu.attn_utils": [("get_kv_cache_layer_configs", "get_kv_cache_spec")],
    "vllm.v1.worker.utils": [("customize_layer_config", "customize_attention_spec",
                              "vllm.v1.worker.gpu.attn_utils:customize_attention_spec"),
                             # module_kv_spec on a layer config: customize_layer_config(backend, cfg, layer_name)
                             ("customize_layer_config(layer_config, layer_name)",
                              "vllm.v1.worker.gpu.attn_utils:get_kv_cache_spec"),
                             # _customize_attention_spec (bare-spec branch only): passes layer_name when accepted
                             ("customize_attention_spec(layer_name)",
                              "vllm.v1.worker.gpu.attn_utils:customize_attention_spec(layer_name)",
                              "vllm.v1.worker.gpu.attn_utils:customize_attention_spec(spec)", None),
                             # create_group_builders: kv_cache_group= only where accepted
                             ("AttentionGroup.create_metadata_builders(kv_cache_group)",
                              "AttentionGroup.create_metadata_builders")],
    "vllm.model_executor.layers.attention": ["Attention.get_attn_backend",
                                             ("Attention.get_kv_cache_config", "Attention.get_kv_cache_spec")],
    "vllm.v1.kv_cache_interface": ["AttentionSpec", ("KVCacheGroup.kv_cache_specs", "KVCacheGroupSpec.kv_cache_spec"),
                                   # vllm_kv_layer_configs / module_kv_spec / manager_sliding_window /
                                   # kv_uses_slot_mapping read a layer config
                                   ("KVCacheLayerConfig.spec", "vllm.v1.worker.gpu.attn_utils:get_kv_cache_spec"),
                                   ("KVCacheLayerConfig.manager_config",
                                    "vllm.v1.worker.gpu.attn_utils:get_kv_cache_spec"),
                                   ("ManagerConfig.manager_cls", "vllm.v1.worker.gpu.attn_utils:get_kv_cache_spec"),
                                   ("ManagerConfig.params", "vllm.v1.worker.gpu.attn_utils:get_kv_cache_spec"),
                                   # one_layer_kv_group (the builders' kv_cache_group on the layer-config API)
                                   ("KVCacheGroup.from_layers", "vllm.v1.worker.gpu.attn_utils:get_kv_cache_spec"),
                                   # kv_group_specs on the old API: a UniformTypeKVCacheSpecs group spec, per layer
                                   ("UniformTypeKVCacheSpecs.kv_cache_specs", None),
                                   # kv_served_uses_slot_mapping: the group's flag where groups carry one
                                   ("KVCacheGroup.uses_slot_mapping", None),
                                   # kv_uses_slot_mapping: getattr(spec, "uses_slot_mapping", True)
                                   ("AttentionSpec.uses_slot_mapping", None)],
    "vllm.v1.core.single_type_kv_cache_manager": [
        # kv_uses_slot_mapping: the manager's flag; manager_sliding_window: the window in the manager's params
        ("SingleTypeKVCacheManager.uses_slot_mapping", "vllm.v1.worker.gpu.attn_utils:get_kv_cache_spec"),
        ("SlidingWindowManager.Params.sliding_window", "vllm.v1.worker.gpu.attn_utils:get_kv_cache_spec")],
    "vllm.v1.core.kv_cache_planning": [("get_global_kv_cache_groups(layer_configs)",
                                        "get_global_kv_cache_groups(kv_cache_specs)")],
    "vllm.v1.attention.backends.utils": ["get_supported_kv_cache_layouts",
                                         ("resolve_kv_cache_layout(layer_configs)",
                                          "resolve_kv_cache_layout(kv_cache_specs)")],
    "vllm.config": ["CacheConfig.kv_cache_layout", "CacheConfig.get_resolved_kv_cache_layout"],
}


_SHIMS = {}


def _sibling(name):
    """``<name>.py`` next to this file, by path, once (tasks vendor flat files; ``ut_contract.load_sibling``)."""
    if "ut_contract" not in _SHIMS:
        path = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ut_contract.py"))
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
        _SHIMS["ut_contract"] = uc
    if name not in _SHIMS:
        _SHIMS[name] = _SHIMS["ut_contract"].load_sibling(name, __file__)
    return _SHIMS[name]


def _fw_vllm():
    return _sibling("fw_vllm")


def _vllm_mod(name):
    """``importlib.import_module(name)`` (honours a module a test placed in ``sys.modules``)."""
    return importlib.import_module(name)


def _accepts(fn, name):
    """Whether callable ``fn`` takes a parameter ``name`` (or ``**kwargs``) (``fw_vllm._accepts``)."""
    return _fw_vllm()._accepts(fn, name)


def vllm_kv_layer_configs(vllm_config):
    """``fw_vllm.vllm_kv_layer_configs`` (cap ``kv_api``)."""
    return _fw_vllm().vllm_kv_layer_configs(vllm_config)


def module_kv_spec(module, vllm_config, layer_name=None):
    """``fw_vllm.module_kv_spec`` (caps ``module_kv`` / ``customize_config`` / ``customize_spec``)."""
    return _fw_vllm().module_kv_spec(module, vllm_config, layer_name)


def _customize_attention_spec(backend, spec, layer_name):
    return _fw_vllm()._customize_attention_spec(backend, spec, layer_name)


def kv_group_specs(group):
    """``fw_vllm.kv_group_specs`` (cap ``group_specs``)."""
    return _fw_vllm().kv_group_specs(group)


def vllm_served_kv(vllm_config, specs, configs=None):
    """``fw_vllm.vllm_served_kv`` (cap ``global_groups_arg``)."""
    return _fw_vllm().vllm_served_kv(vllm_config, specs, configs)


def vllm_resolve_kv_layout(vllm_config, backends, specs, configs=None):
    """``fw_vllm.vllm_resolve_kv_layout`` (cap ``resolve_layout_arg``)."""
    return _fw_vllm().vllm_resolve_kv_layout(vllm_config, backends, specs, configs)


def manager_sliding_window(layer_config):
    """``fw_vllm.manager_sliding_window``."""
    return _fw_vllm().manager_sliding_window(layer_config)


def kv_uses_slot_mapping(spec, layer_config=None):
    """``fw_vllm.kv_uses_slot_mapping``."""
    return _fw_vllm().kv_uses_slot_mapping(spec, layer_config)


def kv_served_uses_slot_mapping(spec, layer_config=None, group=None):
    """``fw_vllm.kv_served_uses_slot_mapping``."""
    return _fw_vllm().kv_served_uses_slot_mapping(spec, layer_config, group)


def one_layer_kv_group(name, layer_config):
    """``fw_vllm.one_layer_kv_group`` (cap ``group_from_layers``)."""
    return _fw_vllm().one_layer_kv_group(name, layer_config)


def create_group_builders(group, vllm_config, device, kernel_block_size=None, kv_cache_group=None):
    """``fw_vllm.create_group_builders`` (cap ``builders_take_group``)."""
    return _fw_vllm().create_group_builders(group, vllm_config, device, kernel_block_size, kv_cache_group)


def is_qsa_ring(module):
    cls = type(module)
    return (cls.__module__, cls.__name__) == (
        "vllm.models.qwen4_exp.common.qsa_indexer", "QSARawKeyCache")


def bound_cache_layout(module, tensor):
    cls = type(module)
    if cls.__module__ != "vllm.models.qwen4_exp.common.qsa_indexer":
        return None
    if (cls.__name__ not in {"QSARawKeyCache", "QSACompressedKeyCache"}
            or tensor.ndim != 4 or tensor.shape[2] != 1
            or tensor.shape[3] != module.head_size):
        raise ValueError(f"Unsupported QSA cache binding: {cls.__name__}, {tuple(tensor.shape)}")
    return {"block_axis": 0, "entry_axis": 1, "bound_stride": tuple(tensor.stride())}


def cache_geometry(shape, spec=None, md_block_size=None, layout=None):
    """Units of one cache from its tensor ``shape``, its spec summary and its metadata ``block_size``.

    ``block_size`` is in tokens (metadata first, then spec, then physical = entries x tokens_per_entry);
    ``entries_per_block`` is the physical size of the block's entry dim (``[nb, entries, ...]`` -> dim 1,
    4-D / 5-D -> dim 2); ``tokens_per_entry`` is the spec's ``tokens_per_state`` (a compressed cache
    stores one entry per that many tokens; its slots are entry indices: ``slot // entries_per_block``
    is the block), else inferred from block_size / entries, else 1."""
    spec = spec if isinstance(spec, dict) else {}
    dim = len(shape)
    bd = 1 if dim == 5 and int(shape[0]) == 2 else 0
    entries = int(shape[1]) if dim == 3 else int(shape[2]) if dim >= 4 else None
    if layout is not None:
        if layout["block_axis"] != 0 or layout["entry_axis"] != 1 or dim != 4:
            raise ValueError(f"Unsupported cache layout: {layout}, {shape}")
        bd, entries = layout["block_axis"], int(shape[layout["entry_axis"]])
    tpe, tpe_src = spec.get("tokens_per_state"), "spec"
    if not (isinstance(tpe, int) and not isinstance(tpe, bool) and tpe >= 1):
        known = md_block_size or spec.get("block_size")
        if entries and known and int(known) % entries == 0 and int(known) // entries > 1:
            tpe, tpe_src = int(known) // entries, "inferred"
        else:
            tpe, tpe_src = 1, "default"
    sources = {"metadata": int(md_block_size) if md_block_size else None,
               "spec": int(spec["block_size"]) if isinstance(spec.get("block_size"), int) else None,
               "physical": entries * tpe if entries else None}
    src = next((k for k in ("metadata", "spec", "physical") if sources[k]), None)
    return {"kv_block_dim": bd, "block_size": sources[src] if src else None, "block_size_source": src,
            "block_size_sources": sources, "tokens_per_entry": tpe, "tokens_per_entry_source": tpe_src,
            "entries_per_block": entries, **({"bound_layout": layout} if layout is not None else {})}


def window_blocks(bt_row, seq_len, block_size, window=None):
    """(first_block, ids) of the blocks a decode at ``seq_len`` reads: the last ``window`` tokens
    (all when None), in token space (block_size is in tokens whatever the entry unit)."""
    first_tok = max(0, seq_len - window) if window else 0
    b0, b1 = first_tok // block_size, (seq_len - 1) // block_size
    return b0, bt_row[b0:b1 + 1]


def _md_tensor(md, name, torch):
    """``md.<name>`` when it is a tensor, else the first nested metadata object's (e.g. ``decode.<name>``):
    (tensor, source) or (None, None)."""
    v = getattr(md, name, None)
    if torch.is_tensor(v):
        return v, name
    for k, sub in (vars(md) if hasattr(md, "__dict__") else {}).items():
        v = getattr(sub, name, None)
        if not k.startswith("_") and torch.is_tensor(v):
            return v, f"{k}.{name}"
    return None, None


_MD_FIELDS = ("seq_lens", "query_start_loc", "slot_mapping", "max_seq_len", "max_query_len", "num_actual_tokens")
_SCALES = ("_k_scale", "_v_scale", "_q_scale", "_prob_scale")


def _legacy_kv_record(rec, cache_name, path, attn, am, window, torch):
    """The single-cache ``extra`` (the legacy flat format, unchanged)."""
    rec["layer_name"], rec["attn_module"] = cache_name, path
    if isinstance(am, dict):
        am = am.get(cache_name)
    if am is None:
        rec["_error"] = f"no attn_metadata for {cache_name}"
        return rec
    for f in _MD_FIELDS:
        v = getattr(am, f, None)
        if v is not None:
            rec[f] = v.detach().cpu() if torch.is_tensor(v) else v
    for s in _SCALES:
        v = getattr(attn, s, None)
        if torch.is_tensor(v):
            rec[s.lstrip("_")] = v.detach().cpu()
    kvc = _kv_tensor(attn.kv_cache)
    if not torch.is_tensor(kvc) or kvc.numel() == 0:
        rec["_error"] = "kv_cache not allocated"
        return rec
    state = is_state_cache_module(attn)
    bd, bs = _block_dim(kvc), (_state_block_size(attn) if state else _block_size(kvc, attn))
    if isinstance(window, dict):  # per-cache override {cache_name: tokens}
        window = window.get(cache_name)
    w = window or _window_of(attn)
    if state and not w:
        # a decode step reads the state of the block holding position seq_len - 2 and writes the
        # block of seq_len - 1 (prefix-caching "align" mode keeps one state per block): one block + 1 token
        w = bs + 1
    rec.update(kv_cache_shape=list(kvc.shape), kv_cache_dtype=str(kvc.dtype), kv_block_dim=bd,
               block_size=bs, window=w)
    if state:
        lay = state_layout(attn.kv_cache)
        if lay:
            # the in-page layout of the states (fuse_gate: mk_guard.json span, separate from the page stride)
            rec["state_layout"] = lay
    bt, sl = getattr(am, "block_table", None), getattr(am, "seq_lens", None)
    cm = getattr(am, "_mk_common", None)
    if (bt is None or sl is None) and cm is not None:
        # a state-cache metadata (GDNAttentionMetadata) keeps neither; the common metadata it was
        # built from (stored by the harness's builders: prefix_live.Engine.metadata / LayerEnv) has both
        bt = bt if bt is not None else getattr(cm, "block_table_tensor", None)
        sl = sl if sl is not None else getattr(cm, "seq_lens", None)
        rec["state_cache"] = True
        if sl is not None and "seq_lens" not in rec:
            # the step's seq_lens, as an attention record carries them (verify_freeze's context buckets read them)
            rec["seq_lens"] = sl.detach().cpu()
    if bt is None or sl is None:
        rec["_error"] = "attn_metadata has no block_table / seq_lens"
        return rec
    bt, sl = bt.detach().cpu(), sl.detach().cpu()
    n = int(sl.shape[0])
    spec = spec_record(am) if state else None
    if spec is not None:
        # a speculative-decode verify step: the state row is 1 + k blocks (columns), every one read or written
        rec["spec_decode"] = spec
        rec["block_table"] = bt[:n, :int(spec["q"])].clone()
    else:
        rec["block_table"] = bt[:n, : max(1, (int(sl.max()) + bs - 1) // bs)].clone()
    pre = _STATE_PRE.pop(id(attn), None) if state else None
    pages = []
    for i in range(n):
        L = int(sl[i])
        b0, ids = _state_window(bt[i], L, bs, w, spec, torch)
        if pre is not None and i < len(pre) and pre[i][0] == b0 and pre[i][1].shape[0] == ids.numel():
            pg = pre[i][1]
        else:
            pg = kvc.index_select(bd, ids.to(kvc.device)).detach().cpu()
            if state:
                rec["_error"] = "state cache: no pre-write snapshot of this step (the recorder's pre-hook did not run)"
        pages.append({"seq_len": L, "first_block": b0, "block_ids": ids, "pages": pg})
    rec["kv_window"] = pages
    if state:
        rec["pages_phase"] = "pre_write"
    return rec


def cache_window(m, spec, tokens_per_entry, override=None):
    """(window tokens | None, source) of one cache of a multi-cache layer. Precedence: an explicit
    per-cache ``override``; the spec's ``sliding_window``; a compressed cache (tokens_per_entry > 1)
    without a spec window -> None (its kernels read the whole compressed history, even when the module
    that owns it, e.g. the attention, carries the layer's ``window_size`` for its sliding-window cache);
    else the module's own ``sliding_window`` / ``window_size``; else None (all)."""
    if isinstance(override, int) and not isinstance(override, bool) and override > 0:
        return override, "override"
    sw = (spec or {}).get("sliding_window") if isinstance(spec, dict) else None
    if isinstance(sw, int) and not isinstance(sw, bool) and sw > 0:
        return sw, "spec"
    if isinstance(tokens_per_entry, int) and tokens_per_entry > 1:
        return None, "compressed_full_history"
    w = _window_of(m)
    return (w, "module") if w else (None, "none")


def _cache_record(key, path, m, md, spec, window, step_sl, torch):
    """One cache of a multi-cache layer: the legacy per-cache fields + key / path / cls / geometry / spec.
    ``step_sl``: (seq_lens, source cache) of the step, for metadata without its own seq_lens."""
    e = {"key": key, "path": path, "cls": f"{type(m).__module__}:{type(m).__qualname__}",
         "layer_name": key, "attn_module": path, "spec": spec}
    if md is None:
        e["_error"] = f"no attn_metadata for {key}"
        return e
    e["metadata_cls"] = type(md).__name__
    for f in _MD_FIELDS:
        v = getattr(md, f, None)
        if v is not None:
            e[f] = v.detach().cpu() if torch.is_tensor(v) else v
    for s in _SCALES:
        v = getattr(m, s, None)
        if torch.is_tensor(v):
            e[s.lstrip("_")] = v.detach().cpu()
    kvc = _kv_tensor(m.kv_cache)
    if not torch.is_tensor(kvc) or kvc.numel() == 0:
        e["_error"] = "kv_cache not allocated"
        return e
    mbs = getattr(md, "block_size", None)
    g = cache_geometry(list(kvc.shape), spec,
                       mbs if isinstance(mbs, int) and not isinstance(mbs, bool) else None,
                       bound_cache_layout(m, kvc))
    bd, bs = g["kv_block_dim"], g["block_size"]
    w, w_src = cache_window(m, spec, g["tokens_per_entry"], window.get(key) if isinstance(window, dict) else None)
    e.update(kv_cache_shape=list(kvc.shape), kv_cache_dtype=str(kvc.dtype), window=w, window_source=w_src,
             slot_unit="entry", **g)
    bt, bt_src = _md_tensor(md, "block_table", torch)
    if bt_src not in (None, "block_table"):
        e["block_table_source"] = bt_src
    sl, e["seq_lens_source"] = (e["seq_lens"], "own") if torch.is_tensor(e.get("seq_lens")) else step_sl
    if bt is None or sl is None or not bs:
        e["_error"] = ("attn_metadata has no block_table" if bt is None else
                       "no seq_lens in this cache's metadata nor in another cache's of the step" if sl is None
                       else "no block size")
        return e
    bt, sl = bt.detach().cpu(), sl.detach().cpu()
    n = int(sl.shape[0])
    ring = is_qsa_ring(m)
    if ring:
        e["circular"] = True
    e["block_table"] = bt[:n, :1 if ring else max(1, (int(sl.max()) + bs - 1) // bs)].clone()
    pages = []
    for i in range(n):
        L = int(sl[i])
        b0, ids = (0, bt[i, :1]) if ring else window_blocks(bt[i], L, bs, w)
        if ring and (ids.numel() != 1 or int(ids[0]) <= 0):
            raise ValueError(f"{key}: missing non-null ring page for request {i}")
        ids = ids.to(torch.long)
        pages.append({"seq_len": L, "first_block": b0, "block_ids": ids,
                      "pages": kvc.index_select(bd, ids.to(kvc.device)).detach().cpu()})
    e["kv_window"] = pages
    return e


# Decode-probe extras (fw_port, DESIGN §0 "decode probe"): with MK_FW_PROBE_DUMP=<dir> (fw_probe_decode's scratch
# capture) the first recorded call also writes <dir>/decode_extra.rank<r>.json (fw_vllm.dump_decode_extra: forward
# signature, call binding, metadata fields, KV strides, TP group). Unset: no call at all. Never changes the record.
PROBE_DUMP_ENV = "MK_FW_PROBE_DUMP"


def _probe_dump(layer, args, kwargs):
    try:
        _fw_vllm().dump_decode_extra(layer, args, kwargs,
                                     kv_layers=lambda reg: kv_cache_layers(layer, reg, keep_empty=True),
                                     rank=_rank())   # same rank as layer_weights / reference_io (RANK is unset in vllm serve workers)
    except Exception:  # noqa: BLE001  (a probe record never fails the capture)
        pass


def spec_record(md):
    """The verify-step record of a Mamba-style cache's metadata (``fw_vllm.mark_spec``: ``_mk_spec`` = {q,
    num_accepted_tokens, num_decode_draft_tokens}), None for a decode / prefill step."""
    sp = getattr(md, "_mk_spec", None)
    if not isinstance(sp, dict) or int(sp.get("q") or 1) < 2:
        return None
    return {"q": int(sp["q"]), "num_accepted_tokens": sp["num_accepted_tokens"].detach().cpu().clone(),
            "num_decode_draft_tokens": sp["num_decode_draft_tokens"].detach().cpu().clone()}


def _state_window(bt_row, L, bs, w, spec, torch):
    """(first block, block ids) a state-cache step reads and writes: a decode step the block of position L - 2 to
    the block of L - 1 (``w`` = block_size + 1); a verify step (``spec``) the row's first q = k + 1 blocks (columns
    0..k: the initial state of column num_accepted - 1, the state after token t into column t, the conv state in
    column 0)."""
    if spec is not None:
        return 0, bt_row[:int(spec["q"])].to(torch.long)
    first_tok = max(0, L - w) if w else 0
    b0, b1 = first_tok // bs, (L - 1) // bs
    return b0, bt_row[b0:b1 + 1].to(torch.long)


# pre-write pages of Mamba-style state caches, {id(cache module): [(first_block, pages cpu) per sequence]},
# taken by kv_window_extra's forward pre-hook. A state cache is not idempotent under a replayed step (the step's
# update applies to whatever state it reads), so its record must hold the state the step READ: the post-write pages
# an attention record keeps would make the replay apply the step twice.
_STATE_PRE = {}


def _snapshot_state_pre(layer):
    import torch
    try:
        from vllm.forward_context import get_forward_context
        ctx = get_forward_context()
    except Exception:
        return
    am = ctx.attn_metadata
    if isinstance(am, (list, tuple)):
        am = am[0] if am else None
    for key, path, m in kv_cache_layers(layer, getattr(ctx, "no_compile_layers", None), keep_empty=True):
        if not is_state_cache_module(m) or not _allocated(getattr(m, "kv_cache", None)):
            continue
        md = am.get(key) if isinstance(am, dict) else am
        cm = getattr(md, "_mk_common", None)
        bt = getattr(cm, "block_table_tensor", None)
        sl = getattr(cm, "seq_lens", None)
        if bt is None or sl is None:
            continue
        kvc = _kv_tensor(m.kv_cache)
        bs = _state_block_size(m)
        w = bs + 1
        spec = spec_record(md)
        bt, sl = bt.detach().cpu(), sl.detach().cpu()
        out = []
        for i in range(int(sl.shape[0])):
            L = int(sl[i])
            b0, ids = _state_window(bt[i], L, bs, w, spec, torch)
            out.append((b0, kvc.index_select(0, ids.to(kvc.device)).detach().cpu().clone()))
        _STATE_PRE[id(m)] = out


def kv_window_extra(window=None):
    """``extra`` callback (vLLM) recording the attention metadata and the KV pages one step reads.

    ``window`` = tokens of history to record. An int (``MK_CAPTURE_WINDOW``) overrides the window of the
    legacy single-cache record only (default there: the module's sliding window, else the whole
    sequence); a layer with several caches ignores it (one token count does not fit caches with
    different windows and units; the step records it under ``window_ignored``) and takes each cache's
    window from ``cache_window`` (spec sliding_window; compressed without one -> whole history; else the
    module's). A dict ``{cache_name: tokens}`` overrides per cache in both formats. A layer with ONE KV cache gets the legacy flat record (``layer_name``, ``block_size``,
    ``kv_window``, ...). A layer with several allocated caches gets ``kv_caches`` (one record per cache,
    see ``_cache_record``; registered caches that stay empty are listed with ``status: "no_cache"``) plus
    the step's ``seq_lens`` / ``seq_lens_source`` (state and compressed caches carry no seq_lens: they take
    the step's). ``.attach(layer)`` (called when a recorder attaches, i.e. inside the server's config
    context) resolves the caches' KV-cache specs. Errors are recorded under ``_error``, never raised."""
    specs = {}

    def attach(layer, vllm_config=None):
        if not getattr(layer, "_mk_state_pre_hook", None) and any(
                is_state_cache_module(m) for _, m in layer.named_modules()):
            # snapshot the state caches' pre-write pages before every recorded call
            layer._mk_state_pre_hook = layer.register_forward_pre_hook(lambda mod, a: _snapshot_state_pre(mod))
        cfg = vllm_config or _vllm_config_or_none() or (_CTOR.get(id(layer)) or {}).get("vllm_config")
        if cfg is None:
            specs[id(layer)] = {"_error": "no vllm_config when the recorder attached"}
            return specs[id(layer)]
        try:
            specs[id(layer)] = kv_specs(layer, cfg)
        except Exception as exc:
            specs[id(layer)] = {"_error": f"kv_specs: {exc!r}"}
        return specs[id(layer)]

    def spec_of(layer, key):
        s = specs.get(id(layer))
        if s is None:
            s = attach(layer)
        if "_error" in s and key not in s:
            return {"_error": s["_error"]}
        return s.get(key, {"_error": f"no spec computed for {key}"})

    def extra(layer, args, kwargs, out):
        if os.environ.get(PROBE_DUMP_ENV):
            _probe_dump(layer, args, kwargs)
        rec = {}
        try:
            import torch
            from vllm.forward_context import get_forward_context
            try:
                ctx = get_forward_context()
            except Exception:
                # no forward context: name the single cache first, as the pre-multi-cache record did
                found = kv_cache_layers(layer, None, keep_empty=True)
                live = [f for f in found if _allocated(f[2].kv_cache)]
                if not found:
                    return {"_error": "no submodule with kv_cache + layer_name"}
                if len(live) <= 1:
                    rec["layer_name"], rec["attn_module"] = (live or found)[0][:2]
                raise
            reg = getattr(ctx, "no_compile_layers", None)
            found = kv_cache_layers(layer, reg, keep_empty=True)
            live = [f for f in found if _allocated(f[2].kv_cache)]
            if not found:
                return {"_error": "no submodule with kv_cache + layer_name"}
            am = ctx.attn_metadata
            if isinstance(am, (list, tuple)):
                am = am[0] if am else None
            if len(live) <= 1:
                cache_name, path, attn = (live or found)[0]
                rec = _legacy_kv_record(rec, cache_name, path, attn, am, window, torch)
                if getattr(attn, "layer_name", None) != cache_name:
                    # a cache module registered by its prefix (not an Attention named by its layer_name): the
                    # replay takes it per cache (cases_vllm.per_cache_mode), and so do the controls
                    rec["registered_by_prefix"] = True
                return rec
            mds = {k: (am.get(k) if isinstance(am, dict) else am) for k, _, _ in live}
            src = next(((getattr(md, "seq_lens"), k) for k, md in mds.items()
                        if torch.is_tensor(getattr(md, "seq_lens", None))), (None, None))
            step_sl = (src[0].detach().cpu() if src[0] is not None else None, src[1])
            caches = []
            for key, path, m in found:
                if not _allocated(m.kv_cache):
                    caches.append({"key": key, "path": path, "status": "no_cache",
                                   "cls": f"{type(m).__module__}:{type(m).__qualname__}",
                                   "spec": spec_of(layer, key)})
                    continue
                caches.append(_cache_record(key, path, m, mds[key], spec_of(layer, key), window, step_sl, torch))
            rec["kv_caches"] = caches
            if window is not None and not isinstance(window, dict):
                rec["window_ignored"] = window
            if step_sl[0] is not None:
                rec["seq_lens"], rec["seq_lens_source"] = step_sl
        except Exception as exc:  # recorded, never raised inside a server worker
            rec["_error"] = repr(exc)
        return rec

    extra.attach = attach
    return extra


def kv_entries(extra):
    """The per-cache records of a step's ``extra``, for both formats: ``kv_caches`` (several caches), or
    the legacy flat record as one entry (``tokens_per_entry`` 1, ``entries_per_block`` = ``block_size``,
    ``key`` = ``layer_name``); [] when the step recorded no cache (e.g. only ``_error``)."""
    if not isinstance(extra, dict):
        return []
    if isinstance(extra.get("kv_caches"), list):
        return list(extra["kv_caches"])
    if "kv_window" not in extra and "block_size" not in extra:
        return []
    e = dict(extra)
    e.setdefault("key", extra.get("layer_name"))
    e.setdefault("path", extra.get("attn_module"))
    e.update(tokens_per_entry=1, entries_per_block=extra.get("block_size"), seq_lens_source="own",
             legacy=True)
    return [e]


def step_seq_lens(extra):
    """The step's seq_lens for both formats (legacy: the cache's own; several caches: the step's)."""
    return extra.get("seq_lens") if isinstance(extra, dict) else None


def is_multi_cache(extra):
    return isinstance(extra, dict) and isinstance(extra.get("kv_caches"), list)


def has_pages(entry):
    """True when a cache record holds at least one non-empty recorded page tensor."""
    for pg in (entry or {}).get("kv_window") or []:
        p = pg.get("pages") if isinstance(pg, dict) else None
        if len(getattr(p, "shape", ())) and p.numel():
            return True
    return False


KINDS = ("params", "buffers", "attrs", "deep")
# Packages whose plain objects may hold a layer's runtime tensors, off the nn.Module tree: e.g. vLLM's
# aiter mxfp4 MoE keeps the repacked experts as triton_kernels Tensors (``w13_weight.storage.data``)
# and their scales under ``quant_method.moe_quant_config._w1.scale.b_mx_scale``.
DEEP_PACKAGES = ("vllm", "aiter", "sglang", "triton_kernels")
# Attribute names never walked: the KV cache, and engine-wide config objects shared by every layer.
DEEP_SKIP = frozenset((
    "kv_cache", "config", "vllm_config", "model_config", "hf_config", "hf_text_config", "cache_config",
    "parallel_config", "compilation_config", "scheduler_config", "device_config", "load_config",
    "_forward_pre_hooks", "_forward_hooks", "_backward_hooks", "_state_dict_hooks",
    "_load_state_dict_pre_hooks", "_load_state_dict_post_hooks"))
DEEP_DEPTH = 8


def _deep_walk(obj, path, depth, seen, emit):
    import torch
    from torch import nn
    if depth > DEEP_DEPTH or id(obj) in seen:
        return
    seen.add(id(obj))
    if torch.is_tensor(obj):
        emit(path, obj)
        return
    if isinstance(obj, nn.Module):
        return  # named_modules() covers it
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _deep_walk(v, f"{path}[{i}]", depth + 1, seen, emit)
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, (str, int)):
                _deep_walk(v, f"{path}[{k!r}]", depth + 1, seen, emit)
        return
    if not (type(obj).__module__ or "").split(".")[0] in DEEP_PACKAGES or not hasattr(obj, "__dict__"):
        return
    for n, v in list(vars(obj).items()):
        if n not in DEEP_SKIP:
            _deep_walk(v, f"{path}.{n}", depth + 1, seen, emit)


# OT-A1 R4: tensor attributes a framework sets on a loaded tensor that change how a kernel reads it (aiter's
# shuffle_weight sets ``is_shuffled`` on the B-preshuffled weight, aiter/ops/shuffle.py:190-207; vLLM's
# replace_parameter carries such flags over to the parameter, vllm/model_executor/utils.py:80-88)
TENSOR_ATTRS = ("is_shuffled",)


def layer_tensors(layer, skip_ids=None, skipped=None, aliases=None, tensor_attrs=None):
    """Every tensor the loaded layer holds, by name: parameters, buffers, plain tensor attributes
    (``mod.attr``), and tensors held by framework objects hanging off a module (``deep``, keyed
    ``"mod|attr.sub[0].x"``), such as repacked fused-MoE experts on ``quant_method.moe_kernel``.
    ``skip_ids``: ids of tensors left out (constructor extras the parent model owns); the names they
    have here are appended to ``skipped`` as ``"kind:name"``.
    OT-A1 R4 (optional, additive): ``aliases`` (a dict) gets ``{other name: indexed name}`` for a module
    tensor held under several names (each tensor is indexed once, parents first: e.g. a scale a repack
    moved onto the parent module keeps its old name on the child projection); ``tensor_attrs`` (a dict)
    gets ``{attr: {indexed name: value}}`` for the :data:`TENSOR_ATTRS` a tensor carries."""
    import torch
    from torch import nn
    out, seen = {k: {} for k in KINDS}, set()
    skip = set(skip_ids or ())
    canon = {}

    def note_attrs(name, t):
        if tensor_attrs is None:
            return
        for a in TENSOR_ATTRS:
            v = getattr(t, a, None)
            if isinstance(v, (bool, int, float, str)):
                tensor_attrs.setdefault(a, {})[name] = v

    def take(kind, name, t):
        if id(t) in skip:
            if skipped is not None and id(t) not in seen:
                skipped.append(f"{kind}:{name}")
            seen.add(id(t))
            return
        seen.add(id(t))
        canon[id(t)] = name
        note_attrs(name, t)
        out[kind][name] = t.detach()

    def alias(name, t):
        if aliases is not None and id(t) in canon and canon[id(t)] != name:
            aliases[name] = canon[id(t)]

    mods = list(layer.named_modules())
    for mod_name, mod in mods:
        pfx = mod_name + "." if mod_name else ""
        for n, p in mod.named_parameters(recurse=False):
            if id(p) not in seen:
                take("params", pfx + n, p)
            else:
                alias(pfx + n, p)
        for n, b in mod.named_buffers(recurse=False):
            if b is not None and id(b) not in seen:
                take("buffers", pfx + n, b)
            elif b is not None:
                alias(pfx + n, b)
        for n, v in list(vars(mod).items()):
            if torch.is_tensor(v) and id(v) not in seen:
                take("attrs", pfx + n, v)
            elif torch.is_tensor(v):
                alias(pfx + n, v)
    tensor_ids = set(seen)
    for mod_name, mod in mods:
        for n, v in list(vars(mod).items()):
            if n.startswith("_") or torch.is_tensor(v) or isinstance(v, nn.Module) or n in DEEP_SKIP:
                continue

            def emit(path, t):
                if id(t) not in tensor_ids:
                    tensor_ids.add(id(t))
                    if id(t) in skip:
                        if skipped is not None:
                            skipped.append(f"deep:{path}")
                    else:
                        note_attrs(path, t)
                        out["deep"][path] = t.detach()

            _deep_walk(v, f"{mod_name}|{n}", 0, set(seen), emit)
    return out


_STEP = re.compile(r"\.([A-Za-z_][A-Za-z0-9_]*)|\[(-?\d+)\]|\[('(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\")\]")


def _deep_path(path):
    """``"mod|a.b[0]['k']"`` -> ("mod", [("attr","a"), ("attr","b"), ("item",0), ("item","k")])."""
    import ast
    mod_name, _, rest = path.partition("|")
    rest = "." + rest
    steps, pos = [], 0
    while pos < len(rest):
        m = _STEP.match(rest, pos)
        if not m:
            raise ValueError(f"bad deep path {path!r}")
        if m.group(1) is not None:
            steps.append(("attr", m.group(1)))
        elif m.group(2) is not None:
            steps.append(("item", int(m.group(2))))
        else:
            steps.append(("item", ast.literal_eval(m.group(3))))
        pos = m.end()
    return mod_name, steps


_CTOR = {}  # id(layer) -> record_ctor_extras(...) of its construction (install's __init__ wrapper)
_CTOR_SKIP = frozenset(("self", "vllm_config", "prefix"))


def _write_json_atomic(path, obj):
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(tmp, path)


def _is_stream(x):
    return hasattr(x, "wait_stream") and hasattr(x, "synchronize")


def _ctor_value(v, shares, tensor_ids):
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if hasattr(v, "detach") and hasattr(v, "element_size"):  # a tensor
        sid = shares.setdefault(id(v), len(shares))
        tensor_ids.add(id(v))
        return {"shape": list(v.shape), "dtype": str(v.dtype).replace("torch.", ""), "share_id": sid}
    if isinstance(v, (list, tuple)):
        if v and all(_is_stream(x) for x in v):
            return {"streams": len(v)}
        if all(x is None or isinstance(x, (bool, int, float, str)) for x in v):
            return list(v)
    attr = _vllm_config_attr(v, _CTOR_VCFG[0])
    if attr:
        # a sub-config object of the vLLM config current at construction (cache_config, quant_config, ...):
        # the replay hands over the same attribute of its rebuilt vllm_config (cases_vllm.ctor_kwargs)
        return {"vllm_config_attr": attr}
    if _is_hf_config(v):
        # a (sub-)config of the model's HF config (e.g. a multimodal model's text config handed to its
        # decoder layers): rebuilt at replay from the rebuilt vllm_config (cases_vllm.ctor_kwargs)
        return {"hf_config": {"class": type(v).__name__, "model_type": getattr(v, "model_type", "") or ""}}
    return {"unsupported": type(v).__name__}


_CTOR_VCFG = [None]   # the vLLM config current while record_ctor_extras runs (for _vllm_config_attr)


def _vllm_config_attr(v, vcfg):
    """The name of the top-level attribute of the vLLM config ``vcfg`` that IS ``v`` (identity), else ''."""
    if vcfg is None or v is None or isinstance(v, (bool, int, float, str, list, tuple, dict)):
        return ""
    for k in sorted(vars(vcfg) if hasattr(vcfg, "__dict__") else []):
        if not k.startswith("_") and getattr(vcfg, k, None) is v:
            return k
    return ""


def _is_hf_config(v):
    """True for a transformers config instance (``PretrainedConfig``; ``PreTrainedConfig`` from transformers 5),
    by its class hierarchy's names (no import)."""
    return any(c.__name__ in ("PretrainedConfig", "PreTrainedConfig") for c in type(v).__mro__) and hasattr(v, "to_dict")


def find_hf_config(hf_config, cls_name, model_type=""):
    """The (sub-)config of ``hf_config`` whose class name is ``cls_name`` (and ``model_type`` when given):
    ``hf_config`` itself, its ``get_text_config()``, or a PretrainedConfig-valued attribute of it, searched
    in that order; None when absent."""
    cands = [hf_config]
    getter = getattr(hf_config, "get_text_config", None)
    if callable(getter):
        try:
            cands.append(getter())
        except Exception:
            pass
    for k in sorted(vars(hf_config) if hasattr(hf_config, "__dict__") else []):
        x = getattr(hf_config, k, None)
        if x is not None and _is_hf_config(x):
            cands.append(x)
    for c in cands:
        if c is not None and type(c).__name__ == cls_name and (not model_type
                                                                or (getattr(c, "model_type", "") or "") == model_type):
            return c
    return None


def record_ctor_extras(fn, self, args, kwargs):
    """What a layer ``__init__`` got besides vllm_config / prefix (arguments the parent model supplies,
    e.g. shared buffers and side streams): {"extras": {name: literal | {shape, dtype, share_id} |
    {"streams": n} | None | {"unsupported": type}}, "tensor_ids": ids of those tensors, "tensors": {name:
    tensor} (in-process only: ``BoundaryRecorder``'s index-set candidates)}. Arguments left
    at their defaults are not recorded (the rebuilt layer gets the same default)."""
    import inspect
    bound = inspect.signature(fn).bind(self, *args, **kwargs)
    shares, tensor_ids, extras, tensors = {}, set(), {}, {}
    _CTOR_VCFG[0] = _vllm_config_or_none()
    params = inspect.signature(fn).parameters
    for name, v in bound.arguments.items():
        if name in _CTOR_SKIP or v is self:
            continue
        if params[name].kind is inspect.Parameter.VAR_KEYWORD:
            for k, x in v.items():
                if k not in _CTOR_SKIP:
                    extras[k] = _ctor_value(x, shares, tensor_ids)
                    if id(x) in tensor_ids:
                        tensors[k] = x
        else:
            extras[name] = _ctor_value(v, shares, tensor_ids)
            if id(v) in tensor_ids:
                tensors[name] = v
    return {"extras": extras, "tensor_ids": tensor_ids, "tensors": tensors}


def wrap_init(cls):
    """Wrap ``cls.__init__`` so every instance's constructor extras (``record_ctor_extras``) and the
    vLLM config current at construction are kept in ``_CTOR``. Never breaks construction."""
    import functools
    orig = cls.__init__
    if getattr(orig, "_mk_ctor_wrapped", False):
        return

    @functools.wraps(orig)
    def __init__(self, *args, **kwargs):
        try:
            rec = record_ctor_extras(orig, self, args, kwargs)
        except Exception as exc:
            rec = {"extras": {"_error": repr(exc)}, "tensor_ids": set()}
        rec["vllm_config"] = _vllm_config_or_none()
        orig(self, *args, **kwargs)
        _CTOR[id(self)] = rec

    __init__._mk_ctor_wrapped = True
    cls.__init__ = __init__


VLLM_READS_LOAD = {
    "vllm.model_executor.model_loader.utils": ["process_weights_after_loading", "get_model_architecture"],
    "vllm.config": ["VllmConfig.model_config"],
}


def vllm_postprocess(layer):
    """Run vLLM's own ``process_weights_after_loading`` on a freshly built layer, so the objects a
    backend creates there (e.g. ``quant_method.moe_kernel``) exist before tensors are restored into
    them. Needs the current vLLM config (call inside ``set_current_vllm_config``)."""
    import torch
    from vllm.config import get_current_vllm_config
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    dev = next((p.device for p in layer.parameters()), torch.device("cuda"))
    model_config = get_current_vllm_config().model_config
    process_weights_after_loading(layer, model_config, dev)
    model_level_postprocess(layer, model_config)


def _delegating_standin(model_cls, layer, torch, *, model_config=None):
    """``model_cls`` -> ``.language_model`` (<P>ForCausalLM) -> ``.model`` (<P>Model) stand-ins built
    with ``cls.__new__`` + ``nn.Module.__init__`` (no constructor runs), the innermost holding only ``layer`` as
    ``layers`` / ``_active_layers``; None when the classes are not found.

    A wrapper whose hook reads ``self.use_deepstack`` (Qwen4Exp) gets it as its constructor sets it:
    ``not language_model_only and bool(vision_config.deepstack_visual_indexes)`` (with the language model only
    the vision tower is a ``StageMissingLayer``). True raises: the stand-in has no deepstack buffers."""
    import sys
    name = model_cls.__name__
    mod = sys.modules.get(model_cls.__module__)
    m = re.match(r"^(\w+?)For\w+$", name)
    if mod is None or not m:
        return None
    pre = m.group(1)
    lm_cls, base_cls = getattr(mod, f"{pre}ForCausalLM", None), getattr(mod, f"{pre}Model", None)
    if lm_cls is None or base_cls is None:
        return None

    def standin(cls, **kids):
        obj = cls.__new__(cls)
        torch.nn.Module.__init__(obj)
        for k, v in kids.items():
            setattr(obj, k, v)
        return obj
    layers = torch.nn.ModuleList([layer])
    base = standin(base_cls, layers=layers)
    base._active_layers = list(layers)
    lm = standin(lm_cls, model=base)
    if model_cls is lm_cls:
        return lm
    wrapper = standin(model_cls, language_model=lm)
    hook = getattr(model_cls, "process_weights_after_loading", None)
    if "use_deepstack" in getattr(getattr(hook, "__code__", None), "co_names", ()):
        mm = getattr(model_config, "multimodal_config", None)
        lmo = True if mm is None else bool(mm.language_model_only)
        vision = getattr(getattr(model_config, "hf_config", None), "vision_config", None)
        wrapper.use_deepstack = (not lmo) and bool(getattr(vision, "deepstack_visual_indexes", None))
        if wrapper.use_deepstack:
            raise NotImplementedError(
                f"{name}.process_weights_after_loading needs deepstack buffers (use_deepstack=True: "
                f"language_model_only=False, deepstack_visual_indexes non-empty) that a stand-in holding "
                f"only the layer cannot provide")
    return wrapper


def model_level_postprocess(layer, model_config, model_cls=None):
    """vLLM's loader ends with the model's own ``process_weights_after_loading()`` when the model class
    defines one (model_loader.utils.process_weights_after_loading), e.g. weight preshuffles that alias
    block scales under new names. Called on a bare layer that check finds nothing, so the rebuilt layer
    would keep another parameter set and code path than the server's. Run the architecture class's hook
    on a stand-in model that holds only this layer as ``.layers[0]`` (such hooks walk ``self.modules()``).
    Returns the hook's qualname, or None when the class has none; a hook that needs more than the layer
    raises here, naming it."""
    import torch
    if model_cls is None:
        from vllm.model_executor.model_loader.utils import get_model_architecture
        model_cls, _ = get_model_architecture(model_config)
    hook = getattr(model_cls, "process_weights_after_loading", None)
    if hook is None or hook is getattr(torch.nn.Module, "process_weights_after_loading", None):
        return None
    holder = torch.nn.Module()
    holder.layers = torch.nn.ModuleList([layer])
    try:
        try:
            hook(holder)
        except AttributeError as first:
            # a multimodal wrapper's hook delegates to its text model (GLM-5.3:
            # ``self.language_model.process_weights_after_loading()`` -> ``self.model.split_mhc_fns()``, which walks
            # ``self._active_layers``). Retry on a stand-in chain of the real classes (wrapper -> <P>ForCausalLM ->
            # <P>Model, found by name in the wrapper's module) holding only this layer.
            chain = _delegating_standin(model_cls, layer, torch, model_config=model_config)
            if chain is None:
                raise first
            hook(chain)
    except Exception as exc:
        raise RuntimeError(f"{model_cls.__qualname__}.process_weights_after_loading (model-level weight "
                           f"post-processing) failed on a stand-in holding only the layer: {exc!r}") from exc
    return getattr(hook, "__qualname__", str(hook))


# == mk_runtime.guard BACKEND_* / backend_facts / layer_backends (the runtime guard compares its own probe of the
# served layer with what this records, probed with the recorded set: layer_weights ``backends_probes``;
# tests/test_guard_span_backend.py::test_capture_probe_equals_guard_probe keeps the two copies equal)
BACKEND_QM_PROBES = ("fp8_backend", "experts_cls", "moe_kernel.fused_experts", "fp8_linear",
                     "fp8_linear.use_bpreshuffle", "use_marlin", "rocm_aiter_moe_enabled", "use_rocm_aiter_moe")
BACKEND_MODULE_FLAGS = ("aiter_bpreshuffled", "rocm_aiter_fmoe_enabled")
BACKEND_TENSOR_FLAGS = ("is_shuffled",)
BACKEND_PROBES = {"quant_method": list(BACKEND_QM_PROBES), "module": list(BACKEND_MODULE_FLAGS),
                  "tensor": list(BACKEND_TENSOR_FLAGS)}
_NOATTR = object()


def _backend_value(v):
    import enum
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, type):
        return v.__name__
    if isinstance(v, enum.Enum):
        return v.name
    return type(v).__name__


def backend_facts(module):
    """mk_runtime.guard.backend_facts."""
    out = {}
    qm = getattr(module, "quant_method", None)
    if qm is not None:
        out["quant_method"] = type(qm).__name__
        for c in BACKEND_QM_PROBES:
            v = qm
            for part in c.split("."):
                try:
                    v = getattr(v, part, _NOATTR)
                except Exception:  # noqa: BLE001
                    v = _NOATTR
                if v is _NOATTR:
                    break
            if v is not _NOATTR:
                out[f"quant_method.{c}"] = _backend_value(v)
    for f in BACKEND_MODULE_FLAGS:
        try:
            v = getattr(module, f, None)
        except Exception:  # noqa: BLE001
            v = None
        if v is not None:
            out[f] = _backend_value(v)
    for kind in ("_parameters", "_buffers"):
        d = getattr(module, kind, None)
        for n, t in (d.items() if isinstance(d, dict) else ()):
            for f in BACKEND_TENSOR_FLAGS:
                v = getattr(t, f, None) if t is not None else None
                if v:
                    out[f"{n}.{f}"] = _backend_value(v)
    return out


def layer_backends(layer):
    """mk_runtime.guard.layer_backends: ``{module path: backend_facts}`` of the sub-modules with any."""
    out = {}
    for n, m in layer.named_modules():
        f = backend_facts(m)
        if f:
            out[n] = f
    return out


def dump_layer_weights(layer, out_dir, rank=None, ctor=None):
    """Save this rank's loaded layer tensors to ``<out_dir>/layer_weights/rank{r}.pt`` (+ a json index).

    ``ctor``: the ``record_ctor_extras`` record of this layer (default: the one ``install`` took when
    the layer was constructed). When the constructor got arguments besides vllm_config / prefix they are
    written to ``layer_weights/ctor.json``, and tensors among them (buffers the parent model owns) are
    left out of the dump, listed under ``ctor_skipped`` (``restore_layer_weights`` asks for them unless
    its caller passes ``ctor_supplied=True``)."""
    import torch
    r = _rank() if rank is None else int(rank)
    ctor = _CTOR.get(id(layer)) if ctor is None else ctor
    skipped = []
    aliases, tensor_attrs = {}, {a: {} for a in TENSOR_ATTRS}
    t = layer_tensors(layer, skip_ids=(ctor or {}).get("tensor_ids"), skipped=skipped,
                      aliases=aliases, tensor_attrs=tensor_attrs)
    cpu = {k: {n: v.cpu() for n, v in d.items()} for k, d in t.items()}
    cpu["layer_class"] = f"{type(layer).__module__}:{type(layer).__qualname__}"
    if skipped:
        cpu["ctor_skipped"] = skipped
    d = os.path.join(out_dir, "layer_weights")
    os.makedirs(d, exist_ok=True)
    if ctor and ctor.get("extras"):
        _write_json_atomic(os.path.join(d, "ctor.json"),
                           {"layer_class": cpu["layer_class"], "extras": ctor["extras"], "skipped_tensors": skipped})
    path = os.path.join(d, f"rank{r}.pt")
    tmp = f"{path}.tmp-{os.getpid()}"
    torch.save(cpu, tmp)
    os.replace(tmp, path)
    # [shape, dtype, stride]: the stride is the live tensor's (after the framework's weight
    # post-processing, e.g. a transposed view), which is what a backend's kernel addresses. Readers
    # that only know [shape, dtype] keep working: they read the first two entries.
    index = {k: {n: [list(v.shape), str(v.dtype).replace("torch.", ""), list(t[k][n].stride())]
                 for n, v in cpu[k].items()}
             for k in KINDS}
    index["layer_class"] = cpu["layer_class"]
    if skipped:
        index["ctor_skipped"] = skipped
    # OT-A1 R4 (additive top-level keys, written only when non-empty like ctor_skipped: a plain layer's index
    # is unchanged): the other names of a tensor indexed once, and per tensor attribute that some tensor
    # carries, the tensors that carry it (a tensor not listed under a present attribute does not carry it)
    if aliases:
        index["aliases"] = aliases
    tensor_attrs = {a: v for a, v in tensor_attrs.items() if v}
    if tensor_attrs:
        index["tensor_attrs"] = tensor_attrs
    # the backends the framework picked for the layer's sub-modules (== mk_runtime.guard.layer_backends: the fp8
    # MoE / linear quant method and backend, aiter's shuffle flags); fuse_gate writes them into mk_guard.json
    # backends and the runtime guard refuses another backend. backends_complete: a module not listed had none.
    # Written only when some module has facts (like the other additive keys: a plain layer's index is unchanged).
    bk = layer_backends(layer)
    if bk:
        index["backends"] = bk
        index["backends_complete"] = True
        index["backends_probes"] = {k: list(v) for k, v in BACKEND_PROBES.items()}
    index["nbytes"] = sum(v.numel() * v.element_size() for k in KINDS for v in cpu[k].values())
    with open(os.path.join(d, f"rank{r}.json"), "w") as fh:
        json.dump(index, fh, indent=1)
    return path


def restore_layer_weights(layer, path_or_payload, *, strict=True, postprocess=None, ctor_supplied=False):
    """Put a ``dump_layer_weights`` payload back into ``layer`` (moved to each tensor's current device).

    ``postprocess(layer)`` runs first. Pass ``vllm_postprocess`` when the payload has ``deep``
    tensors: the objects that hold them only exist after the framework's weight post-processing.
    A tensor whose current shape and dtype match is overwritten in place, so references that
    backend objects keep to it stay valid; otherwise it is replaced (listed under ``replaced``).

    A path is loaded memory-mapped, so each tensor is read once, straight into its device copy.

    Constructor tensors the dump left out (``ctor_skipped``) count as missing unless the caller
    passes ``ctor_supplied=True`` (it built the layer with the constructor extras of ``ctor.json``);
    then they are listed under ``ctor_supplied`` instead.

    Returns {"missing", "unexpected", "replaced", "seconds"}; with ``strict`` missing/unexpected
    raise. ``seconds`` splits the time into load / postprocess / copy."""
    import time
    import torch
    t0 = time.monotonic()
    p = path_or_payload
    if isinstance(p, str):
        try:
            p = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
        except (RuntimeError, TypeError, ValueError):
            p = torch.load(p, map_location="cpu", weights_only=False)  # pre-zipfile format
    t1 = time.monotonic()
    if postprocess is not None:
        postprocess(layer)
    t2 = time.monotonic()
    mods = dict(layer.named_modules())
    have = layer_tensors(layer)
    default_dev = next((t.device for t in layer.parameters()), torch.device("cpu"))
    res = {"missing": [], "unexpected": [], "replaced": []}

    def put(cur, v, replace, tag):
        v = v.to(cur.device if cur is not None else default_dev)
        if cur is not None and cur.shape == v.shape and cur.dtype == v.dtype:
            with torch.no_grad():
                cur.copy_(v)
            return True
        if replace(v) is False:
            res["unexpected"].append(tag)
            return False
        res["replaced"].append(tag)
        return True

    # constructor extras left out of the dump: only the caller that supplied them may skip them
    ctor_skipped = set(p.get("ctor_skipped") or ()) if ctor_supplied else set()
    if ctor_skipped:
        res["ctor_supplied"] = sorted(ctor_skipped)
    for kind in KINDS:
        src, dst = p.get(kind, {}), have[kind]
        res["missing"] += [f"{kind}:{n}" for n in dst if n not in src and f"{kind}:{n}" not in ctor_skipped]
        for full, v in src.items():
            tag = f"{kind}:{full}"
            if kind == "deep":
                try:
                    mod_name, steps = _deep_path(full)
                except ValueError:
                    res["unexpected"].append(tag)
                    continue
                parent = mods.get(mod_name)
                try:
                    for how, key in steps[:-1]:
                        parent = getattr(parent, key) if how == "attr" else parent[key]
                except (AttributeError, KeyError, IndexError, TypeError):
                    parent = None
                if parent is None:
                    res["unexpected"].append(tag)
                    continue
                how, key = steps[-1]

                def replace(t, parent=parent, how=how, key=key):
                    if how == "attr":
                        setattr(parent, key, t)
                    elif isinstance(parent, (list, dict)):
                        parent[key] = t
                    else:
                        return False

                put(dst.get(full), v, replace, tag)
                continue
            mod_name, _, n = full.rpartition(".")
            mod = mods.get(mod_name)
            if mod is None:
                res["unexpected"].append(tag)
                continue
            if kind == "params":
                if n not in mod._parameters:
                    res["unexpected"].append(tag)
                    continue

                def replace(t, mod=mod, n=n):
                    mod._parameters[n].data = t
            elif kind == "buffers":
                if n not in mod._buffers:
                    res["unexpected"].append(tag)
                    continue

                def replace(t, mod=mod, n=n):
                    mod._buffers[n] = t
            else:
                def replace(t, mod=mod, n=n):
                    setattr(mod, n, t)
            put(dst.get(full), v, replace, tag)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    res["seconds"] = {"load": round(t1 - t0, 3), "postprocess": round(t2 - t1, 3),
                      "copy": round(time.monotonic() - t2, 3)}
    if strict and (res["missing"] or res["unexpected"]):
        scale = any(re.search(r"weight_scale(_inv)?\b|input_scale\b", str(t))
                    for t in res["missing"] + res["unexpected"])
        raise KeyError(f"layer weights do not match: missing={res['missing'][:20]} "
                       f"unexpected={res['unexpected'][:20]}"
                       + (" (quantization scales differ: the layer was likely rebuilt under another prefix than the "
                          "served one, so the quantization ignore lists did not match; check freeze_spec.json prefix "
                          "/ pass --prefix)" if scale else ""))
    return res


def _watch_flush(path, flush, poll_s=0.5):
    """Daemon thread: call ``flush()`` each time ``path`` appears or is touched again."""
    import time

    def run():
        last = None
        while True:
            try:
                m = os.stat(path).st_mtime
                if m != last:
                    last = m
                    flush()
            except FileNotFoundError:
                pass
            except Exception as exc:
                sys.stderr.write(f"[layer_capture] flush failed: {exc!r}\n")
            time.sleep(poll_s)

    threading.Thread(target=run, name="layer_capture_flush", daemon=True).start()


def armed_after(path, select=None):
    """A step selector that records nothing until ``path`` exists (keeps warmup / profiling calls out)."""
    state = {"on": False}

    def sel(args, kwargs):
        if not state["on"]:
            if not os.path.exists(path):
                return False
            state["on"] = True
        return select is None or select(args, kwargs)
    return sel


def install(target, out_dir, *, layer_indices=None, boundaries=None, max_steps=4, max_tokens=None,
            extra=None, dump_weights=False, flush_file=None, arm_file=None):
    """Wrap ``<module>:<Class>.forward``; the first call of each selected layer instance attaches a
    BoundaryRecorder to it (and, with ``dump_weights``, saves its loaded tensors first). ``__init__`` is
    wrapped too, to record the constructor's extra arguments (``wrap_init``). A recorder is
    saved as soon as it is full, whenever ``flush_file`` is touched, and at exit. With ``arm_file``,
    steps are recorded only once that file exists."""
    mod_name, _, cls_name = target.partition(":")
    wanted = None if layer_indices is None else {int(i) for i in layer_indices}
    one_layer = wanted is not None and len(wanted) == 1
    seen = set()
    saved = {}
    lock = threading.Lock()

    def dest(index):
        return out_dir if one_layer else os.path.join(out_dir, f"layer{index}")

    def save(rec):
        with rec._lock:
            n = len(rec.steps)
        if not n or saved.get(id(rec)) == n:
            return
        saved[id(rec)] = n
        rec.save(dest(rec.index))
        sys.stderr.write(f"[layer_capture] saved {n} step(s) of layer {rec.index} rank {_rank()}\n")

    def flush():
        for rec in list(_RECORDERS):
            save(rec)

    def patch(module):
        cls = getattr(module, cls_name)
        wrap_init(cls)  # constructor extras -> layer_weights/ctor.json (dump_layer_weights)
        orig = cls.forward

        def forward(self, *args, **kwargs):
            key = id(self)
            if key not in seen:
                with lock:
                    if key not in seen:
                        seen.add(key)
                        idx = layer_index(self)
                        if idx is None:
                            # a server-capture driver can fail fast on this instead of waiting for the flush.
                            sys.stderr.write(f"[layer_capture] NO_LAYER_INDEX {target}: no index attribute, "
                                             "prefix or submodule layer_name; not recorded\n")
                        if wanted is None or idx in wanted:
                            if dump_weights:
                                try:
                                    p = dump_layer_weights(self, dest(idx))
                                    sys.stderr.write(f"[layer_capture] layer weights -> {p}\n")
                                except Exception as exc:
                                    sys.stderr.write(f"[layer_capture] weight dump FAILED: {exc!r}\n")
                            sel = select_max_tokens(max_tokens) if max_tokens else None
                            if arm_file:
                                sel = armed_after(arm_file, sel)
                            if hasattr(extra, "attach"):
                                try:  # the profile run: the server's vLLM config is current here
                                    extra.attach(self)
                                except Exception as exc:
                                    sys.stderr.write(f"[layer_capture] kv spec resolution FAILED: {exc!r}\n")
                            rec = BoundaryRecorder(
                                self, boundaries=boundaries, max_steps=max_steps, name=target, index=idx,
                                select=sel, on_full=save, extra=extra)
                            # The pre-hook missed this first call; it is recorded from the next one.
                            _RECORDERS.append(rec.install())
                            if rec._iset is not None:
                                sys.stderr.write(f"[layer_capture] index-set candidates (buffer: holder modules) "
                                                 f"{rec._iset.holders} layer {idx} rank {_rank()}\n")
                            sys.stderr.write(f"[layer_capture] RECORDER_ATTACHED layer {idx} rank {_rank()}\n")
            return orig(self, *args, **kwargs)

        cls.forward = forward
        sys.stderr.write(f"[layer_capture] hooked {target} (layers {sorted(wanted) if wanted else 'all'})\n")

    atexit.register(flush)
    if flush_file:
        _watch_flush(flush_file, flush)
    after_import(mod_name, patch)


def install_from_env():
    """Overlay installer entry. Env:
    MK_CAPTURE_TARGET  module:Class of the decoder layer (required)
    MK_CAPTURE_OUT     task dir that receives reference_io/ (required)
    MK_CAPTURE_LAYERS  comma list of layer indices (default: all)
    MK_CAPTURE_BOUNDARIES comma list of submodule names (default: direct children)
    MK_CAPTURE_STEPS   decode steps per layer (default 4)
    MK_CAPTURE_MAX_TOKENS record only calls with <= this many rows (decode filter)
    MK_CAPTURE_KV      vllm = record the KV window per step (kv_window_extra); default off
    MK_CAPTURE_WINDOW  tokens of KV history to record (default: the layer's sliding window, else all)
    MK_CAPTURE_WEIGHTS 1 = dump the layer's loaded tensors (dump_layer_weights)
    MK_CAPTURE_FLUSH_FILE save every recorder whenever this file appears / is touched
    MK_CAPTURE_ARM_FILE   record steps only once this file exists
    """
    target = os.environ.get("MK_CAPTURE_TARGET", "")
    out = os.environ.get("MK_CAPTURE_OUT", "")
    if not target or not out:
        sys.stderr.write("[layer_capture] MK_CAPTURE_TARGET / MK_CAPTURE_OUT unset; not installed\n")
        return
    split = lambda v: [s.strip() for s in v.split(",") if s.strip()]
    layers = os.environ.get("MK_CAPTURE_LAYERS", "")
    bnds = os.environ.get("MK_CAPTURE_BOUNDARIES", "")
    mt = os.environ.get("MK_CAPTURE_MAX_TOKENS", "")
    kv = os.environ.get("MK_CAPTURE_KV", "").strip().lower()
    win = os.environ.get("MK_CAPTURE_WINDOW", "")
    install(target, out, layer_indices=[int(x) for x in split(layers)] if layers else None,
            boundaries=split(bnds) if bnds else None,
            max_steps=int(os.environ.get("MK_CAPTURE_STEPS", "4")),
            max_tokens=int(mt) if mt else None,
            extra=kv_window_extra(int(win) if win else None) if kv == "vllm" else None,
            dump_weights=os.environ.get("MK_CAPTURE_WEIGHTS", "") == "1",
            flush_file=os.environ.get("MK_CAPTURE_FLUSH_FILE", "") or None,
            arm_file=os.environ.get("MK_CAPTURE_ARM_FILE", "") or None)


# ---------------------------------------------------------------------------
# Inspection
# ---------------------------------------------------------------------------

def _describe(x):
    if hasattr(x, "shape") and hasattr(x, "dtype"):
        return f"{tuple(x.shape)}:{str(x.dtype).replace('torch.', '')}"
    if isinstance(x, dict):
        if "_skipped" in x:
            return f"skipped{tuple(x['_skipped']['shape'])}"
        return {k: _describe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_describe(v) for v in x]
    return x


def summarize(payload):
    steps = payload.get("steps", [])
    first = steps[0] if steps else {}
    out = {"layer": payload.get("layer"), "layer_index": payload.get("layer_index"),
           "n_steps": len(steps), "boundaries": payload.get("boundaries"),
           "skipped": len(payload.get("skipped", {})),
           "first_step": {"args": _describe(first.get("args")), "out": _describe(first.get("out")),
                          "boundaries": {n: [_describe(c.get("out")) for c in calls]
                                         for n, calls in (first.get("boundaries") or {}).items()}}}
    if is_multi_cache(first.get("extra")):
        out["kv_caches"] = [{k: e.get(k) for k in ("key", "status", "block_size", "tokens_per_entry", "window",
                                                    "_error")} for e in kv_entries(first["extra"])]
    return out


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summarize")
    s.add_argument("path")
    a = ap.parse_args(argv)
    import torch
    print(json.dumps(summarize(torch.load(a.path, map_location="cpu", weights_only=False)), indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
