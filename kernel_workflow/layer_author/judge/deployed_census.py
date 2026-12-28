# new: MKFIX7 (MKCA4 item 4: the deployed-mode GPU leg's census; installed INTO the served processes by
# deployed_leg.py, never imported by the gate process itself)
"""Raw per-forward kernel-launch census of a served vLLM deployment, for the hand-back gate's deployed-mode leg.

Copied by ``deployed_leg`` into the leg's overlay (``mk_leg_census.py``) and registered as a REQUIRED overlay installer
(``e2e_workflow/scripts/overlay_setup.py add-installer``) BEFORE the hand-back's declared bind, so it runs at interpreter
start in the API server and in every worker. ``install()`` registers post-import hooks (stdlib meta-path finder; nothing
from vLLM / torch is imported eagerly) and patches the modules already imported:

  * ``mk_runtime.guard``: ``call(owner, ks, run, native)`` -- a kernel run is recorded when ``run()`` returns (a
    first-call refusal that returns ``native()`` is not a kernel run), with whether the stream was capturing a CUDA
    graph at that moment; ``admit(owner, ...)`` -- the owner's identity sources and the decision, once per owner;
  * ``torch.cuda.graphs``: ``CUDAGraph.capture_begin`` / ``capture_end`` / ``replay`` -- every captured graph gets a
    process-local id (``gid``); the kernel runs made while it was capturing are the graph's own launches, written at
    ``capture_end``; every ``replay`` writes one line (vLLM 0.32's model runner v2 replays a FULL graph with
    ``graphs[desc].replay()`` and no forward context: the replay line is the only trace of that decode step);
  * ``vllm.forward_context``: ``set_forward_context`` -- one record per forward that enters it (eager, piecewise, a
    forward run inside a graph capture, a v1-runner FULL replay).

Every record is ONE raw JSON line (with ``ts`` = time.time()) appended (and flushed) to ``<out>/fwd.<pid>.jsonl``;
``<out>`` comes from the leg's private sidecar ``mk_leg_census.out.json`` next to this module (or ``MK_LEG_CENSUS_OUT``,
popped from the env on first use); nothing is aggregated here (the gate re-derives every count from these lines).
Line kinds (``t``):
  ``config``  once per process at its first forward: the resolved compilation mode / cudagraph mode / splitting ops
              read from the forward's ``vllm_config``;
  ``admit``   once per layer instance reaching ``guard.admit``: ``oid`` (id of the instance), ``owner`` (the guard's
              owner string), ``cls``, ``sources`` (identity: ints / module paths), ``claims_index`` (the adapter's own
              cached identity, if any), ``admitted``;
  ``fwd``     per forward: ``seq``, ``kind`` / ``R`` / ``T`` / ``Q`` (the first target layer's attention-metadata
              entry), ``ctx`` (the first entry's int ``max_seq_len``: the step's context, as the claims read it),
              ``mode`` (cudagraph runtime mode name), ``desc`` (repr of the batch descriptor), ``ntok``, ``capture`` (a
              capture began in it or was running when it began), ``graph`` (gid of the graph being captured when it
              began, else null), ``calls`` (oids whose kernel ran, in order), ``cap_calls`` (those that ran while the
              stream was capturing);
  ``graph``   at ``capture_end``: ``gid`` and ``calls`` (oids whose kernel ran while this graph was capturing);
  ``replay``  per ``CUDAGraph.replay``: ``gid`` (null: a graph this census did not see captured).
The rank is ``torch.distributed`` rank once initialised, remembered (vLLM destroys the group before exit).
"""
import importlib.abc
import json
import os
import re
import sys
import threading
import time

SCHEMA = "mk.deployed_leg_census/1"
OUT_ENV = "MK_LEG_CENSUS_OUT"
SIDECAR = "mk_leg_census.out.json"        # next to this module in the leg's overlay: {"out": <census dir>} (review m6)
CLAIMS_CACHE_KEY = "_mk_claims_layer"     # == mk_runtime.claims.CACHE_KEY (read only)
INT_SOURCES = ("layer_idx", "layer_id", "self_attn.attn.layer_id")
PATH_SOURCES = ("prefix", "_mk_prefix", "linear_attn.prefix", "self_attn.prefix", "attn.prefix",
                "self_attn.attn.layer_name", "self_attn.layer_name", "mlp.prefix")
_IDX = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")
_LOCAL = threading.local()
_STATE = {"rank": None, "seq": 0, "fh": None, "lock": threading.Lock(), "seen": set(), "config": False,
          "installed": False, "pid": os.getpid(), "dir": None}


# new: MKFIX7
def _own():
    """Per-process state: a forked child starts with no rank / identity / config record of its own."""
    if _STATE["pid"] != os.getpid():
        _STATE.update(pid=os.getpid(), rank=None, seq=0, seen=set(), config=False, gid=0)
    return _STATE


# new: MKFIX7
def _rank():
    _own()
    if _STATE["rank"] is not None:
        return _STATE["rank"]
    torch = sys.modules.get("torch")
    try:
        d = getattr(torch, "distributed", None)
        if d is not None and d.is_available() and d.is_initialized():
            _STATE["rank"] = int(d.get_rank())
    except Exception:  # noqa: BLE001
        pass
    return _STATE["rank"]


# new: MKFIX7 (review m6)
def out_dir():
    """The census output dir, resolved once per interpreter: ``MK_LEG_CENSUS_OUT`` POPPED from the env when set (the
    served code never sees it), else the leg's private sidecar next to this module (how the leg passes it: the served
    env carries no census key; a spawned worker reads the same sidecar)."""
    d = _STATE.get("dir")
    if d:
        return d
    d = os.environ.pop(OUT_ENV, None)
    if not d:
        try:
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), SIDECAR)) as fh:
                d = json.load(fh).get("out")
        except (OSError, ValueError, AttributeError):
            d = None
    _STATE["dir"] = d if isinstance(d, str) and d else None
    return _STATE["dir"]


# new: MKFIX7
def emit(rec):
    d = out_dir()
    if not d:
        return
    rec = dict(rec, schema=SCHEMA, pid=os.getpid(), rank=_rank(), ts=time.time())
    line = json.dumps(rec, sort_keys=True, default=str) + "\n"
    with _STATE["lock"]:
        fh = _fh(d)
        fh.write(line)
        fh.flush()


# new: MKFIX7
def _fh(d):
    """This process's census file (a forked child opens its own); call under the lock."""
    fh = _STATE["fh"]
    if fh is None or fh[0] != os.getpid():
        fh = (os.getpid(), open(os.path.join(d, f"fwd.{os.getpid()}.jsonl"), "a"))
        _STATE["fh"] = fh
    return fh[1]


# new: MKFIX7
def _get(o, path):
    for p in path.split("."):
        o = getattr(o, p, None)
        if o is None:
            return None
    return o


# new: MKFIX7
def sources(owner):
    """``{"ints": {name: int}, "paths": {name: str}}``: the identity attributes present on the layer instance."""
    ints, paths = {}, {}
    for a in INT_SOURCES:
        v = _get(owner, a)
        if isinstance(v, int) and not isinstance(v, bool):
            ints[a] = v
    for a in PATH_SOURCES:
        v = _get(owner, a)
        if isinstance(v, str) and v:
            paths[a] = v
    return {"ints": ints, "paths": paths}


# new: MKFIX7
def owner_name(owner):
    lid = getattr(owner, "layer_id", None)          # == mk_runtime.guard's owner string
    return f"{type(owner).__name__}#{lid if lid is not None else id(owner)}"


# -- per-forward frame ------------------------------------------------------------------------------------------------

# new: MKFIX7
class _Frame:
    __slots__ = ("calls", "cap_calls", "captured", "graph")

    def __init__(self):
        self.calls, self.cap_calls, self.captured, self.graph = [], [], False, None


# new: MKFIX7
def _cap_graph():
    """The (gid, [calls]) of the graph this thread is capturing, else None."""
    return getattr(_LOCAL, "graph", None)


# new: MKFIX7
def _frames():
    f = getattr(_LOCAL, "frames", None)
    if f is None:
        f = _LOCAL.frames = []
    return f


# new: MKFIX7
def _capturing():
    torch = sys.modules.get("torch")
    try:
        return bool(torch is not None and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return False


# new: MKFIX7
def wrap_guard_call(orig):
    if getattr(orig, "_mk_leg_census", False):
        return orig

    def call(owner, ks, run, native):
        def counted():
            out = run()
            fs = _frames()
            cap = _capturing()
            g = _cap_graph()
            if g is not None and cap:
                g[1].append(id(owner))
            if fs:
                fs[-1].calls.append(id(owner))
                if cap:
                    fs[-1].cap_calls.append(id(owner))
            else:      # a kernel run outside any forward context: recorded on its own, never dropped
                emit({"t": "orphan_call", "oid": id(owner), "capturing": cap})
            return out
        return orig(owner, ks, counted, native)
    call._mk_leg_census = True
    call.__wrapped__ = orig
    return call


# new: MKFIX7
def wrap_guard_admit(orig):
    if getattr(orig, "_mk_leg_census", False):
        return orig

    def admit(owner, *a, **kw):
        ok = orig(owner, *a, **kw)
        k = id(owner)
        if k not in _own()["seen"]:
            _STATE["seen"].add(k)
            try:
                ci = (getattr(owner, "__dict__", {}) or {}).get(CLAIMS_CACHE_KEY)
                ci = ci[2] if isinstance(ci, tuple) and len(ci) > 2 else None
                emit({"t": "admit", "oid": k, "owner": owner_name(owner), "cls": type(owner).__name__,
                      "sources": sources(owner), "claims_index": ci, "admitted": bool(ok)})
            except Exception as e:  # noqa: BLE001 -- the census never changes the serving path
                sys.stderr.write(f"[mk_leg_census] admit record failed: {type(e).__name__}: {e}\n")
        return ok
    admit._mk_leg_census = True
    admit.__wrapped__ = orig
    return admit


_GIDS = {}          # id(graph) -> gid (a graph object without a __dict__)


# new: MKFIX7
def _gid_of(graph):
    g = getattr(graph, "_mk_leg_gid", None)
    return g if g is not None else _GIDS.get(id(graph))


# new: MKFIX7
def wrap_capture_begin(orig):
    if getattr(orig, "_mk_leg_census", False):
        return orig

    def capture_begin(self, *a, **kw):
        fs = _frames()
        if fs:
            fs[-1].captured = True
        with _STATE["lock"]:
            _own()
            _STATE["gid"] = _STATE.get("gid", 0) + 1
            gid = _STATE["gid"]
        try:
            self._mk_leg_gid = gid
        except Exception:  # noqa: BLE001 -- a C graph object: keyed by id until the next capture of that object
            _GIDS[id(self)] = gid
        _LOCAL.graph = (gid, [])
        return orig(self, *a, **kw)
    capture_begin._mk_leg_census = True
    capture_begin.__wrapped__ = orig
    return capture_begin


# new: MKFIX7
def wrap_capture_end(orig):
    if getattr(orig, "_mk_leg_census", False):
        return orig

    def capture_end(self, *a, **kw):
        try:
            return orig(self, *a, **kw)
        finally:
            g = _cap_graph()
            _LOCAL.graph = None
            gid = _gid_of(self)
            emit({"t": "graph", "gid": gid, "calls": list(g[1]) if g is not None and g[0] == gid else None})
    capture_end._mk_leg_census = True
    capture_end.__wrapped__ = orig
    return capture_end


# new: MKFIX7
def wrap_replay(orig):
    if getattr(orig, "_mk_leg_census", False):
        return orig

    def replay(self, *a, **kw):
        emit({"t": "replay", "gid": _gid_of(self)})
        return orig(self, *a, **kw)
    replay._mk_leg_census = True
    replay.__wrapped__ = orig
    return replay


# new: MKFIX7
def _int(v):
    try:
        return None if v is None or isinstance(v, bool) else int(v)
    except (TypeError, ValueError):
        return None


# new: MKFIX7
def md_shape(md):
    """(kind, R, T, Q) of one attention-metadata entry (decode rows of Q tokens)."""
    if md is None:
        return "idle", None, None, None
    np_, npt = _int(getattr(md, "num_prefills", 0)) or 0, _int(getattr(md, "num_prefill_tokens", 0)) or 0
    R, T = _int(getattr(md, "num_decodes", None)), _int(getattr(md, "num_decode_tokens", None))
    if np_ or npt:
        return ("mixed" if R else "prefill"), R, (T or 0) + npt, None
    if R is None or T is None:
        return "unknown", R, T, None
    if R < 1 or T < 1:
        return "idle", R, T, None
    if T % R:
        return "target_verify", R, T, None
    Q = T // R
    return ("decode" if Q == 1 else "target_verify"), R, T, Q


# new: MKFIX7
def vllm_kind(attn_metadata, n_layers):
    md = attn_metadata
    if isinstance(md, list):
        md = md[0] if md else None
    if md is None:
        return "idle", None, None, None
    if not isinstance(md, dict):
        return md_shape(md)
    idx = {}
    for name in md:
        m = _IDX.search(str(name))
        idx[name] = int(m.group(1)) if m else None
    if n_layers and idx and all(i is not None and i >= n_layers for i in idx.values()):
        _, R, T, Q = md_shape(next(iter(md.values())))
        return "draft", R, T, Q
    tgt = [n for n, i in idx.items() if i is None or not n_layers or i < n_layers]
    entry = next((md[n] for n in tgt if hasattr(md[n], "num_decodes") or hasattr(md[n], "num_decode_tokens")), None)
    return md_shape(entry) if entry is not None else ("unknown", None, None, None)


# new: MKFIX7 (review m2: the reference reader's rule)
def max_seq_len(attn_metadata):
    """The step's context as the claims read it (``knowledge/framework_views/vllm_v0_32/step_view.py`` ``_ctx_entry``
    / ``context_of``): the ``max_seq_len`` of the FIRST metadata entry that has an int one (a GDN / mamba entry has
    none); a non-dict metadata is its own entry. None: no such entry."""
    md = attn_metadata
    if isinstance(md, list):
        md = md[0] if md else None
    vals = md.values() if isinstance(md, dict) else ([md] if md is not None else [])
    for v in vals:
        g = _int(getattr(v, "max_seq_len", None))
        if g is not None:
            return g
    return None


# new: MKFIX7
def _name(x):
    return None if x is None else str(getattr(x, "name", x))


# new: MKFIX7
def _config(vllm_config):
    if _own()["config"]:
        return
    _STATE["config"] = True
    try:
        cc = vllm_config.compilation_config
        emit({"t": "config", "compilation_mode": _name(getattr(cc, "mode", None)),
              "cudagraph_mode": _name(getattr(cc, "cudagraph_mode", None)),
              "splitting_ops": [str(x) for x in (getattr(cc, "splitting_ops", None) or [])],
              "max_model_len": _int(getattr(getattr(vllm_config, "model_config", None), "max_model_len", None))})
    except Exception as e:  # noqa: BLE001
        emit({"t": "config", "error": f"{type(e).__name__}: {e}"[:300]})


# new: MKFIX7
def wrap_set_forward_context(orig):
    """vLLM: ``set_forward_context(attn_metadata, vllm_config, ..., cudagraph_runtime_mode, batch_descriptor, ...)``."""
    if getattr(orig, "_mk_leg_census", False):
        return orig
    import contextlib

    @contextlib.contextmanager
    def set_forward_context(attn_metadata, vllm_config, *a, **kw):
        mode = kw.get("cudagraph_runtime_mode", a[2] if len(a) > 2 else None)
        desc = kw.get("batch_descriptor", a[3] if len(a) > 3 else None)
        ntok = kw.get("num_tokens", a[0] if a else None)
        try:
            n_layers = int(vllm_config.model_config.hf_text_config.num_hidden_layers)
        except Exception:  # noqa: BLE001
            n_layers = None
        try:
            _config(vllm_config)
        except Exception:  # noqa: BLE001
            pass
        kind, R, T, Q = vllm_kind(attn_metadata, n_layers)
        try:
            step_ctx = max_seq_len(attn_metadata)
        except Exception:  # noqa: BLE001
            step_ctx = None
        fr = _Frame()
        g = _cap_graph()
        if g is not None:
            fr.graph, fr.captured = g[0], True
        fs = _frames()
        fs.append(fr)
        try:
            with orig(attn_metadata, vllm_config, *a, **kw) as ctx:
                yield ctx
        finally:
            if fs and fs[-1] is fr:
                fs.pop()
            with _STATE["lock"]:
                _STATE["seq"] += 1
                seq = _STATE["seq"]
            try:
                emit({"t": "fwd", "seq": seq, "kind": kind, "R": R, "T": T, "Q": Q, "ctx": step_ctx, "mode": _name(mode),
                      "desc": None if desc is None else repr(desc), "ntok": _int(ntok), "capture": fr.captured,
                      "graph": fr.graph, "calls": fr.calls, "cap_calls": fr.cap_calls})
            except Exception as e:  # noqa: BLE001
                sys.stderr.write(f"[mk_leg_census] forward record failed: {type(e).__name__}: {e}\n")
    set_forward_context._mk_leg_census = True
    set_forward_context.__wrapped__ = orig
    return set_forward_context


# new: MKFIX7
def _patch_guard(m):
    m.call = wrap_guard_call(m.call)
    m.admit = wrap_guard_admit(m.admit)


# new: MKFIX7
def _patch_torch_graphs(m):
    cls = getattr(m, "CUDAGraph", None)
    if cls is not None:
        cls.capture_begin = wrap_capture_begin(cls.capture_begin)
        cls.capture_end = wrap_capture_end(cls.capture_end)
        cls.replay = wrap_replay(cls.replay)


# new: MKFIX7
def _patch_vllm(m):
    m.set_forward_context = wrap_set_forward_context(m.set_forward_context)


HOOKS = {"mk_runtime.guard": _patch_guard, "torch.cuda.graphs": _patch_torch_graphs,
         "vllm.forward_context": _patch_vllm}


# new: MKFIX7
class _Loader(importlib.abc.Loader):
    def __init__(self, inner, fn):
        self.inner, self.fn = inner, fn

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def create_module(self, spec):
        return self.inner.create_module(spec) if hasattr(self.inner, "create_module") else None

    def exec_module(self, module):
        self.inner.exec_module(module)
        self.fn(module)
        sys.stderr.write(f"[mk_leg_census] hooked {module.__name__}\n")


# new: MKFIX7
class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        fn = HOOKS.get(name)
        if fn is None:
            return None
        for f in sys.meta_path:
            if f is self or not hasattr(f, "find_spec"):
                continue
            spec = f.find_spec(name, path, target)
            if spec is not None and spec.loader is not None:
                spec.loader = _Loader(spec.loader, fn)
                return spec
        return None


# new: MKFIX7
def install():
    """Register the hooks (idempotent); modules already imported are patched now. Requires ``MK_LEG_CENSUS_OUT``."""
    if _STATE["installed"]:
        return
    d = out_dir()
    if not d:
        raise RuntimeError(f"deployed_census: no output dir ({OUT_ENV} / {SIDECAR})")
    os.makedirs(d, exist_ok=True)
    with _STATE["lock"]:
        _fh(d)                      # the fd is open; the env no longer names the dir (out_dir popped it)
    sys.meta_path.insert(0, _Finder())
    for name, fn in HOOKS.items():
        if name in sys.modules:
            fn(sys.modules[name])
            sys.stderr.write(f"[mk_leg_census] patched already-imported {name}\n")
    _STATE["installed"] = True
    sys.stderr.write(f"[mk_leg_census] installed -> {d}\n")
