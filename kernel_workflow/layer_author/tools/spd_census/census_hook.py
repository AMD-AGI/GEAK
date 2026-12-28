# new: MKTV-3 (M3 SPD-on deployment check, REPORT-ONLY). UNPINNED tool; never imported by a judge or by an adapter.
# LABEL: written for vLLM 0.32.1rc1.dev602 (5d35ce393: vllm/forward_context.py set_forward_context, CUDAGraphMode,
# BatchDescriptor) and SGLang ca4bedfffa (ModelRunner.forward(forward_batch, ...), ForwardMode). Another version:
# re-read the names in ``VLLM_READS`` / ``SGLANG_READS`` at the installed source; a missing name disables that framework's
# census (every forward then reads ``unknown`` / no record), which the report shows as a FAIL, never as a pass.
"""census_hook.py -- per-forward census of a served deployment (speculative decoding on), for spd_report.py.

Installed as an overlay installer (e2e_workflow/scripts/overlay_setup.py ``add-installer --module census_hook``,
``required`` true: a failed install stops the server instead of measuring a stock one). ``install()`` registers
post-import hooks (stdlib meta-path finder); nothing from vLLM / SGLang / torch is imported eagerly:
  * ``mk_runtime.guard``: ``call(owner, ks, run, native)`` wrapped: the kernel path is counted when ``run()`` returns
    (a first-call refusal that returns ``native()`` is not a kernel call);
  * ``torch.cuda.graphs``: ``CUDAGraph.capture_begin`` wrapped: a forward during which a capture began is a capture;
  * vLLM ``vllm.forward_context``: ``set_forward_context`` wrapped (every forward of the target model AND of the
    drafter goes through it, eager, capture and graph replay alike; callers import it by name after this hook ran);
  * SGLang ``sglang.srt.model_executor.model_runner``: ``ModelRunner.forward`` wrapped (target forwards and the EAGLE
    drafter's EAGER forwards; ``is_draft_worker`` tells them apart). EAGLE draft graph replays bypass it
    (EagleDraftWorker.draft -> cuda_graph_runner.execute): ``EAGLEDraftCudaGraphRunner`` / ``EAGLEDraftExtendCudaGraphRunner``
    ``execute`` are wrapped too (kind draft), their capture decision is the kernel calls seen while the runner was built.
Per forward one record: kind (decode / target_verify / draft / prefill / mixed / idle / unknown), R, T, Q, graph
(eager / capture / replay), kernel_calls, resolved. A replayed graph runs no Python inside the model: its kernel calls
are the count recorded when the same graph key was captured in this process (vLLM: the BatchDescriptor and runtime
mode; SGLang: the runner, mode and padded batch size); no capture record -> ``resolved`` False (the report FAILs).
Records are aggregated in memory by (kind, R, T, Q, graph, kernel_calls, resolved, why) and the snapshot is rewritten
atomically to ``$MK_CENSUS_OUT/census.<pid>.jsonl`` every ``FLUSH_S`` seconds / ``FLUSH_N`` forwards and at exit
(``schema`` mk.spd_census/1, ``count``). Run it in a separate census pass, never during a timed bench leg.
"""
import importlib.abc
import importlib.util
import json
import os
import re
import sys
import threading
import time

SCHEMA = "mk.spd_census/1"
OUT_ENV = "MK_CENSUS_OUT"
FLUSH_S, FLUSH_N = 2.0, 2000
VLLM_READS = {"vllm.forward_context": ["set_forward_context", "CUDAGraphMode(NONE)"],
              "ForwardContext / set_forward_context args": ["attn_metadata", "vllm_config", "cudagraph_runtime_mode",
                                                            "batch_descriptor"],
              "attention metadata": ["num_decodes", "num_decode_tokens", "num_prefills", "num_prefill_tokens",
                                     "max_query_len"],
              "vllm_config": ["model_config.hf_text_config.num_hidden_layers"]}
SGLANG_READS = {"sglang.srt.model_executor.model_runner": ["ModelRunner.forward(forward_batch, ...)",
                                                           "ModelRunner.is_draft_worker", "ModelRunner.graph_runner"],
                "ForwardBatch": ["forward_mode", "batch_size", "input_ids"],
                "ForwardMode": ["is_target_verify", "is_draft_extend", "is_decode", "is_mixed", "is_extend",
                                "is_idle"],
                "ModelRunnerOutput": ["can_run_graph"],
                "ModelRunner (graph sizes)": ["decode_cuda_graph_capture_bs"],
                "speculative draft graphs": ["eagle_draft_cuda_graph_runner.EAGLEDraftCudaGraphRunner.__init__/execute",
                                             "eagle_draft_extend_cuda_graph_runner.EAGLEDraftExtendCudaGraphRunner"
                                             ".__init__/execute",
                                             "<draft runner>.capture_one_shape(size, ...) (per-size decision)"]}
_IDX = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")
_LOCAL = threading.local()
_STATE = {"agg": {}, "cap": {}, "dcap": {}, "n": 0, "t": 0.0, "lock": threading.Lock(), "flock": threading.Lock(), "path": None,
          "installed": False}


# -- aggregation / output -----------------------------------------------------------------------------------------

def _rank():
    torch = sys.modules.get("torch")
    try:
        d = getattr(torch, "distributed", None)
        if d is not None and d.is_available() and d.is_initialized():
            return int(d.get_rank())
    except Exception:  # noqa: BLE001
        pass
    for k in ("RANK", "LOCAL_RANK"):
        if os.environ.get(k, "").isdigit():
            return int(os.environ[k])
    return None


def record(fw, kind, R, T, Q, graph, kernel_calls, resolved, why=None):
    key = (fw, kind, R, T, Q, graph, kernel_calls, bool(resolved), why)
    st = _STATE
    with st["lock"]:
        st["agg"][key] = st["agg"].get(key, 0) + 1
        st["n"] += 1
        due = st["n"] % FLUSH_N == 0 or time.time() - st["t"] >= FLUSH_S
    if due:
        flush()


def flush():
    out = os.environ.get(OUT_ENV)
    if not out:
        return None
    st = _STATE
    rank, pid = _rank(), os.getpid()
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"census.{pid}.jsonl")
    tmp = path + ".tmp"
    with st["flock"]:                      # one writer at a time; the snapshot taken under it (never an older one last)
        with st["lock"]:
            items = list(st["agg"].items())
            st["t"] = time.time()
        with open(tmp, "w") as fh:
            for (fw, kind, R, T, Q, graph, kc, res, why), n in items:
                fh.write(json.dumps({"schema": SCHEMA, "fw": fw, "pid": pid, "rank": rank, "kind": kind, "R": R,
                                     "T": T, "Q": Q, "graph": graph, "kernel_calls": kc, "resolved": res, "why": why,
                                     "count": n}) + "\n")
        os.replace(tmp, path)
    st["path"] = path
    return path


# -- per-forward frame (thread-local: a forward and the guard.call / capture_begin inside it) ----------------------

class _Frame:
    __slots__ = ("calls", "captured", "under_capture")

    def __init__(self):
        self.calls, self.captured, self.under_capture = 0, False, False


def _frames():
    f = getattr(_LOCAL, "frames", None)
    if f is None:
        f = _LOCAL.frames = []
    return f


def _push():
    fr = _Frame()
    _frames().append(fr)
    return fr


def _pop(fr):
    fs = _frames()
    if fs and fs[-1] is fr:
        fs.pop()


def finish(fw, fr, kind, R, T, Q, key, replay):
    """The record of one finished forward: eager / capture count the kernel calls seen; a capture stores them under
    ``key``; a replay takes the stored count (unresolved without one)."""
    if fr.captured or fr.under_capture:
        _STATE["cap"][key] = fr.calls
        record(fw, kind, R, T, Q, "capture", fr.calls, True)
    elif replay and fr.calls == 0:
        kc = _STATE["cap"].get(key)
        record(fw, kind, R, T, Q, "replay", kc, kc is not None,
               None if kc is not None else "graph replay without a capture record in this process")
    else:
        record(fw, kind, R, T, Q, "eager", fr.calls, True)


# -- wrappers ---------------------------------------------------------------------------------------------------------

def wrap_guard_call(orig):
    if getattr(orig, "_mk_census", False):
        return orig

    def call(owner, ks, run, native):
        fs = _frames()

        def counted():
            out = run()
            if fs:
                fs[-1].calls += 1
                torch = sys.modules.get("torch")
                try:
                    if torch is not None and torch.cuda.is_current_stream_capturing():
                        fs[-1].under_capture = True
                except Exception:  # noqa: BLE001
                    pass
            return out
        return orig(owner, ks, counted, native)
    call._mk_census = True
    call.__wrapped__ = orig
    return call


def wrap_capture_begin(orig):
    if getattr(orig, "_mk_census", False):
        return orig

    def capture_begin(self, *a, **kw):
        fs = _frames()
        if fs:
            fs[-1].captured = True
        return orig(self, *a, **kw)
    capture_begin._mk_census = True
    capture_begin.__wrapped__ = orig
    return capture_begin


def _int(v):
    try:
        return None if v is None or isinstance(v, bool) else int(v)
    except (TypeError, ValueError):
        return None


def md_shape(md):
    """(kind, R, T, Q) of one attention metadata entry (the vLLM step view's reading: decode rows of Q tokens)."""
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
        return "target_verify", R, T, None          # ragged: Q None (the report shows it as not a frozen case)
    Q = T // R
    return ("decode" if Q == 1 else "target_verify"), R, T, Q


def vllm_kind(attn_metadata, n_layers):
    """(kind, R, T, Q) of a vLLM forward: ``draft`` when every layer named in the metadata is a draft layer
    (index >= num_hidden_layers: MTP / EAGLE draft layers are numbered from there), else the shape of the first
    target layer's entry."""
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
        k, R, T, Q = md_shape(next(iter(md.values())))
        return "draft", R, T, Q
    tgt = [n for n, i in idx.items() if i is None or not n_layers or i < n_layers]
    entry = next((md[n] for n in tgt if hasattr(md[n], "num_decodes") or hasattr(md[n], "num_decode_tokens")), None)
    return md_shape(entry) if entry is not None else ("unknown", None, None, None)


def wrap_set_forward_context(orig):
    """vLLM: ``set_forward_context(attn_metadata, vllm_config, ..., cudagraph_runtime_mode, batch_descriptor, ...)``."""
    if getattr(orig, "_mk_census", False):
        return orig
    import contextlib

    @contextlib.contextmanager
    def set_forward_context(attn_metadata, vllm_config, *a, **kw):
        mode = kw.get("cudagraph_runtime_mode", a[2] if len(a) > 2 else None)
        desc = kw.get("batch_descriptor", a[3] if len(a) > 3 else None)
        ntok = kw.get("num_tokens", a[0] if a else None)       # the drafter passes no batch_descriptor
        try:
            n_layers = int(vllm_config.model_config.hf_text_config.num_hidden_layers)
        except Exception:  # noqa: BLE001
            n_layers = None
        kind, R, T, Q = vllm_kind(attn_metadata, n_layers)
        replay = mode is not None and str(getattr(mode, "name", mode)) not in ("NONE", "None")
        key = ("vllm", "draft" if kind == "draft" else "target", str(getattr(mode, "name", mode)), repr(desc),
               _int(ntok) if ntok is not None else T)
        fr = _push()
        try:
            with orig(attn_metadata, vllm_config, *a, **kw) as ctx:
                yield ctx
        finally:
            _pop(fr)
            if attn_metadata is not None or fr.calls or fr.captured:
                finish("vllm", fr, kind, R, T, Q, key, replay)
    set_forward_context._mk_census = True
    set_forward_context.__wrapped__ = orig
    return set_forward_context


def sglang_kind(runner, fb):
    fm = getattr(fb, "forward_mode", None)
    R = _int(getattr(fb, "batch_size", None))
    ids = getattr(fb, "input_ids", None)
    T = _int(ids.shape[0]) if getattr(ids, "shape", None) is not None and len(ids.shape) else None
    Q = (T // R) if R and T and T % R == 0 else None

    def isf(name):
        f = getattr(fm, name, None)
        try:
            return bool(f()) if callable(f) else False
        except Exception:  # noqa: BLE001
            return False
    if fm is None:
        return "unknown", R, T, Q
    if getattr(runner, "is_draft_worker", False) or isf("is_draft_extend") or isf("is_draft_extend_v2"):
        return "draft", R, T, Q
    if isf("is_idle"):
        return "idle", R, T, Q
    if isf("is_target_verify"):
        return "target_verify", R, T, Q
    if isf("is_mixed"):
        return "mixed", R, T, Q
    if isf("is_decode"):
        return "decode", R, T, 1
    if isf("is_extend"):
        return "prefill", R, T, None
    return "unknown", R, T, Q


def _sglang_pad(runner, R):
    """The captured batch size a replay of R requests runs (the smallest captured size >= R)."""
    bs = list(getattr(runner, "decode_cuda_graph_capture_bs", None) or
              getattr(getattr(runner, "graph_runner", None), "capture_bs", None) or [])
    return min([int(b) for b in bs if R is not None and int(b) >= R], default=R)


def wrap_model_runner_forward(orig):
    """SGLang: ``ModelRunner.forward(self, forward_batch, ...) -> ModelRunnerOutput``; ca4bedfffa sets
    ``ModelRunnerOutput.can_run_graph`` (True: the decode CUDA graph was replayed: model_runner.py:1999-2019)."""
    if getattr(orig, "_mk_census", False):
        return orig

    def forward(self, forward_batch, *a, **kw):
        kind, R, T, Q = sglang_kind(self, forward_batch)
        role = "draft" if getattr(self, "is_draft_worker", False) else "target"
        if kind in ("prefill", "mixed"):
            key = ("sglang", role, PREFILL_GRAPH)
        else:
            key = ("sglang", role, str(getattr(getattr(forward_batch, "forward_mode", None), "name", None)),
                   _sglang_pad(self, R))
        fr = _push()
        out = None
        try:
            out = orig(self, forward_batch, *a, **kw)
            return out
        finally:
            _pop(fr)
            replay = bool(getattr(out, "can_run_graph", False))
            finish("sglang", fr, kind, R, T, Q, key, replay)
    forward._mk_census = True
    forward.__wrapped__ = orig
    return forward


PREFILL_GRAPH = "prefill-graph"


def _runner_role(runner):
    mr = getattr(runner, "model_runner", None)
    return "draft" if getattr(mr, "is_draft_worker", False) or type(runner).__name__.startswith("EAGLEDraft") \
        else "target"


def wrap_capture_one_shape(orig, which):
    """SGLang ca4bedfffa captures the target decode / target_verify graphs in ``DecodeCudaGraphRunner.capture_one_shape
    (size, ...)`` (runner/decode_cuda_graph_runner.py:1367, from the runner's constructor in ModelRunner init, outside
    ModelRunner.forward) and the prefill graphs in ``PrefillCudaGraphRunner.capture_one_shape`` (:1744). The kernel
    calls seen while one shape is captured are stored under the key the replay looks up: (sglang, role,
    capture_forward_mode name, size) for a decode runner; (sglang, role, prefill-graph) summed over every prefill
    shape (a prefill replay is resolved native only when no prefill capture ever entered the kernel). The calls also
    count for an enclosing frame (an EAGLE draft runner being built)."""
    if getattr(orig, "_mk_census", False):
        return orig

    def capture_one_shape(self, size, *a, **kw):
        fr = _push()
        try:
            return orig(self, size, *a, **kw)
        finally:
            _pop(fr)
            fs = _frames()
            if fs:
                fs[-1].calls += fr.calls
            role = _runner_role(self)
            if which == "prefill":
                k = ("sglang", role, PREFILL_GRAPH)
                _STATE["cap"][k] = _STATE["cap"].get(k, 0) + fr.calls
            else:
                mode = getattr(getattr(self, "capture_forward_mode", None), "name", None)
                _STATE["cap"][("sglang", role, str(mode), _int(size))] = fr.calls
    capture_one_shape._mk_census = True
    capture_one_shape.__wrapped__ = orig
    return capture_one_shape


def wrap_draft_runner_init(orig, cls_name):
    """SGLang EAGLE draft CUDA-graph runners capture every graph in their constructor (outside ModelRunner.forward):
    the kernel calls seen while one is built are that runner class's capture decision."""
    if getattr(orig, "_mk_census", False):
        return orig

    def __init__(self, *a, **kw):
        fr = _push()
        try:
            return orig(self, *a, **kw)
        finally:
            _pop(fr)
            _STATE["cap"][("sglang-draft-graph", cls_name)] = _STATE["cap"].get(("sglang-draft-graph", cls_name), 0) \
                + fr.calls
    __init__._mk_census = True
    __init__.__wrapped__ = orig
    return __init__


def wrap_draft_runner_capture(orig, cls_name):
    """MKDRAFT2: the per-batch-size capture decision of a SGLang EAGLE draft graph runner (``capture_one_shape(size,
    ...)``, ca4 eagle_draft_cuda_graph_runner.py:380 / eagle_draft_extend_cuda_graph_runner.py:350): the kernel calls
    of one captured size, stored under ``("sglang-draft-graph", cls, size)``. Sizes captured more than once (sampling
    variants) with different counts are dropped (a replay of that size is then unresolved, never guessed)."""
    if getattr(orig, "_mk_census_draft", False):     # own marker: an inherited, already wrapped base method (the
        return orig                                   # target's capture_one_shape) still gets the per-size record

    def capture_one_shape(self, size, *a, **kw):
        fr = _push()
        try:
            return orig(self, size, *a, **kw)
        finally:
            _pop(fr)
            fs = _frames()
            if fs:
                fs[-1].calls += fr.calls
            n = _int(size)
            seen = _STATE["dcap"].setdefault(cls_name, {}).setdefault(n, set())
            seen.add(fr.calls)
            k = ("sglang-draft-graph", cls_name, n)
            if len(seen) == 1:
                _STATE["cap"][k] = fr.calls
            else:
                _STATE["cap"].pop(k, None)
    capture_one_shape._mk_census = capture_one_shape._mk_census_draft = True
    capture_one_shape.__wrapped__ = orig
    return capture_one_shape


def _draft_bucket(cls_name, raw_bs):
    """The captured size a replay of ``raw_bs`` requests runs (the runner pads to the smallest captured size >=
    raw_bs, ca4 ``_pad_to_bucket``), or None (no per-size capture record: the replay is unresolved)."""
    sizes = sorted(s for s in (_STATE["dcap"].get(cls_name) or {}) if s is not None)
    if raw_bs is None:
        return None
    return next((s for s in sizes if s >= raw_bs), None)


def wrap_draft_runner_execute(orig, cls_name):
    """A draft graph replay (EagleDraftWorker.draft -> cuda_graph_runner.execute, eagle_worker_v2.py:692-695 /
    draft extend :1207): no Python model forward; kernel calls = the runner's capture decision."""
    if getattr(orig, "_mk_census", False):
        return orig

    def execute(self, forward_batch, *a, **kw):
        R = _int(getattr(forward_batch, "batch_size", None))
        ids = getattr(forward_batch, "input_ids", None)
        T = _int(ids.shape[0]) if getattr(ids, "shape", None) is not None and len(ids.shape) else None
        fr = _push()
        try:
            return orig(self, forward_batch, *a, **kw)
        finally:
            _pop(fr)
            # MKDRAFT2: the decision of the captured size this replay ran (per shape), not a per-class total: a
            # drafter that engages at one size and stays native at another must not read as kernel at both
            finish("sglang", fr, "draft", R, T, (T // R) if R and T and T % R == 0 else None,
                   ("sglang-draft-graph", cls_name, _draft_bucket(cls_name, R)), True)
    execute._mk_census = True
    execute.__wrapped__ = orig
    return execute


# -- post-import hooks ------------------------------------------------------------------------------------------------

def _patch_guard(m):
    m.call = wrap_guard_call(m.call)


def _patch_torch_graphs(m):
    cls = getattr(m, "CUDAGraph", None)
    if cls is not None:
        cls.capture_begin = wrap_capture_begin(cls.capture_begin)


def _patch_vllm(m):
    m.set_forward_context = wrap_set_forward_context(m.set_forward_context)


def _patch_sglang(m):
    m.ModelRunner.forward = wrap_model_runner_forward(m.ModelRunner.forward)


def _patch_sglang_draft(cls_name):
    def patch(m):
        c = getattr(m, cls_name)
        c.__init__ = wrap_draft_runner_init(c.__init__, cls_name)
        c.execute = wrap_draft_runner_execute(c.execute, cls_name)
        if hasattr(c, "capture_one_shape"):     # absent: every replay of this runner is unresolved (FAIL / no_verdict)
            c.capture_one_shape = wrap_draft_runner_capture(c.capture_one_shape, cls_name)
    return patch


def _patch_sglang_capture(cls_name, which):
    def patch(m):
        c = getattr(m, cls_name)
        c.capture_one_shape = wrap_capture_one_shape(c.capture_one_shape, which)
    return patch


HOOKS = {"sglang.srt.model_executor.runner.decode_cuda_graph_runner":
             _patch_sglang_capture("DecodeCudaGraphRunner", "decode"),
         "sglang.srt.model_executor.runner.prefill_cuda_graph_runner":
             _patch_sglang_capture("PrefillCudaGraphRunner", "prefill"),
         "sglang.srt.speculative.eagle_draft_cuda_graph_runner": _patch_sglang_draft("EAGLEDraftCudaGraphRunner"),
         "sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner":
             _patch_sglang_draft("EAGLEDraftExtendCudaGraphRunner"),
         "mk_runtime.guard": _patch_guard, "torch.cuda.graphs": _patch_torch_graphs,
         "vllm.forward_context": _patch_vllm, "sglang.srt.model_executor.model_runner": _patch_sglang}


class _Loader(importlib.abc.Loader):
    def __init__(self, inner, fn):
        self.inner, self.fn = inner, fn

    def __getattr__(self, name):          # get_source, is_package, get_resource_reader, ...: the real loader's
        return getattr(self.inner, name)

    def create_module(self, spec):
        return self.inner.create_module(spec) if hasattr(self.inner, "create_module") else None

    def exec_module(self, module):
        self.inner.exec_module(module)
        self.fn(module)
        sys.stderr.write(f"[mk_census] hooked {module.__name__}\n")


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


def install():
    """Register the hooks (idempotent). Modules already imported are patched now. Requires ``MK_CENSUS_OUT``."""
    if _STATE["installed"]:
        return
    if not os.environ.get(OUT_ENV):
        raise RuntimeError(f"census_hook: {OUT_ENV} is not set (the census needs an output directory)")
    os.makedirs(os.environ[OUT_ENV], exist_ok=True)
    sys.meta_path.insert(0, _Finder())
    for name, fn in HOOKS.items():
        if name in sys.modules:
            fn(sys.modules[name])
    import atexit
    atexit.register(flush)

    def _flusher():                       # the tail of a run is written even if no forward follows (idle server)
        while True:
            time.sleep(FLUSH_S / 2)
            try:
                if _STATE["n"]:
                    flush()
            except Exception:  # noqa: BLE001
                pass
    threading.Thread(target=_flusher, name="mk_census_flush", daemon=True).start()
    _STATE["installed"] = True
    sys.stderr.write(f"[mk_census] installed -> {os.environ[OUT_ENV]}\n")


CHECK = {"vllm": [("vllm.forward_context", "set_forward_context"), ("vllm.forward_context", "ForwardContext"),
                  ("vllm.config", "CUDAGraphMode")],
         "sglang": [("sglang.srt.model_executor.model_runner", "ModelRunner.forward"),
                    ("sglang.srt.model_executor.model_runner", "ModelRunnerOutput.can_run_graph"),
                    ("sglang.srt.model_executor.forward_batch_info", "ForwardMode.TARGET_VERIFY"),
                    ("sglang.srt.model_executor.runner.decode_cuda_graph_runner",
                     "DecodeCudaGraphRunner.capture_one_shape"),
                    ("sglang.srt.model_executor.runner.prefill_cuda_graph_runner",
                     "PrefillCudaGraphRunner.capture_one_shape"),
                    ("sglang.srt.speculative.eagle_draft_cuda_graph_runner", "EAGLEDraftCudaGraphRunner.execute"),
                    ("sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner",
                     "EAGLEDraftExtendCudaGraphRunner.execute")]}


def check_reads(fw):
    """Import the hooked modules of ``fw`` (CPU) and resolve every hooked name; also the signature heads the wrappers
    rely on. {"ok", "missing", "signatures"}."""
    import importlib
    import inspect
    miss, sigs = [], {}
    for mod, dotted in CHECK[fw]:
        try:
            o = importlib.import_module(mod)
            for part in dotted.split("."):
                if part == "can_run_graph":
                    fields = getattr(o, "__dataclass_fields__", None) or getattr(o, "__annotations__", {})
                    if part not in fields:
                        raise AttributeError(part)
                    o = None
                    break
                o = getattr(o, part)
            if callable(o):
                try:
                    sigs[f"{mod}:{dotted}"] = str(inspect.signature(o))[:200]
                except (TypeError, ValueError):
                    pass
        except Exception as exc:  # noqa: BLE001
            miss.append(f"{mod}:{dotted}: {type(exc).__name__}: {exc}"[:300])
    return {"framework": fw, "ok": not miss, "missing": miss, "signatures": sigs}


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "check-reads":
        r = check_reads(sys.argv[2])
        print(json.dumps(r, indent=1))
        sys.exit(0 if r["ok"] else 1)
    print("usage: census_hook.py check-reads vllm|sglang")
    sys.exit(2)
