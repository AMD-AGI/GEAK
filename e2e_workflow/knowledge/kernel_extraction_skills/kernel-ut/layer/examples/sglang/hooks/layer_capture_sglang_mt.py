# ported from: kernel_workflow/layer/scripts/layer_capture_sglang_mt.py @044c6464; changes: none (header only). Otherwise byte-identical method code (layer/examples, NOT judge: the judge never imports it).
"""Recording SGLang ``TARGET_VERIFY`` calls of a decoder layer (phase B; the MT twin of ``layer_capture_sglang``).

Vendored only into a task that opts in (``mt_cases.files_for``). ``layer_capture_sglang.py`` keeps its bytes (vendored
into frozen tasks and byte-checked) and is never patched here: its classes are subclassed and its functions called
with a batch VIEW, nothing of the module is replaced.

* ``verify_recorder_class(base)`` / ``VerifyRecorder``: a recorder over ``base`` (``layer_capture_sglang.SglRecorder``,
  or a subclass such as ``cases_sglang_topk.TopkOutRecorder``) whose ``_pre`` is a copy of ``SglRecorder._pre`` with the
  phase predicate opened: DECODE calls exactly as before, TARGET_VERIFY calls only when ``"target_verify"`` is in its
  ``phases`` (and their ``draft_token_num`` == ``q`` when given). A verify call is recorded with a ROW VIEW of its
  batch (``verify_row_view``): T = R*Q one-token rows, row i of request i // Q at length P_r + i % Q + 1 -- the rows the
  layer computes (causal within the window) -- so the frozen top-k <-> position mapping (``topk_to_positions``; the
  top-k recorder's ``own_record``) works on [T, k] top-k unchanged and refuses a row that selects a position at or past
  its own token.
* ``kv_window_extra_verify(window, base=...)``: the ``extra`` callback: a DECODE step -> exactly the frozen
  ``kv_window_extra``'s record; a TARGET_VERIFY step -> the frozen record computed on a batch view whose ``seq_lens``
  are P + Q (the pages are post-write: rows ``[0, P_r + Q)``, the DSA index-K pages of ``[0, P_r + Q)``; a
  sliding-window layer (window w) rows ``[max(0, P_r - w), P_r + Q)``: SGLang's TARGET_VERIFY reads the prefix window
  ``[P_r - w, P_r)`` (``update_sliding_window_buffer`` on seq_lens = P) plus the step's own Q rows, so the frozen record
  is taken with window w + Q and ``window`` set back to w), then ``seq_lens`` set back to the framework's P and
  ``extra["verify"]`` added (notes/PLAN_B.md §2). ``kv_window[r]["seq_len"]`` is therefore P_r + Q (decode-like: the
  length after the step).
* ``verify_lcs(lcs, phases, q)``: ``lcs`` as the prefix generator reads it from its env (``env.lcs.SglRecorder`` /
  ``env.lcs.kv_window_extra()``) with those two names replaced by the verify ones; every other name ``lcs``'s.
* the replay direction of the [T, k] top-k mapping: ``verify_rows`` / ``positions_to_topk_verify``.
"""

from __future__ import annotations

import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = "layer_capture_sglang_mt.py"
DECODE, VERIFY = "decode", "target_verify"
SEQ_LENS_SEMANTICS = "prefix_excl_q"
LCS_KEYS = ("_csg_layer_capture_sglang", "layer_capture_sglang")   # cases_sglang._load's key first

# Internal SGLang names read here (framework_reads READERS; tests/test_frameworks_sglang_image.py resolves them).
SGLANG_READS = {
    "sglang.srt.model_executor.forward_batch_info": ["ForwardMode.is_target_verify", "ForwardMode.is_decode",
                                                     "ForwardBatch.spec_info", "ForwardBatch.seq_lens_cpu"],
    "sglang.srt.model_executor.forward_context": ["get_req_to_token_pool"],
    # the verify input's width / topk (EagleVerifyInput / DFlashVerifyInput fields)
    "sglang.srt.speculative.eagle_info": ["EagleVerifyInput.draft_token_num", "EagleVerifyInput.topk"],
    "sglang.srt.speculative.dflash_info": ["DFlashVerifyInput.draft_token_num", "DFlashVerifyInput.topk"],
}


def _same_file(mod, path):
    f = getattr(mod, "__file__", None) or ""
    return bool(f) and os.path.realpath(f) == os.path.realpath(path)


def base_lcs():
    """The pinned ``layer_capture_sglang`` next to this file (the object ``cases_sglang`` loaded when it was loaded
    from this dir), else loaded once under ``cases_sglang``'s key."""
    path = os.path.join(HERE, "layer_capture_sglang.py")
    for key in LCS_KEYS:
        m = sys.modules.get(key)
        if m is not None and _same_file(m, path):
            return m
    spec = importlib.util.spec_from_file_location(LCS_KEYS[0], path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[LCS_KEYS[0]] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(LCS_KEYS[0], None)
        raise
    return mod


# ---------------------------------------------------------------------------------------------------------------
# phase / views
# ---------------------------------------------------------------------------------------------------------------

def _mode(fb, name):
    f = getattr(getattr(fb, "forward_mode", None), name, None)
    try:
        return bool(f()) if callable(f) else False
    except Exception:  # noqa: BLE001
        return False


def is_target_verify(fb):
    return _mode(fb, "is_target_verify")


def verify_q(fb):
    """Q of a TARGET_VERIFY batch: ``spec_info.draft_token_num`` (RuntimeError when the batch has none)."""
    si = getattr(fb, "spec_info", None)
    q = getattr(si, "draft_token_num", None)
    if isinstance(q, bool) or not isinstance(q, int) or q < 1:
        raise RuntimeError(f"{SCRIPT}: a TARGET_VERIFY batch without spec_info.draft_token_num ({q!r})")
    return int(q)


class FbView:
    """``fb`` with some attributes replaced (``over``); every other attribute read / written is ``fb``'s."""

    def __init__(self, fb, **over):
        object.__setattr__(self, "_fb", fb)
        object.__setattr__(self, "_over", dict(over))

    def __getattr__(self, name):
        over = object.__getattribute__(self, "_over")
        if name in over:
            return over[name]
        return getattr(object.__getattribute__(self, "_fb"), name)

    def __setattr__(self, name, value):
        over = object.__getattribute__(self, "_over")
        if name in over:
            over[name] = value
        else:
            setattr(object.__getattribute__(self, "_fb"), name, value)


def verify_rows(prefix_lens, q):
    """(row_req [T], row_len [T]) of a verify step: token row i belongs to request i // q and the layer computes it at
    length P_r + i % q + 1 (its own token included; causal within the window). Lists of ints."""
    q = int(q)
    pre = [int(p) for p in prefix_lens]
    return ([r for r in range(len(pre)) for _ in range(q)], [p + j + 1 for p in pre for j in range(q)])


def verify_row_view(fb, q=None):
    """The batch as T one-token rows (``seq_lens`` [T] = P_r + i % Q + 1, ``req_pool_indices`` [T] = the row's
    request), every other attribute ``fb``'s: what the frozen [rows, k] top-k mapping reads."""
    import torch
    q = int(q if q is not None else verify_q(fb))
    sl = fb.seq_lens.detach().to(torch.int64)
    R = int(sl.shape[0])
    col = torch.arange(q, dtype=torch.int64, device=sl.device)
    lens = (sl[:, None] + col[None, :] + 1).reshape(-1)
    rpi = fb.req_pool_indices.detach().to(torch.int64).repeat_interleave(q)
    if int(lens.shape[0]) != R * q:
        raise RuntimeError(f"{SCRIPT}: verify row view of {R} requests x {q}")
    return FbView(fb, seq_lens=lens, req_pool_indices=rpi)


def topk_to_positions_verify(lcs, topk, fb, req_to_token, q=None):
    """``lcs.topk_to_positions`` of a verify batch's [T, k] top-k (row i: request i // Q, positions < P_r + i % Q + 1).
    RuntimeError (from the frozen mapping) when a row selects a location outside that."""
    return lcs.topk_to_positions(topk, verify_row_view(fb, q), req_to_token)


def positions_to_topk_verify(lcs, pos, token_ids, prefix_lens, q):
    """Inverse on a replay's rows: ``pos`` [T, k] sequence positions -> locations, ``token_ids[r]`` the KV locations
    of request r's positions; a position at or past the row's length (P_r + i % Q + 1) -> -1 (as the frozen
    ``positions_to_topk``)."""
    rr, lens = verify_rows(prefix_lens, q)
    return lcs.positions_to_topk(pos, [token_ids[r] for r in rr], lens)


# ---------------------------------------------------------------------------------------------------------------
# the recorder
# ---------------------------------------------------------------------------------------------------------------

_CLASSES = {}
HELPERS = ("split_call", "owed_partial", "prev_topk_arg", "topk_to_positions", "is_decode", "PREV_TOPK_NAME")


class _Globals:
    """Attribute access to a module's globals dict (the module object a class's methods run in, even when another
    copy of that module has since taken its sys.modules key)."""

    def __init__(self, g):
        self.__dict__["_g"] = g

    def __getattr__(self, name):
        try:
            return self.__dict__["_g"][name]
        except KeyError:
            raise AttributeError(name) from None


def helpers_of(base):
    """The frozen recorder module ``base``'s ``_pre`` runs in (``layer_capture_sglang``: split_call, owed_partial,
    ...): the globals of the first ``_pre`` along the MRO that has them -- the module object itself when it still holds
    its sys.modules key, else a view of its globals; ``base_lcs()`` when none has."""
    for k in base.__mro__:
        f = vars(k).get("_pre")
        g = getattr(f, "__globals__", None)
        if isinstance(g, dict) and all(n in g for n in HELPERS):
            m = sys.modules.get(g.get("__name__"))
            return m if m is not None and getattr(m, "__dict__", None) is g else _Globals(g)
    return base_lcs()


def verify_recorder_class(base=None):
    """``VerifyRecorder`` over the recorder class ``base`` (default: the pinned ``SglRecorder``), one per base. Its
    module (``base.__module__``'s object in sys.modules) provides the frozen helpers ``_pre`` calls."""
    if base is None:
        base = base_lcs().SglRecorder
    hit = _CLASSES.get(id(base))
    if hit is not None and hit[0] is base:
        return hit[1]
    L = helpers_of(base)

    class VerifyRecorder(base):
        __doc__ = (f"``{base.__name__}`` recording DECODE and, when allowed (``phases``), TARGET_VERIFY calls "
                   f"({SCRIPT} module doc).")
        _lcs = L

        def __init__(self, layer, *, phases=(DECODE,), q=None, **kw):
            super().__init__(layer, **kw)
            self.phases = tuple(phases)
            bad = [p for p in self.phases if p not in (DECODE, VERIFY)]
            if bad:
                raise ValueError(f"{SCRIPT}: phases {bad} not in {(DECODE, VERIFY)}")
            self.q = int(q) if q is not None else None
            self.verify_steps = 0

        def _phase(self, fb):
            """DECODE / VERIFY when this call is recorded, else None (skipped: as the frozen recorder skips every
            non-decode call)."""
            if self._lcs.is_decode(fb):
                return DECODE if DECODE in self.phases else None
            if VERIFY in self.phases and is_target_verify(fb):
                q = verify_q(fb)
                if self.q is not None and q != self.q:
                    raise RuntimeError(f"{SCRIPT}: a TARGET_VERIFY call with draft_token_num {q}; the task's "
                                       f"verify Q is {self.q}")
                return VERIFY
            return None

        def _pre(self, _mod, args, kwargs):
            # layer_capture_sglang.SglRecorder._pre, with the phase predicate above and the verify row view
            L = self._lcs
            with self._lock:
                if self._cur is not None or len(self.steps) >= self.max_steps:
                    return
                pos, hidden, fb = L.split_call(args, kwargs)
                if fb is None:
                    return
                phase = self._phase(fb)
                if phase is None:
                    return
                if self.select is not None and not self.select(args, kwargs):
                    return
                i = len(self.steps)
                partial, desc = L.owed_partial(hidden)
                stream = getattr(fb, "residual_stream", None)
                residual = getattr(stream, "residual", None) if stream is not None else None
                view = verify_row_view(fb) if phase == VERIFY else fb
                self._fb = view
                call = [pos, partial, residual]
                prev = L.prev_topk_arg(args, kwargs, self._fwd_names)
                self._prev = prev
                has_prev = prev is not None
                if self._has_prev is None:
                    self._has_prev = has_prev
                elif self._has_prev != has_prev:
                    raise RuntimeError(f"{L.PREV_TOPK_NAME}: given in some recorded steps and not in others")
                if has_prev:
                    # the previous layer's paged top-k, as sequence positions (verify: one row per token)
                    from sglang.srt.model_executor import forward_context as F
                    call.append(L.topk_to_positions(prev, view, F.get_req_to_token_pool().req_to_token))
                self._cur = {"args": self._snap(call, f"step{i}.args"), "kwargs": {},
                             "stream_in": desc, "boundaries": {n: [] for n in self.names}}
                if phase == VERIFY:
                    self.verify_steps += 1
                if self._iset is not None:
                    self._iset.begin(args, kwargs)

    VerifyRecorder.__qualname__ = "VerifyRecorder"
    _CLASSES[id(base)] = (base, VerifyRecorder)
    return VerifyRecorder


def __getattr__(name):
    if name == "VerifyRecorder":
        return verify_recorder_class()
    raise AttributeError(name)


# ---------------------------------------------------------------------------------------------------------------
# the KV-window extra
# ---------------------------------------------------------------------------------------------------------------

def _with_fb(args, kwargs, fb):
    a = list(args)
    if len(a) > 2:
        a[2] = fb
        return tuple(a), dict(kwargs)
    k = dict(kwargs)
    k["forward_batch"] = fb
    return tuple(a), k


def _ints(t):
    import torch
    return [int(x) for x in torch.as_tensor(t).detach().reshape(-1).cpu().tolist()]


def verify_record(fb, positions=None):
    """``extra["verify"]`` of a TARGET_VERIFY batch (notes/PLAN_B.md §2)."""
    q = verify_q(fb)
    si = fb.spec_info
    pre = _ints(fb.seq_lens)
    alg = getattr(fb, "spec_algorithm", None)
    pos = positions if positions is not None else getattr(fb, "positions", None)
    cpu = getattr(fb, "seq_lens_cpu", None)
    return {"q_per_req": q, "prefix_lens": pre, "seq_lens_semantics": SEQ_LENS_SEMANTICS,
            "seq_lens_cpu": _ints(cpu) if cpu is not None else None,
            "spec_input": f"{type(si).__module__}:{type(si).__qualname__}",
            "spec_algorithm": str(getattr(alg, "name", None) or alg),
            "draft_token_num": q, "topk": int(getattr(si, "topk", 1) or 1),
            "positions": _ints(pos) if pos is not None else None,
            "out_cache_loc_rows": int(fb.out_cache_loc.shape[0])}


def verify_window(w):
    """A sliding window as the frozen recorder takes it (``window or _window(attn)``: an int > 0), else None."""
    return int(w) if isinstance(w, int) and not isinstance(w, bool) and w > 0 else None


def verify_window_first(prefix_len, window):
    """First row (token position) a TARGET_VERIFY step of prefix ``prefix_len`` reads on a cache of sliding window
    ``window`` (None: 0): SGLang's prefix window ``[P - w, P)`` (``update_sliding_window_buffer`` on seq_lens = P) --
    one row more than a decode-convention ``[P - w + 1, ...)`` would need, so both are covered."""
    w = verify_window(window)
    return max(0, int(prefix_len) - w) if w else 0


def kv_window_extra_verify(window=None, *, base=None):
    """``extra`` callback (see the module doc): the frozen ``kv_window_extra(window)`` (of ``base``, default the
    pinned ``layer_capture_sglang``) for a decode step; for a verify step the same record over rows through P + Q (a
    windowed layer from ``verify_window_first(P, w)`` = max(0, P - w), ``window`` = w) plus
    ``extra["verify"]``. Errors are recorded under ``_error`` (never raised inside a worker), as the frozen one."""
    L = base or base_lcs()
    frozen = L.kv_window_extra(window)

    def extra(layer, args, kwargs, out):
        _, _, fb = L.split_call(args, kwargs)
        if fb is None or not is_target_verify(fb):
            return frozen(layer, args, kwargs, out)
        try:
            q = verify_q(fb)
            R = int(fb.seq_lens.shape[0])
            if int(fb.out_cache_loc.shape[0]) != R * q:
                return {"_error": f"{SCRIPT}: verify out_cache_loc has {int(fb.out_cache_loc.shape[0])} rows, "
                                  f"not {R} x {q}"}
            pos = L.split_call(args, kwargs)[0]
            view = FbView(fb, seq_lens=fb.seq_lens + q)          # post-write rows: through P + Q
            a2, k2 = _with_fb(args, kwargs, view)
            w = verify_window(window)
            rec = (L.kv_window_extra(w + q) if w else frozen)(layer, a2, k2, out)
            if not isinstance(rec, dict):
                return {"_error": f"{SCRIPT}: the frozen kv_window_extra returned {type(rec).__name__}"}
            ww = verify_window(rec.get("window"))
            if ww and not w and "_error" not in rec:
                # the layer's own sliding window (attn.sliding_window_size): again over the verify extent
                w = ww
                rec = L.kv_window_extra(w + q)(layer, a2, k2, out)
                if not isinstance(rec, dict):
                    return {"_error": f"{SCRIPT}: the frozen kv_window_extra returned {type(rec).__name__}"}
            if w:
                rec["window"] = w                      # the layer's window (rows recorded: [P - w, P + Q))
            if "seq_lens" in rec:
                rec["seq_lens"] = fb.seq_lens.detach().cpu().to(rec["seq_lens"].dtype).clone()  # the framework's P
            rec["verify"] = verify_record(fb, pos)
            return rec
        except Exception as exc:  # recorded, never raised inside a server worker
            return {"_error": repr(exc)}

    return extra


class VerifyLcs:
    """``lcs`` (the module, or a proxy such as ``cases_sglang_topk._LcsProxy``) as the prefix generator reads it from
    its env, with ``SglRecorder`` -> a ``VerifyRecorder`` over ``lcs.SglRecorder`` (``phases`` / ``q`` bound) and
    ``kv_window_extra`` -> ``kv_window_extra_verify`` over ``lcs``; every other name ``lcs``'s."""

    def __init__(self, real, *, phases=(DECODE, VERIFY), q=None):
        object.__setattr__(self, "_real", real)
        object.__setattr__(self, "_cls", verify_recorder_class(real.SglRecorder))
        object.__setattr__(self, "_kw", {"phases": tuple(phases), "q": q})

    def __getattr__(self, name):
        if name == "SglRecorder":
            cls, kw = object.__getattribute__(self, "_cls"), object.__getattribute__(self, "_kw")
            return lambda layer, **k: cls(layer, **kw, **k)
        if name == "kv_window_extra":
            real = object.__getattribute__(self, "_real")
            return lambda window=None: kv_window_extra_verify(window, base=real)
        return getattr(object.__getattribute__(self, "_real"), name)

    @property
    def recorder_class(self):
        return object.__getattribute__(self, "_cls")


def verify_lcs(lcs, *, phases=(DECODE, VERIFY), q=None):
    return VerifyLcs(lcs, phases=phases, q=q)
