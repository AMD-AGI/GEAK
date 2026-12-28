# ported from: kernel_workflow/layer/scripts/cases_sglang_topk.py @044c6464; changes: none (header only). Otherwise byte-identical method code (layer/examples, NOT judge: the judge never imports it).
"""SGLang decoder-layer harness for a layer that RETURNS its own top-k (U3; vendored into such a task and pinned).

``cases_sglang.py`` (pinned, unchanged) records and replays ``(positions, partial_in, residual_in[, prev_topk]) ->
(branch, residual_out)``; a returned top-k is allowed only as the passthrough of ``prev_topk_indices`` (a shared
layer), anything else is refused (``layer_capture_sglang.TOPK_OUT``). A DSA layer that runs its own indexer (GLM-5.3
``moe_full``) returns ``(hidden, topk_indices)`` and the next shared layers read that top-k as their
``prev_topk_indices``: it is an output of the layer. This module extends the pinned harness without changing it:

* ``TopkOutRecorder`` (capture): the base recorder with the returned top-k taken off the output before the base sees
  it, recorded in the step's ``extra["topk_out"]`` (``topk_out.own_record``: sequence positions, refused when not
  canonical / foreign / repeated); passthrough and None steps exactly as the base records them; mixed kinds refused.
* ``TopkLayerEnv`` (replay): ``forward`` returns ``(branch, residual_out, topk positions)`` for an own-top-k layer --
  the base forward (clones, context, the shared top-k contents check) runs on the layer with its top-k split off
  (``_SplitTopk``), the top-k is mapped to sequence positions (``topk_out.to_positions``, sync-free). A layer (native
  or candidate) that returns no own top-k raises. Every other layer: the base forward, byte for byte.
* ``TopkDecoderCases``: the reference / compared outputs gain the top-k positions as their LAST leaf (``ref_out``,
  ``_compare_call``, the replay's ``read_out``: layer_compare's aux leaves keep their indices), and the task's
  ``h.correct`` is wrapped by ``topk_out.wrap_correct`` (armed from every hook mp_harness calls before a check;
  ``compare_call`` / ``read_out`` refuse to run unarmed: fail closed).

The verdict / order / tie rules: ``topk_out`` module docstring.
"""

from __future__ import annotations

import importlib.util
import os
import sys

_D = os.path.dirname(os.path.abspath(__file__))


def _sibling(name):
    """``<name>.py`` next to this file, by path: the module already loaded from that file (e.g. a test's
    ``import cases_sglang``), else loaded once per process under a private key."""
    path = os.path.join(_D, f"{name}.py")
    for key in (name, f"_csgt_{name}"):
        m = sys.modules.get(key)
        if m is not None and os.path.realpath(getattr(m, "__file__", "") or "") == os.path.realpath(path):
            return m
    key = f"_csgt_{name}"
    spec = importlib.util.spec_from_file_location(key, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(key, None)
        raise
    return mod


cs = _sibling("cases_sglang")
topk_out = _sibling("topk_out")
lcs = cs.lcs
HARNESS = topk_out.HARNESS


def _move_topk_last(out):
    """(b, r, topk, aux...) -> (b, r, aux..., topk): the compared output with the top-k positions as its last leaf
    (layer_compare reads aux at [2:5], ``informative`` the router gap / alternative at [3] / [4])."""
    out = tuple(out)
    if len(out) <= 3:
        return out
    return out[:2] + out[3:] + out[2:3]


# -- capture ---------------------------------------------------------------------------------------------

class TopkOutRecorder(lcs.SglRecorder):
    """``SglRecorder`` that records a layer's own returned top-k (``extra["topk_out"]``) instead of refusing it."""

    def __init__(self, layer, **kw):
        super().__init__(layer, **kw)
        self._own = None
        self._topk_kinds = set()

    def _post(self, _mod, args, kwargs, out):
        if self._cur is None:
            return super()._post(_mod, args, kwargs, out)
        main, t = lcs.split_out(out)
        kind = None if t is None else ("passthrough" if (self._prev is not None and t is self._prev) else "own")
        self._topk_kinds.add(kind)
        if len(self._topk_kinds) > 1:
            raise RuntimeError(f"{lcs.TOPK_OUT}: the recorded steps mix returned top-k kinds "
                               f"{sorted(map(str, self._topk_kinds))} (one layer, one kind): refused")
        if kind != "own":
            return super()._post(_mod, args, kwargs, out)      # passthrough / None: the base recorder as is
        from sglang.srt.model_executor import forward_context as F
        own = topk_out.own_record(t, self._fb, F.get_req_to_token_pool().req_to_token, lcs, lcs.lc)
        self._own = own
        base_extra = self.extra

        def extra(layer, a, k, o):
            ex = base_extra(layer, a, k, o) if base_extra is not None else {}
            if ex is None:
                ex = {}
            if not isinstance(ex, dict):
                raise RuntimeError(f"{lcs.TOPK_OUT}: the recorder's extra is {type(ex).__name__}, not a dict: the "
                                   "returned top-k cannot be recorded with it")
            ex = dict(ex)
            ex["topk_out"] = own
            return ex

        self.extra = extra
        try:
            # the base records (branch, residual) and never sees the top-k (its refusal is for an unchecked one)
            return super()._post(_mod, args, kwargs, (main, None))
        finally:
            self.extra = base_extra
            self._own = None

    def payload(self):
        p = super().payload()
        if "own" in self._topk_kinds:
            p["topk_out"] = "own"
        return p


class _LcsProxy:
    """``layer_capture_sglang`` as the prefix generator reads it from its env (``env.lcs.SglRecorder``): every name
    the module's, except ``SglRecorder`` -> ``TopkOutRecorder``."""

    def __init__(self, real):
        object.__setattr__(self, "_real", real)

    def __getattr__(self, name):
        if name == "SglRecorder":
            return TopkOutRecorder
        return getattr(object.__getattribute__(self, "_real"), name)


# -- replay ----------------------------------------------------------------------------------------------

class _SplitTopk:
    """The layer for one base ``forward`` call: calls it, keeps its returned top-k in ``sink`` and returns the main
    output alone (the base forward then never sees a non-passthrough top-k). Attributes: the layer's."""

    def __init__(self, layer, sink):
        self.__dict__["_layer"] = layer
        self.__dict__["_sink"] = sink

    def __call__(self, *args, **kwargs):
        out = self.__dict__["_layer"](*args, **kwargs)
        main, t = lcs.split_out(out)
        sink = self.__dict__["_sink"]
        sink["calls"] = sink.get("calls", 0) + 1
        sink["t"], sink["prev"] = t, kwargs.get(lcs.PREV_TOPK_NAME)
        return (main, None)

    def __getattr__(self, name):
        return getattr(self.__dict__["_layer"], name)


class TopkLayerEnv(cs.LayerEnv):
    """``cases_sglang.LayerEnv`` for a task whose layer may return its own top-k (``topk_own``, from the reference):
    ``forward`` then returns ``(branch, residual_out, topk positions)``; otherwise everything is the base's."""

    topk_own = False

    @property
    def lcs(self):
        return _LcsProxy(self.__dict__.get("_lcs_real", lcs))

    @lcs.setter
    def lcs(self, value):
        self.__dict__["_lcs_real"] = value

    @classmethod
    def build(cls, task_dir, meta, rank, world, layer_cls=None, **kw):
        self = super(TopkLayerEnv, cls).build(task_dir, meta, rank, world, layer_cls, **kw)
        self.topk_own = topk_out.ref_own((self.ref or {}).get("steps") or [])
        lmeta = cs._task_meta(task_dir) or dict(meta or {})
        check_declaration(self.ref, lmeta)
        return self

    def _kv(self, token_ids, req_rows, seq_lens):
        kv = super()._kv(token_ids, req_rows, seq_lens)
        if self.topk_own:
            kv.topk_lut = topk_out.positions_lut(kv.token_ids, kv.seq_lens)
        return kv

    def forward(self, kv, *args, **kwargs):
        """The base forward; for an own-top-k layer ``(branch, residual_out, positions)`` (int32 [w, k] sequence
        positions of the top-k the layer returned, ``topk_out.to_positions``)."""
        if not self.topk_own:
            return super().forward(kv, *args, **kwargs)
        import torch
        capturing = torch.cuda.is_current_stream_capturing()
        lut = getattr(kv, "topk_lut", None)
        if lut is None:
            if capturing:
                raise RuntimeError("cases_sglang_topk: no top-k position table for this batch (built per DecodeKV, "
                                   "outside any graph)")
            lut = kv.topk_lut = topk_out.positions_lut(kv.token_ids, kv.seq_lens)
        sink = {}
        real = self.layer
        self.layer = _SplitTopk(real, sink)
        try:
            branch, res = super().forward(kv, *args, **kwargs)
        finally:
            self.layer = real
        if sink.get("calls") != 1:
            raise RuntimeError(f"cases_sglang_topk: layer {self.index} called {sink.get('calls', 0)} times in one forward")
        t, prev = sink.get("t"), sink.get("prev")
        if t is None or (prev is not None and t is prev):
            raise RuntimeError(
                f"cases_sglang_topk: layer {self.index} returned "
                + ("no top-k" if t is None else "its prev_topk_indices input")
                + f"; it must return its own top-k [w, k] (the capture's layer does: the next layers read it as "
                  f"{lcs.PREV_TOPK_NAME})")
        pos = topk_out.to_positions(t, lut)
        if not capturing:
            pos = pos.clone()
        return branch, res, pos


def check_declaration(ref, meta):
    """The reference's returned top-k against the task's declaration (``meta.compare.topk_out``), both directions;
    skipped before ``generate`` wrote ``meta.compare`` (the capture itself) and without a reference."""
    if ref is None or "compare" not in (meta or {}):
        return
    own = topk_out.ref_own((ref or {}).get("steps") or [])
    decl = topk_out.declared(meta)
    if own != bool(decl):
        raise RuntimeError(f"cases_sglang_topk: the reference's layer {'returns' if own else 'does not return'} its own "
                           f"top-k but meta.compare.topk_out is {'absent' if not decl else 'set'}: the task and its "
                           "reference disagree (rerun freeze_layer generate)")


# -- cases -----------------------------------------------------------------------------------------------

class TopkDecoderCases(cs.DecoderCases):
    """``cases_sglang.DecoderCases`` with the layer's own returned top-k as a judged output (see the module
    docstring). A layer without one: every hook is the base's."""

    _h = None

    def setup(self, h, meta, rank, world):
        # cases_sglang.DecoderCases.setup with TopkLayerEnv (tests pin the attribute set against the base)
        import importlib
        mod, cls = self.target.split(":")
        layer_cls = getattr(importlib.import_module(mod), cls)
        self.env = TopkLayerEnv.build(self.task, meta, rank, world, layer_cls, prefix=self.prefix,
                                      engine=dict((meta.get("regime") or {}).get("engine") or {}))
        cmp = meta.get("compare") or {}
        self.compare = cmp if cmp.get("form") == "decoder_residual" else None
        self.tap = None
        if self.compare and self.compare.get("router"):
            try:
                self.tap = cs.RouterTap(self.env.layer, self.compare["router"])
            except AttributeError:
                self.tap = None
        self.topk_ops = cs.install_sgl_topk_hooks()
        self._h = h

    @property
    def _topk_own(self):
        return bool(getattr(self.env, "topk_own", False))

    def _arm(self, h):
        """Install the top-k judge on ``h.correct`` (mp_harness replaces it with layer_compare's after ``setup``)."""
        if not self._topk_own or h is None:
            return
        self._h = h
        if not topk_out.is_judged(h.correct):
            h.correct = topk_out.wrap_correct(h, h.correct)

    def _guard(self):
        if self._topk_own and not (self._h is not None and topk_out.is_judged(getattr(self._h, "correct", None))):
            raise RuntimeError("cases_sglang_topk: topk_out judge not installed (h.correct is not wrapped by "
                               "topk_out.wrap_correct): the layer's returned top-k would go unchecked; refused")

    def ref_out(self, step):
        out = super().ref_out(step)
        if not self._topk_own:
            return out
        rec = (step.get("extra") or {}).get("topk_out")
        if not isinstance(rec, dict) or rec.get("kind") != "own" or rec.get("positions") is None:
            raise RuntimeError("cases_sglang_topk: a reference step without its own top-k record")
        return tuple(out) + (self._dev(rec["positions"]),)

    def _compare_call(self, args):
        if not self._topk_own:
            return super()._compare_call(args)
        self._guard()
        return _move_topk_last(super()._compare_call(args))

    def eager_cases(self, h, meta):
        self._arm(h)
        return super().eager_cases(h, meta)

    def random_shapes(self, h, meta):
        self._arm(h)
        return super().random_shapes(h, meta)

    def sequence_cases(self, h, meta):
        self._arm(h)
        return super().sequence_cases(h, meta)

    def replay_draws_spec(self, h, meta):
        self._arm(h)
        return super().replay_draws_spec(h, meta)

    def independence_pair(self, h, meta):
        self._arm(h)
        return super().independence_pair(h, meta)

    def kv_write_cases(self, h, meta):
        self._arm(h)
        return super().kv_write_cases(h, meta)

    def timing_cases(self, h, meta):
        self._arm(h)
        return super().timing_cases(h, meta)

    def replay(self, h, meta):
        self._arm(h)
        d = super().replay(h, meta)
        if not self._topk_own:
            return d
        inner = d["read_out"]

        def read_out():
            self._guard()
            return _move_topk_last(inner())

        return dict(d, read_out=read_out)


# the names a generated cases.py reads (freeze_layer.render_cases(cases_module=HARNESS))
DecoderCases = TopkDecoderCases
LayerEnv = TopkLayerEnv
