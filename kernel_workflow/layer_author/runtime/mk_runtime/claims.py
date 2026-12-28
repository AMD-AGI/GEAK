"""Support claims enforced at run time (MKHAND1): WHICH layers and WHICH contexts a hand-back's kernel may run on.

``support.json`` says which decoder layers (``layers``) and contexts (``max_context``; above it: native) the kernel
was frozen, built and checked for. Before MKHAND1 nothing checked either at run time: an unclaimed layer of the same
class (T03 layer 2, another attention kind) or a draft layer (MTP numbered 0) reached the guard, and a context above
``max_context`` (T11: the indexer clamps the length) ran the kernel -- silent wrong output. This module is the one
place that decides both, framework-neutral (no framework / torch import; plain python values only):

    from mk_runtime import claims as mk_claims

    MK_CLAIMS = {"schema": "mk.claims/1", "layers": [1, 2, ...], "max_context": 8192,
                 "layer_prefix": "model.layers.", "num_hidden_layers": 48,          # == support.json / config
                 "identity": {"ints": ["self_attn.attn.layer_id"], "paths": ["_mk_prefix"]}}

    def mk_views(layer, *args, **kwargs):   # module level, the adapter's own readers: (mk.step_view/1, context view)
        fb = args[2]
        return view_of(fb), context_of(fb)

    class MkLayer(_Base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._mk_prefix = mk_claims.ctor_arg(_Base.__init__, args, kwargs, "prefix")
            mk_claims.bind_layer(self, _Base, MK_CLAIMS)        # not claimed: the stock class from here on

        def forward(self, *args, **kwargs):
            ok, why, st = mk_claims.admit(self, MK_CLAIMS, MK_CASES, lambda: mk_views(self, *args, **kwargs))
            if not ok:
                return super().forward(*args, **kwargs)        # native; one "[mk_step] skipped" line
            ... guard.admit / guard.call as before ...

``admit`` is the FIRST statement of ``forward`` and the views are computed only after the identity passed; the
hand-back gate drives exactly this (an unclaimed layer, a draft layer, a draft step, a context above max_context,
a capture with a larger deployment bound: native, nothing else touched; a claimed in-range decode step: reaches
the guard) with ``mk_views`` replaced.

1. **Layer identity** (``layer_index`` / ``bind_layer`` / ``admit``): ``MK_CLAIMS["identity"]`` names the attribute
   chains of the instance that carry its index -- ``ints`` (``layer_id`` / ``layer_idx`` ...) and ``paths`` (module
   paths: the constructor's ``prefix`` kept as ``_mk_prefix``, attention ``layer_name`` / cache prefixes ...); every
   chain must resolve (a renamed attribute refuses). The index
   is known only when there is at least one module path, EVERY path is anchored under ``layer_prefix`` (the TARGET
   model's decoder-layer path, e.g. ``language_model.model.layers.``: a draft model's ``model.layers.0`` is not under
   it) and every source names the same index. The layer is claimed only when that index is below
   ``num_hidden_layers`` (the TARGET config's, frozen in the claims: never read from a draft block's config) and in
   ``layers``. Decided once per instance (cached). ``bind_layer`` (called from the adapter's ``__init__``) turns an
   unclaimed instance back into the stock class (``__class__ = base``): it is the framework's own layer from then
   on, the kernel path cannot be reached from it, and "exactly the claimed layers are the Mk class" holds for a
   built model (the hand-back gate builds one and counts).
2. **Context** (``context_problem`` / ``admit``): the adapter's ``context_of(batch)`` reader returns a context view
   ``{"ctx", "ctx_bound", "problem", "source"}``. ONE definition (MKCTX1) for the freeze, support.json, these claims,
   the harness maximum and the server flag: the context of a step = the largest number of tokens any request of the
   step holds in its KV once this step's tokens are written (its post-step ``seq_len``: cached before + 1 for a
   decode step, + Q for a target_verify step). ``ctx`` = that, read from CPU-resident values (a python int, a CPU
   tensor the framework already holds) -- never from a device tensor (no GPU->CPU sync on the hot path);
   ``ctx_bound`` = the largest ``ctx`` any step of this deployment can have: a server never computes a step whose
   seq_len equals its flag M (the last token is sampled, never forwarded), so vLLM ``--max-model-len M`` / SGLang
   ``--context-length M`` without speculative decoding give M - 1; an SGLang verify step runs past M (the request
   row width of req_to_token bounds it) -- the reader says. ``max_context`` N = the largest context a judged kernel
   step reached; the harness and the server both run with M = N + 1. Rule:
   - an eager call runs the kernel only when ``ctx`` is known and ``<= max_context``;
   - torch.compile tracing (a compiled model, e.g. vLLM ``@support_torch_compile``): the traced decision is reused
     for later calls of ANY phase / width / context, so the claims refuse outright (native) without reading the
     views and without I/O inside the trace (the loud line is printed from the next eager call);
   - a call under CUDA / HIP graph capture: python does NOT run when the graph is replayed, and the kernel reads the
     context from device tensors, so a graph captured with the kernel would run it at whatever context a later step
     has. A captured graph cannot refuse per replay. So under capture the kernel is captured only when
     ``ctx_bound`` is known and ``<= max_context`` (every replay is then within the claim); otherwise the graph
     captures the NATIVE layer (a clean refusal: the replay is the framework's own code) and ONE loud
     ``[mk_claims] REFUSED graph capture ...`` line is printed at start-up (capture time) naming the deployment
     bound, ``max_context`` and the fix (serve with a maximum model length <= max_context + 1).
     ``MK_GUARD_STRICT=1`` raises ``ClaimRefusal`` there instead (fail at start-up).
   A context view that is missing, malformed or carries a ``problem`` refuses (fail closed).
3. **Order**: identity, then the step (``mk_runtime.step``: draft step, phase, width), then the context -- before
   ``guard.admit`` and before any state is built. Every refusal is native, logged once per (layer, reason) as
   ``[mk_step] {"event": "skipped", "claim": "layer" | "context" | "step", ...}`` (the line tools already parse;
   never an ``engaged`` / ``refused`` guard event).

Hot path: identity is one dict lookup after the first call; the step and context checks read plain ints.
"""

from __future__ import annotations

import json
import os
import re
import sys

SCHEMA = "mk.claims/1"
CONTEXT_SCHEMA = "mk.context_view/1"
CLAIM_KEYS = ("schema", "layers", "max_context", "layer_prefix", "num_hidden_layers", "identity",
              "max_context_by_phase")
CONTEXT_KEYS = ("ctx", "ctx_bound", "problem", "source")
LOG_TAG = "[mk_step]"           # == mk_runtime.step.LOG_TAG (skipped records)
LOUD_TAG = "[mk_claims]"
STRICT_ENV = "MK_GUARD_STRICT"  # == mk_runtime.guard.STRICT_ENV
CACHE_KEY = "_mk_claims_layer"  # per-instance identity decision (owner.__dict__)
_LOGGED = set()
_LOUD = set()


class ClaimRefusal(RuntimeError):
    """MK_GUARD_STRICT=1: a graph capture the claims cannot cover (fail at start-up instead of native)."""


def _int(v):
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def claims_problems(claims):
    """Schema problems of an adapter's ``MK_CLAIMS`` (the gate compares the values with support.json)."""
    if not isinstance(claims, dict):
        return [f"MK_CLAIMS is {type(claims).__name__}, not a dict"]
    out = []
    if claims.get("schema") != SCHEMA:
        out.append(f"MK_CLAIMS schema {claims.get('schema')!r} != {SCHEMA!r}")
    out += [f"MK_CLAIMS: unknown key {k!r}" for k in claims if k not in CLAIM_KEYS]
    layers = claims.get("layers")
    if not isinstance(layers, (list, tuple)) or not layers or any(_int(x) is None or x < 0 for x in layers):
        out.append("MK_CLAIMS layers must be a non-empty list of layer indices")
    if _int(claims.get("max_context")) is None or claims["max_context"] < 1:
        out.append("MK_CLAIMS max_context must be a positive int")
    nh = _int(claims.get("num_hidden_layers"))
    if nh is None or nh < 1:
        out.append("MK_CLAIMS num_hidden_layers must be a positive int (the TARGET config's)")
    elif isinstance(layers, (list, tuple)) and any(_int(x) is not None and x >= nh for x in layers):
        out.append(f"MK_CLAIMS layers reach num_hidden_layers {nh}")
    bp = claims.get("max_context_by_phase")
    if bp is not None and (not isinstance(bp, dict) or not all(isinstance(k, str) and _int(v) is not None and v >= 1
                                                                 for k, v in bp.items())):
        out.append("MK_CLAIMS max_context_by_phase must be {phase: positive int}")
    ident = claims.get("identity")
    if not isinstance(ident, dict) or set(ident) - {"ints", "paths"} \
            or not all(isinstance(ident.get(k, []), list) and all(isinstance(c, str) and c for c in ident.get(k, []))
                       for k in ("ints", "paths")):
        out.append("MK_CLAIMS identity must be {\"ints\": [attribute chain, ...], \"paths\": [attribute chain, ...]}")
    elif not ident.get("paths"):
        out.append("MK_CLAIMS identity needs at least one module-path chain (an index alone cannot tell a draft layer)")
    pre = claims.get("layer_prefix")
    if not isinstance(pre, str) or not pre.endswith(".") or not pre.strip("."):
        out.append("MK_CLAIMS layer_prefix must be the target model's decoder-layer module path ending in '.', "
                   "e.g. 'model.layers.'")
    return out


def _prefix_re(prefix):
    return re.compile(r"^" + re.escape(prefix) + r"(\d+)(?:\.|$)")


def _chain(obj, chain):
    for a in chain.split("."):
        obj = getattr(obj, a)
    return obj


def sources_of(owner, claims):
    """``{"ints": {chain: value}, "paths": {chain: value}}`` read from ``owner`` along ``MK_CLAIMS["identity"]``
    (AttributeError when a chain does not resolve)."""
    ident = claims.get("identity") or {}
    return {k: {c: _chain(owner, c) for c in ident.get(k) or []} for k in ("ints", "paths")}


def ctor_arg(fn, args, kwargs, name, default=None):
    """The value the call ``fn(self, *args, **kwargs)`` binds to parameter ``name`` (its default when not passed)."""
    import inspect
    try:
        ba = inspect.signature(fn).bind_partial(None, *args, **kwargs)
    except TypeError:
        return kwargs.get(name, default)
    if name in ba.arguments:
        return ba.arguments[name]
    p = inspect.signature(fn).parameters.get(name)
    return p.default if p is not None and p.default is not inspect.Parameter.empty else default


def layer_index(claims, sources):
    """``(index, why)``: the index every identity source agrees on, or None with the reason (module doc 1)."""
    if not isinstance(sources, dict):
        return None, "identity sources missing"
    ints = sources.get("ints") or {}
    paths = sources.get("paths") or {}
    if not isinstance(ints, dict) or not isinstance(paths, dict):
        return None, "identity sources malformed"
    prefix = claims.get("layer_prefix") if isinstance(claims, dict) else None
    if not isinstance(prefix, str) or not prefix:
        return None, "no layer_prefix claimed"
    rx = _prefix_re(prefix)
    seen = {}
    if not paths:
        return None, f"no module path source: the layer cannot be placed under {prefix!r}"
    for name, p in sorted(paths.items()):
        m = rx.match(p) if isinstance(p, str) else None
        if m is None:
            return None, f"{name} {p!r} is not under the target model's {prefix!r} (a draft / other model's layer?)"
        seen[name] = int(m.group(1))
    for name, v in sorted(ints.items()):
        if _int(v) is None:
            return None, f"{name} {v!r} is not an int"
        seen[name] = v
    if len(set(seen.values())) != 1:
        return None, f"identity sources disagree: {seen}"
    return next(iter(seen.values())), ""


def layer_decision(claims, sources):
    """``(ok, why, index)`` of one layer instance (not cached)."""
    bad = claims_problems(claims)
    if bad:
        return False, "claims: " + "; ".join(bad), None
    idx, why = layer_index(claims, sources)
    if idx is None:
        return False, f"layer identity unknown ({why})", None
    if idx >= claims["num_hidden_layers"]:
        return False, (f"layer {idx} >= num_hidden_layers {claims['num_hidden_layers']}: not a target decoder layer "
                       "(a draft / MTP layer?)"), idx
    if idx not in set(claims["layers"]):
        return False, f"layer {idx} is not in support.json layers (not claimed: native)", idx
    return True, "", idx


def _decide(owner, claims, sources=None):
    d = owner.__dict__
    hit = d.get(CACHE_KEY)
    if hit is not None:
        return hit
    try:
        src = (sources() if callable(sources) else sources) if sources is not None else sources_of(owner, claims)
    except Exception as e:  # noqa: BLE001 -- a renamed framework attribute: refuse, loudly
        src, err = None, f"{type(e).__name__}: {e}"
    else:
        err = None
    if err is not None:
        res = (False, f"layer identity sources could not be read ({err})", None)
    else:
        res = layer_decision(claims, src)
    d[CACHE_KEY] = res
    return res


def skip(owner, claim, step, why, stream=None):
    """One ``[mk_step] {"event": "skipped", "claim": ...}`` line per (owner, claim, step, reason)."""
    # one line per (layer, claim, phase, reason class): the numbers (context, widths) are stripped from the key, so a
    # context refusal is logged once per layer, not once per decode step (and the set stays bounded)
    k = (id(owner), claim, step[0] if step is not None else None, re.sub(r"\d+", "#", str(why)))
    if k in _LOGGED:
        return False
    _LOGGED.add(k)
    rec = {"event": "skipped", "claim": claim, "layer": type(owner).__name__,
           "index": (owner.__dict__.get(CACHE_KEY) or (None, None, None))[2],
           "step": list(step) if step is not None else None, "reason": str(why), "fallback": "native"}
    print(f"{LOG_TAG} {json.dumps(rec, sort_keys=True)}", file=stream or sys.stderr, flush=True)
    return True


def bind_layer(owner, base, claims, sources=None, stream=None):
    """At construction (the adapter's ``__init__``, after ``super().__init__``): decide the instance's identity once;
    an unclaimed instance becomes ``base`` (the stock class) for good. Returns the ``(ok, why, index)`` decision."""
    ok, why, idx = _decide(owner, claims, sources)
    if not ok:
        if not (isinstance(base, type) and isinstance(owner, base)):
            raise TypeError(f"bind_layer: {base!r} is not a base class of {type(owner).__name__}")
        skip(owner, "layer", None, why, stream)
        if type(owner).__mro__[1] is base:
            owner.__class__ = base
        # else: a class derived FROM the Mk class (SGLang llama_eagle's ``class LlamaDecoderLayer(LlamaDecoderLayer)``
        # defined after the bind): demoting it would drop its own overrides; it stays, and every call is refused by
        # the cached identity decision in ``admit`` (native through its MRO)
    return ok, why, idx


def admit_layer(owner, claims, sources=None):
    """``(ok, why)``: the instance is a claimed target layer (cached per instance)."""
    ok, why, _ = _decide(owner, claims, sources)
    return ok, why


def capturing():
    """True when this call's decision can be FROZEN into code that later runs without python: CUDA / HIP graph
    capture, or torch.compile tracing (a compiled model -- e.g. vLLM ``@support_torch_compile`` -- runs the layer's
    python forward only while Dynamo traces; the traced graph is reused for later steps). torch is read from
    sys.modules, never imported here."""
    torch = sys.modules.get("torch")
    if torch is None:
        return False
    try:
        comp = getattr(getattr(torch, "compiler", None), "is_compiling", None)
        if comp is not None and comp() is True:
            return True
    except Exception:  # noqa: BLE001 -- an old torch without torch.compiler: not tracing
        pass
    try:
        return torch.cuda.is_current_stream_capturing() is True
    except Exception:  # noqa: BLE001 -- no CUDA: not capturing
        return False


def context_view_problems(cv):
    if not isinstance(cv, dict):
        return [f"context view is {type(cv).__name__}, not a dict ({CONTEXT_SCHEMA})"]
    out = [f"context view: unknown key {k!r}" for k in cv if k not in CONTEXT_KEYS]
    for k in ("ctx", "ctx_bound"):
        v = cv.get(k)
        if v is not None and (_int(v) is None or v < 0):
            out.append(f"context view: {k} must be a non-negative int or None, not {v!r}")
    if cv.get("problem") is not None and not isinstance(cv.get("problem"), str):
        out.append("context view: problem must be a string or None")
    return out


def context_problem(claims, cv, under_capture=None, phase=None):
    """None when the call's context is within ``claims["max_context"]`` -- or, for ``phase``, within
    ``claims["max_context_by_phase"][phase]`` when the claims narrow that phase (support.json "<phase> context > N")
    -- (module doc 2), else the reason."""
    mc = _int(claims.get("max_context")) if isinstance(claims, dict) else None
    bp = claims.get("max_context_by_phase") if isinstance(claims, dict) else None
    if mc is not None and isinstance(bp, dict) and phase in bp and _int(bp[phase]) is not None:
        mc = min(mc, bp[phase])
    if mc is None:
        return "no max_context claimed"
    bad = context_view_problems(cv)
    if bad:
        return "; ".join(bad)
    if cv.get("problem"):
        return f"context unknown ({cv['problem']})"
    cap = capturing() if under_capture is None else bool(under_capture)
    if cap:
        b = cv.get("ctx_bound")
        if b is None:
            return ("graph capture: the deployment's maximum context is unknown, and a replay cannot be refused "
                    "(python does not run at replay): captured native")
        if b > mc:
            return (f"graph capture: a replay of this graph can run at a context up to {b} > max_context {mc} and "
                    f"cannot be refused at replay (python does not run then): captured native; serve with a maximum "
                    f"model length <= {mc + 1} (vLLM --max-model-len, SGLang --context-length without speculative "
                    f"decoding) to run the kernel in graphs")
        return None
    c = cv.get("ctx")
    if c is None:
        return "context of the call unknown (no CPU-resident value): native"
    if c > mc:
        return f"context {c} > max_context {mc}"
    return None


def _loud(owner, why, stream=None):
    if why not in _LOUD:
        _LOUD.add(why)
        print(f"{LOUD_TAG} REFUSED {why} [{type(owner).__name__}]", file=stream or sys.stderr, flush=True)
    if os.environ.get(STRICT_ENV) == "1":
        raise ClaimRefusal(f"{LOUD_TAG} {why}")


COMPILE_REFUSAL = ("torch.compile tracing: a traced decision is reused for later calls of any phase / width / "
                   "context without python; the claims cannot be re-checked per call: native")
DEFERRED = []                   # refusals met while tracing (no I/O inside a traced region); printed by flush_deferred


def _compiling():
    torch = sys.modules.get("torch")
    try:
        comp = getattr(getattr(torch, "compiler", None), "is_compiling", None)
        return comp is not None and comp() is True        # a real bool only (never a stand-in's truthiness)
    except Exception:  # noqa: BLE001
        return False


def flush_deferred(stream=None):
    """Print the refusals recorded while tracing (call from eager code; ``admit`` does it on its next eager call)."""
    while DEFERRED:
        why = DEFERRED.pop(0)
        if why not in _LOUD:
            _LOUD.add(why)
            print(f"{LOUD_TAG} REFUSED {why}", file=stream or sys.stderr, flush=True)


def admit(owner, claims, cases, views, sources=None, stream=None):
    """``(ok, why, step)``: identity, then the step (``mk_runtime.step``), then the context (module doc 3). ``views``
    is the call's ``(mk.step_view/1, context view)`` pair or a callable returning it (called only after the identity
    passed). ``step`` is the ``mk_runtime.step.Step`` (None when refused before it). On a refusal: one skipped line;
    a capture the claims cannot cover also prints the loud line (MK_GUARD_STRICT=1 raises)."""
    if _compiling():
        # nothing below may run inside a Dynamo trace: no views (a CPU tensor reduction), no logging; and the traced
        # decision would be reused for every later call, so the only safe one is native
        if COMPILE_REFUSAL not in DEFERRED and COMPILE_REFUSAL not in _LOUD:
            DEFERRED.append(COMPILE_REFUSAL)
        return False, COMPILE_REFUSAL, None
    if DEFERRED:
        flush_deferred(stream)
    ok, why, _ = _decide(owner, claims, sources)
    if not ok:
        skip(owner, "layer", None, why, stream)
        return False, why, None
    try:
        view, cv = views() if callable(views) else views
    except ClaimRefusal:
        raise
    except Exception as e:  # noqa: BLE001 -- a reader that cannot read: native, loudly
        why = f"the step / context views could not be read ({type(e).__name__}: {e})"
        skip(owner, "step", None, why, stream)
        return False, why, None
    from . import step as mk_step
    d = mk_step.draft_step(view)
    if d:
        skip(owner, "step", None, f"draft step: {d}", stream)
        return False, d, None
    st = mk_step.step_of(view)
    ok, why = mk_step.admit(cases, st)
    if not ok:
        skip(owner, "step", st, why, stream)
        return False, why, st
    cp = context_problem(claims, cv, phase=st[0])
    if cp is not None:
        skip(owner, "context", st, cp, stream)
        if cp.startswith("graph capture"):
            _loud(owner, cp, stream)
        return False, cp, st
    return True, "", st
