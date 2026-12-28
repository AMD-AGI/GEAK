"""An opaque layer call for a torch.compile'd model (MKCTX1 item 4: T16, vLLM ``@support_torch_compile``).

A compiled model runs a layer's python ``forward`` only while Dynamo traces it; the traced graph is then called for
every later step without guards (vLLM ``TorchCompileWithNoGuardsWrapper``). A per-call admission written in the
forward is therefore baked in at trace time, which is why ``mk_runtime.claims.admit`` refuses outright while tracing
(the layer is traced native and the kernel never runs). This module keeps the decision per call instead: while
tracing, the adapter emits ONE opaque ``torch.library`` custom op (``mk::layer_call``); Dynamo records a call node,
never its body, and the op's python -- the adapter's eager forward, ``claims.admit`` first -- runs at every call of
the traced graph with that call's views (forward context, metadata):

    from mk_runtime import claims as mk_claims, opaque as mk_opaque

    class MkLayer(_Base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            ...
            mk_claims.bind_layer(self, _Base, MK_CLAIMS)
            if type(self) is not _Base:                    # still the Mk class (claimed)
                self._mk_op_key = mk_opaque.register(self, self._mk_prefix)     # its module path: None = taken
                cc = <the compiler's CompilationConfig>
                self._mk_op_ok = bool(self._mk_op_key and mk_opaque.ensure() and
                                      mk_opaque.splitting_ok(cc.splitting_ops) and mk_opaque.graph_mode_ok(cc))

        def forward(self, hidden_states, residual, positions, **kwargs):
            if mk_opaque.tracing():
                if getattr(self, "_mk_op_ok", False) and residual is not None and not kwargs:
                    return mk_opaque.call(self, hidden_states, residual, positions)
                return super().forward(hidden_states, residual, positions, **kwargs)     # traced native
            return self._mk_eager_forward(hidden_states, residual, positions, **kwargs)  # claims first

The op must be a SPLITTING op of the compiler (vLLM ``compilation_config.splitting_ops``): a piecewise CUDA graph
replays whatever its capture recorded for a token count, mixed prefill batches included, so the op must run
eagerly between the pieces, never inside one. A FULL (uniform-decode) graph captures it whole: its python runs at
that capture, where ``claims`` applies the capture rule (the deployment bound <= max_context) -- but only when FULL
graphs replay uniform decode batches only (vLLM cudagraph_mode NONE / PIECEWISE / FULL_DECODE_ONLY /
FULL_AND_PIECEWISE): with FULL a mixed prefill + decode batch of the captured token count replays a graph whose
capture looked like a decode step (``graph_mode_ok`` False: native). Without the op in the splitting ops the adapter
must stay native under tracing (``splitting_ok`` False: fail closed).

One registry per PROCESS (``sys.modules["_mk_opaque_registry"]``), keyed by the layer's module path (a ``str``
argument of the op, stable across processes and AOT-compile caches; review MAJOR-4): every copy of this module (two
hand-backs, a reload) resolves a call to the right layer; a key already taken by another layer is refused; an op
registered by a DIFFERENT version of this file makes ``ensure`` False (native).

The op never mutates its inputs (the native layer may update them in place -- a fused add + RMSNorm -- so it gets
clones) and writes the two results into fresh outputs. torch is imported lazily (``ensure``); nothing here imports
a framework.
"""

import hashlib
import sys
import types

OP = "mk::layer_call"
GRAPH_MODES = ("NONE", "PIECEWISE", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE")
_REG_NAME = "_mk_opaque_registry"


def _registry():
    reg = sys.modules.get(_REG_NAME)
    if reg is None:
        reg = types.ModuleType(_REG_NAME)
        reg.layers, reg.owner = {}, None
        sys.modules[_REG_NAME] = reg
    return reg


def _version():
    try:
        with open(__file__, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()
    except OSError:
        return None


def register(layer, key):
    """Register ``layer`` under its module path ``key``; returns the key, or None when another layer holds it."""
    if not isinstance(key, str) or not key:
        return None
    layers = _registry().layers
    if key in layers and layers[key] is not layer:
        return None
    layers[key] = layer
    return key


def layer_of(key):
    return _registry().layers[key]


def tracing():
    """True only while torch.compile / Dynamo traces (a real bool from ``torch.compiler.is_compiling``)."""
    torch = sys.modules.get("torch")
    try:
        comp = getattr(getattr(torch, "compiler", None), "is_compiling", None)
        return comp is not None and comp() is True
    except Exception:  # noqa: BLE001
        return False


def splitting_ok(splitting_ops):
    """The op is one of the compiler's splitting ops (it runs eagerly between piecewise graphs). Only a real list /
    tuple counts (a stand-in object -- the gate's drive stubs the framework -- is never iterated)."""
    return isinstance(splitting_ops, (list, tuple)) and OP in splitting_ops


def graph_mode_ok(compilation_config):
    """The compiler's CUDA-graph mode replays FULL graphs for uniform decode batches only (or has none)."""
    mode = getattr(compilation_config, "cudagraph_mode", None)
    name = getattr(mode, "name", None)
    return isinstance(name, str) and name in GRAPH_MODES


def ensure():
    """Register ``mk::layer_call`` once per process (idempotent across copies of this file). False when this torch has
    no ``torch.library.custom_op`` or another version of this file registered the op."""
    reg = _registry()
    ver = _version()
    if reg.owner is not None:
        return reg.owner == ver and ver is not None
    try:
        import torch
        custom_op = torch.library.custom_op
    except (ImportError, AttributeError):
        return False

    @custom_op(OP, mutates_args=("out_h", "out_r"))
    def layer_call(h: torch.Tensor, r: torch.Tensor, positions: torch.Tensor, out_h: torch.Tensor,
                   out_r: torch.Tensor, layer_key: str) -> None:
        nh, nr = layer_of(layer_key)._mk_eager_forward(h.clone(), r.clone(), positions)
        out_h.copy_(nh)
        out_r.copy_(nr)

    @layer_call.register_fake
    def _(h, r, positions, out_h, out_r, layer_key):
        return None

    reg.owner = ver
    return ver is not None


def call(layer, hidden_states, residual, positions):
    """Emit the op for ``layer`` (inside a trace); returns the two outputs."""
    import torch
    out_h = torch.empty_like(hidden_states)
    out_r = torch.empty_like(residual)
    torch.ops.mk.layer_call(hidden_states, residual, positions, out_h, out_r, str(layer._mk_op_key))
    return out_h, out_r
