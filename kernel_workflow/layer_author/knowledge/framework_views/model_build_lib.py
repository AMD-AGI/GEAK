"""Shared part of the ``<framework>_<version>/model_build.py`` recipes (MKHAND1, the hand-back gate's model build).

A recipe builds the framework's REAL model class for a checkpoint on ``torch.device("meta")`` on the CPU (GPUs
hidden; whatever the framework queries at import is patched IN THE RECIPE'S PROCESS ONLY, never in the installed
package), after installing the hand-back's declared bind exactly as a deployment would (``kernel_src/mk_bind.json``,
``mk.bind/1``; a hand-back without one: the ``candidate_bind`` module-attribute rebind it declared), and prints ONE line
``MK_MODEL_BUILD {json}``::

    {"model_class", "num_hidden_layers", "bind": [...install records...] | {"error"},
     "layers": [{"index", "path", "cls", "is_impl", "decision"}],      # every module of the target class (or a subclass)
     "draft": {"method", "model_class", "layers": [...]} | {"skipped": why} | {"error": why},
     "patches": [...], "notes": [...],
     "engine_mode": {"judged": {"compiled", ...}, "deployed": {"compiled", "traced_by", ...}}}   # MKCA4 (below)

``decision`` is the instance's ``mk_runtime.claims`` identity decision (``[ok, why, index]``) or null (an adapter
without run-time claims). The gate (``handback_check.model_build_problems``) requires: the ``is_impl`` indices ==
support.json ``layers``; every Mk instance admitted by its own identity; one module per index; ``len(layers)`` ==
num_hidden_layers; no draft layer ``is_impl``. Nothing here imports torch / a framework at import time.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import traceback

TAG = "MK_MODEL_BUILD "
HERE = os.path.dirname(os.path.abspath(__file__))
LA = os.path.dirname(os.path.dirname(HERE))
_IDX = re.compile(r"(?:^|\.)layers\.(\d+)$")


def parser(doc):
    ap = argparse.ArgumentParser(description=doc)
    ap.add_argument("--model", required=True)
    ap.add_argument("--ks", required=True, help="the hand-back's kernel_src")
    ap.add_argument("--target", required=True, help="candidate_bind.target module:Class")
    ap.add_argument("--impl", default=None, help="impl_module:impl_attr (default: mk_bind.json impl)")
    ap.add_argument("--serve-flags", default="[]", help="JSON list: meta.regime.serve_flags")
    ap.add_argument("--draft", action="store_true", help="also build the draft (MTP / NextN) model")
    ap.add_argument("--num-layers", type=int, default=None, help="reduced config (tests of the recipe only)")
    ap.add_argument("--judged-engine", default=None,
                    help="JSON dict: meta.regime.engine, the harness engine the gates judged the kernel in (MKCA4)")
    return ap


def judge_bind():
    """The judge's own mk_runtime/bind.py (by file, under a private name: never the hand-back's copy)."""
    p = os.path.join(LA, "runtime", "mk_runtime", "bind.py")
    spec = importlib.util.spec_from_file_location("_mk_judge_bind", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def bind_spec(ks, target, impl):
    """``(spec, how)``: the hand-back's mk_bind.json, else its candidate_bind as a module-attribute rebind."""
    p = os.path.join(ks, "mk_bind.json")
    if os.path.isfile(p):
        with open(p) as fh:
            return json.load(fh), "mk_bind.json"
    if not impl:
        raise SystemExit("no mk_bind.json and no --impl")
    return ({"schema": "mk.bind/1", "target": target, "impl": impl,
             "sites": [{"kind": "module_attr", "at": target}]}, "candidate_bind rebind (no mk_bind.json)")


def install_bind(ks, target, impl, out):
    """Install the hand-back's bind THE WAY A DEPLOYMENT DOES (``out["bind"]``); returns ``(stock, impl_cls)`` or
    ``(stock, None)`` on failure. A declared bind (``kernel_src/mk_bind.json``): the installer text of the hand-back's
    own ``mk_runtime/bind.py`` (what ``overlay_setup.py add-declared-bind`` writes) is written to a scratch dir,
    imported and its ``install()`` called. Without one: the ``candidate_bind`` module-attribute rebind (the overlay's
    ``rebinds`` form)."""
    import tempfile
    B = judge_bind()
    spec, how = bind_spec(ks, target, impl)
    stock = B._obj(spec["target"])
    try:
        if how == "mk_bind.json":
            hb = os.path.join(ks, "mk_runtime", "bind.py")
            hspec = importlib.util.spec_from_file_location("_mk_hb_bind_writer", hb)
            hmod = importlib.util.module_from_spec(hspec)
            hspec.loader.exec_module(hmod)
            d = tempfile.mkdtemp(prefix="mk_bind_ov_")
            hmod.write_installer(d, ks)
            sys.path.insert(0, d)
            inst = importlib.import_module(hmod.INSTALLER_MODULE)
            recs = inst.install()
            how = "overlay installer (mk_bind.json, add-declared-bind)"
        else:
            if ks not in sys.path:
                sys.path.insert(0, ks)
            recs = B.install(spec, stream=sys.stderr)
        implc = B._obj(spec["impl"])
        stock = implc.__dict__.get(B.STOCK_ATTR) or stock
        out["bind"] = {"how": how, "sites": recs}
        return stock, implc
    except Exception as e:  # noqa: BLE001 -- a refused bind is the result
        out["bind"] = {"how": how, "error": f"{type(e).__name__}: {e}"}
        return stock, None


def layer_records(model, stock, impl):
    """Every module of the stock class (or a subclass) in ``model``: index from the module path."""
    out = []
    for name, m in model.named_modules():
        if not isinstance(m, stock):
            continue
        mm = _IDX.search(name)
        dec = m.__dict__.get("_mk_claims_layer")
        out.append({"index": int(mm.group(1)) if mm else None, "path": name,
                    "deploy_max": m.__dict__.get("_mk_deploy_max"),
                    "cls": f"{type(m).__module__}.{type(m).__qualname__}",
                    "is_impl": impl is not None and type(m) is impl,
                    "is_mk": impl is not None and isinstance(m, impl),      # the Mk class or a class derived from it
                    "decision": list(dec) if isinstance(dec, tuple) else None})
    return out


def emit(out):
    print(TAG + json.dumps(out, default=repr), flush=True)


CACHE_ENV = ("VLLM_CACHE_ROOT", "XDG_CACHE_HOME", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "VLLM_CONFIG_ROOT",
             "AITER_JIT_DIR_USER", "TMPDIR")   # MKCA4: TMPDIR -- aiter (ca4 image) merges its tuned-GEMM configs into
                                              # <tempdir>/aiter_configs at import (aiter/jit/core.py:646-660)


def private_caches():
    """Every cache of this process in its own scratch dir (``MK_BUILD_SCRATCH`` or a new temp dir): a shared
    framework cache is neither read-modified nor written by the build."""
    import tempfile
    root = os.environ.get("MK_BUILD_SCRATCH") or tempfile.mkdtemp(prefix="mk_model_build_")
    for k in CACHE_ENV:
        d = os.path.join(root, k.lower())
        os.makedirs(d, exist_ok=True)
        os.environ[k] = d
    tempfile.tempdir = os.environ["TMPDIR"]       # gettempdir() may already have been cached (mkdtemp above)
    return root


def fake_triton_target(arch="gfx942", warp=64):
    """Kernel modules that query ``triton.runtime.driver.active.get_current_target()`` at IMPORT (e.g. aiter's gated
    delta net autotune configs) find no driver without a GPU: give triton a driver whose only answer is the target;
    any other driver call raises (nothing is compiled or launched in a model build)."""
    try:
        import triton
        from triton.backends.compiler import GPUTarget
    except Exception:  # noqa: BLE001 -- no triton: nothing to do
        return None

    class _TargetOnlyDriver:
        def get_current_target(self):
            return GPUTarget("hip", arch, warp)

        def __getattr__(self, name):
            raise RuntimeError(f"triton driver.{name}: no GPU in the model build (CPU, meta device)")
    triton.runtime.driver.set_active(_TargetOnlyDriver())
    return f"triton.runtime.driver.set_active(target-only hip {arch})"


def run(main):
    """Run a recipe's ``main(out)`` and always print the result line (an exception is ``error``)."""
    out = {"layers": [], "notes": [], "scratch": private_caches()}
    try:
        main(out)
    except BaseException as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {str(e)[:600]} | {traceback.format_exc()[-1500:]}"
    emit(out)
    return 0 if not out.get("error") else 1


# --- MKCA4 engine mode: does the adapter's python run per call (judged engine vs deployed engine) --------------------
# ``out["engine_mode"] = {"judged": rec, "deployed": rec}``; ``rec["compiled"]``: True = the deployment torch.compiles
# a module at or above a target-class layer (Dynamo traces the adapter once, the server replays the trace: the python
# does not run per call), False = nothing above the layer is compiled, None = cannot tell (the gate fails closed).
# Plain CUDA-graph capture is not a mode here: the harness captures its own graphs (census DG-8).

ENGINE_MODE_OP = "mk::layer_call"       # == mk_runtime.opaque.OP (mkctx1)


def is_torch_compiled(m):
    """``torch.compile(module)``'s wrapper (``torch._dynamo.eval_frame.OptimizedModule``), by name: no import."""
    return any(c.__name__ == "OptimizedModule" and c.__module__.startswith("torch._dynamo") for c in type(m).__mro__)


def traced_by(model, paths, decide):
    """``(traced, unknown)``: the modules on the path from ``model`` down to each layer path (the root, every ancestor,
    the layer itself) that ``decide(module)`` says compile it (True) or cannot tell about (None); a torch.compile'd
    module is always traced. A path ``model`` does not have, or no path at all, is unknown."""
    mods = dict(model.named_modules())
    traced, unknown, seen = [], [], set()
    if not paths:
        return [], [{"path": "<no layer>", "why": "no target-class layer in the built model"}]
    for p in paths:
        parts = p.split(".") if p else []
        if p not in mods:
            unknown.append({"path": p, "why": "not a module path of the built model"})
            continue
        for i in range(len(parts) + 1):
            a = ".".join(parts[:i])
            if a in seen:
                continue
            seen.add(a)
            m = mods[a]
            d = True if is_torch_compiled(m) else decide(m)
            rec = {"path": a, "cls": f"{type(m).__module__}.{type(m).__qualname__}"}
            if d is True:
                traced.append(rec)
            elif d is not False:
                unknown.append(rec)
    return traced, unknown


def mode_record(source, *, whole_model, traced, unknown, **extra):
    """One side's record: compiled True when the whole model is compiled or a module above a layer is traced; None
    when that cannot be told; else False."""
    if whole_model is True or traced:
        compiled = True
    elif whole_model is None or unknown:
        compiled = None
    else:
        compiled = False
    return dict({"source": source, "compiled": compiled, "whole_model_compile": whole_model, "traced_by": traced,
                 "unknown": unknown}, **extra)


def engine_mode_side(out, side, fn):
    """``out["engine_mode"][side] = fn()``; an exception is the side's ``error`` (compiled unknown)."""
    em = out.setdefault("engine_mode", {})
    try:
        em[side] = fn()
    except Exception as e:  # noqa: BLE001 -- an unresolved side is unknown, never eager
        em[side] = {"compiled": None, "error": f"{type(e).__name__}: {str(e)[:400]}"}
