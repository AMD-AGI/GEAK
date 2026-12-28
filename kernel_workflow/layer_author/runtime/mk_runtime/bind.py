"""The declared bind of a hand-back (MKHAND1): every place the framework holds the stock layer class, replaced by the
hand-back's Mk class -- fail closed.

Why: a module-attribute rebind (``candidate_bind`` kind ``rebind``: ``setattr(module, "Layer", MkLayer)``) does not
reach code that captured the class object earlier. SGLang 512127045d ``Qwen3MoeModel.__init__(...,
decoder_layer_type=Qwen3MoeDecoderLayer)`` is a DEFAULT ARGUMENT bound when the class was defined, and
``Qwen3MoeForCausalLM.model_cls = Qwen3MoeModel`` a class attribute: the T15 server built stock layers and the kernel
never ran, while every gate passed. The declared form names each such site; ``install`` checks that every site holds
exactly the stock class object (``is``) BEFORE it changes any, then replaces them all. A site holding anything else
(a framework change, another overlay) raises ``BindError`` -- the overlay runtime treats a required installer's
exception as fatal (exit 70), never a silent stock server.

``kernel_src/mk_bind.json`` (``schema mk.bind/1``)::

    {"schema": "mk.bind/1",
     "target": "sglang.srt.models.qwen3_moe:Qwen3MoeDecoderLayer",     # == meta.candidate_bind.target
     "impl": "mk_adapter:MkQwen3MoeDecoderLayer",                       # == candidate_bind impl_module:impl_attr
     "sites": [
       {"kind": "module_attr", "at": "sglang.srt.models.qwen3_moe:Qwen3MoeDecoderLayer"},
       {"kind": "default_arg", "at": "sglang.srt.models.qwen3_moe:Qwen3MoeModel.__init__",
        "param": "decoder_layer_type"},
       {"kind": "class_attr", "at": "some.module:SomeModel", "attr": "layer_cls"}]}

Site kinds: ``module_attr`` (``at`` = ``module:attr``), ``default_arg`` (``at`` = ``module:Qual.name`` of a function
or method, ``param`` = a parameter with a default: positional ``__defaults__`` or keyword-only ``__kwdefaults__``),
``class_attr`` (``at`` = ``module:Class``, ``attr`` = a name in that class's own ``__dict__``). Every site must hold
the stock class (``target``) object itself. ``refs(stock, modules)`` lists the places that still hold it (discovery
for the author and the hand-back gate; a draft model's own reference is expected to stay stock). ``refs`` sees module
globals, function defaults and class attributes only -- not registries in dicts / lists, ``functools.partial``,
closures or nested classes: check the model build (the gate does) rather than trusting it alone.

Deployment: ``overlay_setup.py add-declared-bind --overlay <ov> --ks <kernel_src>`` registers ``installer_text`` as a
REQUIRED installer (never the non-fatal module-attribute ``rebinds`` list); the gate's model build imports the same
installer text.

Import is pure python (the framework modules are imported by ``install`` / ``resolve`` only).
"""

from __future__ import annotations

import importlib
import inspect
import json
import os
import sys
import types

SCHEMA = "mk.bind/1"
BIND_FILE = "mk_bind.json"
KINDS = ("module_attr", "default_arg", "class_attr")
LOG_TAG = "[mk_bind]"
STOCK_ATTR = "_mk_bind_stock"    # set on the impl class by install: the stock class it replaced


class BindError(RuntimeError):
    """A declared site does not hold the stock class (or cannot be resolved): nothing was changed."""


def _obj(spec):
    mod, _, path = str(spec).partition(":")
    if not mod or not path:
        raise BindError(f"{spec!r} is not module:qualname")
    o = importlib.import_module(mod)
    for p in path.split("."):
        o = getattr(o, p)
    return o


def spec_problems(spec):
    """Schema problems of an ``mk_bind.json`` dict (no import)."""
    if not isinstance(spec, dict):
        return [f"{BIND_FILE} is not a JSON object"]
    out = []
    if spec.get("schema") != SCHEMA:
        out.append(f"{BIND_FILE} schema {spec.get('schema')!r} != {SCHEMA!r}")
    for k in ("target", "impl"):
        v = spec.get(k)
        if not isinstance(v, str) or v.count(":") != 1 or not all(v.split(":")):
            out.append(f"{BIND_FILE} {k} must be 'module:qualname'")
    sites = spec.get("sites")
    if not isinstance(sites, list) or not sites:
        out.append(f"{BIND_FILE} sites must be a non-empty list")
        return out
    seen = set()
    for i, s in enumerate(sites):
        if not isinstance(s, dict) or s.get("kind") not in KINDS:
            out.append(f"{BIND_FILE} sites[{i}]: kind must be one of {KINDS}")
            continue
        at = s.get("at")
        if not isinstance(at, str) or at.count(":") != 1 or not all(at.split(":")):
            out.append(f"{BIND_FILE} sites[{i}]: at must be 'module:qualname'")
        need = {"default_arg": "param", "class_attr": "attr"}.get(s["kind"])
        if need and not isinstance(s.get(need), str):
            out.append(f"{BIND_FILE} sites[{i}]: {s['kind']} needs {need!r}")
        extra = set(s) - {"kind", "at", "param", "attr"}
        if extra:
            out.append(f"{BIND_FILE} sites[{i}]: unknown keys {sorted(extra)}")
        key = (s.get("kind"), at, s.get("param"), s.get("attr"))
        if key in seen:
            out.append(f"{BIND_FILE} sites[{i}]: duplicate site")
        seen.add(key)
    if isinstance(spec.get("target"), str) and not any(
            isinstance(s, dict) and s.get("kind") == "module_attr" and s.get("at") == spec["target"] for s in sites):
        out.append(f"{BIND_FILE} sites lack the module_attr site of the target itself ({spec.get('target')})")
    return out


def load(ks):
    """``mk_bind.json`` of kernel_src ``ks`` (None when absent)."""
    p = os.path.join(ks, BIND_FILE)
    if not os.path.isfile(p):
        return None
    with open(p) as fh:
        return json.load(fh)


class _Site:
    def __init__(self, s):
        self.s = s
        self.kind = s["kind"]

    def __repr__(self):
        s = self.s
        return f"{s['kind']} {s['at']}" + (f" {s.get('param') or s.get('attr')}" if self.kind != "module_attr" else "")

    def resolve(self):
        """(get, set) closures of the site; BindError when it cannot be resolved."""
        s = self.s
        try:
            if self.kind == "module_attr":
                mod, _, attr = s["at"].partition(":")
                m = importlib.import_module(mod)
                if "." in attr:
                    raise BindError(f"{self!r}: module_attr must name a module-level attribute")
                if attr not in vars(m):
                    raise BindError(f"{self!r}: {mod} has no attribute {attr}")
                return (lambda: vars(m)[attr]), (lambda v: setattr(m, attr, v))
            if self.kind == "class_attr":
                cls = _obj(s["at"])
                if not isinstance(cls, type):
                    raise BindError(f"{self!r}: {s['at']} is not a class")
                if s["attr"] not in cls.__dict__:
                    raise BindError(f"{self!r}: {s['at']} has no own class attribute {s['attr']!r}")
                return (lambda: cls.__dict__[s["attr"]]), (lambda v: setattr(cls, s["attr"], v))
            fn = _obj(s["at"])
            fn = getattr(fn, "__func__", fn)
            if not isinstance(fn, types.FunctionType):
                raise BindError(f"{self!r}: {s['at']} is not a python function")
            p = s["param"]
            kw = fn.__kwdefaults__ or {}
            if p in kw:
                return (lambda: fn.__kwdefaults__[p]), (lambda v: fn.__kwdefaults__.__setitem__(p, v))
            params = list(inspect.signature(fn).parameters.values())
            pos = [x.name for x in params if x.default is not inspect.Parameter.empty
                   and x.kind in (x.POSITIONAL_ONLY, x.POSITIONAL_OR_KEYWORD)]
            if p not in pos:
                raise BindError(f"{self!r}: {s['at']} has no parameter {p!r} with a default")
            i = len(fn.__defaults__) - len(pos) + pos.index(p)

            def put(v):
                d = list(fn.__defaults__)
                d[i] = v
                fn.__defaults__ = tuple(d)
            return (lambda: fn.__defaults__[i]), put
        except BindError:
            raise
        except Exception as e:  # noqa: BLE001 -- a renamed framework object: fail closed
            raise BindError(f"{self!r}: cannot resolve ({type(e).__name__}: {e})") from e


def resolve(spec):
    """``(stock, impl, [(site, get, set)])``; BindError on any schema / resolution problem."""
    bad = spec_problems(spec)
    if bad:
        raise BindError("; ".join(bad))
    stock, impl = _obj(spec["target"]), _obj(spec["impl"])
    if stock is impl:           # installed already: the module attribute holds the impl; the stock is recorded on it
        stock = impl.__dict__.get(STOCK_ATTR)
    if not (isinstance(stock, type) and isinstance(impl, type) and issubclass(impl, stock) and impl is not stock):
        raise BindError(f"impl {spec['impl']} is not a strict subclass of target {spec['target']}")
    return stock, impl, [(_Site(s),) + _Site(s).resolve() for s in spec["sites"]]


def own_ks():
    """The kernel_src this module was delivered in (``<ks>/mk_runtime/bind.py``)."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def install(spec_or_ks=None, stream=None):
    """Install every site of ``spec_or_ks`` (an ``mk.bind/1`` dict or a kernel_src dir; default: the kernel_src this
    file was delivered in -- the overlay installer form, ``installer_text``). Every site must hold the stock class
    (or already the impl: idempotent) before ANY is changed; else ``BindError``. A write that fails half-way puts the
    sites already written back to the stock class before raising. Returns the records."""
    if spec_or_ks is None:
        spec_or_ks = own_ks()
    if isinstance(spec_or_ks, str) and spec_or_ks not in sys.path:
        sys.path.insert(0, spec_or_ks)        # the impl module (mk_adapter) lives in this kernel_src
    spec = load(spec_or_ks) if isinstance(spec_or_ks, str) else spec_or_ks
    if spec is None:
        raise BindError(f"no {BIND_FILE} in {spec_or_ks}")
    stock, impl, sites = resolve(spec)
    wrong = []
    for site, get, _ in sites:
        cur = get()
        if cur is not stock and cur is not impl:
            wrong.append(f"{site!r} holds {getattr(cur, '__module__', '?')}.{getattr(cur, '__qualname__', cur)!s}, "
                         f"not the stock {stock.__module__}.{stock.__qualname__}")
    if wrong:
        raise BindError("bind refused, nothing changed: " + "; ".join(wrong))
    setattr(impl, STOCK_ATTR, stock)
    out, done = [], []
    for site, get, put in sites:
        was = "impl" if get() is impl else "stock"
        try:
            put(impl)
            if get() is not impl:
                raise BindError(f"{site!r}: the write did not hold")
        except BaseException:
            for _s, _g, _p in done:               # roll back: never a half-bound process
                try:
                    _p(stock)
                except Exception:  # noqa: BLE001
                    pass
            raise
        done.append((site, get, put))
        out.append({"site": repr(site), "was": was})
        print(f"{LOG_TAG} {site!r}: {stock.__qualname__} -> {impl.__module__}.{impl.__qualname__}"
              + (" (already)" if was == "impl" else ""), file=stream or sys.stderr, flush=True)
    return out


INSTALLER_MODULE = "mk_bind_installer"


def installer_text(ks):
    """The overlay installer for a hand-back's declared bind (``overlay_setup.py add-declared-bind`` writes it;
    the hand-back gate's model build imports the same text): ``install()`` with no argument, required (a failure
    exits the server, 70)."""
    return (f'''"""mk_bind installer (generated by mk_runtime.bind.installer_text): the hand-back's declared bind."""
import sys

KS = {ks!r}


def install():
    if KS not in sys.path:
        sys.path.insert(0, KS)
    from mk_runtime import bind
    return bind.install(KS)
''')


def write_installer(dst_dir, ks):
    """Write ``<dst_dir>/mk_bind_installer.py`` for kernel_src ``ks``; returns its path."""
    os.makedirs(dst_dir, exist_ok=True)
    p = os.path.join(dst_dir, INSTALLER_MODULE + ".py")
    with open(p, "w") as fh:
        fh.write(installer_text(os.path.abspath(ks)))
    return p


def uninstall(spec, stream=None):
    """Put the stock class back on every site that holds the impl (tests / the gate's model build)."""
    stock, impl, sites = resolve(spec)
    for site, get, put in sites:
        if get() is impl:
            put(stock)


def refs(stock, modules=None, prefix=None):
    """Places in loaded modules that hold ``stock``: ``[{kind, at, param|attr}]`` in the site format. ``modules``:
    module names to scan (default: every loaded module whose name starts with ``prefix``, default the stock's top
    package)."""
    top = prefix or stock.__module__.split(".")[0]
    names = sorted(modules) if modules is not None else sorted(n for n in list(sys.modules) if n == top
                                                               or n.startswith(top + "."))
    out, seen = [], set()

    def fn_sites(qual, fn, modname):
        fn = getattr(fn, "__func__", fn)
        if not isinstance(fn, types.FunctionType) or id(fn) in seen:
            return
        seen.add(id(fn))
        try:
            params = list(inspect.signature(fn).parameters.values())
        except (TypeError, ValueError):
            return
        for x in params:
            if x.default is stock:
                out.append({"kind": "default_arg", "at": f"{modname}:{qual}", "param": x.name})

    for n in names:
        m = sys.modules.get(n)
        if m is None:
            continue
        for k, v in list(vars(m).items()):
            if v is stock:
                out.append({"kind": "module_attr", "at": f"{n}:{k}"})
            elif isinstance(v, types.FunctionType) and v.__module__ == n:
                fn_sites(k, v, n)
            elif isinstance(v, type) and v.__module__ == n:
                for ck, cv in list(vars(v).items()):
                    if cv is stock:
                        out.append({"kind": "class_attr", "at": f"{n}:{v.__qualname__}", "attr": ck})
                    elif isinstance(cv, (types.FunctionType, staticmethod, classmethod)):
                        fn_sites(f"{v.__qualname__}.{ck}", getattr(cv, "__func__", cv), n)
    return out


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="schema + every site holds the stock class (nothing changed)")
    c.add_argument("ks")
    r = sub.add_parser("refs", help="places that hold the stock class of <ks>/mk_bind.json target")
    r.add_argument("ks")
    a = ap.parse_args(argv)
    spec = load(a.ks)
    if spec is None:
        print(f"no {BIND_FILE} in {a.ks}")
        return 2
    if a.cmd == "check":
        try:
            stock, impl, sites = resolve(spec)
        except BindError as e:
            print(f"FAIL {e}")
            return 1
        wrong = [repr(s) for s, get, _ in sites if get() is not stock]
        print(json.dumps({"ok": not wrong, "sites": [repr(s) for s, _, _ in sites], "not_stock": wrong}, indent=1))
        return 0 if not wrong else 1
    stock = _obj(spec["target"])
    print(json.dumps(refs(stock), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
