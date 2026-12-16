#!/usr/bin/env python3
"""Structural facts read off a layer's model source (AST only; nothing is imported or executed).

Some backend-table inputs are set by the model's own code and never reach a config field or a
tensor: the router's ``scoring_func="sigmoid"``, ``renormalize=config.norm_topk_prob``, the gate's
``out_dtype=torch.float32``, the class a decoder layer instantiates for ``self.input_layernorm``.
Freeze records the layer's ``target_callable`` (``pkg.module:Class.forward``) and the framework
commit; this module parses that module's file in the framework checkout and reports

- ``calls``: every call to a callable whose (last) name is in ``CALLS`` -> list of
  ``{kw: value}``; values are literals, ``torch.<dtype>`` as a format name (``"fp32"``),
  ``config.<field>`` resolved through the model config (left as ``{"config": field}`` when absent),
  or ``{"unresolved": "<source text>"}``;
- ``attrs``: ``{attr: class name}`` for ``self.<attr> = <Class>(...)`` in the decoder-layer class
  (and every class of the module, keyed ``Class.attr``); the last assignment wins. ``attrs_all`` (keyed
  ``Class.attr``) lists every class an attribute is assigned (an ``if`` / ``else`` choosing between two).

``kw(src, calls, name, absent=...)`` picks one keyword across calls of the given names: the value
when every call that passes it agrees, ``absent`` when no call passes it, None when they disagree.
A fact that cannot be read stays None -- the caller reports it missing, never guesses.
"""

from __future__ import annotations

import ast
import os

CALLS = ("FusedMoE", "FusedMoEFactory", "SharedFusedMoE", "GateLinear", "ReplicatedLinear",
         "get_rope", "Attention", "RMSNorm", "GemmaRMSNorm",
         # OT-A1: the clamped SwiGLU's alpha / beta (keywords or positional arguments;
         # vllm/model_executor/layers/activation.py:222-226)
         "SiluAndMulWithClamp",
         # MLA attention modules: the softmax scale is their 3rd positional argument / ``scale=``
         # (vllm/model_executor/layers/mla.py:44-56, attention/mla_attention.py MLAAttention)
         "MultiHeadLatentAttentionWrapper", "MLAAttention",
         # SGLang MoE blocks: the routing keywords go to TopK(...), the experts are built through the class
         # get_moe_impl_class() returned (``experts_type(...)``), the attention module is RadixAttention
         "TopK", "experts_type", "RadixAttention")
MLA_CALLS = ("MultiHeadLatentAttentionWrapper", "MLAAttention")
DTYPES = {"float32": "fp32", "float": "fp32", "bfloat16": "bf16", "float16": "fp16", "half": "fp16"}


def module_file(target_callable, src_root):
    """``vllm.model_executor.models.x:Cls.forward`` -> ``<src_root>/vllm/model_executor/models/x.py``."""
    mod = (target_callable or "").split(":", 1)[0]
    if not mod or not src_root:
        return None
    p = os.path.join(src_root, *mod.split(".")) + ".py"
    return p if os.path.isfile(p) else None


def _value(node, cfg, assigns):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Attribute):
        base = node.value
        if isinstance(base, ast.Name) and base.id == "torch" and node.attr in DTYPES:
            return DTYPES[node.attr]
        if isinstance(base, ast.Name) and base.id == "config":
            return cfg[node.attr] if node.attr in (cfg or {}) else {"config": node.attr}
        # self.<x>.<kw>: the keyword ``kw`` of the call assigned to self.<x> (one level)
        if (isinstance(base, ast.Attribute) and isinstance(base.value, ast.Name)
                and base.value.id == "self" and base.attr in assigns):
            call = assigns[base.attr]
            for k in call.keywords:
                if k.arg == node.attr:
                    return _value(k.value, cfg, {})
    return {"unresolved": ast.unparse(node)}


def _call_name(call):
    f = call.func
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        return f.attr
    return None


def read(target_callable, src_root, cfg=None):
    """``{"file", "layer_class", "calls", "attrs"}``; ``file`` None when the source is not found."""
    path = module_file(target_callable, src_root)
    out = {"file": path, "layer_class": None, "calls": {}, "attrs": {},
           # additive (M4): the checkout root, the module's ``from X import name`` table and every
           # ``self.<attr> = <Call>(...)`` / ``self.<attr>: T = <Call>(...)`` of every class, so a
           # module handed to another constructor (``router=self.x``, ``runner_args={...: self.y}``)
           # can be followed to its own constructor keywords and class
           "src_root": src_root, "imports": {}, "attr_calls": {}}
    if not path:
        return out
    try:
        tree = ast.parse(open(path).read())
    except (OSError, SyntaxError):
        out["file"] = None
        return out
    cls_name = (target_callable.split(":", 1)[1].split(".")[0] if ":" in target_callable else None)
    out["layer_class"] = cls_name
    out["imports"] = _imports(tree, (target_callable or "").split(":", 1)[0])
    for cls in [n for n in tree.body if isinstance(n, ast.ClassDef)]:
        for node in ast.walk(cls):
            tgt = val = None
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                tgt, val = node.targets[0], node.value
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                tgt, val = node.target, node.value
            if (isinstance(val, ast.Call) and _call_name(val) and isinstance(tgt, ast.Attribute)
                    and isinstance(tgt.value, ast.Name) and tgt.value.id == "self"):
                out["attr_calls"].setdefault(f"{cls.name}.{tgt.attr}", []).append(
                    {"call": _call_name(val),
                     "kwargs": {k.arg: _value(k.value, cfg or {}, {}) for k in val.keywords if k.arg},
                     # additive (V6): the positional arguments as source text
                     "args": [ast.unparse(a) for a in val.args]})
        assigns = {}
        for node in ast.walk(cls):
            if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                    and len(node.targets) == 1 and isinstance(node.targets[0], ast.Attribute)
                    and isinstance(node.targets[0].value, ast.Name) and node.targets[0].value.id == "self"):
                assigns[node.targets[0].attr] = node.value
                cname = _call_name(node.value)
                if cname:
                    # additive (OT-A1 R5): every class the attribute is assigned, in ast.walk order (``attrs``
                    # keeps the last one; e.g. an act_fn chosen by an if / else lists both)
                    alts = out.setdefault("attrs_all", {}).setdefault(f"{cls.name}.{node.targets[0].attr}", [])
                    if cname not in alts:
                        alts.append(cname)
                    out["attrs"][f"{cls.name}.{node.targets[0].attr}"] = cname
                    if cls.name == cls_name:
                        out["attrs"][node.targets[0].attr] = cname
                        # the decoder layer's submodule constructor keywords, as source text
                        out.setdefault("attr_kwargs", {})[node.targets[0].attr] = {
                            k.arg: ast.unparse(k.value) for k in node.value.keywords if k.arg}
        # every `self.<attr> = <expr>` of the class, as source text (several = ambiguous)
        exprs = {}
        for node in ast.walk(cls):
            if (isinstance(node, (ast.Assign, ast.AugAssign)) and
                    any(isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self"
                        for t in (node.targets if isinstance(node, ast.Assign) else [node.target]))):
                for t in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                    if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                        exprs.setdefault(t.attr, []).append(
                            None if isinstance(node, ast.AugAssign) else ast.unparse(node.value))
        for node in ast.walk(cls):
            if isinstance(node, ast.Call) and _call_name(node) in CALLS:
                kws = {k.arg: _value(k.value, cfg or {}, assigns) for k in node.keywords if k.arg}
                if node.args:
                    kws["_args"] = [ast.unparse(a) for a in node.args]
                kws["_class"] = cls.name
                out["calls"].setdefault(_call_name(node), []).append(kws)
        out.setdefault("self_exprs", {})[cls.name] = exprs
    return out


def _arith(expr, env):
    """A float from a numeric expression over ``env`` names (+ - * / ** and parentheses only)."""
    import operator
    ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
           ast.Pow: operator.pow}

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.Name) and n.id in env:
            return env[n.id]
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "self" and n.attr in env:
            return env[n.attr]
        if isinstance(n, ast.BinOp) and type(n.op) in ops:
            return ops[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            v = ev(n.operand)
            return -v if isinstance(n.op, ast.USub) else v
        raise ValueError(ast.unparse(n))
    return float(ev(ast.parse(expr, mode="eval")))


def attention_scale(src, env, calls=("Attention",)):
    """The softmax scale the layer passes to ``Attention`` (its 3rd positional argument or ``scale=``):
    a literal, or ``self.<attr>`` assigned exactly once in the same class by an arithmetic expression
    over ``env`` (e.g. ``self.head_dim ** -0.5`` with env {"head_dim": 192}). None otherwise (a
    second assignment, an mscale correction, a call: the Contract reads it from the layer).
    ``calls``: the attention constructors read (``MLA_CALLS`` for an MLA layer's latent attention)."""
    # only the attention class this decoder layer instantiates (a module may define several and pick
    # one through a variable: then nothing is attributed)
    cls = attr_class(src, "self_attn")
    calls = [c for n in calls for c in (src or {}).get("calls", {}).get(n, []) if cls and c.get("_class") == cls]
    if not calls:
        return None
    vals = set()
    for c in calls:
        arg = c.get("scale")
        text = arg if isinstance(arg, (int, float)) else (
            arg.get("unresolved") if isinstance(arg, dict) else None)
        if text is None and len(c.get("_args") or []) >= 3:
            text = c["_args"][2]
        if isinstance(text, (int, float)):
            vals.add(float(text))
            continue
        if not isinstance(text, str):
            return None
        try:
            vals.add(_arith(text, env))
            continue
        except (ValueError, SyntaxError, ZeroDivisionError, TypeError):
            pass
        node = ast.parse(text, mode="eval").body
        if not (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self"):
            return None
        defs = ((src.get("self_exprs") or {}).get(c.get("_class")) or {}).get(node.attr) or []
        if len(defs) != 1 or defs[0] is None:
            return None
        try:
            vals.add(_arith(defs[0], env))
        except (ValueError, SyntaxError, ZeroDivisionError, TypeError):
            return None
    return vals.pop() if len(vals) == 1 else None


def kw(src, names, key, *, absent=None):
    """One keyword across the calls ``names``: the agreed value, ``absent`` if never passed, None
    when the calls disagree or the value could not be read."""
    seen = []
    called = False
    for n in names:
        for c in (src or {}).get("calls", {}).get(n, []):
            called = True
            if key in c:
                seen.append(c[key])
    if not called:
        return None
    if not seen:
        return absent
    vals = {repr(v) for v in seen}
    if len(vals) != 1 or isinstance(seen[0], dict):
        return None
    return seen[0]


def attr_kwargs(src, attr):
    """``{keyword: source text}`` of the call the decoder layer assigns to ``self.<attr>`` ({} if none)."""
    return dict(((src or {}).get("attr_kwargs") or {}).get(attr) or {})


def attr_class(src, attr):
    """The class ``self.<attr> = <Class>(...)`` instantiates in the decoder-layer class, else None."""
    return ((src or {}).get("attrs") or {}).get(attr)


def attr_classes(src, key):
    """OT-A1 R5: every class ``self.<attr> = <Class>(...)`` assigns, keyed ``Class.attr`` (e.g. both arms of an
    ``if`` choosing an activation), [] when none."""
    return list(((src or {}).get("attrs_all") or {}).get(key) or [])


# --- M4 (additive): following a module across constructor calls and imports -------------------------

def _imports(tree, module):
    """``{local name: (module, name)}`` of the module-level ``from X import name [as local]`` lines;
    relative imports are resolved against ``module`` (the layer's dotted module)."""
    pkg = module.rsplit(".", 1)[0] if "." in module else ""
    out = {}
    for node in tree.body:
        if not isinstance(node, ast.ImportFrom):
            continue
        base = node.module or ""
        if node.level:
            parts = pkg.split(".") if pkg else []
            parts = parts[:len(parts) - (node.level - 1)] if node.level > 1 else parts
            base = ".".join(p for p in parts + ([base] if base else []) if p)
        for a in node.names:
            out[a.asname or a.name] = (base, a.name)
    return out


def _module_path(src_root, module):
    if not src_root or not module:
        return None
    base = os.path.join(src_root, *module.split("."))
    for p in (base + ".py", os.path.join(base, "__init__.py")):
        if os.path.isfile(p):
            return p
    return None


_TREES: dict = {}


def _tree(path):
    if path not in _TREES:
        try:
            _TREES[path] = ast.parse(open(path).read())
        except (OSError, SyntaxError, TypeError):
            _TREES[path] = None
    return _TREES[path]


def _find_class(src_root, path, module, name, depth=0):
    """``(path, module, ClassDef)`` of ``name`` as seen from the module at ``path``: defined there, or
    imported there with ``from X import name`` (followed up to a few re-exports). None otherwise."""
    tree = _tree(path) if path else None
    if tree is None or depth > 4:
        return None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return path, module, node
    imp = _imports(tree, module).get(name)
    if imp:
        mod, orig = imp
        return _find_class(src_root, _module_path(src_root, mod), mod, orig, depth + 1)
    return None


def _mro(src, class_name):
    """The class ``class_name`` (visible in the layer's module) and its bases that can be found the same
    way, first base first: ``[(path, module, ClassDef), ...]``."""
    if not src or not src.get("file") or not class_name:
        return []
    module = None
    root = src.get("src_root") or ""
    rel = os.path.relpath(src["file"], root) if root else ""
    if rel and not rel.startswith(".."):
        module = rel[:-3].replace(os.sep, ".")
    out, todo, seen = [], [(src["file"], module, class_name)], set()
    while todo:
        path, mod, name = todo.pop(0)
        hit = _find_class(root, path, mod, name)
        if not hit or (hit[0], hit[2].name) in seen:
            continue
        seen.add((hit[0], hit[2].name))
        out.append(hit)
        todo[:0] = [(hit[0], hit[1], b.id) for b in hit[2].bases if isinstance(b, ast.Name)]
    return out


def class_constant(src, class_name, attr):
    """The literal of a class-level ``attr = <constant>`` of ``class_name`` (defined in or imported by the
    layer's module), the first one along its bases; None when not a literal or not found."""
    for _, _, cls in _mro(src, class_name):
        for node in cls.body:
            if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id == attr):
                return node.value.value if isinstance(node.value, ast.Constant) else None
            if (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == attr
                    and node.value is not None):
                return node.value.value if isinstance(node.value, ast.Constant) else None
    return None


def method_return(src, class_name, method):
    """``(argument names, expression text)`` of ``class_name.method`` when its body is one ``return
    <expr>`` (a docstring allowed), the first definition along the bases; None otherwise."""
    for _, _, cls in _mro(src, class_name):
        for node in cls.body:
            if isinstance(node, ast.FunctionDef) and node.name == method:
                body = [b for b in node.body if not (isinstance(b, ast.Expr) and isinstance(b.value, ast.Constant))]
                if len(body) == 1 and isinstance(body[0], ast.Return) and body[0].value is not None:
                    return [a.arg for a in node.args.args[1:]], ast.unparse(body[0].value)
                return None
    return None


def _calls_kw_text(src, names, key):
    """``[(calling class, source text)]`` of keyword ``key`` over the calls ``names``."""
    out = []
    for n in names:
        for c in (src or {}).get("calls", {}).get(n, []):
            if key in c:
                v = c[key]
                text = v.get("unresolved") if isinstance(v, dict) else repr(v)
                out.append((c.get("_class"), text))
    return out


def call_kw_name(src, names, key):
    """The bare name passed as keyword ``key`` (e.g. a class: ``moe_config_cls=SomeConfig``), agreed by
    every call of ``names`` that passes it; None otherwise."""
    vals = {t for _, t in _calls_kw_text(src, names, key)}
    if len(vals) != 1:
        return None
    t = vals.pop()
    return t if t and t.isidentifier() else None


def call_kw_module(src, names, key, item=None):
    """The module handed to the calls ``names`` as keyword ``key`` (``key=self.<attr>``), or as entry
    ``item`` of a dict literal passed as ``key`` (``key={'item': self.<attr>}``): ``{"owner", "attr",
    "class", "kwargs"}`` from the single ``self.<attr> = <Class>(...)`` of the calling class. None when
    the keyword is absent, not of that form, assigned several times or the calls disagree."""
    found = set()
    for owner, text in _calls_kw_text(src, names, key):
        try:
            node = ast.parse(text or "", mode="eval").body
        except SyntaxError:
            return None
        if item is not None:
            if not isinstance(node, ast.Dict):
                return None
            hit = [v for k, v in zip(node.keys, node.values) if isinstance(k, ast.Constant) and k.value == item]
            if len(hit) != 1:
                continue
            node = hit[0]
        if not (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self"):
            return None
        found.add((owner, node.attr))
    if len(found) != 1:
        return None
    owner, attr = found.pop()
    calls = ((src or {}).get("attr_calls") or {}).get(f"{owner}.{attr}") or []
    if len(calls) != 1:
        return None
    return {"owner": owner, "attr": attr, "class": calls[0]["call"], "kwargs": dict(calls[0]["kwargs"])}


def kw_resolved(src, names, key, cfg=None, *, absent=None):
    """:func:`kw`, and when the agreed value is ``self.<attr>`` assigned exactly once in the calling class
    as ``config.<f>`` or ``getattr(config, '<f>', <literal>)``: the config's value (else that literal)."""
    v = kw(src, names, key, absent=absent)
    if v is not None:
        return v
    texts = {(o, t) for o, t in _calls_kw_text(src, names, key)}
    if len(texts) != 1:
        return None
    owner, text = texts.pop()
    try:
        node = ast.parse(text or "", mode="eval").body
    except SyntaxError:
        return None
    if not (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self"):
        return None
    defs = ((src.get("self_exprs") or {}).get(owner) or {}).get(node.attr) or []
    if len(defs) != 1 or defs[0] is None:
        return None
    e = ast.parse(defs[0], mode="eval").body
    cfg = cfg or {}
    if isinstance(e, ast.Attribute) and isinstance(e.value, ast.Name) and e.value.id == "config":
        return cfg.get(e.attr)
    if (isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id == "getattr" and len(e.args) == 3
            and isinstance(e.args[0], ast.Name) and e.args[0].id == "config"
            and isinstance(e.args[1], ast.Constant) and isinstance(e.args[2], ast.Constant)):
        return cfg.get(e.args[1].value, e.args[2].value)
    return None


# --- V11 (additive): the torch.compile scope of the code holding a decoder layer ----------------------

COMPILE_DECORATORS = {"support_torch_compile": "compiled", "ignore_torch_compile": "ignored"}


def _decorator_scope(cls):
    """``'compiled'`` / ``'ignored'`` from the class's own vLLM compile decorator
    (vllm/compilation/decorators.py: support_torch_compile / ignore_torch_compile), ``'conditional'``
    for ``@support_torch_compile(enable_if=...)`` (decided by the config at run time), None without one."""
    for d in cls.decorator_list:
        f = d.func if isinstance(d, ast.Call) else d
        name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
        if name in COMPILE_DECORATORS:
            if isinstance(d, ast.Call) and any(k.arg == "enable_if" for k in d.keywords):
                return "conditional"
            return COMPILE_DECORATORS[name]
    return None


def _chain_scope(src, class_name):
    """The compile decorator that applies to ``class_name``: its own, else the nearest base's (both
    decorators are inherited: support_torch_compile rewrites the class, ignore_torch_compile sets a class
    attribute; a subclass's own decorator wins). None when no class along the chain has one."""
    for _, _, cls in _mro(src, class_name):
        s = _decorator_scope(cls)
        if s:
            return s
    return None


def compile_scope(src):
    """Whether vLLM's torch.compile covers the decoder layer's forward, read off the decorators of the
    layer's module (AST only):

    - ``'compiled'``: the layer class (or a base) is @support_torch_compile, or every decorated class of
      the module that names the layer class (the model that builds the layers) is;
    - ``'ignored'``: those are @ignore_torch_compile (the layer runs eagerly even when the engine compiles);
    - ``'not_compiled'``: classes of the module name the layer class and none of them (nor the layer) is
      decorated -- vLLM compiles only decorated modules;
    - None: not decidable here (no source, no class of the module names the layer class, decorated
      classes disagree, or ``enable_if`` decides at run time)."""
    layer = (src or {}).get("layer_class")
    tree = _tree(src.get("file")) if src and src.get("file") else None
    if not layer or tree is None:
        return None
    own = _chain_scope(src, layer)
    if own == "compiled":
        return own
    if own:
        return None if own == "conditional" else own
    holders = [c for c in tree.body if isinstance(c, ast.ClassDef) and c.name != layer
               and any(isinstance(n, ast.Name) and n.id == layer for n in ast.walk(c))]
    if not holders:
        return None
    scopes = {s for s in (_chain_scope(src, c.name) for c in holders) if s}
    if not scopes:
        return "not_compiled"
    return scopes.pop() if len(scopes) == 1 and "conditional" not in scopes else None


# --- V6 (additive): where a module's submodules are called --------------------------------------------

def self_call_lines(src, class_name):
    """``{attr: first line}`` of the calls ``self.<attr>(...)`` in the methods of ``class_name`` (the class
    as the layer's module defines or imports it; its own body only). {} when not found."""
    chain = _mro(src, class_name)
    if not chain:
        return {}
    out = {}
    for node in ast.walk(chain[0][2]):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "self"):
            a = node.func.attr
            out[a] = min(out.get(a, node.lineno), node.lineno)
    return out


# --- I4 (additive): a class handed over in a constructor -------------------------------------------------

def init_kw_name(src, class_name, key):
    """The bare name a call inside ``class_name.__init__`` passes as keyword ``key`` (e.g. ``super().__init__(...,
    attn_backend=SomeBackend)``), the first ``__init__`` along the class's bases (imports followed) that passes
    one; None when no such keyword, several different names, or a non-name value."""
    for _, _, cls in _mro(src, class_name):
        for node in cls.body:
            if not (isinstance(node, ast.FunctionDef) and node.name == "__init__"):
                continue
            vals = {ast.unparse(k.value) for c in ast.walk(node) if isinstance(c, ast.Call)
                    for k in c.keywords if k.arg == key}
            if not vals:
                continue
            if len(vals) != 1:
                return None
            v = vals.pop()
            return v if v.isidentifier() else None
    return None
