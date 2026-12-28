#!/usr/bin/env python3
"""Backend mapping tables: what a framework backend does to an op, as rules over the deployment.

``knowledge/backends/<framework>/<BACKEND>.json`` holds, per op the backend runs:

- ``native_sources``: the files / symbols to put in ``op_spec.native_sources``;
- ``inputs``: the deployment facts the rules read (``how`` says where to read each; ``default`` is an
  expression used when the fact is not supplied);
- ``derived``: named intermediate rules, evaluated in order;
- ``op_params``: one rule per parameter of the op's template (``params.derive`` input), each naming
  the ``facts`` it rests on;
- ``out_of_scope``: conditions under which the template does not apply, with the reason;
- ``facts``: each claim with the source lines it was read from (``source``: paths in the framework
  checkout, validated; ``external``: other packages, e.g. ``aiter 0.1.26:ops/quant.py:64-94``), a
  ``status`` (``source_read`` < ``one_model`` < ``multi_model``) and how it was checked.

Rules are Python expressions over names, literals, arithmetic (``**`` with |exponent| <= 64), comparisons, ``and`` / ``or`` /
``not``, ``x if c else y``, subscripts, ``dict.get`` and a few functions (:data:`FUNCS`); nothing
else evaluates, so a table cannot run code.

``resolve`` turns a deployment into ``op_params`` and reports which of them rest only on
``source_read`` facts: those are the parameters a Contract still has to confirm against a capture.

A table is a cache of facts read at ONE framework commit (``source.commit``). ``recheck --framework F --src
<checkout>`` re-locates every ``source`` citation of every table of F in that checkout (against the cited text at
the table's commit: ``git show`` in the checkout's repository, or ``--old-src``) and reports each table ``current``
or ``needs_rederive`` (other commit / unknown commit, or a citation moved / changed / stale). Read only; never edit
a table's numerics by hand: re-derive and re-cite (``references/backend_tables.md``).

Speculative verify (``target_verify``, Q query tokens per request, chain only): an ``out_of_scope`` entry that
refuses a multi-token step carries ``"verify_q": "<expr>"`` (the step's tokens per request, e.g.
``max_query_len``). Such an entry is lifted -- the step is in scope -- only when the deployment DECLARES a verify
step with exactly that Q: the op's inputs :data:`VERIFY_INPUTS` (``verify_q``: the declared verify Qs, from the
task's ``meta.mt.verify.q_per_req`` / ``facts/verify.json``; ``spec_topk`` 1: chain, not tree verify;
``verify_ragged`` False: a static Q, not SGLang's compact / ragged mode). Their defaults declare nothing, so a
deployment that does not give them resolves exactly as before (an undeclared Q > 1 stays out of scope with the
entry's reason). ``resolve`` reports a lifted entry's reason in ``verify_lifted`` (the key is absent otherwise).
Whether the template can run the verify rows is its own ``params.derive``'s decision (``q_per_req``).
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
import re
import sys

WF = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # layer_author/ (OLD kernel_workflow/layer/); MKE2E: was 3 dirnames = skills/
TABLES = os.path.join(WF, "knowledge", "backends")
TEMPLATES = os.path.join(WF, "knowledge", "op_templates")
def _find_src(start):
    """The vLLM checkout the citations refer to: ``$MK_VLLM_SRC``, else the nearest ``<ancestor>/vllm``
    that holds the ``vllm`` package (the tree may sit one or more levels below the checkout's
    parent, e.g. ``mk_fast/<tree>/``). Falls back to the old fixed guess when none is found."""
    env = os.environ.get("MK_VLLM_SRC")
    if env:
        return env
    d = os.path.dirname(start)
    while d and d != os.path.dirname(d):
        cand = os.path.join(d, "vllm")
        if os.path.isfile(os.path.join(cand, "vllm", "__init__.py")):
            return cand
        d = os.path.dirname(d)
    return os.path.join(os.path.dirname(os.path.dirname(WF)), "vllm")


SRC_DEFAULT = _find_src(WF)


def _find_sglang_src(start):
    """The SGLang python root the ``sglang/*`` citations refer to (paths ``sglang/srt/...``):
    ``$MK_SGLANG_SRC``, else the image's ``/sgl-workspace/sglang/python``, else the nearest
    ``<ancestor>/sglang/python`` holding the package; None when there is none (citations unchecked)."""
    env = os.environ.get("MK_SGLANG_SRC")
    if env:
        return env
    if os.path.isfile("/sgl-workspace/sglang/python/sglang/__init__.py"):
        return "/sgl-workspace/sglang/python"
    d = os.path.dirname(start)
    while d and d != os.path.dirname(d):
        cand = os.path.join(d, "sglang", "python")
        if os.path.isfile(os.path.join(cand, "sglang", "__init__.py")):
            return cand
        d = os.path.dirname(d)
    return None


SGLANG_SRC_DEFAULT = _find_sglang_src(WF)


def src_for(framework, vllm_src=None, sglang_src=None):
    """The source root a table of ``framework`` cites (vLLM: ``vllm_src`` / SRC_DEFAULT)."""
    if framework == "sglang":
        return sglang_src or SGLANG_SRC_DEFAULT
    return vllm_src or SRC_DEFAULT
STATUSES = ("source_read", "one_model", "multi_model")


def _nearest(xs, x):
    """vLLM's ``min(xs, key=lambda c: abs(c - x))``: ties go to the first in ``xs``'s order."""
    return min(xs, key=lambda c: abs(c - x))


def _first_supported(priority, supports):
    """vLLM IR dispatch: the first provider in ``priority`` whose ``supports_args`` holds."""
    for p in priority:
        if supports.get(p):
            return p
    raise RuleError(f"no provider of {list(priority)} supports the call ({supports})")


FUNCS = {"nearest": _nearest, "first_supported": _first_supported, "min": min, "max": max,
         "abs": abs, "int": int, "float": float, "bool": bool, "len": len}
_OPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
        ast.FloorDiv: lambda a, b: a // b, ast.Mod: lambda a, b: a % b, ast.Div: lambda a, b: a / b,
        ast.Pow: lambda a, b: _pow(a, b)}


def _pow(a, b):
    # a power for scale rules (``head_dim ** -0.5``); bounded so a table cannot ask for a huge integer
    if abs(b) > 64:
        raise RuleError(f"exponent {b!r} out of range")
    return a ** b
_CMP = {ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b, ast.Lt: lambda a, b: a < b,
        ast.LtE: lambda a, b: a <= b, ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b,
        ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b,
        ast.Is: lambda a, b: a is b, ast.IsNot: lambda a, b: a is not b}


class RuleError(ValueError):
    pass


# the inputs an op with a liftable (``verify_q``) out_of_scope entry declares; defaults declare no verify step
VERIFY_INPUTS = {"verify_q": "[]", "spec_topk": "1", "verify_ragged": "False"}


def declared_qs(v):
    """The declared verify Qs of a ``verify_q`` input: an int or a list of ints (each >= 2) -> sorted list; [] for
    None / [] (nothing declared). RuleError on anything else (a declaration that cannot be read is not a
    declaration)."""
    if v is None or v == []:
        return []
    vs = v if isinstance(v, (list, tuple)) else [v]
    if not all(isinstance(q, int) and not isinstance(q, bool) and q >= 2 for q in vs):
        raise RuleError(f"verify_q {v!r}: the declared verify Qs are ints >= 2 (Q 1 is a decode step)")
    return sorted(set(vs))


def verify_lifted(entry, env):
    """Is the out_of_scope ``entry`` (whose ``when`` holds over ``env``) lifted by a declared verify step? Only an
    entry with ``verify_q`` is: its Q (``evaluate(entry["verify_q"])``) must be one of the declared ``verify_q``,
    with ``spec_topk`` 1 (chain) and ``verify_ragged`` false (static Q)."""
    expr = entry.get("verify_q")
    if not expr:
        return False
    declared = declared_qs(env.get("verify_q"))
    if not declared:
        return False
    q = evaluate(expr, env)
    if isinstance(q, bool) or not isinstance(q, int) or q not in declared:
        return False
    topk = env.get("spec_topk", 1)
    return (not isinstance(topk, bool)) and topk == 1 and not env.get("verify_ragged", False)


def verify_deploy(meta):
    """The :data:`VERIFY_INPUTS` values a task declares (``meta.mt.verify``: ``q_per_req``, ``topk``, ``ragged``),
    ``{}`` for a task without a ``target_verify`` phase (every task frozen before it): what a Contract / the stage
    scaffold adds to a template request's ``deploy`` when the task runs verify steps."""
    mt = (meta or {}).get("mt") if isinstance(meta, dict) else None
    if not isinstance(mt, dict) or "target_verify" not in (mt.get("phases") or []):
        return {}
    v = mt.get("verify") or {}
    if v.get("q_per_req") is None:
        return {}
    return {"verify_q": [int(v["q_per_req"])], "spec_topk": int(v.get("topk", 1)),
            "verify_ragged": str(v.get("ragged", "static")) != "static"}


def names(expr):
    """The free names an expression reads (function names excluded)."""
    tree = ast.parse(expr, mode="eval")
    called = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and id(n) not in called}


def evaluate(expr, env):
    """``expr`` evaluated over ``env`` with the restricted grammar of this module."""
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.Name):
            if n.id in ("True", "False", "None"):
                return {"True": True, "False": False, "None": None}[n.id]
            if n.id not in env:
                raise RuleError(f"{expr!r}: unknown name {n.id!r}")
            return env[n.id]
        if isinstance(n, (ast.List, ast.Tuple)):
            return [ev(e) for e in n.elts]
        if isinstance(n, ast.Dict):
            return {ev(k): ev(v) for k, v in zip(n.keys, n.values)}
        if isinstance(n, ast.BoolOp):
            if isinstance(n.op, ast.And):
                v = True
                for e in n.values:
                    v = ev(e)
                    if not v:
                        return v
                return v
            v = False
            for e in n.values:
                v = ev(e)
                if v:
                    return v
            return v
        if isinstance(n, ast.UnaryOp):
            if isinstance(n.op, ast.Not):
                return not ev(n.operand)
            if isinstance(n.op, ast.USub):
                return -ev(n.operand)
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.Compare):
            left = ev(n.left)
            for op, right in zip(n.ops, n.comparators):
                r = ev(right)
                if type(op) not in _CMP or not _CMP[type(op)](left, r):
                    return False
                left = r
            return True
        if isinstance(n, ast.IfExp):
            return ev(n.body) if ev(n.test) else ev(n.orelse)
        if isinstance(n, ast.Subscript):
            if isinstance(n.slice, ast.Slice):
                lo = ev(n.slice.lower) if n.slice.lower else None
                hi = ev(n.slice.upper) if n.slice.upper else None
                return ev(n.value)[lo:hi]
            return ev(n.value)[ev(n.slice)]
        if isinstance(n, ast.Call) and not n.keywords:
            f = n.func
            if isinstance(f, ast.Name) and f.id in FUNCS:
                return FUNCS[f.id](*[ev(a) for a in n.args])
            if isinstance(f, ast.Attribute) and f.attr == "get" and len(n.args) in (1, 2):
                d = ev(f.value)
                if isinstance(d, dict):
                    return d.get(*[ev(a) for a in n.args])
        raise RuleError(f"{expr!r}: {type(n).__name__} is not allowed in a rule")
    return ev(ast.parse(expr, mode="eval"))


def path(framework, backend):
    return os.path.join(TABLES, framework, f"{backend}.json")


def load(backend, framework="vllm"):
    with open(path(framework, backend)) as fh:
        return json.load(fh)


def _template_params(template):
    p = os.path.join(TEMPLATES, template, "params.py")
    if not os.path.isfile(p):
        return None
    spec = importlib.util.spec_from_file_location(f"_bt_params_{template}", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rule_values(expr):
    """The values a rule can produce when all of them are literals (``'a' if c else ('b' if d else
    'c')``, a bare constant, ``x or 'd'`` ...): a set; None when some branch is computed."""
    def leaves(n):
        if isinstance(n, ast.Expression):
            return leaves(n.body)
        if isinstance(n, ast.Constant):
            return {n.value}
        if isinstance(n, ast.IfExp):
            a, b = leaves(n.body), leaves(n.orelse)
            return None if a is None or b is None else a | b
        return None
    try:
        return leaves(ast.parse(expr, mode="eval"))
    except SyntaxError:
        return None


def conditional_gaps(conditional, op_params):
    """``[(switch, value, missing keys)]``: a template's ``CONDITIONAL_REQUIRED`` ({switch: {value:
    [keys]}}, keys required when op_params[switch] == value) against a table's op_params rules. Every
    value the table's rule for the switch can produce counts (all of them when it is computed)."""
    out = []
    for switch, by_value in (conditional or {}).items():
        rule = (op_params or {}).get(switch)
        if rule is None:
            continue                      # the switch itself is checked as REQUIRED (or defaults off)
        vals = rule_values(rule.get("expr", ""))
        for value, keys in by_value.items():
            if vals is not None and value not in vals:
                continue
            gap = [k for k in keys if k not in op_params]
            if gap:
                out.append((switch, value, gap))
    return out


def _source_problems(ref, src_root):
    f, _, lines = ref.rpartition(":")
    if not f or "-" not in lines and not lines.isdigit():
        return [f"source {ref!r} is not file:line or file:a-b"]
    a, _, b = lines.partition("-")
    a, b = int(a), int(b or a)
    full = os.path.join(src_root, f)
    if not os.path.isfile(full):
        return [f"source {ref!r}: {f} does not exist under {src_root}"]
    with open(full, errors="replace") as fh:
        n = sum(1 for _ in fh)
    if not 1 <= a <= b <= n:
        return [f"source {ref!r}: lines {a}-{b} are outside the file's {n}"]
    return []


def validate(table, src_root=None):
    """Problems with ``table`` (empty when it is usable). With ``src_root`` every cited file and line
    range is checked against that checkout."""
    out = []
    for k in ("schema", "framework", "backend", "source", "ops"):
        if k not in table:
            out.append(f"missing {k!r}")
    for op, o in (table.get("ops") or {}).items():
        where = f"ops.{op}"
        facts = {f.get("id"): f for f in o.get("facts") or []}
        for fid, f in facts.items():
            for k in ("id", "claim", "status", "checked"):
                if not f.get(k):
                    out.append(f"{where}.facts.{fid}: missing {k!r}")
            if not f.get("source") and not f.get("external"):
                out.append(f"{where}.facts.{fid}: cites no source")
            if f.get("status") not in STATUSES:
                out.append(f"{where}.facts.{fid}: status {f.get('status')!r} is not one of {STATUSES}")
            if src_root:
                for ref in f.get("source") or []:
                    out += [f"{where}.facts.{fid}: {p}" for p in _source_problems(ref, src_root)]
        if src_root:
            for s in o.get("native_sources") or []:
                if "file" not in s and s.get("external"):
                    continue
                if not os.path.isfile(os.path.join(src_root, s.get("file", ""))):
                    out.append(f"{where}.native_sources: {s.get('file')!r} does not exist under {src_root}")
        known = set(o.get("inputs") or {})
        for name, rule in (o.get("derived") or {}).items():
            try:
                miss = names(rule) - known
            except SyntaxError as e:
                out.append(f"{where}.derived.{name}: {e}")
                continue
            if miss:
                out.append(f"{where}.derived.{name} reads {sorted(miss)} before they are defined")
            known.add(name)
        for name, spec in (o.get("inputs") or {}).items():
            if "default" in spec:
                try:
                    miss = names(spec["default"]) - known
                except SyntaxError as e:
                    out.append(f"{where}.inputs.{name}.default: {e}")
                    continue
                if miss:
                    out.append(f"{where}.inputs.{name}.default reads unknown {sorted(miss)}")
        for name, spec in (o.get("op_params") or {}).items():
            try:
                miss = names(spec.get("expr", "")) - known
            except SyntaxError as e:
                out.append(f"{where}.op_params.{name}: {e}")
                continue
            if miss:
                out.append(f"{where}.op_params.{name} reads unknown {sorted(miss)}")
            for fid in spec.get("facts") or []:
                if fid not in facts:
                    out.append(f"{where}.op_params.{name} cites unknown fact {fid!r}")
        for i, c in enumerate(o.get("out_of_scope") or []):
            try:
                miss = names(c.get("when", "")) - known
            except SyntaxError as e:
                out.append(f"{where}.out_of_scope[{i}]: {e}")
                continue
            if miss or not c.get("why"):
                out.append(f"{where}.out_of_scope[{i}] reads unknown {sorted(miss)} or has no 'why'")
            if "verify_q" in c:
                vq = c.get("verify_q")
                try:
                    vmiss = names(vq) - known if isinstance(vq, str) and vq else {"<not an expression>"}
                except SyntaxError as e:
                    vmiss = {str(e)}
                if vmiss:
                    out.append(f"{where}.out_of_scope[{i}].verify_q {vq!r} reads unknown {sorted(vmiss)}")
                lack = [k for k in VERIFY_INPUTS if k not in (o.get("inputs") or {})]
                if lack:
                    out.append(f"{where}.out_of_scope[{i}] is liftable by a declared verify step (verify_q) but "
                               f"the op has no inputs {lack}")
        for fid, f in facts.items():
            ext = f.get("external", [])
            if not isinstance(ext, list) or not all(isinstance(e, str) and e for e in ext):
                out.append(f"{where}.facts.{fid}: 'external' must be a list of 'package:file:lines' strings")
        # A table may come first and propose the template's keys; coverage is checked once it exists.
        mod = _template_params(o.get("template")) if o.get("template") else None
        if mod is not None:
            req = tuple(getattr(mod, "REQUIRED", ()))
            gap = [k for k in req if k not in (o.get("op_params") or {})]
            if gap:
                out.append(f"{where}: op_params lacks the template's required {gap}")
            # keys a switch makes required (params.CONDITIONAL_REQUIRED), for every value the table's
            # rule for that switch can produce
            for switch, value, keys in conditional_gaps(getattr(mod, "CONDITIONAL_REQUIRED", None),
                                                        o.get("op_params") or {}):
                out.append(f"{where}: op_params lacks {keys}, which the template requires when "
                           f"{switch} = {value!r} (a value this table's rule can produce)")
    return out


def resolve(table, op, deploy):
    """``{"ok", "op_params", "out_of_scope", "missing", "defaulted", "unverified"}`` for ``deploy``.

    ``ok`` is false when a fact without a default is missing or the deployment is out of the
    template's scope; ``unverified`` lists the parameters resting on a ``source_read`` fact."""
    o = table["ops"][op]
    env, missing, defaulted = {}, [], []
    for name, spec in o["inputs"].items():
        if name in deploy:
            env[name] = deploy[name]
        elif "default" not in spec:
            missing.append(name)
    res = {"ok": False, "op_params": {}, "out_of_scope": [], "missing": missing, "defaulted": defaulted,
           "unverified": {}}
    if missing:
        return res
    # A default may read derived names, so defaults fill in as soon as what they read exists.
    pending = {n: s["default"] for n, s in o["inputs"].items() if n not in env}

    def settle():
        # to a fixed point: a default may read another input's default
        while True:
            ready = [n for n, d in pending.items() if names(d) <= set(env)]
            if not ready:
                return
            for n in ready:
                env[n] = evaluate(pending.pop(n), env)
                defaulted.append(n)
    settle()
    for name, rule in o.get("derived", {}).items():
        env[name] = evaluate(rule, env)
        settle()
    if pending:
        raise RuleError(f"defaults {sorted(pending)} read names that are never defined")
    lifted = []
    for c in o.get("out_of_scope", []):
        if evaluate(c["when"], env):
            if verify_lifted(c, env):
                lifted.append(c["why"])
            else:
                res["out_of_scope"].append(c["why"])
    if lifted:
        res["verify_lifted"] = lifted
    facts = {f["id"]: f for f in o.get("facts", [])}
    for name, spec in o["op_params"].items():
        res["op_params"][name] = evaluate(spec["expr"], env)
        weak = [f for f in spec.get("facts", []) if facts[f]["status"] == "source_read"]
        if weak:
            res["unverified"][name] = weak
    res["ok"] = not res["out_of_scope"]
    return res


def native_sources(table, op):
    """``op_spec.native_sources`` entries for ``op`` on this backend."""
    commit = table.get("source", {}).get("commit")
    return [dict(s, framework=table["framework"], commit=commit) for s in table["ops"][op]["native_sources"]]


# --- version alignment (V1): which framework / package versions a table op was read on, and whether a task's
# Freeze runs the same ones. Pure: the task side is passed in (contract_draft.task_packages reads it).

# package names the tables cite -> the canonical package compared; anything else is not compared
PACKAGE_CANON = {"aiter": "aiter", "amd-aiter": "aiter", "amd_aiter": "aiter", "aiter_meta": "aiter",
                 "torch": "torch", "triton": "triton", "pytorch-triton-rocm": "triton",
                 "rocm-sdk": "hip", "hip": "hip"}
# a label naming a framework itself is a pseudo-package compared with meta.framework.version
FRAMEWORK_NAMES = ("vllm", "sglang")
_HEX_RE = re.compile(r"^[0-9a-f]{7,40}$")
_GHASH_RE = re.compile(r"(?:^|[+.])g([0-9a-f]{7,40})(?=$|[.+])")
_LABEL_RE = re.compile(r"^(?P<name>[A-Za-z][\w.\-]*)(?: \((?P<inner>[^)]*)\))?(?: (?P<ver>[0-9][^\s(]*))?"
                       r"(?: \(.*\))?$")


def external_label(ext):
    """The ``<label>`` of an ``external`` citation ``"<label>:<path>[:<lines>]"``: the text before the first
    ``:`` outside parentheses (``sgl_kernel (lmsysorg/sglang-rocm:v0.5.23-... build)`` keeps its image tag)."""
    depth = 0
    for i, ch in enumerate(str(ext)):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(depth - 1, 0)
        elif ch == ":" and depth == 0:
            return str(ext)[:i].strip()
    return str(ext).strip()


def _is_commit(v):
    # a git hash: hex, no dots, >= 7 digits, and not a plain number (a date / build number) unless long
    v = str(v or "").lower()
    return bool(_HEX_RE.match(v)) and (any(c in "abcdef" for c in v) or len(v) >= 12)


def parse_external(ext, framework=None):
    """``{"package", "version", "kind", "label"}`` of an ``external`` citation (or its label); None when it
    names no versioned package (``PORT_FACTS ...``, ``sgl_kernel (<image> build)``, ``aiter (the image's
    install)``): such citations are not compared. ``kind``: ``commit`` (the table cites a git hash, e.g.
    ``aiter 285579b6``), ``framework`` (the framework itself, e.g. ``vllm 0.32.1rc1.dev602+g5d35ce393``,
    compared with ``meta.framework.version``), else ``version``. A bundled package names its carrier in
    parentheses: ``composable_kernel (aiter_meta 0.1.26)`` is aiter 0.1.26."""
    label = external_label(ext)
    m = _LABEL_RE.match(label)
    if not m:
        return None
    name, ver = m.group("name"), m.group("ver")
    if not ver and m.group("inner"):
        inner = parse_external(m.group("inner"), framework)
        return dict(inner, label=label) if inner else None
    if not ver:
        return None
    low = name.lower()
    fws = set(FRAMEWORK_NAMES) | ({str(framework).lower()} if framework else set())
    if low in fws:
        return {"package": low, "version": ver, "kind": "framework", "label": label}
    canon = PACKAGE_CANON.get(low)
    if canon is None:
        return None
    return {"package": canon, "version": ver, "kind": "commit" if _is_commit(ver) else "version", "label": label}


def op_versions(table, op):
    """What ``table``'s ``op`` was read on: ``{"framework": {"repo", "commit"}, "packages": [{"package",
    "version", "kind", "cited_as", "facts"}], "not_compared": [labels]}``. Packages come from the op's facts'
    ``external`` labels and its ``native_sources[].external`` (``"native_sources"`` in ``facts``), one entry
    per (package, version), sorted; the table's free-text ``source.external`` is not parsed."""
    src = table.get("source") or {}
    fw = table.get("framework")
    o = (table.get("ops") or {}).get(op) or {}
    cites = [(f.get("id"), e) for f in o.get("facts") or [] for e in f.get("external") or []]
    cites += [("native_sources", s["external"]) for s in o.get("native_sources") or [] if s.get("external")]
    pk, skip = {}, []
    for who, ext in cites:
        p = parse_external(ext, fw)
        if p is None:
            lab = external_label(ext)
            if lab not in skip:
                skip.append(lab)
            continue
        e = pk.setdefault((p["package"], p["version"]), {"package": p["package"], "version": p["version"],
                                                         "kind": p["kind"], "cited_as": [], "facts": []})
        if p["label"] not in e["cited_as"]:
            e["cited_as"].append(p["label"])
        if who not in e["facts"]:
            e["facts"].append(who)
    return {"framework": {"repo": src.get("repo") or fw, "commit": src.get("commit")},
            "packages": [pk[k] for k in sorted(pk)], "not_compared": sorted(skip)}


def same_commit(a, b):
    """Prefix equality of two git hashes (>= 7 hex digits, case-insensitive): a table cites 9-10 digits, a
    task records 40 (verify_freeze._same_commit)."""
    a, b = str(a or "").strip().lower(), str(b or "").strip().lower()
    if not a or not b or min(len(a), len(b)) < 7:
        return False
    return a.startswith(b) or b.startswith(a)


def _ghash(version):
    m = _GHASH_RE.search(str(version or "").partition("+")[2])
    return m.group(1) if m else ""


def same_version(table_ver, have, kind="version"):
    """``(verdict, why)`` with verdict ``aligned`` / ``mismatch`` / ``unknown``: the version a table cites
    against what the task runs, ``have = {"version", "commit"}`` (either may be empty).

    - ``kind == "commit"`` (a hex table value): prefix-compared with ``have.commit``, else the ``+g<hash>``
      of ``have.version``; neither -> unknown.
    - otherwise ``public[+local]`` on both sides: a ``+g<hash>`` table local compares by hash (and the public
      part); any other table local must equal the task's local exactly (``+rocm10.0.0``); then the table's
      public version must be a component prefix of the task's (``3.8.0`` ~ ``3.8.0+git669b31ac``, ``7.15`` ~
      ``7.15.26333``, ``0.1.2`` != ``0.1.26``, ``0.1.26`` != ``0.1.29.post1``); components the task adds must be
      purely numeric (``0.1.26`` != ``0.1.26.dev144``, ``0.1.26`` != ``0.1.26.post1``, ``7.15`` != ``7.15.0rc1``)."""
    have = have or {}
    hv, hc = str(have.get("version") or "").strip(), str(have.get("commit") or "").strip()
    tv = str(table_ver or "").strip()
    if kind == "commit" or (kind != "framework" and _is_commit(tv)):
        got = hc or _ghash(hv)
        if not got:
            return "unknown", f"the table cites commit {tv}; the task records no commit for it (version {hv or '?'})"
        if same_commit(tv, got):
            return "aligned", f"commit {tv} = {got}"
        return "mismatch", f"the table cites commit {tv}; the task runs {got}"
    if not hv:
        return "unknown", f"the table cites {tv}; the task records no version"
    tpub, _, tloc = tv.partition("+")
    hpub, _, hloc = hv.partition("+")
    th = _ghash(tv)
    if th:
        got = _ghash(hv) or hc
        if not got:
            return "mismatch", f"the table cites {tv} (git {th}); the task runs {hv}, which names no git hash"
        if not same_commit(th, got):
            return "mismatch", f"the table cites {tv} (git {th}); the task runs {hv} (git {got})"
    elif tloc and tloc != hloc:
        return "mismatch", f"the table cites {tv}; the task runs {hv} (local version {hloc or 'none'} != {tloc})"
    tp, hp = tpub.split("."), hpub.split(".")
    if hp[:len(tp)] != tp:
        return "mismatch", f"the table cites {tv}; the task runs {hv}"
    extra = hp[len(tp):]
    if not all(c.isdigit() for c in extra):
        # only purely numeric release components may extend the table's version: a .devN build precedes
        # the release, .postN / rcN / aN / bN are other releases
        return "mismatch", (f"the table cites {tv}; the task runs {hv} (extra version component(s) "
                            f"{'.'.join(extra)} are not release numbers)")
    return "aligned", f"{tv} ~ {hv}"


def alignment(table, op, task_fw, task_packages):
    """Is ``table``'s ``op`` aligned with a task? ``task_fw`` = the task's ``meta.framework``;
    ``task_packages`` = ``{package: {"version", "commit", "source"}}`` or ``{package: {"unknown": why}}``
    (the task side of each canonical package, see contract_draft.task_packages).

    Framework: ``meta.framework.src_commit`` prefix-compared with ``source.commit`` (``meta.framework.commit``
    is the installed wheel's hash, never compared); no src_commit -> unknown. Packages: every versioned
    citation of the op (:func:`op_versions`), framework pseudo-packages against ``meta.framework.version``.
    ``unknown`` is not aligned. Returns ``{"aligned", "framework", "packages", "not_compared"}``."""
    task_fw = task_fw or {}
    task_packages = task_packages or {}
    ov = op_versions(table, op)
    tc, sc = ov["framework"]["commit"] or "", str(task_fw.get("src_commit") or "")
    fwr = {"verdict": "aligned", "table_commit": tc, "task_src_commit": sc, "task_version": task_fw.get("version")}
    if not sc:
        fwr.update(verdict="unknown", why="meta.framework.src_commit not recorded")
    elif not tc:
        fwr.update(verdict="unknown", why="the table's source.commit is not recorded")
    elif not same_commit(tc, sc):
        fwr.update(verdict="mismatch", why=f"the table was read at {ov['framework']['repo']} {tc}; "
                                           f"the task's framework source is at {sc}")
    pkgs = []
    for p in ov["packages"]:
        e = {"package": p["package"], "verdict": "", "table": p["version"], "cited_as": p["cited_as"],
             "facts": p["facts"], "task": None, "task_source": None, "why": ""}
        if p["kind"] == "framework":
            have = {"version": task_fw.get("version") or ""}
            e.update(task=have["version"] or None, task_source="meta.framework.version")
        else:
            have = task_packages.get(p["package"]) or {"unknown": f"no task-side value for {p['package']}"}
            if "unknown" in have:
                e.update(verdict="unknown", why=have["unknown"])
                pkgs.append(e)
                continue
            e.update(task=have.get("version") or None, task_source=have.get("source"))
            if have.get("commit"):
                e["task_commit"] = have["commit"]
        e["verdict"], e["why"] = same_version(p["version"], have, p["kind"])
        pkgs.append(e)
    ok = fwr["verdict"] == "aligned" and all(p["verdict"] == "aligned" for p in pkgs)
    return {"aligned": ok, "framework": fwr, "packages": pkgs, "not_compared": ov["not_compared"]}


# --- recheck: a table is a cache of facts read at ONE framework version (``source.commit``). Against another
# version's source checkout it is never trusted silently: every citation is re-located and the table is reported
# ``current`` (same commit, every citation in place) or ``needs_rederive`` (references/backend_tables.md).
# Read only: nothing here writes a table.

def _git(src, *args):
    import subprocess
    try:
        r = subprocess.run(["git", "-C", src] + list(args), capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


_VERSION_FILES = {"vllm": "vllm/_version.py", "sglang": "sglang/version.py"}


def checkout_commit(src, framework, given=None):
    """``(commit, how)`` of a source checkout: ``given`` (--src-commit), else git HEAD, else the ``+g<hash>`` of
    the package's version file (an installed wheel's build hash, which need not be the source commit)."""
    if given:
        return str(given), "given (--src-commit)"
    head = _git(src, "rev-parse", "HEAD")
    if head:
        return head.decode().strip(), "git HEAD of the checkout"
    vf = os.path.join(src, _VERSION_FILES.get(framework, ""))
    if os.path.isfile(vf):
        with open(vf, errors="replace") as fh:
            m = re.search(r"""version\s*=\s*['"]([^'"]+)['"]""", fh.read())
        if m and _ghash(m.group(1)):
            return _ghash(m.group(1)), f"+g hash of {m.group(1)} (build hash; may differ from the source commit)"
    return "", "unknown (no git, no --src-commit, no +g hash in the version file)"


class _Old:
    """The cited files as they were at the table's commit: from ``old_src`` (a checkout of that commit) or from
    ``git show <commit>:<path>`` in the new checkout's repository; None when neither has it."""

    def __init__(self, src, commit, old_src=None):
        self.src, self.commit, self.old_src, self.cache = src, commit, old_src, {}
        self.prefix = ""
        if not old_src and commit and _git(src, "cat-file", "-e", f"{commit}^{{commit}}") is not None:
            self.prefix = (_git(src, "rev-parse", "--show-prefix") or b"").decode().strip()
        elif not old_src:
            self.commit = None

    def lines(self, f):
        if f not in self.cache:
            data = None
            if self.old_src:
                p = os.path.join(self.old_src, f)
                if os.path.isfile(p):
                    with open(p, "rb") as fh:
                        data = fh.read()
            elif self.commit:
                data = _git(self.src, "show", f"{self.commit}:{self.prefix}{f}")
            self.cache[f] = None if data is None else data.decode(errors="replace").splitlines()
        return self.cache[f]


def _read_lines(p):
    with open(p, errors="replace") as fh:
        return fh.read().splitlines()


def _find_block(lines, block):
    """1-based start lines where ``block`` occurs in ``lines`` (exact, line by line)."""
    n = len(block)
    return [i + 1 for i in range(len(lines) - n + 1) if lines[i:i + n] == block] if n else []


def recheck_citation(ref, src, old):
    """``(state, detail)`` of one ``file:a-b`` citation: ``ok`` (the cited lines are what they were at the table's
    commit), ``moved`` (the same lines now sit elsewhere: detail = the new ``file:a-b``), ``changed`` (the cited
    text is gone), ``stale`` (file / range missing or malformed), ``unverifiable`` (the range exists but the old
    text is not available, so it cannot be compared)."""
    probs = _source_problems(ref, src)
    if probs:
        return "stale", probs[0]
    f, _, rng = ref.rpartition(":")
    a, _, b = rng.partition("-")
    a, b = int(a), int(b or a)
    then = old.lines(f)
    if then is None or b > len(then):
        return "unverifiable", f"{f} at the table's commit is not available"
    now, block = _read_lines(os.path.join(src, f)), then[a - 1:b]
    if now[a - 1:b] == block:
        return "ok", ref
    hits = _find_block(now, block)
    if hits:
        return "moved", ", ".join(f"{f}:{h}-{h + len(block) - 1}" for h in hits[:3])
    return "changed", f"the {len(block)} cited line(s) are not in {f} any more"


def _symbols(text):
    """Names of a native_sources ``symbol`` text, read like contract_stage.symbol_in_source (``A.forward / b, C``
    -> forward, b, C; a parenthesised annotation is not a name)."""
    text = re.sub(r"\([^()]*\)", " ", text or "")
    return [t.rsplit(".", 1)[-1] for t in re.findall(r"[A-Za-z_][\w.]*", text) if t != "or"]


def recheck_table(table, src, src_commit="", old_src=None):
    """The recheck report of one table against the checkout ``src`` (whose commit is ``src_commit``): ``current``
    only when the checkout is the table's commit and no ``source`` citation moved, changed or went stale.
    ``symbols_missing`` (a native_sources symbol name absent from its file) is a warning: the symbol texts are
    descriptive, and several name no literal identifier even at the table's own commit."""
    tc = str((table.get("source") or {}).get("commit") or "")
    if not tc:
        ver = {"verdict": "unknown", "why": "the table records no source.commit"}
    elif not src_commit:
        ver = {"verdict": "unknown", "why": "the checkout's commit is unknown"}
    elif same_commit(tc, src_commit):
        ver = {"verdict": "aligned", "why": f"table {tc} = checkout {src_commit[:12]}"}
    else:
        ver = {"verdict": "mismatch", "why": f"table read at {tc}; checkout at {src_commit[:12]}"}
    ver["table_commit"] = tc
    old = _Old(src, tc, old_src)
    cites = {"ok": 0, "unverifiable": 0, "external": 0, "moved": [], "changed": [], "stale": []}
    symbols_missing = []
    for op, o in sorted((table.get("ops") or {}).items()):
        for f in o.get("facts") or []:
            cites["external"] += len(f.get("external") or [])
            for ref in f.get("source") or []:
                state, detail = recheck_citation(ref, src, old)
                if state in ("ok", "unverifiable"):
                    cites[state] += 1
                else:
                    cites[state].append({"op": op, "fact": f.get("id"), "ref": ref, "now": detail})
        for s in o.get("native_sources") or []:
            if "file" not in s:
                continue
            p = os.path.join(src, s["file"])
            if not os.path.isfile(p):
                cites["stale"].append({"op": op, "fact": "native_sources", "ref": s["file"], "now": "missing"})
                continue
            with open(p, errors="replace") as fh:
                text = fh.read()
            gone = [x for x in _symbols(s.get("symbol")) if x not in text]
            if gone:
                symbols_missing.append({"op": op, "file": s["file"], "symbols": gone})
    reasons = []
    if ver["verdict"] != "aligned":
        reasons.append(f"version {ver['verdict']}: {ver['why']}")
    for k in ("moved", "changed", "stale"):
        if cites[k]:
            reasons.append(f"{len(cites[k])} citation(s) {k}")
    return {"table": f"{table.get('framework')}/{table.get('backend')}",
            "verdict": "needs_rederive" if reasons else "current", "reasons": reasons, "version": ver,
            "citations": cites, "symbols_missing": symbols_missing}


def recheck(framework, src, src_commit=None, old_src=None, only=None):
    """``{"framework", "src", "src_commit", "how", "tables": [...], "summary"}`` for every table of ``framework``
    (or the backends in ``only``)."""
    commit, how = checkout_commit(src, framework, src_commit)
    rows = [recheck_table(load(be, fw), src, commit, old_src)
            for fw, be in _all_tables() if fw == framework and (not only or be in only)]
    summary = {v: sum(r["verdict"] == v for r in rows) for v in ("current", "needs_rederive")}
    return {"framework": framework, "src": src, "src_commit": commit, "how": how, "old_src": old_src,
            "tables": rows, "summary": summary}


def _all_tables():
    for fw in sorted(os.listdir(TABLES)) if os.path.isdir(TABLES) else []:
        d = os.path.join(TABLES, fw)
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                if f.endswith(".json"):
                    yield fw, f[:-5]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="validate every table (and its source citations)")
    c.add_argument("--src", default=SRC_DEFAULT, help="vLLM checkout the vllm/* tables' citations refer to")
    c.add_argument("--src-sglang", default=SGLANG_SRC_DEFAULT or "",
                   help="SGLang python root the sglang/* tables' citations refer to")
    r = sub.add_parser("resolve", help="op_params of one deployment")
    r.add_argument("--framework", default="vllm")
    r.add_argument("--backend", required=True)
    r.add_argument("--op", required=True)
    r.add_argument("--deploy", required=True, help="JSON file of the op's inputs")
    k = sub.add_parser("recheck", help="re-locate every citation of every table of a framework in a source checkout "
                                       "and report each table current / needs_rederive (read only)")
    k.add_argument("--framework", required=True, choices=FRAMEWORK_NAMES)
    k.add_argument("--src", default="", help="the checkout (vLLM: repo root; SGLang: its python/ root); default "
                                             "$MK_VLLM_SRC / $MK_SGLANG_SRC or the nearest one found")
    k.add_argument("--src-commit", default="", help="the checkout's source commit when it is not a git checkout")
    k.add_argument("--old-src", default="", help="a checkout of the tables' commit (when --src's repository "
                                                 "does not hold that commit)")
    k.add_argument("--table", action="append", default=[], help="only this backend (repeatable)")
    k.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "recheck":
        src = a.src or src_for(a.framework) or ""
        if not os.path.isdir(src):
            print(f"recheck: no {a.framework} source checkout at {src!r} (--src)", file=sys.stderr)
            return 2
        rep = recheck(a.framework, src, a.src_commit or None, a.old_src or None, a.table or None)
        if a.json:
            print(json.dumps(rep, indent=1))
        else:
            print(f"{a.framework} checkout {src} at {rep['src_commit'] or '?'} ({rep['how']})")
            for t in rep["tables"]:
                c = t["citations"]
                print(f"{t['table']}: {t['verdict']}  [{c['ok']} ok, {len(c['moved'])} moved, {len(c['changed'])} "
                      f"changed, {len(c['stale'])} stale, {c['unverifiable']} unverifiable, {c['external']} external]")
                for why in t["reasons"]:
                    print(f"  {why}")
                for kind in ("moved", "changed", "stale"):
                    for x in c[kind]:
                        print(f"  {kind}: {x['op']}.{x['fact']} {x['ref']} -> {x['now']}")
                for x in t["symbols_missing"]:
                    print(f"  warning: symbol not found: {x['op']} {x['file']}: {', '.join(x['symbols'])}")
            print(f"summary: {rep['summary']}")
        return 0 if not rep["summary"]["needs_rederive"] else 1
    if a.cmd == "check":
        bad = 0
        for fw, be in _all_tables():
            src = a.src_sglang if fw == "sglang" else a.src
            probs = validate(load(be, fw), src if src and os.path.isdir(src) else None)
            print(f"{fw}/{be}: {'ok' if not probs else 'FAIL'}")
            for p in probs:
                print(f"  {p}")
            bad += bool(probs)
        return 1 if bad else 0
    with open(a.deploy) as fh:
        deploy = json.load(fh)
    print(json.dumps(resolve(load(a.backend, a.framework), a.op, deploy), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
