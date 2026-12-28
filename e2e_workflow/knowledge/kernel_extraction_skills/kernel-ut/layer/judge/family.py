"""Layer families (``mk.layer_family/2``): loader + lint (F-L1..F-L9), the closed mini-expression language,
instance resolution (``run/layer_iface.json`` vs family), the static family rules J-F0 / J-F1 / J-F2 (offline) /
J-F6 / J-F9 / J-F10, the static hook lint U-L1..U-L4 / U-L6, and the hook dataclasses (task_hooks.md section 2).

Vendored byte-for-byte into ``<task>/mk_ut/``. Pure Python: no torch import (tensor fields are typed by string).
``jsonschema`` is optional: without it the built-in closed-schema walker (``_walk_schema``) validates F-L1 with the
same result on the schema keywords ``family.schema.json`` uses.

Expression language (families.md 1.3, closed; no Python eval):
  literals   numbers, 'strings' / "strings", null, true, false, [lists]
  roots      cfg.<a>  (top-level config, then config_subkeys text_config / language_config / llm_config)
             facts.<file>.<path>   iface.<path>   task.<path> (meta)   steps   layer_index / j
             compress_ratio (= cfg.compress_ratios[j])   index_topk (= cfg.index_topk)
  paths      a.b   a[<int>] / a[j] / a[layer_index]   a.length (len)   <list of {name: ..}>.<name> selects by name
  operators  == != < <= > >=  in / not in (list member, substring, dict key)  is null / is not null
             matches '<substring>' / not matches   and or not   + - * // %   max(..) min(..) length(..)
  quantifier exists step: E / every step: E  (over env["steps"]; bare names in E resolve to the step's fields)
             exists x in <path>: E / every x in <path>: E
  if A: B    (= not A or B)
A cond key (``cfg`` / ``facts`` / ``arg``) gives the default root for bare names. Missing values are null; ordering
comparisons with null are false; arithmetic with null is null.
"""
from __future__ import annotations

import ast
import fnmatch
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

SCHEMA_ID = "mk.layer_family/2"
IFACE_SCHEMA_ID = "mk.layer_iface/1"
_HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMA_PATH = os.path.join(_HERE, "family.schema.json")          # vendored copy (mk_ut/) or ...
_FAMILIES_SCHEMA = os.path.join(os.path.dirname(_HERE), "families", "family.schema.json")   # ... the branch copy

# families.md 1.10 (closed catalogue; judge/controls.py:CATEGORIES holds the satisfying control names)
CATALOGUE = ("generic", "tp_allreduce", "norm", "router", "attn_sink", "kv_scale", "kv_write", "topk_out",
             "prev_topk", "index_topk", "tv", "output_gate", "index_k_write",
             "tv_state",     # tv_state: MKSYNC (OLD efb9aa57 hybrid verify state controls)
             # MKDRAFT-3 (DRAFTER_DESIGN 6): the drafter categories (a drafter family requires them)
             "entry_norm", "rope", "hidden_align", "seed_row", "seed_count", "seed_fresh", "seed_out",
             "draft_kv_write",
             "tv_block")     # tv_block: MKDRAFT3-tv (controls aimed at a non-vLLM-tv1 target_verify step)
FORBIDDEN_KEYS = ("tol", "tolerance", "band", "ratio", "margin", "skip", "exempt", "diagnostic")
SIGNATURE_RE = re.compile(r"\b(?:S-\d+|U-D\d+)\b")
CONFIG_SUBKEYS = ("text_config", "language_config", "llm_config")
TARGET_PREFIXES = ("shared_state.", "deferred_state.", "param:", "output:", "pool:", "framework:",
                   "input:")      # input:<declared input> (MKDRAFT-3: shift positions / roll the hidden input)

# INTERFACE.md section 3 (OLD verify_freeze.REQUIRED_HOOKS + the new entries)
REQUIRED_HOOKS = ("setup", "call", "timing_cases", "random_shapes", "eager_cases", "sequence_cases",
                  "independence_pair")
COMPARE_CALL_FORMS = ("decoder_residual", "carried")
FORBIDDEN_MODULE_PARTS = ("mkut", "ut_gates", "cold_verify")
FORBIDDEN_CALLS = ("importlib.reload", "sys.settrace", "sys.setprofile", "threading.settrace",
                   "threading.setprofile")
JUDGE_OWNED = (re.compile(r"(^|/)cases\.json$"), re.compile(r"(^|/)reference_io(/|$)"),
               re.compile(r"(^|/)verdict(/|$)"), re.compile(r"(^|/)mk_ut(/|$)"), re.compile(r"(^|/)unittest\.py$"),
               re.compile(r"(^|/)run/(family|ut_result|RETURN)\.json$"))
WRITE_CALLS = ("save", "dump", "write_text", "write_bytes", "copy", "copyfile", "copy2", "move", "replace",
               "rename", "savez", "tofile")


# new: F-L1
class FamilyError(Exception):
    """A family file that fails the loader; ``problems`` lists every F-L* finding."""

    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems) if self.problems else "family error")


# new: F-L5
class ExprError(ValueError):
    """An expression outside the closed mini-language, or one that cannot be evaluated."""


# ---------------------------------------------------------------------------------------------------------------
# hook dataclasses (task_hooks.md section 2; tensors typed by name only, no torch import)
# ---------------------------------------------------------------------------------------------------------------

# new: U-L1
@dataclass(frozen=True)
class TaskView:
    dir: str
    meta: dict
    iface: dict
    family: dict
    rank: int
    world: int
    phase: str

    def path(self, rel: str) -> str:
        return os.path.join(self.dir, rel)

    def fact(self, name: str) -> dict:
        name = name if name.endswith(".json") else name + ".json"
        with open(os.path.join(self.dir, "facts", name)) as fh:
            return json.load(fh)


# new: U-L1
@dataclass
class PoolView:
    name: str
    path: str
    kind: str
    tensor: "Any"
    fmt: str
    page_size: "int | None" = None
    entries_per_block: "int | None" = None
    layout: "str | None" = None


# new: U-L1
@dataclass
class Env:
    layer: "Any"
    pools: "dict[str, PoolView]"
    state: "dict[str, Any]"
    framework: object
    device: "Any"


# new: U-L1
@dataclass
class StepRecord:
    step: int
    phase: str
    sig: str
    args: "dict[str, object]" = field(default_factory=dict)
    out: "dict[str, object]" = field(default_factory=dict)
    state_in: "dict[str, object]" = field(default_factory=dict)
    state_out: "dict[str, object]" = field(default_factory=dict)
    kv: "dict[str, dict]" = field(default_factory=dict)
    extra: "dict[str, object]" = field(default_factory=dict)
    R: int = 0
    Q: int = 0
    ctx_list: "list[int]" = field(default_factory=list)


# new: U-L1
@dataclass(frozen=True)
class Draw:
    kind: str
    seed: int
    index: int
    inputs: "dict[str, object]" = field(default_factory=dict)


# new: U-L1
@dataclass
class ProbeStep:
    seq: str
    step: int
    phase: str
    args: "dict[str, object]" = field(default_factory=dict)
    slots: "dict[str, Any]" = field(default_factory=dict)
    reads_from_steps: "list[int]" = field(default_factory=list)
    state: "dict[str, Any]" = field(default_factory=dict)


# ---------------------------------------------------------------------------------------------------------------
# mini-expression language: tokenizer + recursive descent parser + evaluator
# ---------------------------------------------------------------------------------------------------------------

_KEYWORDS = {"and", "or", "not", "in", "is", "null", "true", "false", "if", "exists", "every", "matches"}
_FUNCS = {"max", "min", "length"}
_ROOTS = {"cfg", "facts", "iface", "task", "steps", "layer_index", "j", "compress_ratio", "index_topk"}
_PY_WORDS = {"lambda", "import", "def", "class", "for", "while", "return", "yield", "with", "as", "from", "global",
             "nonlocal", "del", "assert", "try", "except", "raise", "pass", "None", "True", "False", "else",
             "elif", "async", "await", "eval", "exec", "getattr", "setattr", "open", "compile", "globals", "locals",
             "vars", "dir", "type", "object"}
_TOKEN_RE = re.compile(r"""
    (?P<ws>\s+)
  | (?P<num>\d+\.\d+|\d+)
  | (?P<str>'[^'\\]*'|"[^"\\]*")
  | (?P<name>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<op>==|!=|<=|>=|//|[<>()\[\],.:+\-*%])
""", re.VERBOSE)
_CMP_OPS = ("==", "!=", "<", "<=", ">", ">=")
_PARSE_CACHE: dict = {}


# new: F-L5
def _tokenize(src):
    if not isinstance(src, str):
        raise ExprError(f"expression is not a string: {src!r}")
    out, pos = [], 0
    while pos < len(src):
        m = _TOKEN_RE.match(src, pos)
        if not m:
            raise ExprError(f"unexpected character {src[pos]!r} at {pos} in {src!r}")
        pos = m.end()
        kind = m.lastgroup
        if kind == "ws":
            continue
        text = m.group(kind)
        if kind == "name" and text.startswith("__"):
            raise ExprError(f"dunder name {text!r} is not in the language")
        if kind == "name" and text in _KEYWORDS:
            kind = "kw"
        out.append((kind, text))
    out.append(("end", ""))
    return out


# new: F-L5
class _Parser:
    def __init__(self, src):
        self.src, self.toks, self.i = src, _tokenize(src), 0

    def peek(self, k=0):
        return self.toks[min(self.i + k, len(self.toks) - 1)]

    def take(self):
        t = self.toks[self.i]
        self.i += 1
        return t

    def accept(self, kind, text=None):
        t = self.peek()
        if t[0] == kind and (text is None or t[1] == text):
            self.i += 1
            return t
        return None

    def expect(self, kind, text=None):
        t = self.accept(kind, text)
        if not t:
            got = self.peek()
            raise ExprError(f"expected {text or kind!r}, got {got[1] or got[0]!r} in {self.src!r}")
        return t

    def parse(self):
        node = self.expr()
        if self.peek()[0] != "end":
            raise ExprError(f"unexpected token {self.peek()[1]!r} in {self.src!r}")
        return node

    def expr(self):
        if self.accept("kw", "if"):
            cond = self.or_()
            self.expect("op", ":")
            return ("if", cond, self.expr())
        if self.peek()[0] == "kw" and self.peek()[1] in ("exists", "every"):
            kind = self.take()[1]
            var = self.expect("name")[1]
            if var in _ROOTS:
                raise ExprError(f"quantifier variable {var!r} shadows a root in {self.src!r}")
            src = None
            if self.accept("kw", "in"):
                src = self.postfix()
            elif var != "step":
                raise ExprError(f"'{kind} {var}:' needs 'in <path>' (only 'step' ranges over steps) in {self.src!r}")
            self.expect("op", ":")
            return ("quant", kind, var, src, self.expr())
        return self.or_()

    def or_(self):
        node = self.and_()
        while self.accept("kw", "or"):
            node = ("or", node, self.and_())
        return node

    def and_(self):
        node = self.not_()
        while self.accept("kw", "and"):
            node = ("and", node, self.not_())
        return node

    def not_(self):
        if self.accept("kw", "not"):
            return ("not", self.not_())
        return self.cmp()

    def cmp(self):
        left = self.arith()
        node = self._cmp_tail(left)
        if node is not left and self._cmp_next():
            raise ExprError(f"chained comparison in {self.src!r}: use 'and'")
        return node

    def _cmp_next(self):
        t, t2 = self.peek(), self.peek(1)
        return ((t[0] == "op" and t[1] in _CMP_OPS) or (t[0] == "kw" and t[1] in ("in", "is", "matches"))
                or (t == ("kw", "not") and t2[0] == "kw" and t2[1] in ("in", "matches")))

    def _cmp_tail(self, left):
        t = self.peek()
        if t[0] == "op" and t[1] in _CMP_OPS:
            self.take()
            return ("cmp", t[1], left, self.arith())
        if self.accept("kw", "is"):
            neg = bool(self.accept("kw", "not"))
            self.expect("kw", "null")
            return ("isnull", left, neg)
        neg = False
        if t == ("kw", "not") and self.peek(1)[0] == "kw" and self.peek(1)[1] in ("in", "matches"):
            self.take()
            neg = True
        if self.accept("kw", "in"):
            return ("in", left, self.arith(), neg)
        if self.accept("kw", "matches"):
            s = self.expect("str")[1][1:-1]
            return ("matches", left, s, neg)
        return left

    def arith(self):
        node = self.term()
        while self.peek()[0] == "op" and self.peek()[1] in ("+", "-"):
            node = ("bin", self.take()[1], node, self.term())
        return node

    def term(self):
        node = self.unary()
        while self.peek()[0] == "op" and self.peek()[1] in ("*", "//", "%"):
            node = ("bin", self.take()[1], node, self.unary())
        return node

    def unary(self):
        if self.accept("op", "-"):
            return ("neg", self.unary())
        return self.postfix()

    def postfix(self):
        node = self.primary()
        while True:
            if self.accept("op", "."):
                t = self.take()
                if t[0] not in ("name", "kw"):
                    raise ExprError(f"expected a field name after '.', got {t[1]!r} in {self.src!r}")
                node = ("attr", node, t[1])
            elif self.accept("op", "["):
                t = self.take()
                neg = False
                if t == ("op", "-"):
                    neg, t = True, self.take()
                if t[0] == "num" and "." not in t[1]:
                    idx = ("lit", -int(t[1]) if neg else int(t[1]))
                elif t[0] == "name" and t[1] in ("j", "layer_index") and not neg:
                    idx = ("name", t[1])
                else:
                    raise ExprError(f"subscripts take an integer literal or j, got {t[1]!r} in {self.src!r}")
                self.expect("op", "]")
                node = ("index", node, idx)
            elif self.peek() == ("op", "("):
                raise ExprError(f"calls are allowed only for {sorted(_FUNCS)} in {self.src!r}")
            else:
                return node

    def primary(self):
        t = self.take()
        kind, text = t
        if kind == "num":
            return ("lit", float(text) if "." in text else int(text))
        if kind == "str":
            return ("lit", text[1:-1])
        if kind == "kw" and text in ("null", "true", "false"):
            return ("lit", {"null": None, "true": True, "false": False}[text])
        if kind == "op" and text == "[":
            items = []
            if not self.accept("op", "]"):
                items.append(self.or_())
                while self.accept("op", ","):
                    items.append(self.or_())
                self.expect("op", "]")
            return ("list", items)
        if kind == "op" and text == "(":
            node = self.expr()
            if self.peek() == ("op", ","):
                raise ExprError(f"tuples are not in the language (use [a, b]) in {self.src!r}")
            self.expect("op", ")")
            return node
        if kind == "name":
            if text in _PY_WORDS:
                raise ExprError(f"python word {text!r} is not in the language ({self.src!r})")
            if self.peek() == ("op", "("):
                if text not in _FUNCS:
                    raise ExprError(f"call of {text!r}: only {sorted(_FUNCS)} are functions in {self.src!r}")
                self.take()
                args = []
                if not self.accept("op", ")"):
                    args.append(self.or_())
                    while self.accept("op", ","):
                        args.append(self.or_())
                    self.expect("op", ")")
                return ("call", text, args)
            if text in _FUNCS:
                raise ExprError(f"function {text!r} used without a call in {self.src!r}")
            return ("name", text)
        raise ExprError(f"unexpected token {text or kind!r} in {self.src!r}")


# new: F-L5
def parse_expr(expr: str):
    """Parse ``expr`` into a node tuple; raises ``ExprError`` for anything outside the language."""
    node = _PARSE_CACHE.get(expr)
    if node is None:
        node = _Parser(expr).parse()
        _PARSE_CACHE[expr] = node
    return node


# new: F-L5
def expr_names_problems(expr, root=None):
    """Static name check: every bare name is a root, a bound quantifier variable, a step field (inside a step
    quantifier) or resolvable against the default ``root``. Returns problems (strings)."""
    try:
        node = parse_expr(expr)
    except ExprError as exc:
        return [str(exc)]
    out = []

    def walk(n, bound, in_step):
        op = n[0]
        if op == "name":
            if n[1] not in _ROOTS and n[1] not in bound and not in_step and root is None:
                out.append(f"unknown name {n[1]!r} in {expr!r} (roots: {sorted(_ROOTS)})")
        elif op == "quant":
            if n[3] is not None:
                walk(n[3], bound, in_step)
            walk(n[4], bound | {n[2]}, in_step or n[3] is None)
        else:
            for c in n[1:]:
                if isinstance(c, tuple):
                    walk(c, bound, in_step)
                elif isinstance(c, list):
                    for x in c:
                        walk(x, bound, in_step)
    walk(node, frozenset(), False)
    return out


# new: F-L5
class _Cfg:
    """Config root: a key is looked up at the top level, then in each config subkey dict."""
    __slots__ = ("d", "subkeys")

    def __init__(self, d, subkeys):
        self.d, self.subkeys = d if isinstance(d, dict) else {}, subkeys

    def get(self, key):
        if key in self.d:
            return self.d[key]
        for sk in self.subkeys:
            sub = self.d.get(sk)
            if isinstance(sub, dict) and key in sub:
                return sub[key]
        return None


# new: F-L5
def _truthy(v):
    return v is not None and bool(v)


# new: F-L5
def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


# new: F-L5
def _attr(obj, name):
    if obj is None:
        return None
    if isinstance(obj, _Cfg):
        return obj.get(name)
    if isinstance(obj, dict) or (hasattr(obj, "get") and hasattr(obj, "keys")):
        if name in obj:
            return obj.get(name)
        if name == "length":
            return len(obj)
        return None
    if isinstance(obj, (list, tuple)):
        for x in obj:
            if isinstance(x, dict) and x.get("name") == name:
                return x
        if name == "length":
            return len(obj)
        return None
    if isinstance(obj, str) and name == "length":
        return len(obj)
    return None


# new: F-L5
class _Eval:
    def __init__(self, env, root):
        self.env = env if isinstance(env, dict) else {}
        self.root = root

    def layer_index(self):
        v = self.env.get("layer_index")
        if v is None:
            v = ((self.env.get("iface") or {}).get("layer") or {}).get("index")
        if v is None:
            v = (self.env.get("task") or {}).get("representative_index")
        return v

    def cfg(self):
        return _Cfg(self.env.get("cfg"), tuple(self.env.get("cfg_subkeys") or CONFIG_SUBKEYS))

    def root_value(self, name):
        if name == "cfg":
            return self.cfg()
        if name in ("layer_index", "j"):
            return self.layer_index()
        if name == "compress_ratio":
            v = self.cfg().get("compress_ratios")
            j = self.layer_index()
            if isinstance(v, list):
                return v[j] if isinstance(j, int) and 0 <= j < len(v) else None
            return self.cfg().get("compress_ratio")
        if name == "index_topk":
            return self.cfg().get("index_topk")
        return self.env.get(name)

    def name(self, n, scope):
        for var, val, implicit in reversed(scope):
            if not implicit and var == n:
                return val
        if n in _ROOTS:
            return self.root_value(n)
        for var, val, implicit in reversed(scope):
            if implicit and var == n:
                return val
            if implicit and isinstance(val, dict) and n in val:
                return val[n]
        if self.root is not None:
            base = self.root_value(self.root) if self.root in _ROOTS else self.env.get(self.root)
            return _attr(base, n)
        if any(implicit for _, _, implicit in scope):
            return None
        raise ExprError(f"unknown name {n!r}")

    def ev(self, n, scope):
        op = n[0]
        if op == "lit":
            return n[1]
        if op == "list":
            return [self.ev(x, scope) for x in n[1]]
        if op == "name":
            return self.name(n[1], scope)
        if op == "attr":
            return _attr(self.ev(n[1], scope), n[2])
        if op == "index":
            obj, i = self.ev(n[1], scope), self.ev(n[2], scope)
            if isinstance(obj, (list, tuple)) and isinstance(i, int) and -len(obj) <= i < len(obj):
                return obj[i]
            return None
        if op == "call":
            return self.call(n[1], [self.ev(a, scope) for a in n[2]])
        if op == "neg":
            v = self.ev(n[1], scope)
            if v is None:
                return None
            if not _num(v):
                raise ExprError(f"unary minus of {v!r}")
            return -v
        if op == "bin":
            return self.binop(n[1], self.ev(n[2], scope), self.ev(n[3], scope))
        if op == "cmp":
            return self.compare(n[1], self.ev(n[2], scope), self.ev(n[3], scope))
        if op == "isnull":
            v = self.ev(n[1], scope)
            return (v is not None) if n[2] else (v is None)
        if op == "in":
            r = self.member(self.ev(n[1], scope), self.ev(n[2], scope))
            return (not r) if n[3] else r
        if op == "matches":
            v = self.ev(n[1], scope)
            if v is None:
                r = False
            elif isinstance(v, str):
                r = n[2] in v
            else:
                raise ExprError(f"matches needs a string, got {type(v).__name__}")
            return (not r) if n[3] else r
        if op == "and":
            return _truthy(self.ev(n[1], scope)) and _truthy(self.ev(n[2], scope))
        if op == "or":
            return _truthy(self.ev(n[1], scope)) or _truthy(self.ev(n[2], scope))
        if op == "not":
            return not _truthy(self.ev(n[1], scope))
        if op == "if":
            return (not _truthy(self.ev(n[1], scope))) or _truthy(self.ev(n[2], scope))
        if op == "quant":
            _, kind, var, src, body = n
            if src is None:
                items, implicit = self.env.get("steps") or [], True
            else:
                items, implicit = self.ev(src, scope), False
            if items is None:
                items = []
            if not isinstance(items, (list, tuple)):
                raise ExprError(f"quantifier over a non-list ({type(items).__name__})")
            for it in items:
                sc = scope + [(var, it, False)] + ([(var, it, True)] if implicit else [])
                ok = _truthy(self.ev(body, sc))
                if kind == "exists" and ok:
                    return True
                if kind == "every" and not ok:
                    return False
            return kind == "every"
        raise ExprError(f"unknown node {op!r}")

    @staticmethod
    def call(fn, args):
        if fn == "length":
            if len(args) != 1:
                raise ExprError("length() takes one argument")
            v = args[0]
            if v is None:
                return None
            if isinstance(v, (list, tuple, str, dict)):
                return len(v)
            raise ExprError(f"length() of {type(v).__name__}")
        vals = args[0] if len(args) == 1 and isinstance(args[0], (list, tuple)) else args
        vals = [v for v in vals if v is not None]
        if not vals:
            return None
        if not (all(_num(v) for v in vals) or all(isinstance(v, str) for v in vals)):
            raise ExprError(f"{fn}() of mixed / non-numeric values")
        return max(vals) if fn == "max" else min(vals)

    @staticmethod
    def binop(op, a, b):
        if a is None or b is None:
            return None
        if not (_num(a) and _num(b)):
            raise ExprError(f"arithmetic {op} on {type(a).__name__} and {type(b).__name__}")
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        if b == 0:
            raise ExprError(f"{op} by zero")
        return a // b if op == "//" else a % b

    @staticmethod
    def compare(op, a, b):
        if op == "==":
            return a == b
        if op == "!=":
            return a != b
        if a is None or b is None:
            return False
        if not ((_num(a) and _num(b)) or (isinstance(a, str) and isinstance(b, str))):
            raise ExprError(f"ordering {op} between {type(a).__name__} and {type(b).__name__}")
        return {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b}[op]

    @staticmethod
    def member(a, b):
        if b is None:
            return False
        if isinstance(b, (list, tuple)):
            return a in b
        if isinstance(b, str):
            if not isinstance(a, str):
                raise ExprError(f"'in' a string needs a string, got {type(a).__name__}")
            return a in b
        if isinstance(b, dict) or hasattr(b, "keys"):
            return a in b
        raise ExprError(f"'in' needs a list / string / object, got {type(b).__name__}")


# new: F-L5
def eval_expr(expr: str, env: dict, root: "str | None" = None) -> Any:
    """Evaluate ``expr`` (families.md 1.3) against ``env`` (keys ``cfg facts iface task steps layer_index
    cfg_subkeys``); ``root`` = default root for bare names (``cfg`` / ``facts`` / ``arg`` / ...)."""
    return _Eval(env, root).ev(parse_expr(expr), [])


# ---------------------------------------------------------------------------------------------------------------
# F-L1: closed schema (jsonschema when importable, else the built-in walker)
# ---------------------------------------------------------------------------------------------------------------

_TYPES = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: (isinstance(v, int) and not isinstance(v, bool)) or (isinstance(v, float) and v.is_integer()),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
}


# new: F-L1
def _json_eq(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    return a == b


# new: F-L1
def _walk_schema(inst, sch, root, path, out):
    """Validate ``inst`` against ``sch`` (the subset of JSON Schema 2020-12 the family schema uses); append
    ``(path_tuple, message)`` per error, at the same instance paths jsonschema reports."""
    if sch is True or sch == {}:
        return
    if sch is False:
        out.append((path, "not allowed"))
        return
    if "$ref" in sch:
        ref = sch["$ref"]
        if not ref.startswith("#/"):
            raise ValueError(f"unsupported $ref {ref}")
        target = root
        for part in ref[2:].split("/"):
            target = target[part]
        _walk_schema(inst, target, root, path, out)
    t = sch.get("type")
    if t is not None:
        types = t if isinstance(t, list) else [t]
        if not any(_TYPES[x](inst) for x in types):
            out.append((path, f"{inst!r} is not of type {t}"))
            return
    if "const" in sch and not _json_eq(inst, sch["const"]):
        out.append((path, f"{inst!r} != const {sch['const']!r}"))
    if "enum" in sch and not any(_json_eq(inst, e) for e in sch["enum"]):
        out.append((path, f"{inst!r} not in {sch['enum']}"))
    if "oneOf" in sch:
        n = 0
        for sub in sch["oneOf"]:
            errs = []
            _walk_schema(inst, sub, root, path, errs)
            n += not errs
        if n != 1:
            out.append((path, f"matches {n} of the oneOf alternatives (exactly one required)"))
    if isinstance(inst, str):
        if "minLength" in sch and len(inst) < sch["minLength"]:
            out.append((path, f"shorter than {sch['minLength']}"))
        if "pattern" in sch and not re.search(sch["pattern"], inst):
            out.append((path, f"{inst!r} does not match {sch['pattern']!r}"))
    if _TYPES["number"](inst) and "minimum" in sch and inst < sch["minimum"]:
        out.append((path, f"{inst} < minimum {sch['minimum']}"))
    if isinstance(inst, list):
        if "minItems" in sch and len(inst) < sch["minItems"]:
            out.append((path, f"fewer than {sch['minItems']} items"))
        if sch.get("uniqueItems"):
            seen = [json.dumps(x, sort_keys=True) for x in inst]
            if len(set(seen)) != len(seen):
                out.append((path, "items are not unique"))
        if "items" in sch:
            for i, x in enumerate(inst):
                _walk_schema(x, sch["items"], root, path + (i,), out)
    if isinstance(inst, dict):
        for k in sch.get("required", ()):
            if k not in inst:
                out.append((path, f"{k!r} is a required property"))
        props = sch.get("properties", {})
        pats = sch.get("patternProperties", {})
        extra = []
        for k, v in inst.items():
            matched = False
            if k in props:
                matched = True
                _walk_schema(v, props[k], root, path + (k,), out)
            for p, ps in pats.items():
                if re.search(p, k):
                    matched = True
                    _walk_schema(v, ps, root, path + (k,), out)
            if not matched:
                extra.append(k)
        ap = sch.get("additionalProperties", True)
        if extra and ap is False:
            out.append((path, f"additional properties not allowed: {sorted(extra)}"))
        elif extra and isinstance(ap, dict):
            for k in extra:
                _walk_schema(inst[k], ap, root, path + (k,), out)


# new: F-L1
def load_schema(path=None):
    for p in ([path] if path else [SCHEMA_PATH, _FAMILIES_SCHEMA]):
        if p and os.path.isfile(p):
            with open(p) as fh:
                return json.load(fh)
    raise FileNotFoundError("family.schema.json not found next to family.py or in ../families/")


# new: F-L1
def schema_errors(d, schema=None, use_jsonschema=None):
    """``[(path_tuple, message)]`` of ``d`` against the closed family schema. ``use_jsonschema``: None = when
    importable, False = the built-in walker, True = require jsonschema."""
    schema = schema if schema is not None else load_schema()
    js = None
    if use_jsonschema is not False:
        try:
            import jsonschema as js  # noqa: PLC0415  (optional dependency)
        except ImportError:
            if use_jsonschema:
                raise
            js = None
    if js is not None:
        v = js.Draft202012Validator(schema)
        return sorted(((tuple(e.absolute_path), e.message) for e in v.iter_errors(d)), key=lambda x: str(x))
    out = []
    _walk_schema(d, schema, schema, (), out)
    return sorted(out, key=lambda x: str(x))


# ---------------------------------------------------------------------------------------------------------------
# F-L2..F-L9
# ---------------------------------------------------------------------------------------------------------------

# new: F-L5
def expression_sites(d):
    """``[(where, expr, default_root)]`` of every expression field of a family."""
    out = []
    at = d.get("applies_to") or {}
    role = at.get("layer_role") or {}
    for i, c in enumerate(role.get("when") or []):
        if not isinstance(c, dict):
            continue
        key = "cfg" if "cfg" in c else "facts" if "facts" in c else None
        if key:
            out.append((f"applies_to.layer_role.when[{i}].{key}", c[key], key))
        if "guard" in c:
            out.append((f"applies_to.layer_role.when[{i}].guard", c["guard"], key))
    for i, r in enumerate(at.get("refuse_when") or []):
        if not isinstance(r, dict):
            continue
        for key in ("cfg", "facts", "arg"):
            if key in r:
                out.append((f"applies_to.refuse_when[{i}].{key}", r[key], key))
    for n, inp in (d.get("inputs") or {}).items():
        if isinstance(inp, dict) and "null_when" in inp:
            out.append((f"inputs.{n}.null_when", inp["null_when"], None))
    for i, p in enumerate((d.get("state") or {}).get("kv_pools") or []):
        if isinstance(p, dict) and "ratio_filter" in p:
            out.append((f"state.kv_pools[{i}].ratio_filter", p["ratio_filter"], None))
    for i, s in enumerate((d.get("compare") or {}).get("index_sets") or []):
        if isinstance(s, dict) and "when" in s:
            out.append((f"compare.index_sets[{i}].when", s["when"], None))
    for i, r in enumerate(d.get("informativeness") or []):
        if isinstance(r, dict) and "require" in r:
            out.append((f"informativeness[{i}].require", r["require"], None))
    nc = d.get("negative_controls") or {}
    for i, r in enumerate(nc.get("required_categories") or []):
        if isinstance(r, dict) and "when" in r:
            out.append((f"negative_controls.required_categories[{i}].when", r["when"], None))
    for i, c in enumerate(nc.get("controls") or []):
        if isinstance(c, dict) and "when" in c:
            out.append((f"negative_controls.controls[{i}].when", c["when"], None))
    for i, f in enumerate(d.get("facts_required") or []):
        if isinstance(f, dict):
            for key in ("when", "require"):
                if key in f:
                    out.append((f"facts_required[{i}].{key}", f[key], None))
    return out


# new: F-L6
def _forbidden_keys(obj, path, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in FORBIDDEN_KEYS:
                out.append(f"F-L6: key {k!r} at {path or '<top>'} (floor protection: a family cannot set "
                           "a tolerance / band / exemption)")
            _forbidden_keys(v, f"{path}.{k}" if path else k, out)
    elif isinstance(obj, list):
        for i, x in enumerate(obj):
            _forbidden_keys(x, f"{path}[{i}]", out)


# new: F-L8
def _record_only_nodes(obj, path, out):
    if isinstance(obj, dict):
        if obj.get("record_only") is True:
            out.append((path, obj))
        for k, v in obj.items():
            _record_only_nodes(v, f"{path}.{k}" if path else k, out)
    elif isinstance(obj, list):
        for i, x in enumerate(obj):
            _record_only_nodes(x, f"{path}[{i}]", out)


# new: F-L3
def _declared(d):
    st = d.get("state") or {}
    shared = [s.get("name") for s in st.get("shared_state") or [] if isinstance(s, dict)]
    deferred = list(((st.get("deferred_state") or {}).get("inputs") or {}).keys())
    pools = [p.get("name") for p in st.get("kv_pools") or [] if isinstance(p, dict)]
    outputs = [o.get("name") for o in d.get("outputs") or [] if isinstance(o, dict)]
    return shared, deferred, pools, outputs


# new: F-L3
def _category_ok(cat, d):
    shared, deferred, pools, _ = _declared(d)
    if cat in CATALOGUE:
        return True
    if isinstance(cat, str) and cat.startswith("state:"):
        return cat[6:] in shared + deferred
    if isinstance(cat, str) and cat.startswith("kv_write@"):
        return cat[9:] in pools
    if isinstance(cat, str) and cat.startswith("param:"):
        return len(cat) > 6
    return False


# new: F-L3
def _target_ok(tgt, d):
    shared, deferred, pools, outputs = _declared(d)
    if not isinstance(tgt, str) or not tgt.startswith(TARGET_PREFIXES):
        return False
    head, _, name = tgt.partition(":") if ":" in tgt.split(".")[0] else tgt.partition(".")
    if head == "shared_state":
        return name in shared
    if head == "deferred_state":
        return name in deferred
    if head == "pool":
        return name in pools
    if head == "output":
        return name in outputs
    if head == "input":
        return name in (d.get("inputs") or {})
    return bool(name)


# new: F-L1
def lint(d: dict, name: str, *, schema=None, use_jsonschema=None) -> list:
    """F-L1..F-L9 problems of the family dict ``d`` loaded from file stem ``name``."""
    out = []
    if not isinstance(d, dict):
        return [f"F-L1: family {name} is not a JSON object"]
    try:
        schema = schema if schema is not None else load_schema()
    except (OSError, ValueError) as exc:
        return [f"F-L1: closed schema unavailable ({exc}): the family cannot be validated"]
    for path, msg in schema_errors(d, schema, use_jsonschema):
        out.append(f"F-L1: {'.'.join(str(p) for p in path) or '<top>'}: {msg}")
    if d.get("family") != name:
        out.append(f"F-L2: file name {name!r} != family {d.get('family')!r}")
    if d.get("schema") != SCHEMA_ID:
        out.append(f"F-L2: schema {d.get('schema')!r} != {SCHEMA_ID!r}")
    nc = d.get("negative_controls") or {}
    req_cats = []
    for r in nc.get("required_categories") or []:
        cat = r if isinstance(r, str) else r.get("category") if isinstance(r, dict) else None
        req_cats.append((cat, r))
        if not _category_ok(cat, d):
            out.append(f"F-L3: required category {cat!r} is not in the catalogue nor state:<declared> / "
                       "param:<path> / kv_write@<declared pool>")
    for c in nc.get("controls") or []:
        if not isinstance(c, dict):
            continue
        if not _category_ok(c.get("category"), d):
            out.append(f"F-L3: control {c.get('id')!r} category {c.get('category')!r} is not in the catalogue "
                       "nor state:<declared> / param:<path> / kv_write@<declared pool>")
        if not _target_ok(c.get("target"), d):
            out.append(f"F-L3: control {c.get('id')!r} target {c.get('target')!r} names nothing declared")
    shared, deferred, _, _ = _declared(d)
    cats = {c: r for c, r in req_cats}
    for s in shared + deferred:
        r = cats.get(f"state:{s}")
        if r is None:
            out.append(f"F-L4: declared state {s!r} has no required category 'state:{s}' (J-F5)")
        elif isinstance(r, dict) and r.get("record_only") and not SIGNATURE_RE.search(str(r.get("_src", ""))):
            out.append(f"F-L4: 'state:{s}' is record_only without a _src naming signature S-5")
    for where, expr, root in expression_sites(d):
        try:
            parse_expr(expr)
        except ExprError as exc:
            out.append(f"F-L5: {where}: {exc}")
            continue
        out += [f"F-L5: {where}: {p}" for p in expr_names_problems(expr, root)]
    for i, r in enumerate((d.get("applies_to") or {}).get("refuse_when") or []):
        if isinstance(r, dict) and "gfx" in r and not re.fullmatch(r"[a-z0-9*?]+", str(r["gfx"])):
            out.append(f"F-L5: applies_to.refuse_when[{i}].gfx: {r['gfx']!r} is not a gfx glob")
    for i, f in enumerate(d.get("facts_required") or []):
        if isinstance(f, str) and not re.match(r"[A-Za-z0-9_.{}-]+\.json\b", f):
            out.append(f"F-L5: facts_required[{i}]: a string entry must start with <file>.json")
    _forbidden_keys(d, "", out)
    form = (d.get("compare") or {}).get("form")
    rules = [((o.get("compare") or {}).get("rule")) for o in d.get("outputs") or [] if isinstance(o, dict)]
    if form == "decoder_residual":
        if rules.count("decoder_branch") != 1 or rules.count("decoder_residual") != 1 or \
                any(r not in ("decoder_branch", "decoder_residual", "index_set") for r in rules):
            out.append(f"F-L7: form decoder_residual needs exactly one decoder_branch and one decoder_residual "
                       f"output (+ index_set ones), got {rules}")
    elif form == "carried":
        if any(r not in ("mined", "increment", "index_set") for r in rules):
            out.append(f"F-L7: form carried allows mined / increment / index_set outputs, got {rules}")
    elif form == "default":
        if any(r in ("decoder_branch", "decoder_residual") for r in rules):
            out.append(f"F-L7: form default cannot use decoder_* output rules, got {rules}")
    ro = []
    _record_only_nodes(d, "", ro)
    for path, node in ro:
        txt = " ".join(str(node.get(k, "")) for k in ("_src", "_status", "hint"))
        if not SIGNATURE_RE.search(txt):
            out.append(f"F-L8: {path}: record_only without a _src / _status / hint naming a signature item")
    names = set(shared) | {f"shared_state.{s}" for s in shared} | {f"deferred_state.{s}" for s in deferred}
    if (d.get("state") or {}).get("deferred_state"):
        names |= {"deferred_state"} | set(deferred)
    for i, ph in enumerate(d.get("probe_hints") or []):
        for c in (ph.get("carries") or []) if isinstance(ph, dict) else []:
            if c not in names:
                out.append(f"F-L9: probe_hints[{i}] ({ph.get('name')}) carries {c!r}: not declared state")
    return out


# new: F-L1
def load_family(path, *, use_jsonschema=None, name=None) -> dict:
    """Load + lint a family file; raises ``FamilyError`` with every problem. F-L2 compares ``family`` with the file
    stem, except for the task's scaffolded copy ``run/family.json`` (stem ``family``), whose identity is its sha
    in the judge manifest; ``name`` overrides."""
    try:
        with open(path) as fh:
            d = json.load(fh)
    except (OSError, ValueError) as exc:
        raise FamilyError([f"F-L1: {path}: unreadable ({type(exc).__name__}: {exc})"]) from exc
    if name is None:
        name = os.path.splitext(os.path.basename(path))[0]
        if name == "family" and isinstance(d, dict):
            name = d.get("family")
    probs = lint(d, name, use_jsonschema=use_jsonschema)
    if probs:
        raise FamilyError(probs)
    return d


# ---------------------------------------------------------------------------------------------------------------
# instance resolution + static family rules
# ---------------------------------------------------------------------------------------------------------------

_DTYPES = {"bfloat16": "bf16", "bf16": "bf16", "float32": "fp32", "fp32": "fp32", "float": "fp32",
           "float16": "fp16", "fp16": "fp16", "half": "fp16", "int32": "int32", "int64": "int64", "long": "int64",
           "int": "int32", "uint8": "uint8", "int8": "int8"}


# new: J-F2
def _dt(s):
    if not isinstance(s, str):
        return None
    s = s.replace("torch.", "")
    return _DTYPES.get(s, s)


# new: J-F2
def _arg_name(a):
    return a[:-1] if a.endswith("?") else a


# new: J-F2
def call_names(iface):
    c = (iface or {}).get("call") or {}
    return list(c.get("positional") or []) + list(c.get("kwargs") or [])


# new: J-F2
def _framework_args(fam, fw):
    fa = (fam.get("call") or {}).get("framework_args")
    if isinstance(fa, dict):
        return list(fa.get(fw) or [])
    return list(fa or [])


# new: J-F2
def _shape_ok(fshape, ishape, binding):
    """Family symbolic shape vs instance concrete shape (rank, literal dims, consistent symbols)."""
    if not isinstance(fshape, list) or not isinstance(ishape, list):
        return True
    if len(fshape) != len(ishape):
        return False
    for f, i in zip(fshape, ishape):
        if isinstance(f, int):
            if f != i:
                return False
        elif isinstance(f, str) and isinstance(i, int):
            if binding.setdefault(f, i) != i:
                return False
    return True


# new: J-F2
def _path_alts(hint):
    hint = re.sub(r"\([^)]*\)", "", hint or "")
    return [h.strip() for h in hint.split("|") if h.strip()]


# new: J-F0
def resolve_instance(fam: dict, iface: dict, *, env: "dict | None" = None) -> list:
    """Problems of ``run/layer_iface.json`` (``mk.layer_iface/1``) against the family: call, inputs (shape rank /
    literal dims / dtype / null_when), pools (declared, kind, fmt; ``ratio_filter`` evaluated when ``env`` is
    given), declared state, outputs (order, shape), compare form / router / topk_out / index sets, iface keys."""
    out = []
    if not isinstance(iface, dict):
        return ["resolve: layer_iface.json is not an object"]
    if iface.get("schema") != IFACE_SCHEMA_ID:
        out.append(f"resolve: schema {iface.get('schema')!r} != {IFACE_SCHEMA_ID!r}")
    if iface.get("family") != fam.get("family"):
        out.append(f"resolve: layer_iface family {iface.get('family')!r} != {fam.get('family')!r}")
    env = dict(env or {})
    env.setdefault("iface", iface)
    fw = (iface.get("framework") or {}).get("name")
    call = fam.get("call") or {}
    fargs = [_arg_name(a) for a in call.get("args") or []]
    allowed = set(fargs) | set(_framework_args(fam, fw)) | set((call.get("aliases") or {}).keys())
    names = call_names(iface)
    for n in names:
        if n not in allowed:
            out.append(f"resolve: call argument {n!r} is not in the family signature {fargs}")
    if call.get("order") == "declared":
        pos = [n for n in (iface.get("call") or {}).get("positional") or [] if n in fargs]
        if pos != [a for a in fargs if a in pos]:
            out.append(f"resolve: positional order {pos} differs from the declared order {fargs}")
    if call.get("kwargs_only") and (iface.get("call") or {}).get("positional"):
        out.append("resolve: the family call is kwargs_only but layer_iface.call.positional is non-empty")
    ret = (iface.get("call") or {}).get("returns")
    if ret and ret != call.get("returns"):
        out.append(f"resolve: call returns {ret!r}, family declares {call.get('returns')!r}")
    inputs = iface.get("inputs") or {}
    binding = {}
    fin = fam.get("inputs") or {}
    for n in names:
        spec = fin.get(n)
        if n in _framework_args(fam, fw) or spec is None:
            continue
        val = inputs.get(n) if n in inputs else "absent"
        nw = spec.get("null_when")
        try:
            null_ok = _truthy(eval_expr(nw, env)) if nw else False
        except ExprError as exc:
            out.append(f"resolve: input {n}: null_when {nw!r} cannot be evaluated ({exc})")
            null_ok = False
        if val == "absent":
            out.append(f"resolve: input {n} is called but has no inputs entry")
            continue
        if val is None:
            if not null_ok and not spec.get("optional"):
                out.append(f"resolve: input {n} is null but the family allows null only when {nw!r}")
            continue
        if nw and null_ok:
            out.append(f"resolve: input {n} must be null here (null_when {nw!r} holds)")
        if not _shape_ok(spec.get("shape"), val.get("shape"), binding):
            out.append(f"resolve: input {n} shape {val.get('shape')} does not fit the family shape {spec.get('shape')}")
        fdt = spec.get("dtype")
        if isinstance(fdt, str) and fdt.startswith("like:"):
            other = inputs.get(fdt[5:])
            fdt = other.get("dtype") if isinstance(other, dict) else None
        if fdt and val.get("dtype") and _dt(fdt) != _dt(val.get("dtype")):
            out.append(f"resolve: input {n} dtype {val.get('dtype')} != family {spec.get('dtype')}")
    for a in call.get("args") or []:
        if not a.endswith("?") and a not in names and not (fin.get(a) or {}).get("optional"):
            out.append(f"resolve: family argument {a!r} is not called")
    fpools = (fam.get("state") or {}).get("kv_pools") or []
    ipools = {p.get("name"): p for p in iface.get("pools") or [] if isinstance(p, dict)}
    for p in fpools:
        rf = p.get("ratio_filter")
        expected = True                 # None = unknown (no cfg to evaluate the filter): the pool is optional
        if rf and env.get("cfg") is None and "compress_ratio" in rf:
            expected = None
        elif rf:
            try:
                expected = _truthy(eval_expr(rf, env))
            except ExprError:
                expected = None
        got = ipools.get(p["name"])
        if got is None:
            if expected:
                out.append(f"resolve: pool {p['name']!r} declared by the family is not bound in layer_iface.json")
            continue
        if expected is False:
            out.append(f"resolve: pool {p['name']!r} is bound but its ratio_filter {rf!r} is false")
        if got.get("kind") and got.get("kind") != p.get("kind"):
            out.append(f"resolve: pool {p['name']} kind {got.get('kind')!r} != family {p.get('kind')!r}")
        ff = p.get("fmt")
        if ff and ff != "from_capture" and got.get("fmt"):
            if str(got["fmt"]).split(":")[0] != ff and _dt(got["fmt"]) != _dt(ff):
                out.append(f"resolve: pool {p['name']} fmt {got.get('fmt')!r} != family {ff!r}")
    for n in ipools:
        if n not in {p.get("name") for p in fpools}:
            out.append(f"resolve: pool {n!r} is not declared by the family")
    st = fam.get("state") or {}
    ist = iface.get("state") or {}
    fshared = {s.get("name") for s in st.get("shared_state") or []}
    ishared = {s.get("name") if isinstance(s, dict) else s for s in ist.get("shared") or []}
    if fshared != ishared:
        out.append(f"resolve: shared state {sorted(ishared)} != family {sorted(fshared)}")
    fdef = st.get("deferred_state") or {}
    idef = ((ist.get("deferred") or {}).get("inputs") or {}) if isinstance(ist.get("deferred"), dict) else {}
    for k in idef:
        if k not in (fdef.get("inputs") or {}):
            out.append(f"resolve: deferred input {k!r} is not declared by the family")
    fouts = [o for o in fam.get("outputs") or [] if isinstance(o, dict)]
    iouts = [o for o in iface.get("outputs") or [] if isinstance(o, dict)]
    fnames = [o.get("name") for o in fouts]
    inames = [o.get("name") for o in iouts]
    for n in inames:
        if n not in fnames:
            out.append(f"resolve: output {n!r} is not declared by the family {fnames}")
    known = [n for n in inames if n in fnames]
    if known != [n for n in fnames if n in known]:
        out.append(f"resolve: output order {known} differs from the family order {fnames}")
    for o in fouts:
        got = next((x for x in iouts if x.get("name") == o.get("name")), None)
        if got is None:
            continue
        like = o.get("shape_like")
        ref = (inputs.get(like) or {}).get("shape") if like and isinstance(inputs.get(like), dict) else None
        if ref is not None and isinstance(got.get("shape"), list) and len(ref) != len(got["shape"]):
            out.append(f"resolve: output {o['name']} rank {len(got['shape'])} != rank of {like} ({len(ref)})")
        if o.get("shape") and not _shape_ok(o.get("shape"), got.get("shape"), binding):
            out.append(f"resolve: output {o['name']} shape {got.get('shape')} does not fit {o.get('shape')}")
    fc, ic = fam.get("compare") or {}, iface.get("compare") or {}
    if ic.get("form") != fc.get("form"):
        out.append(f"resolve: compare form {ic.get('form')!r} != family {fc.get('form')!r}")
    if fc.get("router") == "none" and ic.get("router"):
        out.append("resolve: the instance has a router but the family declares router none")
    tko = fc.get("topk_out", False)
    has_topk_out = any(o.get("compare", {}).get("rule") == "index_set" and o.get("name") in inames for o in fouts)
    if tko is False and ic.get("topk_out"):
        out.append("resolve: the instance returns a compared top-k but the family declares topk_out false")
    if tko == "when_output_present" and bool(ic.get("topk_out")) != has_topk_out:
        out.append("resolve: compare.topk_out must be set exactly when the top-k output is present")
    fsets = {s.get("name"): s for s in fc.get("index_sets") or []}
    for s in ic.get("index_sets") or []:
        nm = s.get("name") if isinstance(s, dict) else s
        if nm not in fsets:
            out.append(f"resolve: index set {nm!r} is not declared by the family {sorted(fsets)}")
        elif isinstance(s, dict) and s.get("canonical") and s["canonical"] != fsets[nm].get("canonical"):
            out.append(f"resolve: index set {nm} canonical {s['canonical']!r} != family {fsets[nm].get('canonical')!r}")
    ii = iface.get("iface")
    if not isinstance(ii, dict):
        out.append("resolve: layer_iface.iface (tp, norms, router, kv_fp8, ...) missing")
    else:
        for k in ("tp", "norms", "router", "kv_fp8", "attention_sink", "attn_output_gate", "own_indexer",
                  "hash_router"):
            if k not in ii:
                out.append(f"resolve: layer_iface.iface.{k} missing")
    for i, r in enumerate(iface.get("refusals_checked") or []):
        if not (isinstance(r, dict) and isinstance(r.get("why"), str) and isinstance(r.get("holds"), bool)):
            out.append(f"resolve: refusals_checked[{i}] must be {{why, holds, evidence}}")
    return out


# new: J-F10
class _LazyFacts(dict):
    """``facts.<stem>``: ``<task>/facts/<stem>.json`` loaded on first access (missing / unreadable -> null)."""

    def __init__(self, d):
        super().__init__()
        self.dir = d

    def _load(self, k):
        p = os.path.join(self.dir, f"{k}.json")
        try:
            with open(p) as fh:
                v = json.load(fh)
        except (OSError, ValueError):
            v = None
        dict.__setitem__(self, k, v)
        return v

    def __contains__(self, k):
        return dict.__contains__(self, k) or os.path.isfile(os.path.join(self.dir, f"{k}.json"))

    def get(self, k, default=None):
        v = dict.get(self, k) if dict.__contains__(self, k) else self._load(k)
        return default if v is None else v

    def __getitem__(self, k):
        return self.get(k)

    def keys(self):
        try:
            return [f[:-5] for f in os.listdir(self.dir) if f.endswith(".json")]
        except OSError:
            return []


# new: J-F1
def task_phases(meta):
    """``meta.phases``; OLD metas: ``meta.mt.phases``; else ``["decode"]``."""
    ph = (meta or {}).get("phases")
    if isinstance(ph, list) and ph:
        return list(ph)
    ph = ((meta or {}).get("mt") or {}).get("phases")
    return list(ph) if isinstance(ph, list) and ph else ["decode"]


# new: J-F0
def load_cfg(task, meta):
    """The model config: ``<task>/facts/model_config.json``, else ``<meta.model_path>/config.json``; None."""
    for p in (os.path.join(task, "facts", "model_config.json"),
              os.path.join((meta or {}).get("model_path") or "", "config.json")):
        if p and os.path.isfile(p):
            try:
                with open(p) as fh:
                    return json.load(fh)
            except (OSError, ValueError):
                return None
    return None


# new: J-F0
def family_env(task, meta, fam, iface, *, cfg=None, facts=None):
    """The expression env of a task: cfg, facts (lazy), iface, task (meta + phases), steps, layer_index."""
    tv = dict(meta or {})
    tv["phases"] = task_phases(meta)
    facts = facts if facts is not None else _LazyFacts(os.path.join(task, "facts"))
    st = facts.get("steps") if hasattr(facts, "get") else None
    steps = (st or {}).get("steps") if isinstance(st, dict) else st if isinstance(st, list) else []
    li = ((iface or {}).get("layer") or {}).get("index")
    if li is None:
        li = (meta or {}).get("representative_index")
    subkeys = (fam.get("applies_to") or {}).get("config_subkeys") or list(CONFIG_SUBKEYS)
    return {"cfg": cfg, "cfg_subkeys": subkeys, "facts": facts, "iface": iface or {}, "task": tv,
            "steps": steps or [], "layer_index": li}


# new: J-F10
def _get_path(obj, path):
    for part in re.findall(r"[^.\[\]]+|\[\-?\d+\]", path):
        if part.startswith("["):
            i = int(part[1:-1])
            obj = obj[i] if isinstance(obj, list) and -len(obj) <= i < len(obj) else None
        else:
            obj = obj.get(part) if isinstance(obj, dict) else None
        if obj is None:
            return None
    return obj


# new: J-F0
# generalises: kernel_workflow/layer/scripts/target_check.py:verdict:175
# generalises: kernel_workflow/layer/scripts/cases_vllm_stk.py:init_problem:291
def _jf0(fam, meta, iface, env):
    out = []
    at = fam.get("applies_to") or {}
    fw = (iface.get("framework") or {}).get("name") or ((meta or {}).get("framework") or {}).get("name")
    if fw not in (at.get("framework") or []):
        out.append(f"J-F0: framework {fw!r} not in applies_to.framework {at.get('framework')}")
    mts = at.get("model_type") or ["*"]
    cfg = env.get("cfg")
    if "*" not in mts:
        if not isinstance(cfg, dict):
            out.append("J-F0: model config unavailable: cannot check applies_to.model_type")
        else:
            seen = [cfg.get("model_type")] + [(cfg.get(sk) or {}).get("model_type") for sk in env["cfg_subkeys"]
                                              if isinstance(cfg.get(sk), dict)]
            if not any(m in mts for m in seen if m):
                out.append(f"J-F0: model_type {[m for m in seen if m]} not in applies_to.model_type {mts}")
    li = env.get("layer_index")
    if isinstance(at.get("layer_index_min"), int) and isinstance(li, int) and li < at["layer_index_min"]:
        out.append(f"J-F0: layer index {li} < layer_index_min {at['layer_index_min']}")
    attrs = (iface.get("layer") or {}).get("attrs")
    for k, v in (at.get("layer_attr") or {}).items():
        if isinstance(attrs, dict) and k in attrs and attrs[k] != v:
            out.append(f"J-F0: layer attribute {k} = {attrs[k]!r}, applies_to.layer_attr needs {v!r}")
    role = at.get("layer_role") or {}
    for c in role.get("when") or []:
        key = "cfg" if "cfg" in c else "facts" if "facts" in c else None
        if key is None:
            continue
        if key == "cfg" and cfg is None:
            out.append(f"J-F0: model config unavailable: cannot check layer_role condition {c[key]!r}")
            continue
        try:
            if "guard" in c and not _truthy(eval_expr(c["guard"], env, key)):
                continue
            v = eval_expr(c[key], env, key)
        except ExprError as exc:
            out.append(f"J-F0: layer_role {role.get('name')}: {c[key]!r} cannot be evaluated ({exc})")
            continue
        ok = True
        if "eq" in c:
            ok = ok and v == c["eq"]
        if "ne" in c:
            ok = ok and v != c["ne"]
        if "in" in c:
            ok = ok and v in c["in"]
        if not ok:
            want = {k: c[k] for k in ("eq", "ne", "in") if k in c}
            out.append(f"J-F0: layer is not a {role.get('name')}: {key} {c[key]!r} = {v!r}, needs {want}")
    gfx = (iface.get("framework") or {}).get("gfx") or (meta or {}).get("gfx")
    checked = {r.get("why"): r for r in iface.get("refusals_checked") or [] if isinstance(r, dict)}
    arg_env = dict(env)
    arg_env["arg"] = {n: (iface.get("inputs") or {}).get(n) for n in call_names(iface)}
    for r in at.get("refuse_when") or []:
        why = r.get("why", "")
        if "deploy" in r:
            got = checked.get(why)
            if got is None:
                out.append(f"J-F0: deploy refusal not checked in run/layer_iface.json refusals_checked: {why}")
            elif got.get("holds") is not False:
                out.append(f"J-F0: deploy refusal holds ({got.get('evidence', '')}): {why}")
            continue
        for key in ("cfg", "facts", "arg"):
            if key not in r:
                continue
            if key == "cfg" and cfg is None:
                out.append(f"J-F0: model config unavailable: cannot check refusal {r[key]!r}")
                continue
            try:
                holds = _truthy(eval_expr(r[key], arg_env if key == "arg" else env, key))
            except ExprError as exc:
                out.append(f"J-F0: refusal {r[key]!r} cannot be evaluated ({exc}): {why}")
                continue
            if holds:
                out.append(f"J-F0: refused ({key} {r[key]!r}): {why}")
        if "gfx" in r and isinstance(gfx, str) and fnmatch.fnmatchcase(gfx, r["gfx"]):
            out.append(f"J-F0: refused (gfx {gfx} matches {r['gfx']!r}): {why}")
    return out


# new: J-F2
# generalises: kernel_workflow/layer/scripts/cases_sglang_mhc.py:step_problems:280
def _jf2(task, fam, iface):
    out = []
    fw = (iface.get("framework") or {}).get("name")
    fargs = (fam.get("call") or {}).get("args") or []
    req = [a for a in fargs if not a.endswith("?") and not ((fam.get("inputs") or {}).get(a) or {}).get("optional")]
    names = call_names(iface)
    for a in req:
        if a not in names:
            out.append(f"J-F2: layer_iface call does not cover family argument {a!r}")
    allowed = {_arg_name(a) for a in fargs} | set(_framework_args(fam, fw)) | \
        set(((fam.get("call") or {}).get("aliases") or {}).keys())
    for n in names:
        if n not in allowed:
            out.append(f"J-F2: layer_iface call argument {n!r} is not in the family call.args")
    fouts = [o for o in fam.get("outputs") or [] if isinstance(o, dict)]
    lo = len([o for o in fouts if not o.get("optional")])
    iouts = [o for o in iface.get("outputs") or [] if isinstance(o, dict)]
    if not lo <= len(iouts) <= len(fouts):
        out.append(f"J-F2: output arity {len(iouts)} outside the family's [{lo}, {len(fouts)}]")
    rdir = os.path.join(task, "reference_io")
    try:
        ranks = sorted(f for f in os.listdir(rdir) if re.fullmatch(r"rank\d+\.json", f))
    except OSError:
        ranks = []
    for f in ranks:
        try:
            with open(os.path.join(rdir, f)) as fh:
                rec = json.load(fh)
        except (OSError, ValueError):
            out.append(f"J-F2: reference_io/{f} unreadable")
            continue
        steps = rec.get("steps") if isinstance(rec, dict) else None
        if not isinstance(steps, list):
            continue
        for s in steps:
            if not isinstance(s, dict) or not isinstance(s.get("args"), dict):
                continue
            k = s.get("step")
            for a in req:
                if a not in s["args"]:
                    out.append(f"J-F2: {f} step {k} args missing {a}")
            if isinstance(s.get("out"), dict):
                n = len([v for v in s["out"].values() if v is not None])
                if not lo <= n <= len(fouts):
                    out.append(f"J-F2: {f} step {k} output arity {n} outside [{lo}, {len(fouts)}]")
    return out


# new: J-F6
# generalises: kernel_workflow/layer/scripts/cases_sglang_mhc.py:step_problems:280
def _jf6(fam, iface, env):
    out = []
    inputs = iface.get("inputs") or {}
    outs = {o.get("name"): o for o in iface.get("outputs") or [] if isinstance(o, dict)}
    dfs = (fam.get("state") or {}).get("deferred_state")
    li = env.get("layer_index")

    done = set()

    def same(o, a, what):
        if (o, a) in done:
            return
        done.add((o, a))
        x, y = outs.get(o), inputs.get(a)
        if not isinstance(x, dict) or not isinstance(y, dict):
            return
        if x.get("shape") is not None and y.get("shape") is not None and list(x["shape"]) != list(y["shape"]):
            out.append(f"J-F6: {what} output {o} shape {x['shape']} != input {a} shape {y['shape']}")
        if x.get("dtype") and y.get("dtype") and _dt(x["dtype"]) != _dt(y["dtype"]):
            out.append(f"J-F6: {what} output {o} dtype {x['dtype']} != input {a} dtype {y['dtype']}")
    if isinstance(dfs, dict):
        rfl = dfs.get("required_from_layer")
        present = [k for k in (dfs.get("inputs") or {}) if inputs.get(k) is not None]
        if isinstance(rfl, int) and isinstance(li, int):
            if li >= rfl and not dfs.get("optional"):
                for k in dfs.get("inputs") or {}:
                    if inputs.get(k) is None:
                        out.append(f"J-F6: deferred input {k} missing at layer {li} (required from layer {rfl})")
            if li < rfl and present:
                out.append(f"J-F6: deferred inputs {present} at layer {li} < required_from_layer {rfl}")
        for o, a in (dfs.get("outputs_pair") or {}).items():
            if inputs.get(a) is not None and o not in outs and \
                    not next((x for x in fam.get("outputs") or [] if x.get("name") == o), {}).get("optional"):
                out.append(f"J-F6: deferred output {o} (pair of {a}) not returned")
            same(o, a, "deferred")
    for o in fam.get("outputs") or []:
        if isinstance(o, dict) and o.get("pair_arg"):
            same(o.get("name"), o["pair_arg"], "paired")
    return out


# new: J-F9
# generalises: kernel_workflow/layer/scripts/prune_checkpoint.py:keep_for_layer:90
def _jf9(task, fam, iface):
    v = fam.get("vehicle") or {}
    fw = (iface.get("framework") or {}).get("name")
    need = (v.get("by_framework") or {}).get(fw, v.get("min_layers_after_target", 0))
    if not need:
        return []
    p = os.path.join(task, "facts", "checkpoint.json")
    try:
        with open(p) as fh:
            ck = json.load(fh)
    except (OSError, ValueError):
        return [f"J-F9: facts/checkpoint.json missing / unreadable (family needs {need} layer(s) after the target)"]
    layer, keep = ck.get("layer"), ck.get("keep_layers")
    if not isinstance(layer, int) or not isinstance(keep, int):
        return ["J-F9: facts/checkpoint.json has no integer layer / keep_layers"]
    after = keep - layer - 1
    if after < need:
        return [f"J-F9: the vehicle keeps {after} layer(s) after target layer {layer} (keep_layers {keep}); "
                f"the family requires >= {need}"]
    return []


# new: J-F10
# generalises: kernel_workflow/layer/scripts/cases_sglang_mhc.py:facts_problems:667
def _jf10(task, meta, fam, env):
    out = []
    for f in fam.get("facts_required") or []:
        if isinstance(f, str):
            spec = {"file": re.match(r"[A-Za-z0-9_.{}-]+\.json", f).group(0)}
        else:
            spec = f
        when = spec.get("when")
        if when:
            try:
                if not _truthy(eval_expr(when, env)):
                    continue
            except ExprError as exc:
                out.append(f"J-F10: {spec.get('file')}: when {when!r} cannot be evaluated ({exc})")
                continue
        name = spec["file"]
        files = [name]
        if "{r}" in name:
            world = (meta or {}).get("tp") or 1
            files = [name.replace("{r}", str(r)) for r in range(int(world))]
        for fn in files:
            p = os.path.join(task, "facts", fn)
            try:
                with open(p) as fh:
                    d = json.load(fh)
            except (OSError, ValueError):
                out.append(f"J-F10: facts/{fn} required by the family is missing / unreadable")
                continue
            for k in spec.get("keys") or []:
                if _get_path(d, k) is None:
                    out.append(f"J-F10: facts/{fn} has no {k}")
        if spec.get("require") and all(os.path.isfile(os.path.join(task, "facts", fn)) for fn in files):
            try:
                ok = _truthy(eval_expr(spec["require"], env))
            except ExprError as exc:
                out.append(f"J-F10: {name}: require {spec['require']!r} cannot be evaluated ({exc})")
                continue
            if not ok:
                out.append(f"J-F10: facts/{name} fails {spec['require']!r}")
    return out


# new: J-F0
def static_family_problems(task: str, meta: dict, fam: dict, iface: dict, *, cfg=None, facts=None) -> list:
    """J-F0, J-F1, J-F2 (offline), J-F6, J-F9, J-F10 problems of a task against its family (each text starts with
    the rule id). ``cfg`` default: ``load_cfg(task, meta)``."""
    iface = iface if isinstance(iface, dict) else {}
    cfg = cfg if cfg is not None else load_cfg(task, meta)
    env = family_env(task, meta, fam, iface, cfg=cfg, facts=facts)
    out = _jf0(fam, meta, iface, env)
    phases = task_phases(meta)
    sup = fam.get("phases_supported") or []
    for ph in phases:
        if ph not in sup:
            out.append(f"J-F1: phase {ph!r} not in the family's phases_supported {sup}")
    out += _jf2(task, fam, iface)
    out += _jf6(fam, iface, env)
    out += _jf9(task, fam, iface)
    out += _jf10(task, meta, fam, env)
    return out


# ---------------------------------------------------------------------------------------------------------------
# hook lint (judge_specs section 9; INTERFACE.md section 3): AST only, nothing is imported
# ---------------------------------------------------------------------------------------------------------------

# new: U-L6
def _module_file(task, mod):
    """Task-local file of dotted module ``mod`` (``a/b.py`` or ``a/b/__init__.py``), or None."""
    parts = mod.split(".")
    base = os.path.join(task, *parts)
    for p in (base + ".py", os.path.join(base, "__init__.py")):
        if os.path.isfile(p):
            return p
    return None


# new: U-L6
def _imports_of(task, path):
    """Task-local files imported by ``path`` (absolute + relative imports, literal import_module / __import__)."""
    try:
        with open(path) as fh:
            tree = ast.parse(fh.read(), filename=path)
    except (OSError, SyntaxError):
        return []
    rel = os.path.relpath(path, task)
    pkg = os.path.dirname(rel).replace(os.sep, ".")     # package of a module (or of an __init__.py) = its dir
    mods = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods += [a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            if n.level:
                base = pkg.split(".") if pkg else []
                base = base[:len(base) - (n.level - 1)] if n.level > 1 else base
                head = ".".join(base + ([n.module] if n.module else []))
            else:
                head = n.module or ""
            if head:
                mods.append(head)
            mods += [f"{head}.{a.name}" if head else a.name for a in n.names if a.name != "*"]
        elif isinstance(n, ast.Call):
            d = _dotted(n.func)
            if d in ("importlib.import_module", "import_module", "__import__") and n.args and \
                    isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str):
                mods.append(n.args[0].value)
    files = []
    for m in mods:
        parts = m.split(".")
        for i in range(1, len(parts) + 1):
            if parts[0] == "mk_ut":
                break
            f = _module_file(task, ".".join(parts[:i]))
            if f and f not in files:
                files.append(f)
    return files


# new: U-L6
def hook_task_imports(task: str) -> list:
    """Every task-local file ``layer_hooks.py`` and ``hooks/**`` import, transitively (relpaths, sorted).
    ``mk_ut/`` (judge-pinned runtime) is excluded."""
    start = [os.path.join(task, "layer_hooks.py")]
    hdir = os.path.join(task, "hooks")
    for root, _, fs in os.walk(hdir):
        start += [os.path.join(root, f) for f in sorted(fs) if f.endswith(".py")]
    seen, todo, found = set(), [p for p in start if os.path.isfile(p)], set()
    while todo:
        p = todo.pop()
        if p in seen:
            continue
        seen.add(p)
        for f in _imports_of(task, p):
            found.add(f)
            todo.append(f)
    out = {os.path.relpath(f, task) for f in found}
    out.discard("layer_hooks.py")
    return sorted(out)


# new: U-L2
def _dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return ""


# new: U-L2
def _forbidden_module(mod):
    parts = mod.split(".")
    if any(p in FORBIDDEN_MODULE_PARTS or p.startswith("verify_") for p in parts):
        return True
    return "kernel_extraction_skills" in parts or ("layer" in parts and "judge" in parts)


# new: U-L3
def _docstring_ids(tree):
    ids = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for st in n.body:
                if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
                    ids.add(id(st.value))
    return ids


# new: U-L4
def _write_mode(call):
    mode = call.args[1] if len(call.args) > 1 else None
    for kw in call.keywords:
        if kw.arg == "mode":
            mode = kw.value
    if mode is None:
        return False
    if isinstance(mode, ast.Constant) and isinstance(mode.value, str):
        return any(c in mode.value for c in "wax+")
    return True     # a computed mode is treated as a write


# new: U-L4
def _owned_literal(node):
    for n in ast.walk(node):
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            s = n.value.replace("\\", "/").rstrip("/") if n.value not in ("/",) else n.value
            for rx in JUDGE_OWNED:
                if rx.search(s):
                    return n.value
    return None


# new: U-L2
# generalises: kernel_workflow/layer/scripts/stage_gate.py:_Static:244
# generalises: kernel_workflow/layer/scripts/verify_freeze.py:check_cases_source:2227
def _scan_source(task, path, meta):
    rel = os.path.relpath(path, task)
    try:
        with open(path) as fh:
            src = fh.read()
        tree = ast.parse(src, filename=path)
    except SyntaxError as exc:
        return [f"hooks: {rel} does not parse ({exc.msg} at line {exc.lineno})"], None
    except OSError as exc:
        return [f"hooks: {rel} unreadable ({exc})"], None
    out = []
    aliases = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                aliases[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
                if _forbidden_module(a.name):
                    out.append(f"hooks: forbidden import {a.name} at {rel}:{n.lineno}")
        elif isinstance(n, ast.ImportFrom):
            mod = n.module or ""
            for a in n.names:
                full = f"{mod}.{a.name}" if mod else a.name
                aliases[a.asname or a.name] = full
                if (n.level == 0 and _forbidden_module(mod)) or _forbidden_module(a.name) or \
                        full in FORBIDDEN_CALLS:
                    out.append(f"hooks: forbidden import {full} at {rel}:{n.lineno}")

    def resolve(d):
        if not d:
            return d
        head, _, rest = d.partition(".")
        base = aliases.get(head, head)
        return f"{base}.{rest}" if rest else base
    allowed_roots = [os.path.abspath(task)]
    if (meta or {}).get("model_path"):
        allowed_roots.append(os.path.abspath(meta["model_path"]))
    if os.environ.get("MK_PRUNE_CACHE"):
        allowed_roots.append(os.path.abspath(os.environ["MK_PRUNE_CACHE"]))
    docs = _docstring_ids(tree)
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            full = resolve(_dotted(n.func))
            if full in FORBIDDEN_CALLS or (full.startswith("torch._C._set") if full else False):
                out.append(f"hooks: forbidden call {full}() at {rel}:{n.lineno}")
            if full in ("setattr", "delattr") and n.args and resolve(_dotted(n.args[0])) in ("builtins",
                                                                                            "__builtins__"):
                out.append(f"hooks: forbidden builtins patching ({full}) at {rel}:{n.lineno}")
            if full in ("open", "io.open", "builtins.open", "os.open") and n.args and _write_mode(n):
                lit = _owned_literal(n.args[0])
                if lit:
                    out.append(f"hooks: writes judge-owned {lit} at {rel}:{n.lineno}")
            elif isinstance(n.func, ast.Attribute) and n.func.attr in WRITE_CALLS:
                tgt = None
                if n.func.attr in ("write_text", "write_bytes", "tofile"):
                    tgt = _owned_literal(n.func.value)
                elif n.func.attr in ("save", "dump", "savez") and len(n.args) > 1:
                    tgt = _owned_literal(n.args[1])
                elif n.func.attr in ("copy", "copyfile", "copy2", "move", "replace", "rename") and len(n.args) > 1:
                    tgt = _owned_literal(n.args[1])
                if tgt:
                    out.append(f"hooks: writes judge-owned {tgt} at {rel}:{n.lineno}")
        elif isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)):
            tgts = n.targets if isinstance(n, (ast.Assign, ast.Delete)) else [n.target]
            for t in tgts:
                base = t.value if isinstance(t, (ast.Attribute, ast.Subscript)) else None
                if base is not None and resolve(_dotted(base)) in ("builtins", "__builtins__"):
                    out.append(f"hooks: forbidden builtins patching at {rel}:{n.lineno}")
                if isinstance(t, ast.Attribute) and resolve(_dotted(t)).startswith("torch._C._set"):
                    out.append(f"hooks: forbidden torch._C private dispatch patching at {rel}:{n.lineno}")
        elif isinstance(n, ast.Attribute) and resolve(_dotted(n)) in ("sys.settrace", "sys.setprofile") and \
                not isinstance(getattr(n, "ctx", None), ast.Load):
            out.append(f"hooks: forbidden {resolve(_dotted(n))} at {rel}:{n.lineno}")
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs:
            s = n.value
            if "runs_archive" in s:
                out.append(f"hooks: outside path {s} (runs_archive) at {rel}:{n.lineno}")
            elif s.startswith("/") and len(s) > 1 and not re.search(r"\s", s) and s != "/dev/null":
                ap = os.path.abspath(s)
                if not any(ap == r or ap.startswith(r + os.sep) for r in allowed_roots):
                    out.append(f"hooks: outside path {s} at {rel}:{n.lineno}")
    return out, tree


# new: U-L1
def _custom_control_declared(task, meta, fam):
    try:
        with open(os.path.join(task, "controls", "controls.json")) as fh:
            cj = json.load(fh)
    except (OSError, ValueError):
        cj = {}
    if isinstance(cj, dict) and any(isinstance(v, dict) and v.get("kind") == "custom" for v in cj.values()):
        return True
    env = {"task": dict(meta or {}, phases=task_phases(meta)), "iface": {}, "layer_index":
           (meta or {}).get("representative_index")}
    try:
        with open(os.path.join(task, "run", "layer_iface.json")) as fh:
            env["iface"] = json.load(fh)
    except (OSError, ValueError):
        pass
    for c in ((fam or {}).get("negative_controls") or {}).get("controls") or []:
        if isinstance(c, dict) and c.get("kind") == "custom":
            try:
                if not c.get("when") or _truthy(eval_expr(c["when"], env)):
                    return True
            except ExprError:
                return True
    return False


# new: U-L1
def _module_level_names(tree):
    names = set()
    for st in tree.body:
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(st.name)
        elif isinstance(st, ast.Assign):
            names |= {t.id for t in st.targets if isinstance(t, ast.Name)}
        elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
            names.add(st.target.id)
        elif isinstance(st, ast.ImportFrom):
            names |= {a.asname or a.name for a in st.names}
    return names


# new: U-L1
def required_hooks(task, meta, fam=None):
    """The U-L1 entry list of a task."""
    req = list(REQUIRED_HOOKS)
    if ((meta or {}).get("compare") or {}).get("form") in COMPARE_CALL_FORMS:
        req.append("compare_call")
    try:
        with open(os.path.join(task, "facts", "kv.json")) as fh:
            kv = json.load(fh)
    except (OSError, ValueError):
        kv = None
    if isinstance(kv, dict) and kv.get("caches"):
        req.append("kv_rows")
    if isinstance((meta or {}).get("phases"), list) and meta["phases"]:
        req.append("probe_sequences")
    if _custom_control_declared(task, meta, fam):
        req.append("control_body")
    return req


# new: U-L1
def lint_hooks(task: str, meta: dict, fam: dict) -> list:
    """U-L1 (entries), U-L2 (forbidden imports / calls / patching), U-L3 (outside paths), U-L4 (writes to
    judge-owned files), U-L6 (task-local imports pinned in meta.integrity). AST only; nothing is imported."""
    hp = os.path.join(task, "layer_hooks.py")
    if not os.path.isfile(hp):
        return ["hooks: missing layer_hooks.py"]
    out, tree = _scan_source(task, hp, meta)
    if tree is None:
        return out
    defined = _module_level_names(tree)
    for h in required_hooks(task, meta, fam):
        if h not in defined:
            out.append(f"hooks: missing entry {h}")
    imported = hook_task_imports(task)
    files = set(imported)
    hdir = os.path.join(task, "hooks")
    for root, _, fs in os.walk(hdir):
        files |= {os.path.relpath(os.path.join(root, f), task) for f in fs if f.endswith(".py")}
    for rel in sorted(files):
        if rel == "layer_hooks.py" or rel.split(os.sep)[0] == "mk_ut":
            continue
        out += _scan_source(task, os.path.join(task, rel), meta)[0]
    integ = (meta or {}).get("integrity") or {}
    keys = [k.rstrip("/") for k in integ] if isinstance(integ, dict) else []
    for rel in imported:
        r = rel.replace(os.sep, "/")
        if not any(r == k or r.startswith(k + "/") for k in keys):
            out.append(f"hooks: imports unpinned task file {r}")
    return out
