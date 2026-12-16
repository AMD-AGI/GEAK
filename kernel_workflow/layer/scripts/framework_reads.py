"""The framework-internal names the layer harness reads, and a resolver for them (pure stdlib).

Every module that touches framework internals declares what it reads, next to the code that reads it:

    VLLM_READS = {"vllm.forward_context": ["get_forward_context", "ForwardContext.attn_metadata"], ...}
    SGLANG_READS = {"sglang.srt.server_args": ["ServerArgs.add_cli_args"], ...}

An entry of a module's list is one of:

* ``"Name"`` / ``"Class.attr"``: a dotted path from the module. An attribute counts as present when ``hasattr`` finds
  it or it is a declared field of a class (dataclass / pydantic / msgspec fields, class annotations): config fields
  without a class default exist only on instances.
* ``"fn(param, ...)"``: the dotted path is callable and takes each named parameter (or ``**kwargs``), the way the
  harness's own feature detection (``layer_capture._accepts``) decides which API to call.
* ``"registrar[--flag --flag2]"``: a command-line surface. ``registrar`` is an ``add_cli_args(parser)``-style
  callable; on a fresh argparse parser it registers, the flags must parse without an argparse error and without
  unknown arguments (a flag a framework removed but keeps registered only to stop the launch -- SGLang 1.0's
  ``--disable-cuda-graph`` -- is missing). A missing required argument of the parser is not an error here.
* a tuple of the above: **alternatives** (the code accepts any of them; at least one must resolve). An alternative
  may name another module as ``"module:dotted"`` (e.g. a function that moved between modules). Order: newest API
  first, the API the code read before its compatibility shim (8dabd1e6) last. A tuple whose LAST item is ``None`` is
  an **optional probe**: the code degrades or skips when none of the named alternatives resolves, so it is never
  missing; ``probes`` still reports which alternative this build takes. A tuple whose FIRST item is ``...``
  (Ellipsis) is **oldest-preferred**: the code keeps the OLDEST alternative that resolves while it exists (SGLang's
  ``--disable-cuda-graph`` / ``disable_cuda_graph``: the capture command and meta stay byte-identical on an older
  launcher) and takes a newer one only where the older is gone. The alternatives stay newest first.

Every compatibility shim of the harness is keyed by a capability probe (``hasattr`` / ``inspect.signature`` / a
try-import / a declared field / the CLI parser), never by a version number, and each probe is declared here as an
alternative (DESIGN.md §7). ``probes(reads)`` lists, per tuple, the alternative the shim takes on the installed build:
the newest one that resolves, or the oldest one for an oldest-preferred tuple.

``declared(framework, scripts_dir)`` collects the lists from the reader files by parsing them (no import: the
readers import torch / the framework at module level), ``resolve(reads)`` checks them in the installed framework and
returns EVERY missing name at once, ``import_scan`` lists the framework imports a file makes (statically), and
``check`` combines them for ``framework_compat.py`` and the tests.
"""

import argparse
import ast
import contextlib
import importlib
import inspect
import io
import os

_HERE = os.path.dirname(os.path.abspath(__file__))

# The files that read framework internals (each declares a READS dict; vendored task copies keep theirs). The
# per-framework shims (fw_vllm.py / fw_sglang.py, fw_port B) hold the framework-interface code the older files now
# delegate to, so they are readers too.
READERS = {
    "vllm": ("layer_capture.py", "cases_vllm.py", "prefix_live.py", "frameworks.py", "weights_share.py",
             "synth_ref.py", "freeze_plan.py", "freeze_layer.py", "stage_cases.py", "verify_freeze.py",
             "contract_aliases.py", "fw_vllm.py"),
    "sglang": ("frameworks.py", "cases_sglang.py", "layer_capture_sglang.py", "prefix_live_sglang.py", "fw_sglang.py"),
}
READS_VAR = {"vllm": "VLLM_READS", "sglang": "SGLANG_READS"}
# Lists other modules declare for a narrower purpose that are also resolved by importing (contract_aliases'
# I4 sparse names; SPARSE_SGLANG_READS is resolved from source by test_frameworks_sparse_names, not here).
EXTRA_VARS = {"vllm": {"contract_aliases.py": ("SPARSE_VLLM_READS",)}, "sglang": {}}
PACKAGE = {"vllm": "vllm", "sglang": "sglang"}


def _literal_assigns(path, prefixes, exact=()):
    """[(var, literal value)] of the module-level assignments ``var = <literal>`` in ``path`` whose name is in
    ``exact`` or is a READS variable (``<PREFIX>`` or ``<PREFIX>_<part>``), in file order (AST only)."""
    with open(path) as fh:
        tree = ast.parse(fh.read(), filename=path)
    out = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            v = node.targets[0].id
            if v in exact or any(v == p or v.startswith(p + "_") for p in prefixes):
                out.append((v, ast.literal_eval(node.value)))
    return out


def declared(framework, scripts_dir=_HERE, files=None):
    """``({module: [entries]}, {file: {module: [entries]}})`` declared by the reader files of ``framework``: every
    module-level ``VLLM_READS`` / ``VLLM_READS_<part>`` dict (``SGLANG_READS`` for SGLang) of each reader file, so a
    file can keep one list next to each block of code that reads the names."""
    var = READS_VAR[framework]
    merged, per_file = {}, {}
    for f in files or READERS[framework]:
        path = os.path.join(scripts_dir, f)
        if not os.path.isfile(path):
            continue
        mine = {}
        for _v, value in _literal_assigns(path, (var,), EXTRA_VARS.get(framework, {}).get(f, ())):
            for m, entries in (value or {}).items():
                mine.setdefault(m, []).extend(entries)
        per_file[f] = mine
        for m, entries in mine.items():
            lst = merged.setdefault(m, [])
            for e in entries:
                if e not in lst:
                    lst.append(e)
    return merged, per_file


def alternatives(entry):
    """The named alternatives of ``entry`` (one string, or a tuple without its ``...`` / ``None`` markers)."""
    if not isinstance(entry, tuple):
        return [entry]
    return [a for a in entry if a is not None and a is not Ellipsis]


def prefers_oldest(entry):
    """Whether ``entry`` is an oldest-preferred tuple (first item ``...``): the code keeps the oldest alternative
    that resolves."""
    return isinstance(entry, tuple) and len(entry) > 0 and entry[0] is Ellipsis


def entry_names(module, entry):
    """[(module, dotted)] an entry refers to (all alternatives of a tuple; ``fn(params)`` without the params)."""
    out = []
    for a in alternatives(entry):
        m, d = (a.split(":", 1) if ":" in a else (module, a))
        out.append((m, d.split("(", 1)[0].split("[", 1)[0]))
    return out


def is_optional(entry):
    """Whether ``entry`` is an optional probe (a tuple whose last item is None)."""
    return isinstance(entry, tuple) and len(entry) > 0 and entry[-1] is None


def _fields(cls):
    names = set()
    for c in getattr(cls, "__mro__", (cls,)):
        names.update(getattr(c, "__dataclass_fields__", {}) or {})
        names.update(getattr(c, "__struct_fields__", ()) or ())
        mf = vars(c).get("model_fields") if isinstance(vars(c), dict) else None
        if isinstance(mf, dict):
            names.update(mf)
        names.update(vars(c).get("__annotations__", {}) or {})
    return names


_sentinel = object()     # "a declared field": present, nothing to follow


def _walk(obj, dotted):
    """(obj | None, error) after following ``dotted`` from ``obj``."""
    parts = dotted.split(".")
    for i, part in enumerate(parts):
        if hasattr(obj, part):
            obj = getattr(obj, part)
            continue
        if inspect.isclass(obj) and part in _fields(obj):
            if i == len(parts) - 1:
                return _sentinel, None       # a declared field (instance-only): present, nothing to follow
            return None, f"field {part!r} of {obj.__name__} has no class value to follow"
        return None, f"no {part!r}"
    return obj, None


def _params_ok(fn, params):
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError) as exc:
        return f"no signature ({exc})"
    have = sig.parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in have.values()):
        return None
    miss = [p for p in params if p not in have]
    return f"takes no {', '.join(miss)} (has {', '.join(have)})" if miss else None


def oldest(reads):
    """``reads`` with every tuple of alternatives collapsed to its LAST alternative: the convention is newest API
    first, so this is the name set of the code before its compatibility shims (what an older tree read)."""
    out = {}
    for m, entries in reads.items():
        for e in entries:
            if is_optional(e):     # optional: nothing was required of the older code either
                continue
            alt = alternatives(e)[-1]
            tm, td = (alt.split(":", 1) if ":" in alt else (m, alt))
            if td not in out.setdefault(tm, []):
                out[tm].append(td)
    return out


class _CliError(Exception):
    pass


class _ProbeParser(argparse.ArgumentParser):
    """An argparse parser whose ``error`` raises (a removed flag's action calls ``parser.error``) instead of exiting."""

    def error(self, message):
        raise _CliError(message)

    def exit(self, status=0, message=None):
        raise _CliError(message or f"exit {status}")


def _cli_ok(registrar, flags):
    """None when ``flags`` parse on a parser ``registrar`` populated, else why not."""
    p = _ProbeParser(add_help=False)
    try:
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            registrar(p)
    except (SystemExit, Exception) as exc:  # noqa: BLE001 (a registrar that cannot run, or exits, is a finding)
        return f"registering the flags raised {type(exc).__name__}: {str(exc)[:200]}"
    for act in p._actions:        # only the probed flags matter: the parser's own required options are not given
        if act.option_strings:
            act.required = False
    try:
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            _, unknown = p.parse_known_args(list(flags))
    except _CliError as exc:
        msg = str(exc)
        if msg.startswith("the following arguments are required"):
            return None       # the flags themselves parsed; only the parser's own required args are absent
        return f"rejected: {msg[:300]}"
    except (SystemExit, Exception) as exc:  # noqa: BLE001 (an action calling sys.exit directly: as _sgl_accepts)
        return f"parsing raised {type(exc).__name__}: {str(exc)[:200]}"
    return f"unknown: {' '.join(map(str, unknown))}" if unknown else None


def resolve_one(module, entry, import_module=importlib.import_module, _cache=None):
    """None when ``entry`` (one string) resolves in ``module``, else why not."""
    m, d = (entry.split(":", 1) if ":" in entry else (module, entry))
    params = flags = None
    if d.endswith("]") and "[" in d:
        d, _, f = d[:-1].partition("[")
        flags = f.split()
    if d.endswith(")") and "(" in d:
        d, _, p = d[:-1].partition("(")
        params = [x.strip() for x in p.split(",") if x.strip()]
    cache = _cache if _cache is not None else {}
    if m not in cache:
        try:
            cache[m] = (import_module(m), None)
        except Exception as exc:      # noqa: BLE001 (every failure is a finding)
            cache[m] = (None, f"import failed: {type(exc).__name__}: {str(exc)[:200]}")
    mod, err = cache[m]
    if mod is None:
        return f"{m}: {err}"
    obj, err = _walk(mod, d)
    if err:
        return f"{m}:{d} ({err})"
    if params is not None:
        if obj is _sentinel or not callable(obj):
            return f"{m}:{d} is not callable"
        err = _params_ok(obj, params)
        if err:
            return f"{m}:{d}({', '.join(params)}) ({err})"
    if flags is not None:
        if obj is _sentinel or not callable(obj):
            return f"{m}:{d} is not callable"
        err = _cli_ok(obj, flags)
        if err:
            return f"{m}:{d}[{' '.join(flags)}] ({err})"
    return None


def resolve(reads, import_module=importlib.import_module):
    """Every entry of ``{module: [entries]}`` that does not resolve, as readable lines (all of them, sorted by
    module). A tuple entry is missing only when none of its alternatives resolves."""
    missing, cache = [], {}
    for m in sorted(reads):
        for e in reads[m]:
            if is_optional(e):
                continue
            if isinstance(e, tuple):
                errs = [resolve_one(m, a, import_module, cache) for a in alternatives(e)]
                if all(errs):
                    missing.append("none of the alternatives resolves: " + " | ".join(errs))
            else:
                err = resolve_one(m, e, import_module, cache)
                if err:
                    missing.append(err)
    return missing


def probes(reads, import_module=importlib.import_module):
    """``[{module, alternatives, chosen, index, optional, prefers}]``: for every tuple of ``reads`` (sorted by
    module), the alternative the shim takes in the installed framework: the FIRST that resolves (``prefers``
    "newest"), or the LAST that resolves for an oldest-preferred tuple (``prefers`` "oldest"). ``chosen`` None,
    ``index`` None: none resolves -- missing unless ``optional``. ``index`` counts in the declared newest-first order:
    0 is the newest API, the last index the pre-shim one."""
    out, cache = [], {}
    for m in sorted(reads):
        for e in reads[m]:
            if not isinstance(e, tuple):
                continue
            alts = alternatives(e)
            old_first = prefers_oldest(e)
            chosen = idx = None
            order = range(len(alts) - 1, -1, -1) if old_first else range(len(alts))
            for i in order:
                if resolve_one(m, alts[i], import_module, cache) is None:
                    chosen, idx = alts[i], i
                    break
            out.append({"module": m, "alternatives": alts, "chosen": chosen, "index": idx,
                        "optional": is_optional(e), "prefers": "oldest" if old_first else "newest"})
    return out


_IMPORT_ERRORS = {"*", "ImportError", "ModuleNotFoundError", "Exception", "BaseException"}


def _catches_import_error(node):
    """Whether a ``try`` (or ``try*``) has a handler that catches ImportError (or everything)."""
    for h in node.handlers:
        t = h.type
        names = [x.id if isinstance(x, ast.Name) else getattr(x, "attr", "") for x in
                 (t.elts if isinstance(t, ast.Tuple) else [t])] if t is not None else ["*"]
        if set(names) & _IMPORT_ERRORS:
            return True
    return False


_TRY_NODES = (ast.Try,) + ((ast.TryStar,) if hasattr(ast, "TryStar") else ())
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


def import_scan(path, package):
    """[{module, name, line, guarded[, fallback_of]}] of the ``package`` imports in the file at ``path``: ``from m
    import n`` (name n), ``import m`` / ``import m as a`` (name ""), ``importlib.import_module("m")`` (name "").
    ``guarded``: in the body of a ``try`` that catches ImportError, in the same function scope (a handler / else /
    finally block or a nested function is not protected by it). ``fallback_of``: for an import in such a handler,
    the [(module, name)] the ``try`` body imports (the handler runs only when one of those failed)."""
    with open(path) as fh:
        tree = ast.parse(fh.read(), filename=path)
    out = []

    def add(module, name, line, guarded, fallback):
        out.append({"module": module, "name": name, "line": line, "guarded": guarded})
        if fallback:
            out[-1]["fallback_of"] = list(fallback)

    def visit(node, guarded, fallback=()):
        # ``guarded``: the node runs inside the BODY of a try that catches ImportError, in the same scope. A handler,
        # else or finally block is not protected by its own try, and a function body runs later, outside it.
        if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == package and not node.level:
            for a in node.names:
                add(node.module, a.name, node.lineno, guarded, fallback)
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] == package:
                    add(a.name, "", node.lineno, guarded, fallback)
        elif (isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant)
              and isinstance(node.args[0].value, str) and node.args[0].value.split(".")[0] == package
              and getattr(node.func, "attr", getattr(node.func, "id", "")) in ("import_module", "_vllm_mod", "_mod")):
            add(node.args[0].value, "", node.lineno, guarded, fallback)
        if isinstance(node, _TRY_NODES):
            catches = _catches_import_error(node)
            start = len(out)
            for child in node.body:
                visit(child, guarded or catches, fallback)
            primary = [(x["module"], x["name"]) for x in out[start:]] if catches else []
            for child in node.handlers:
                visit(child, guarded, primary or fallback)
            for child in node.orelse + node.finalbody:
                visit(child, guarded, fallback)
            return
        if isinstance(node, _SCOPES):
            guarded, fallback = False, ()
        for child in ast.iter_child_nodes(node):
            visit(child, guarded, fallback)
    visit(tree, False)
    return out


def undeclared_imports(framework, scripts_dir=_HERE):
    """``file:line module:name`` of each unguarded framework import of a reader file that its own READS dict does not
    declare (a module import needs its module as a key; a name import needs the name, alone, in an alternative, as
    the prefix of a declared dotted path (``Class`` of ``Class.attr``), or as a submodule declared by its own key)."""
    _, per_file = declared(framework, scripts_dir)
    out = []
    for f, reads in sorted(per_file.items()):
        names = {(m, d) for mod, entries in reads.items() for e in entries for m, d in entry_names(mod, e)}
        # a declared dotted path declares each of its prefixes (``Class.attr`` resolves only through ``Class``)
        names |= {(m, ".".join(d.split(".")[:i])) for m, d in list(names) for i in range(1, d.count(".") + 1)}
        for imp in import_scan(os.path.join(scripts_dir, f), PACKAGE[framework]):
            if imp["guarded"]:
                continue
            if imp["name"]:
                # ``from pkg import submodule``: declared by the submodule's own key
                if (imp["module"], imp["name"]) not in names and f"{imp['module']}.{imp['name']}" not in reads:
                    out.append(f"{f}:{imp['line']} {imp['module']}:{imp['name']}")
            elif imp["module"] not in reads and imp["module"] != PACKAGE[framework]:
                out.append(f"{f}:{imp['line']} {imp['module']}")
    return out


def _import_err(key, import_module, cache):
    """None when the import ``(module, name)`` (name "" = ``import module``) resolves, else why not."""
    m, n = key
    if n:
        err = resolve_one(m, n, import_module, cache)
        if err:          # ``from pkg import submodule``
            try:
                import_module(f"{m}.{n}")
                err = None
            except Exception:     # noqa: BLE001
                pass
        return err
    if m not in cache:
        try:
            cache[m] = (import_module(m), None)
        except Exception as exc:      # noqa: BLE001
            cache[m] = (None, f"import failed: {type(exc).__name__}: {str(exc)[:200]}")
    return None if cache[m][0] is not None else f"{m}: {cache[m][1]}"


def imports_missing(framework, scripts_dir=_HERE, files=None, import_module=importlib.import_module):
    """``(missing, guarded_missing)``: the static framework imports of ``files`` (default: every ``*.py`` of
    ``scripts_dir``) that do not resolve in the installed framework; guarded ones (inside a ``try`` that catches
    ImportError) are listed apart -- the code degrades there, often silently. A fallback import (in the handler of
    such a ``try``) counts as missing only when what the ``try`` body imports is missing too; else it is listed
    apart, as unused here."""
    pkg = PACKAGE[framework]
    files = files or sorted(f for f in os.listdir(scripts_dir) if f.endswith(".py"))
    seen, missing, guarded, cache = {}, [], [], {}

    def err_of(key):
        if key not in seen:
            seen[key] = _import_err(key, import_module, cache)
        return seen[key]
    for f in files:
        path = os.path.join(scripts_dir, f)
        if not os.path.isfile(path):
            continue
        for imp in import_scan(path, pkg):
            err = err_of((imp["module"], imp["name"]))
            if not err:
                continue
            if imp["guarded"]:
                guarded.append(f"{f}:{imp['line']} {err}")
            elif imp.get("fallback_of") and not all(err_of(k) for k in imp["fallback_of"]):
                guarded.append(f"{f}:{imp['line']} {err} (a fallback, not needed here: the try body's import resolves)")
            else:
                missing.append(f"{f}:{imp['line']} {err}")
    return missing, guarded


def check(framework, scripts_dir=_HERE, reads=None, import_module=importlib.import_module):
    """The inventory check of one framework against the installed one: ``{declared, missing, imports_missing,
    imports_missing_guarded, undeclared_imports, ok}``. ``reads``: a name set to check instead of the declared one
    (e.g. an older tree's)."""
    if reads is None:
        reads, _ = declared(framework, scripts_dir)
    missing = resolve(reads, import_module)
    imp_missing, imp_guarded = imports_missing(framework, scripts_dir, import_module=import_module)
    undecl = undeclared_imports(framework, scripts_dir)
    return {"framework": framework, "declared": sum(len(v) for v in reads.values()), "modules": len(reads),
            "missing": missing, "imports_missing": imp_missing, "imports_missing_guarded": imp_guarded,
            "undeclared_imports": undecl, "probes": probes(reads, import_module),
            "ok": not missing and not imp_missing}
