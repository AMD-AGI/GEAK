"""Framework-neutral layout descriptor ``mk.desc/1`` (W1): what the engine allocated, read off live tensors, and the
per-layout build of a kernel_src from it.

A *desc shim* (``kernel_src/mk_shims/<framework>/<family>.py``, the only code that knows framework objects) fills a
descriptor from the live caches / index tensors of one layer; the kernel never reads the Freeze's strides at run time:

    from mk_runtime import desc as D
    d = D.make(width, tp_world,
               [D.cache_desc("k", kb, block_size=1), D.cache_desc("v", vb, block_size=1)],
               [D.index_desc("kv", slot=out_cache_loc, seq_lens=seq_lens, table=req_to_token, rows=req_pool_indices)],
               native=shim.NATIVE)
    spec, problems = D.load_spec(_KS)            # kernel_src/mk_desc.json
    problems = D.validate(d, spec)               # the framework-neutral layout check (the guard runs it: admit(desc=))
    K = D.variant(_KS, spec, d)                  # the entry module (``mk_full_moe``) built for THIS layout

**Descriptor** (``make``; a plain JSON-serialisable dict):
``{"abi": "mk.desc/1", "width", "tp_world", "cache": {role: CacheDesc}, "index": {role: IndexDesc}, "native"}``.

- ``CacheDesc`` (``cache_desc(role, t, fmt, block_size, entries_per_page)``): ``role`` (k / v / kv / swa / compressed /
  idx_key / state / idx_state ...), ``fmt`` (a ``FMTS`` key: the record format, not just the dtype; None = the dtype
  names no format unambiguously, e.g. a ``torch.uint8`` storage view without ``fmt=`` -> refused), ``dtype``,
  ``elem_bytes`` (``t.element_size()``), ``tail_shape`` (shape past dim 0), ``stride`` (every dim, elements),
  ``page_stride`` (``stride[0]``, elements), ``page_bytes`` (``stride[0] * elem_bytes``: the engine's padded page),
  ``block_size`` (tokens per page), ``entries_per_page`` (records per page; default ``block_size``), ``pages``
  (``shape[0]``: allocation size, not layout) and ``ptr`` (``data_ptr()``).
- ``IndexDesc`` (``index_desc(role, slot, seq_lens, table, rows, extra)``; any tensor may be None): ``slot_es``,
  ``seq_es``, ``table_es``, ``rows_es`` (element sizes, None when absent), ``table_row_stride`` (``table.stride(0)``:
  SGLang's ``req_to_token`` row width, vLLM's block-table row; 140004 on the old SGLang image, 140001 on the new),
  ``table_inner_stride`` (``table.stride(-1)``), ``table_cols`` (``table.shape[-1]``), ``extra`` ``{name: {"es"}}``
  (DSv4: ``decode_swa_indices`` / ``decode_swa_lens`` / ``topk_indices_buffer``), and ``dtypes`` / ``ptr`` per tensor.
- ``native``: what the shim DECLARES about the framework's own numerics (``NATIVE``, e.g. ``{"ar": {"round": "trunc",
  "order": "rank_asc"}}``). Recorded, never used to build or branch: numerics stay template op_params; the guard
  compares the declaration with the build's (mk_guard.json ``numerics``).

**Static key** (``static_key`` / ``key_tag``): the canonical JSON (sorted keys, no spaces) of the LAYOUT fields only --
abi, width, tp_world, per cache ``CACHE_STATIC`` and per index ``INDEX_STATIC`` (+ ``extra`` element sizes). Never a
pointer, an allocation size (pages, table rows / columns), a dtype spelling the format already fixes, or a numerics
declaration. ``key_tag`` = sha256(static_key)[:10]. Two descriptors with one key are the same build.

**Build spec** ``kernel_src/mk_desc.json`` (``load_spec(ks) -> (spec, problems)``)::

    {"schema": "mk.desc/1",
     "shim": {"framework": "sglang", "family": "mimo_v2.full_moe"},
     "entry": "mk_full_moe",                                   # the module variant() returns
     "build_params": {"stage_attn": {"BT_STRIDE": "index.kv.table_row_stride",
                                     "KV_PAGE_STRIDE": "cache.k.page_stride", "KV_HEAD_STRIDE": "cache.k.stride.1",
                                     "KV_FMT": "cache.k.fmt", ...}},
     "supports": {"cache.k.fmt": ["fp8_e4m3fnuz"], "cache.k.tail_shape": [[1, 192]],
                  "index.kv.table_es": [4], "index.kv.table_row_stride": {"min": 1, "multiple_of": 1}, ...},
     "defaults": {"stage_attn": {"BT_STRIDE": 140004, ...}}}  # the build-time Contract values (record / CPU refs)

- ``build_params``: ``{module: {CONST: <desc field path>}}``. A path (``field``) is dotted: ``cache.<role>.<key>``,
  ``index.<role>.<key>``, ``width``, ``tp_world``; an int component indexes a list (``cache.k.stride.1``). Every path
  must name a STATIC field (a pointer can never become a build constant). ``CONST`` must be assigned exactly once at
  the module's top level, to a literal (``CONST = 140004``): that assignment's value is what ``variant`` rewrites.
- ``supports``: ``{<desc field path>: [allowed values] | {"min", "max", "multiple_of"}}``. Anything else the kernel
  cannot build (a format, a block size, a tail shape, an element size) is listed here; a value outside = refused.

**validate(desc, spec) -> problems** (empty = the kernel can be built for and run on this layout; the guard prefixes
``desc:``). Intrinsic (with or without a spec): the abi; every cache's ``fmt`` in ``FMTS`` (``unsupported fmt``), its
dtype one the format accepts and its element size the format's; a record format's last dim its record bytes
(``fp8_ds_mla_584``: 584); the tail dims (past the page) contiguous row-major (``inner stride not contiguous``: a
size-1 dim's stride is free) and the page stride at least one page of them; the K and V caches not one buffer (``K
and V same buffer``: equal non-zero ``data_ptr`` of a ``DISTINCT_ROLES`` pair; other roles may share a base
pointer); every index tensor an integer of 4 or 8 bytes (``unsupported elem size``); the table's inner stride 1 and
its row stride at least its columns (``table row stride < needed``: rows would overlap). With a spec: every
``supports`` path present and allowed, every build-param path present, static and a JSON scalar or list, and its
``supports`` constraint (min / max / multiple_of) met. Never loosens a guard check: it runs next to
``guard.check_kv_layout`` (mk_guard.json still pins dtype / tail / inner strides exactly; only the build-param dims
are ``null`` there).

**variant(ks, spec, desc, module=None)**: the kernel_src's user modules -- ``stage_*.py`` and ``mk_*.py`` in ``ks``
itself except ``mk_adapter.py`` (the framework-facing adapter; ``mk_runtime/`` and ``mk_shims/`` are shared, not
specialised) -- instantiated for this layout and cached per ``(abspath ks, key_tag)``; returns the instance of
``module`` (default: the spec's ``entry``; another user module, e.g. ``mk_stage_attn``, joins the same instance on
first request). Rules (FlyDSL 0.4/0.5 keys its compile cache on the module globals of every same-directory function a
launcher reaches and raises on a global that changed after the first compile -- ``jit_function._check_globals_drift``
-- so a loaded module's globals are NEVER edited in place):

1. each user module is parsed, every ``CONST`` its ``build_params`` name gets its one top-level literal assignment's
   VALUE replaced (line numbers kept), and the code is compiled with the ORIGINAL file path (same directory = FlyDSL
   user functions; ``inspect.getsource`` reads the unchanged file, function bodies read the instance's globals), so
   everything the module derives at import (``PAGE_BYTES``, ``KVEC``, ...) is recomputed from the new values;
2. ``__mk_desc_tag__`` (the key tag) is set in every instance module BEFORE its code runs, so ``kernel_name()`` /
   the launcher name can carry it (one FlyDSL disk-cache entry per layout; the kernel's own job);
3. the modules execute under a temporary ``sys.modules`` overlay (the user module names map to this instance's
   modules; missing ones are created by a ``sys.meta_path`` finder) so ``import stage_attn`` / ``from stage_attn import
   X`` inside the kernel bind the instance; afterwards every user module name is restored exactly (the original
   module object if one was loaded -- untouched --, else absent). ``ks`` is put on ``sys.path`` for the build when it is
   not there (``mk_runtime`` imports) and removed again;
4. a failed build is not cached and leaves ``sys.modules`` as it was; an invalid descriptor (``validate``) raises
   ``DescError`` before anything runs; one lock serialises builds (thread-safe). Other threads importing a user
   module name during a build would see the overlay (the adapter builds its state outside other imports;
   documented, not locked against);
5. every instance module gets its own ``__builtins__`` whose ``__import__`` resolves the kernel_src's user-module
   names to THIS instance (:func:`_instance_builtins`; a module first needed then is loaded into the instance), so a
   FUNCTION-level ``import mk_lds`` / ``from stage_x import y`` executed later -- at FlyDSL trace or call time, after
   the overlay is gone -- binds the instance too, never the original module and its state (found on the GPU: the E1
   MiMo stages' lazy ``import mk_lds`` reached the original module's empty LDS-arena list, so each stage allocated
   its own SharedAllocator and FlyDSL refused the kernel). Any other import goes to the real ``__import__``.

Pure Python at import (no torch / flydsl): tensors are read through ``dtype``, ``shape``, ``stride()``,
``element_size()``, ``data_ptr()``.
"""

import ast
import hashlib
import importlib
import importlib.abc
import importlib.util
import json
import os
import sys
import threading

ABI = "mk.desc/1"
SPEC_FILE = "mk_desc.json"

# fmt -> element bytes, the torch dtypes a tensor of it may have (a byte format's uint8 storage view included) and,
# for a fixed record format, the record bytes (the cache's last dim)
FMTS = {
    "fp8_e4m3fnuz": {"bytes": 1, "dtypes": ("torch.float8_e4m3fnuz", "torch.uint8")},
    "fp8_e4m3": {"bytes": 1, "dtypes": ("torch.float8_e4m3fn", "torch.uint8")},
    "bf16": {"bytes": 2, "dtypes": ("torch.bfloat16",)},
    "fp16": {"bytes": 2, "dtypes": ("torch.float16",)},
    "fp32": {"bytes": 4, "dtypes": ("torch.float32",)},
    "fp8_ds_mla_584": {"bytes": 1, "dtypes": ("torch.uint8",), "record": 584},   # DSv4 576 data + 8 scale bytes
    "idx_fp8_132": {"bytes": 1, "dtypes": ("torch.uint8",), "record": 132},      # DSv4 indexer key 128 + fp32 scale
    "fp32_state": {"bytes": 4, "dtypes": ("torch.float32",)},                    # DSv4 compressor state rows
    "int32": {"bytes": 4, "dtypes": ("torch.int32",)},
    "int64": {"bytes": 8, "dtypes": ("torch.int64",)},
}
# a dtype that names one format (``cache_desc`` without fmt=); uint8 is a storage view of several: fmt= required
DTYPE_FMT = {"torch.float8_e4m3fnuz": "fp8_e4m3fnuz", "torch.float8_e4m3fn": "fp8_e4m3", "torch.bfloat16": "bf16",
             "torch.float16": "fp16", "torch.float32": "fp32", "torch.int32": "int32", "torch.int64": "int64"}
INDEX_DTYPES = ("torch.int32", "torch.int64")
INDEX_ES = (4, 8)
CACHE_STATIC = ("role", "fmt", "elem_bytes", "tail_shape", "stride", "page_stride", "page_bytes", "block_size",
                "entries_per_page")
INDEX_STATIC = ("role", "slot_es", "seq_es", "table_es", "table_row_stride", "table_inner_stride", "rows_es")
INDEX_TENSORS = ("slot", "seq_lens", "table", "rows")
TOP_STATIC = ("abi", "width", "tp_world")
# cache role pairs that must be distinct allocations (a split K / V pool: the kernel writes both at one slot). Other
# roles may share a base pointer: vLLM's hybrid KV allocator can hand several cache groups views of one tensor whose
# blocks the engine keeps disjoint (DSv4's swa / compressed / indexer caches -- unverified on GPU), so equal pointers
# there are the engine's contract, not a layout error
DISTINCT_ROLES = (("k", "v"),)
CONSTRAINT_KEYS = ("min", "max", "multiple_of")
SPEC_KEYS = ("schema", "shim", "entry", "build_params", "supports", "defaults")
TAG_ATTR = "__mk_desc_tag__"
ADAPTER = "mk_adapter"
SHIM_DIR = "mk_shims"          # kernel_src/mk_shims/<framework>/<family with "." -> "_">.py: the vendored desc shim


class DescError(ValueError):
    """A descriptor / build spec the kernel cannot be built for (``variant``); ``problems`` lists why."""

    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


# ---------------------------------------------------------------------------
# descriptor
# ---------------------------------------------------------------------------

def _meta(t):
    return (str(t.dtype), [int(x) for x in t.shape], [int(x) for x in t.stride()], int(t.element_size()),
            int(t.data_ptr()))


def cache_desc(role, t, fmt=None, block_size=1, entries_per_page=None):
    """One cache's ``CacheDesc`` from the live tensor ``t`` (metadata only). ``fmt`` None: the format the dtype names
    (``DTYPE_FMT``), else None (refused by ``validate``)."""
    dtype, shape, stride, es, ptr = _meta(t)
    if fmt is None:
        fmt = DTYPE_FMT.get(dtype)
    return {"role": str(role), "fmt": fmt, "dtype": dtype, "elem_bytes": es, "tail_shape": shape[1:],
            "stride": stride, "page_stride": stride[0] if stride else None,
            "page_bytes": stride[0] * es if stride else None, "block_size": int(block_size),
            "entries_per_page": int(entries_per_page if entries_per_page is not None else block_size),
            "pages": shape[0] if shape else None, "ptr": ptr}


def index_desc(role, slot=None, seq_lens=None, table=None, rows=None, extra=None):
    """One cache group's ``IndexDesc`` (slot / seq_lens / table / rows tensors, any None; ``extra`` ``{name:
    tensor}``)."""
    out = {"role": str(role), "dtypes": {}, "ptr": {}, "extra": {}}
    for name, key, t in (("slot", "slot_es", slot), ("seq_lens", "seq_es", seq_lens), ("table", "table_es", table),
                         ("rows", "rows_es", rows)):
        if t is None:
            out[key] = None
            continue
        dtype, shape, stride, es, ptr = _meta(t)
        out[key] = es
        out["dtypes"][name], out["ptr"][name] = dtype, ptr
        if name == "table":
            out["table_row_stride"] = stride[0] if len(stride) >= 2 else None
            out["table_inner_stride"] = stride[-1] if stride else None
            out["table_cols"] = shape[-1] if shape else None
            out["table_rows"] = shape[0] if len(shape) >= 2 else None
    if table is None:
        out.update(table_row_stride=None, table_inner_stride=None, table_cols=None, table_rows=None)
    for name, t in sorted((extra or {}).items()):
        dtype, _, _, es, ptr = _meta(t)
        out["extra"][str(name)] = {"es": es, "dtype": dtype, "ptr": ptr}
    return out


def make(width, tp_world, caches, index, native=None):
    """The descriptor: ``caches`` / ``index`` are lists of ``cache_desc`` / ``index_desc`` results (or dicts keyed by
    role). A role twice is a ValueError (a shim bug, not a layout)."""
    def by_role(xs, what):
        if isinstance(xs, dict):
            xs = list(xs.values())
        out = {}
        for x in xs or []:
            if x["role"] in out:
                raise ValueError(f"mk.desc: {what} role {x['role']!r} given twice")
            out[x["role"]] = x
        return out
    return {"abi": ABI, "width": int(width), "tp_world": int(tp_world), "cache": by_role(caches, "cache"),
            "index": by_role(index, "index"), "native": json.loads(json.dumps(native or {}))}


def static_view(desc):
    """The layout fields of ``desc`` (``static_key`` serialises this)."""
    out = {k: desc.get(k) for k in TOP_STATIC}
    out["cache"] = {r: {k: c.get(k) for k in CACHE_STATIC} for r, c in sorted((desc.get("cache") or {}).items())}
    out["index"] = {}
    for r, x in sorted((desc.get("index") or {}).items()):
        v = {k: x.get(k) for k in INDEX_STATIC}
        v["extra"] = {n: {"es": e.get("es")} for n, e in sorted((x.get("extra") or {}).items())}
        out["index"][r] = v
    return out


def static_key(desc):
    """Canonical JSON of the layout fields only (no pointers, no allocation sizes, no numerics)."""
    return json.dumps(static_view(desc), sort_keys=True, separators=(",", ":"))


def key_tag(desc):
    """sha256(static_key)[:10]: the build's name suffix and the variant cache key."""
    return hashlib.sha256(static_key(desc).encode()).hexdigest()[:10]


_NO = object()


def _walk(obj, path):
    for part in str(path).split("."):
        if isinstance(obj, dict):
            obj = obj.get(part, _NO)
        elif isinstance(obj, (list, tuple)) and part.lstrip("-").isdigit() and -len(obj) <= int(part) < len(obj):
            obj = obj[int(part)]
        else:
            obj = _NO
        if obj is _NO:
            return _NO
    return obj


def field(desc, path):
    """The value at a dotted desc path (``index.kv.table_row_stride``, ``cache.k.page_stride``, ``cache.k.stride.1``,
    ``width``). KeyError when absent."""
    v = _walk(desc, path)
    if v is _NO:
        raise KeyError(f"mk.desc has no field {path!r}")
    return v


def _is_static_path(path):
    parts = str(path).split(".")
    if parts[0] in TOP_STATIC:
        return len(parts) == 1
    if parts[0] == "cache":
        return len(parts) >= 3 and parts[2] in CACHE_STATIC
    if parts[0] == "index":
        return len(parts) >= 3 and (parts[2] in INDEX_STATIC or (parts[2] == "extra" and len(parts) == 5
                                                                  and parts[4] == "es"))
    return False


# ---------------------------------------------------------------------------
# build spec (kernel_src/mk_desc.json)
# ---------------------------------------------------------------------------

def user_modules(ks):
    """``{module name: path}`` of the kernel_src's user modules (``stage_*.py``, ``mk_*.py`` except mk_adapter.py)."""
    out = {}
    try:
        names = sorted(os.listdir(ks))
    except OSError:
        return out
    for f in names:
        p = os.path.join(ks, f)
        if f.endswith(".py") and (f.startswith("stage_") or f.startswith("mk_")) and f[:-3] != ADAPTER \
                and os.path.isfile(p):
            out[f[:-3]] = p
    return out


def _const_sites(tree, name):
    """Top-level assignments of ``name`` in a module AST: [(node, literal_ok)]."""
    out = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            tgt = node.targets[0].id
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            tgt = node.target.id
        else:
            continue
        if tgt != name:
            continue
        try:
            ast.literal_eval(node.value)
            out.append((node, True))
        except ValueError:
            out.append((node, False))
    return out


def _const_problem(tree, mod, name):
    sites = _const_sites(tree, name)
    if len(sites) != 1:
        return f"build_params {mod}.{name}: {len(sites)} top-level assignment(s) in {mod}.py, need exactly one"
    if not sites[0][1]:
        return f"build_params {mod}.{name}: its top-level assignment (line {sites[0][0].lineno}) is not a literal"
    return None


def _parse(path):
    with open(path) as fh:
        src = fh.read()
    return ast.parse(src, filename=path)


def load_spec(ks, file=SPEC_FILE):
    """``(spec, problems)`` of ``<ks>/<file>``: spec None when the file is missing / unreadable / not ``mk.desc/1``.
    Checks the structure, the entry / build-param modules (user modules of ``ks``), that every build-param CONST has
    one top-level literal assignment and a static desc path, and that ``supports`` holds value lists or
    ``{min, max, multiple_of}`` (formats in ``FMTS``)."""
    ks = os.path.abspath(ks)
    path = os.path.join(ks, file)
    try:
        with open(path) as fh:
            spec = json.load(fh)
    except FileNotFoundError:
        return None, [f"{file} missing in {ks}"]
    except (OSError, ValueError) as e:
        return None, [f"{file} unreadable ({e})"]
    if not isinstance(spec, dict) or spec.get("schema") != ABI:
        return None, [f"{file} is not a {ABI} document"]
    problems = []
    users = user_modules(ks)
    shim = spec.get("shim")
    if not isinstance(shim, dict) or not shim.get("framework") or not shim.get("family"):
        problems.append(f"{file} shim is not {{framework, family}}")
    entry = spec.get("entry")
    if not isinstance(entry, str) or entry not in users:
        problems.append(f"{file} entry {entry!r} is not a user module of kernel_src ({sorted(users)})")
    bp = spec.get("build_params")
    if not isinstance(bp, dict):
        problems.append(f"{file} build_params is not {{module: {{CONST: desc path}}}}")
        bp = {}
    for mod, consts in sorted(bp.items()):
        if mod not in users:
            problems.append(f"{file} build_params module {mod!r} is not a user module of kernel_src")
            continue
        if not isinstance(consts, dict) or not consts:
            problems.append(f"{file} build_params.{mod} is not {{CONST: desc path}}")
            continue
        try:
            tree = _parse(users[mod])
        except (OSError, SyntaxError) as e:
            problems.append(f"{file} build_params module {mod}.py unreadable ({type(e).__name__}: {e})")
            continue
        for name, p in sorted(consts.items()):
            if not isinstance(p, str) or not _is_static_path(p):
                problems.append(f"build_params {mod}.{name}: {p!r} is not a static desc field path")
            q = _const_problem(tree, mod, name)
            if q:
                problems.append(q)
    sup = spec.get("supports", {})
    if not isinstance(sup, dict):
        problems.append(f"{file} supports is not {{desc path: [values] | {{min, max, multiple_of}}}}")
    else:
        for p, rule in sorted(sup.items()):
            if isinstance(rule, list):
                if p.split(".")[-1] == "fmt":
                    bad = [f for f in rule if f not in FMTS]
                    if bad:
                        problems.append(f"{file} supports {p}: formats {bad} not in mk.desc FMTS {sorted(FMTS)}")
            elif isinstance(rule, dict) and rule and set(rule) <= set(CONSTRAINT_KEYS) \
                    and all(isinstance(v, int) and not isinstance(v, bool) for v in rule.values()):
                if rule.get("multiple_of", 1) < 1:
                    problems.append(f"{file} supports {p}: multiple_of {rule['multiple_of']} < 1")
            else:
                problems.append(f"{file} supports {p}: {rule!r} is not a list or {{min, max, multiple_of}} of ints")
    if spec.get("defaults") is not None and not isinstance(spec["defaults"], dict):
        problems.append(f"{file} defaults is not {{module: {{CONST: value}}}}")
    return spec, problems


def shim_rel(framework, family):
    """The vendored desc shim of ``framework`` / ``family`` relative to kernel_src:
    ``mk_shims/<framework>/<family, "." -> "_">.py`` (``sglang`` / ``mimo_v2.full_moe`` ->
    ``mk_shims/sglang/mimo_v2_full_moe.py``; the shared copy is ``layer/shims/<framework>/<same name>``)."""
    return "/".join((SHIM_DIR, str(framework), str(family).replace(".", "_") + ".py"))


def load_shim(ks, rel=None):
    """``(module, problem)``: the vendored desc shim ``<ks>/<rel>`` (default: the one mk_desc.json's ``shim`` names --
    its ``file``, else ``shim_rel(framework, family)``), loaded by path under a private module name (one per file,
    reused once loaded). A shim imports framework classes lazily, inside its functions: loading it never imports the
    framework. ``rel`` must stay inside ``ks``. A file changed since it was loaded (size / mtime) is loaded again."""
    ks = os.path.abspath(ks)
    if rel is None:
        spec, _ = load_spec(ks)
        shim = (spec or {}).get("shim") if isinstance((spec or {}).get("shim"), dict) else {}
        rel = shim.get("file") or (shim_rel(shim["framework"], shim["family"])
                                   if shim.get("framework") and shim.get("family") else None)
    path = os.path.realpath(os.path.join(ks, str(rel or "")))
    if not rel or not path.startswith(os.path.realpath(ks) + os.sep) or not os.path.isfile(path):
        return None, f"desc shim file {rel!r} is not a file inside kernel_src"
    name = "_mk_desc_shim_" + hashlib.sha256(path.encode()).hexdigest()[:12]
    st = os.stat(path)
    sig = (st.st_size, st.st_mtime_ns)
    with _LOCK:
        mod = sys.modules.get(name)
        if mod is not None and getattr(mod, "__mk_shim_sig__", None) == sig:
            return mod, None        # loaded already, file unchanged
        try:
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            mod.__mk_shim_sig__ = sig
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
        except Exception as e:  # noqa: BLE001 -- a broken shim: the caller's problem (refused)
            sys.modules.pop(name, None)
            return None, f"desc shim {rel} could not be loaded ({type(e).__name__}: {e})"
    return mod, None


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------

def _contig_problem(role, shape, stride):
    """The tail dims (past the page) row-major contiguous; a size-1 dim's stride is free."""
    want = 1
    for i in range(len(shape) - 1, 0, -1):
        if shape[i] != 1 and stride[i] != want:
            return (f"cache.{role}: inner stride not contiguous (shape {shape}, stride {stride}: dim {i} stride "
                    f"{stride[i]}, contiguous {want})")
        want *= max(shape[i], 1)
    return None


def _cache_problems(role, c):
    p = []
    fmt, f = c.get("fmt"), FMTS.get(c.get("fmt"))
    if f is None:
        p.append(f"cache.{role}: unsupported fmt {fmt!r} (dtype {c.get('dtype')}; mk.desc formats {sorted(FMTS)})")
    else:
        if c.get("dtype") not in f["dtypes"]:
            p.append(f"cache.{role}: dtype {c.get('dtype')} is not fmt {fmt} ({list(f['dtypes'])})")
        if c.get("elem_bytes") != f["bytes"]:
            p.append(f"cache.{role}: element size {c.get('elem_bytes')} != fmt {fmt} {f['bytes']} B")
        tail = c.get("tail_shape") or []
        if f.get("record") and (not tail or tail[-1] != f["record"]):
            p.append(f"cache.{role}: last dim {tail[-1] if tail else None} != fmt {fmt} record {f['record']} B")
    stride, tail = list(c.get("stride") or []), list(c.get("tail_shape") or [])
    if len(stride) != len(tail) + 1 or len(stride) < 2:
        p.append(f"cache.{role}: shape [*, {tail}] / stride {stride}: a cache is [pages, ...] of rank >= 2")
        return p
    q = _contig_problem(role, [0] + tail, stride)
    if q:
        p.append(q)
    page = 1
    for s in tail:
        page *= max(int(s), 0)
    if stride[0] < page:
        p.append(f"cache.{role}: page stride {stride[0]} < one page of {tail} ({page} elements): pages overlap")
    bs, epp = c.get("block_size"), c.get("entries_per_page")
    if not isinstance(bs, int) or bs < 1 or not isinstance(epp, int) or epp < 1:
        p.append(f"cache.{role}: block_size {bs!r} / entries_per_page {epp!r} not ints >= 1")
    return p


def _index_problems(role, x):
    p = []
    for name, key in (("slot", "slot_es"), ("seq_lens", "seq_es"), ("table", "table_es"), ("rows", "rows_es")):
        es = x.get(key)
        if es is None:
            continue
        dt = (x.get("dtypes") or {}).get(name)
        if es not in INDEX_ES or (dt is not None and dt not in INDEX_DTYPES):
            p.append(f"index.{role}.{name}: unsupported elem size {es} B / dtype {dt} (an int32 / int64 index)")
    for n, e in sorted((x.get("extra") or {}).items()):
        if e.get("es") not in INDEX_ES or e.get("dtype") not in INDEX_DTYPES:
            p.append(f"index.{role}.extra.{n}: unsupported elem size {e.get('es')} B / dtype {e.get('dtype')}")
    if x.get("table_es") is not None:
        rs, inner, cols = x.get("table_row_stride"), x.get("table_inner_stride"), x.get("table_cols")
        if rs is None:
            p.append(f"index.{role}.table: not a 2-D [rows, cols] table")
        else:
            if inner != 1:
                p.append(f"index.{role}.table: inner stride {inner} not contiguous (1)")
            if cols is not None and rs < cols:
                p.append(f"index.{role}.table: table row stride {rs} < needed {cols} (one row of {cols} entries; "
                         f"rows overlap)")
    return p


def _rule_problem(path, v, rule):
    if isinstance(rule, list):
        return None if v in rule else f"{path} {v!r} not supported by this build ({rule})"
    if not isinstance(v, int) or isinstance(v, bool):
        return f"{path} {v!r} is not an int (build constraint {rule})"
    if "min" in rule and v < rule["min"]:
        return f"{path} {v} < build minimum {rule['min']}"
    if "max" in rule and v > rule["max"]:
        return f"{path} {v} > build maximum {rule['max']}"
    if rule.get("multiple_of", 1) > 1 and v % rule["multiple_of"]:
        return f"{path} {v} is not a multiple of {rule['multiple_of']}"
    return None


def _jsonable_scalar(v):
    return v is None or isinstance(v, (bool, int, float, str)) or (
        isinstance(v, list) and all(_jsonable_scalar(x) for x in v))


def validate(desc, spec=None):
    """Problems of ``desc`` (empty = buildable and safe to run); ``spec`` = ``load_spec``'s spec (None: intrinsic
    checks only). See the module docstring for the rules."""
    if not isinstance(desc, dict):
        return [f"not a {ABI} descriptor ({type(desc).__name__})"]
    p = []
    if desc.get("abi") != ABI:
        p.append(f"abi {desc.get('abi')!r} != {ABI}")
    for k in ("width", "tp_world"):
        if not isinstance(desc.get(k), int) or desc[k] < 1:
            p.append(f"{k} {desc.get(k)!r} is not an int >= 1")
    caches = desc.get("cache") or {}
    for r in sorted(caches):
        p += _cache_problems(r, caches[r])
    for a, b in DISTINCT_ROLES:
        pa, pb = (caches.get(a) or {}).get("ptr"), (caches.get(b) or {}).get("ptr")
        if pa and pa == pb:
            p.append(f"cache.{a} and cache.{b}: same buffer (data_ptr {pa:#x}); the kernel addresses them as "
                     f"distinct allocations (K and V same buffer)")
    for r, x in sorted((desc.get("index") or {}).items()):
        p += _index_problems(r, x)
    if spec:
        for path, rule in sorted((spec.get("supports") or {}).items()):
            v = _walk(desc, path)
            if v is _NO:
                p.append(f"{path}: missing in the descriptor (the build supports {rule})")
                continue
            q = _rule_problem(path, v, rule)
            if q:
                p.append(q)
        for mod, consts in sorted((spec.get("build_params") or {}).items()):
            for name, path in sorted((consts or {}).items()):
                if not isinstance(path, str) or not _is_static_path(path):
                    p.append(f"build_params {mod}.{name}: {path!r} is not a static desc field path")
                    continue
                v = _walk(desc, path)
                if v is _NO:
                    p.append(f"build_params {mod}.{name}: {path} missing in the descriptor")
                elif not _jsonable_scalar(v):
                    p.append(f"build_params {mod}.{name}: {path} = {v!r} is not a literal")
    return list(dict.fromkeys(p))


def build_params(desc, spec):
    """``{module: {CONST: value}}``: the spec's build-param paths read off ``desc`` (KeyError when one is absent)."""
    return {mod: {name: field(desc, path) for name, path in sorted(consts.items())}
            for mod, consts in sorted((spec.get("build_params") or {}).items())}


# ---------------------------------------------------------------------------
# variant: one module instance set per (kernel_src, layout)
# ---------------------------------------------------------------------------

_LOCK = threading.RLock()
_VARIANTS = {}      # (abspath ks, key_tag) -> {"tag", "params", "modules": {name: module}, "key"}


def reset():
    """Forget every built variant (tests). Modules already handed out stay valid."""
    with _LOCK:
        _VARIANTS.clear()


def variants():
    """``{(ks, tag): {"params", "modules": [names], "key"}}`` of the variants built so far (record / tests)."""
    with _LOCK:
        return {k: {"params": v["params"], "modules": sorted(v["modules"]), "key": v["key"]}
                for k, v in _VARIANTS.items()}


def _literal(v):
    if isinstance(v, (list, tuple)):
        return ast.List(elts=[_literal(x) for x in v], ctx=ast.Load())
    return ast.Constant(v)


def _rewrite(tree, mod, consts):
    """Replace the value of each CONST's one top-level literal assignment (line numbers kept)."""
    for name, v in consts.items():
        q = _const_problem(tree, mod, name)
        if q:
            raise DescError([q])
        node = _const_sites(tree, name)[0][0]
        node.value = ast.copy_location(_literal(v), node.value)
    ast.fix_missing_locations(tree)
    return tree


def _instance_builtins(inst):
    """The ``__builtins__`` of every module of one variant instance: the real builtins with an ``__import__`` that
    resolves the kernel_src's user-module names (``import mk_lds`` / ``from stage_attn import X`` run INSIDE a function
    at trace or call time, after the load's ``sys.modules`` overlay is gone) to THIS instance's modules -- loading one
    on first use -- and everything else to the real import. Without it a stage's lazy ``import mk_lds`` would bind the
    original (non-variant) module and its state (e.g. the layer kernel's one LDS arena: FlyDSL then sees a second
    SharedAllocator). Statement-independent: it holds for any function compiled against the module's globals, also
    one FlyDSL re-parses from source."""
    import builtins
    if inst.get("builtins") is not None:
        return inst["builtins"]
    real = builtins.__import__
    users = inst["users"]

    def mk_import(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002 -- the __import__ signature
        if level == 0 and name in users:
            mod = inst["modules"].get(name)          # registered when its code starts (an import cycle sees it)
            if mod is not None:
                return mod
            with _LOCK:
                mod = inst["modules"].get(name)
                if mod is None:
                    mod = _load(inst["ks"], inst, name)
            return mod
        return real(name, globals, locals, fromlist, level)

    b = dict(builtins.__dict__)
    b["__import__"] = mk_import
    inst["builtins"] = b
    return b


class _Loader(importlib.abc.Loader):
    def __init__(self, inst, name, path):
        self.inst, self.name, self.path = inst, name, path

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        setattr(module, TAG_ATTR, self.inst["tag"])
        module.__dict__["__builtins__"] = _instance_builtins(self.inst)
        # registered BEFORE its code runs (as sys.modules is for a normal import): a user module importing it back
        # while it executes (an import cycle) gets this partly initialised module, never a second load
        self.inst["modules"][self.name] = module
        try:
            self._run(module)
        except BaseException:
            if self.inst["modules"].get(self.name) is module:
                del self.inst["modules"][self.name]
            raise

    def _run(self, module):
        tree = _rewrite(_parse(self.path), self.name, self.inst["params"].get(self.name) or {})
        code = compile(tree, self.path, "exec", dont_inherit=True)
        exec(code, module.__dict__)  # noqa: S102 -- the kernel's own source, specialised


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self, inst, users):
        self.inst, self.users = inst, users

    def find_spec(self, name, path=None, target=None):
        if path is not None or name not in self.users:
            return None
        spec = importlib.util.spec_from_loader(name, _Loader(self.inst, name, self.users[name]),
                                               origin=self.users[name])
        spec.has_location = True
        return spec


def _load(ks, inst, name):
    users = user_modules(ks)
    inst.setdefault("ks", ks)
    inst.setdefault("users", users)
    if name not in users:
        raise DescError([f"{name!r} is not a user module of {ks} ({sorted(users)})"])
    saved = {n: sys.modules[n] for n in users if n in sys.modules}
    added = ks not in sys.path
    finder = _Finder(inst, users)
    for n in users:
        sys.modules.pop(n, None)
    sys.modules.update(inst["modules"])
    if added:
        sys.path.insert(0, ks)
    sys.meta_path.insert(0, finder)
    built = {}
    try:
        importlib.import_module(name)
        built = {n: sys.modules[n] for n in users if n in sys.modules}
    finally:
        try:
            sys.meta_path.remove(finder)
        except ValueError:
            pass
        for n in users:
            sys.modules.pop(n, None)
        sys.modules.update(saved)
        if added:
            try:
                sys.path.remove(ks)
            except ValueError:
                pass
    for n, m in built.items():
        if getattr(m, TAG_ATTR, None) != inst["tag"]:
            raise DescError([f"variant {inst['tag']}: {n} did not come from the instance loader"])
    inst["modules"].update(built)
    return inst["modules"][name]


def variant(ks, spec, desc, module=None):
    """The module ``module`` (default the spec's ``entry``) of the kernel_src ``ks`` built for ``desc``'s layout;
    cached per (abspath ks, key_tag). Raises ``DescError`` when ``validate`` finds a problem (refuse -> native)."""
    ks = os.path.abspath(ks)
    problems = validate(desc, spec)
    if not spec or not spec.get("entry"):
        problems = ["no mk_desc.json spec with an entry"] + problems
    if problems:
        raise DescError(problems)
    params = build_params(desc, spec)
    tag = key_tag(desc)
    name = module or spec["entry"]
    with _LOCK:
        inst = _VARIANTS.get((ks, tag))
        if inst is not None and name in inst["modules"]:
            return inst["modules"][name]
        fresh = inst is None
        if fresh:
            inst = {"tag": tag, "params": params, "modules": {}, "key": static_key(desc), "ks": ks,
                    "users": user_modules(ks), "builtins": None}
        mod = _load(ks, inst, name)
        if fresh:
            _VARIANTS[(ks, tag)] = inst
        return mod
