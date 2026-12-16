"""Desc shims (W1, ``mk.desc/1``): the registry of ``layer/shims/<framework>/<family>.py``, the ``mk_desc.json``
build spec of a decode_attention kernel_src, and the ``mk_guard.json`` desc additions (pure stdlib, no import of
any shim, framework, torch or flydsl: shims are read by AST).

A *desc shim* (not fw-port's ``fw_sglang.py`` / ``fw_vllm.py`` harness shims) is the only kernel-side code that
knows framework objects: it turns one layer's live caches / index tensors into the framework-neutral descriptor of
``runtime/mk_runtime/desc.py``. Its module-level literals (read here without importing it):

- ``FRAMEWORK`` (``vllm`` / ``sglang``), ``FAMILY`` (``<model module>.<layer kind>``, e.g. ``mimo_v2.full_moe``),
  ``TARGET`` (the class the adapter rebinds: ``meta.candidate_bind.target``), ``KIND`` (the layer kind);
- ``VERSIONS`` ``{"versions": [installed version strings], "src_commits": {version: commit}, ...}``: the builds it
  covers (``matches``); a handback's ``support.json.framework`` lists them;
- ``LAYOUT`` (optional) ``{"template": "decode_attention", "k", "v", "index", "block_size"}``: the descriptor roles
  of a decode_attention template's K / V caches and index group (what ``desc_spec`` maps the template's layout
  constants onto);
- ``DESC_READS``: every framework name it reads (``framework_reads`` format; ``resolve_source`` checks them in a
  source tree, tests/test_desc_shims.py in every tree it finds).

**Lookup** (``find``): a shim applies to a layer task when its ``FRAMEWORK`` is ``meta.framework.name``, its
``TARGET`` is ``meta.candidate_bind.target`` and its ``KIND`` the task's layer kind. None = no shim: every caller
keeps the old path (no file written, no key added).

**Build spec** (``desc_spec``): the decode_attention template's parameter block (``params.py`` renders it between
``# --- parameters`` and ``# --- end of parameters``) is the kernel's layout. Supported (mk.desc/1, first slice): K
and V in two allocations (``KV_SPLIT = True``), ``BLOCK_SIZE = 1`` token rows, no x-packing (``KV_X = 0``) and a
``req_pool`` table (``BT_ROWS``). Its ``build_params``: ``BT_STRIDE`` <- ``index.<ix>.table_row_stride``,
``KV_PAGE_STRIDE`` / ``KV_HEAD_STRIDE`` <- ``cache.<k>.page_stride`` / ``stride.1``, ``KV_V_PAGE_STRIDE`` /
``KV_V_HEAD_STRIDE`` <- ``cache.<v>.page_stride`` / ``stride.1``; ``defaults`` = the block's values (the
Contract's, as filled); ``supports``: the K / V format (``KV_FMT``), block size, tails ``[N_KV_HEADS, QK_DIM]`` /
``[N_KV_HEADS, V_DIM]``, a V role (split), an int32 table, int64 slot / seq_lens (``SEQ_BYTES`` / ``SEQ_I64`` of the
module; 4 without) / rows, a table row stride >= 1, the build's width and TP world. Anything else -> no spec
(problems; the kernel stays a V3 kernel).

**Guard** (``desc_guard``): the V3 ``guard_doc`` plus ``desc`` ``{abi, spec, shim: {framework, family, file}}``,
``numerics`` ``{"ar_round": <the build's>}`` (``ar_numerics``: the Contract stages' ``allreduce.round``, the entry
module's ``AR_ROUND`` and every ``rounding="..."`` keyword literal of the kernel's user modules must agree) and, for
every tensor of role ``block_table`` whose row stride is a build parameter, ``stride[0] = null`` (built from the
descriptor, no longer an assumption; ``desc.validate`` checks the live value against ``supports``). The K / V specs
stay exact: ``mk_kv_layout.json`` (the R5 harness contract) still pins their page strides.

**Cache-table spec** (``caches_spec``, W1 second slice: a shim with ``CACHES`` / ``TENSOR_KEYS`` and no
decode_attention ``LAYOUT``, e.g. ``vllm/deepseek_v4.csa_moe``; ``guard_retrofit --desc``): the kernel was built for
the Freeze's cache layouts -- the build's mk_guard.json tensor specs (``fuse_gate.guard_doc``: task facts / Contract)
under the shim's ``TENSOR_KEYS`` -- and takes every page stride as a run-time argument, so there are no build
parameters (``build_params {}``: ``desc.variant`` builds one instance per key tag of the unchanged source); ``supports``
pins per role the shim's format, the spec's tail shape, entries per page (tail dim 0), block size, element size and a
page byte stride of at least one page and a multiple of the spec's ``align``, plus int64 slot mappings / int32 block
tables (``index_es``: what the kernel loads), the task's widths and TP world. **Numerics as one build constant**
(``set_ar_round``): the Contract stages' ``allreduce.round`` (one value) is written into every all-reduce rounding
constant of the kernel (``ar_sites``: the entry's ``AR_ROUND``, a user module's non-empty ``AR_ROUND`` whose ``AR`` is
True, a top-level string literal NAME passed as ``rounding=NAME`` to an all-reduce call -- a callee whose name holds
``allreduce`` / ``all_reduce`` -- or by a module whose ``AR`` is True) before ``ar_numerics`` cross-checks them; a
``rounding="..."`` literal is never rewritten (a disagreement stays an ambiguity: no desc kernel). The Contract's round
must be one of ``AR_ROUNDINGS`` (== ``mk_runtime.device.ROUNDINGS``). ``ar_numerics`` itself is unchanged by this
slice (the gate's desc static rule: Contract + entry ``AR_ROUND`` + ``rounding="..."`` literals); the other sites are
only written by ``set_ar_round``. Not seen: a rounding passed positionally (``from_f32(acc, "bf16", R)``) outside the
entry -- the GPU gate is the check for those.
"""

import ast
import json
import os
import re
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(HERE)
SHIMS_DIR = os.path.join(LAYER, "shims")
SHIM_DIR = "mk_shims"           # == mk_runtime.desc.SHIM_DIR (kernel_src/mk_shims/<fw>/<file>)
DESC_FILE = "mk_desc.json"      # == mk_runtime.desc.SPEC_FILE
DESC_ABI = "mk.desc/1"          # == mk_runtime.desc.ABI
DECLARED = ("FRAMEWORK", "FAMILY", "TARGET", "KIND", "VERSIONS", "LAYOUT", "DESC_READS", "NATIVE", "CACHES",
            "TENSOR_KEYS")
PARAM_BEGIN = "# --- parameters"
PARAM_END = "# --- end of parameters"
TEMPLATE_CONSTS = ("BT_STRIDE", "KV_FMT", "KV_PAGE_STRIDE", "KV_HEAD_STRIDE", "BLOCK_SIZE", "KV_SPLIT")


def shim_rel(framework, family):
    """``mk_shims/<framework>/<family, "." -> "_">.py`` (== ``mk_runtime.desc.shim_rel``)."""
    return "/".join((SHIM_DIR, str(framework), str(family).replace(".", "_") + ".py"))


def shim_path(framework, family, root=SHIMS_DIR):
    """The shared shim file of ``framework`` / ``family`` (may not exist)."""
    return os.path.join(root, str(framework), str(family).replace(".", "_") + ".py")


def declared(path):
    """``{NAME: literal}`` of the shim's module-level literal assignments named in ``DECLARED`` (AST only; a
    non-literal value -- e.g. a probed ``NATIVE`` -- is absent)."""
    with open(path) as fh:
        tree = ast.parse(fh.read(), filename=path)
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id in DECLARED:
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                continue
    return out


def available(root=SHIMS_DIR):
    """``[(framework, family, path, declared)]`` of every shim under ``root``."""
    out = []
    if not os.path.isdir(root):
        return out
    for fw in sorted(os.listdir(root)):
        d = os.path.join(root, fw)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if f.endswith(".py") and not f.startswith("_"):
                p = os.path.join(d, f)
                try:
                    decl = declared(p)
                except (OSError, SyntaxError):
                    continue
                if decl.get("FRAMEWORK") == fw and decl.get("FAMILY"):
                    out.append((fw, decl["FAMILY"], p, decl))
    return out


def find(framework, target, kind, root=SHIMS_DIR):
    """``(family, path, declared)`` of the shim for a task (framework name, candidate_bind target, layer kind), or
    None."""
    for fw, fam, p, decl in available(root):
        if fw == framework and decl.get("TARGET") == target and decl.get("KIND") == kind:
            return fam, p, decl
    return None


def for_task(meta, kind, root=SHIMS_DIR):
    """``find`` for a layer task's meta.json (``framework.name``, ``candidate_bind.target``) and kind."""
    fw = ((meta or {}).get("framework") or {}).get("name")
    target = ((meta or {}).get("candidate_bind") or {}).get("target")
    if not fw or not target:
        return None
    return find(fw, target, kind, root)


def covers(decl, version):
    """True when the shim's literal ``VERSIONS["versions"]`` lists ``version`` (the task's ``meta.framework.version``):
    the shim's ``DESC_READS`` were checked against that build's source and the kernel family gated on it (what its
    ``matches`` -- membership -- accepts at admit). Read by AST (``declared``): a shim whose VERSIONS is not a
    literal covers nothing here (prepare keeps the V3 path)."""
    v = (decl or {}).get("VERSIONS")
    vs = v.get("versions") if isinstance(v, dict) else None
    return isinstance(version, str) and isinstance(vs, list) and version in vs


def not_covered(framework, family, version):
    """prepare.json ``desc.skipped`` text for a task whose version the shim does not cover."""
    return (f"version {version!r} not in desc shim {framework}/{family} VERSIONS: add it after the shim's DESC_READS "
            f"check passes on that version's source (tests/test_desc_shims.py) and the kernel family is gated on it "
            f"(docs/desc.md, 'Adding a framework version'); the kernel stays a V3 kernel (stamp guard)")


def vendor(ks, framework, family, root=SHIMS_DIR):
    """Copy the shared shim into ``ks`` (``mk_shims/<fw>/<file>``, overwriting a stale copy). Returns its path
    relative to ``ks``; FileNotFoundError when there is no such shim."""
    src = shim_path(framework, family, root)
    if not os.path.isfile(src):
        raise FileNotFoundError(f"no desc shim {framework}/{family} ({src})")
    rel = shim_rel(framework, family)
    dst = os.path.join(ks, *rel.split("/"))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    return rel


# ---------------------------------------------------------------------------
# the kernel's template parameter block -> mk_desc.json
# ---------------------------------------------------------------------------

def literals(path):
    """``{CONST: value}`` of the module's top-level ``CONST = <literal>`` assignments (the first of each name)."""
    with open(path) as fh:
        tree = ast.parse(fh.read(), filename=path)
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                out.setdefault(node.targets[0].id, ast.literal_eval(node.value))
            except ValueError:
                continue
    return out


def _user_modules(ks):
    out = {}
    for f in sorted(os.listdir(ks)) if os.path.isdir(ks) else []:
        if f.endswith(".py") and (f.startswith("stage_") or f.startswith("mk_")) and f != "mk_adapter.py":
            out[f[:-3]] = os.path.join(ks, f)
    return out


def template_modules(ks):
    """User modules of ``ks`` holding a decode_attention parameter block (``TEMPLATE_CONSTS`` all top-level
    literals and the template's begin / end markers)."""
    out = []
    for name, p in _user_modules(ks).items():
        if not name.startswith("stage_"):
            continue
        try:
            with open(p) as fh:
                src = fh.read()
            lit = literals(p)
        except (OSError, SyntaxError, ValueError):
            continue
        if PARAM_BEGIN in src and PARAM_END in src and all(c in lit for c in TEMPLATE_CONSTS):
            out.append(name)
    return out


def desc_spec(ks, framework, family, entry, decl=None, tp_world=None, module=None, require_entry=True):
    """``(spec, problems)``: the ``mk_desc.json`` of kernel_src ``ks`` for the shim ``framework`` / ``family``
    (``decl``: its ``declared``; default read from the shared shim). ``module``: the template module (default the
    one ``template_modules`` finds). ``require_entry`` False (fuse_gate prepare): the entry module need not exist yet
    -- its name is fixed (``mk_<kind>``) and the fusion engineer writes it after prepare; the runtime ``load_spec``
    (spec problem at admit) and the gate's desc static rule check it once the kernel exists. See the module doc for
    the rules; spec None when it cannot be built."""
    if decl is None:
        p = shim_path(framework, family)
        decl = declared(p) if os.path.isfile(p) else {}
    lay = decl.get("LAYOUT") or {}
    if lay.get("template") != "decode_attention":
        return None, [f"desc shim {framework}/{family} declares no decode_attention LAYOUT"]
    mods = [module] if module else template_modules(ks)
    if len(mods) != 1:
        return None, [f"kernel_src has {len(mods)} decode_attention parameter blocks ({mods}), need exactly one"]
    mod = mods[0]
    users = _user_modules(ks)
    if mod not in users:
        return None, [f"{mod}.py is not a user module of kernel_src"]
    if not entry or (require_entry and entry not in users):
        return None, [f"entry {entry!r} is not a user module of kernel_src ({sorted(users)})"]
    v = literals(users[mod])
    problems = []
    if v.get("KV_SPLIT") is not True:
        problems.append(f"{mod}.KV_SPLIT {v.get('KV_SPLIT')!r}: only split K / V pools are descriptor-built")
    if v.get("BLOCK_SIZE") != 1:
        problems.append(f"{mod}.BLOCK_SIZE {v.get('BLOCK_SIZE')!r}: only token-row pools (1) are descriptor-built")
    if v.get("KV_X"):
        problems.append(f"{mod}.KV_X {v.get('KV_X')!r}: x-packed K is not descriptor-built")
    if v.get("BT_ROWS") != "req_pool":
        problems.append(f"{mod}.BT_ROWS {v.get('BT_ROWS')!r}: only a req_pool table is descriptor-built")
    for c in ("N_KV_HEADS", "QK_DIM", "V_DIM", "WIDTH", "KV_V_PAGE_STRIDE", "KV_V_HEAD_STRIDE"):
        if not isinstance(v.get(c), int) or isinstance(v.get(c), bool):
            problems.append(f"{mod}.{c} is not an int literal ({v.get(c)!r})")
    if problems:
        return None, problems
    k, vv, ix = lay.get("k", "k"), lay.get("v", "v"), lay.get("index", "kv")
    bp = {"BT_STRIDE": f"index.{ix}.table_row_stride",
          "KV_PAGE_STRIDE": f"cache.{k}.page_stride", "KV_HEAD_STRIDE": f"cache.{k}.stride.1",
          "KV_V_PAGE_STRIDE": f"cache.{vv}.page_stride", "KV_V_HEAD_STRIDE": f"cache.{vv}.stride.1"}
    seq_es = v["SEQ_BYTES"] if isinstance(v.get("SEQ_BYTES"), int) else 8 if v.get("SEQ_I64") is True else 4
    sup = {f"cache.{k}.fmt": [v["KV_FMT"]], f"cache.{vv}.fmt": [v["KV_FMT"]],
           f"cache.{k}.block_size": [v["BLOCK_SIZE"]], f"cache.{vv}.block_size": [v["BLOCK_SIZE"]],
           f"cache.{k}.tail_shape": [[v["N_KV_HEADS"], v["QK_DIM"]]],
           f"cache.{vv}.tail_shape": [[v["N_KV_HEADS"], v["V_DIM"]]],
           f"cache.{vv}.role": [vv],
           f"index.{ix}.table_es": [4], f"index.{ix}.slot_es": [8], f"index.{ix}.seq_es": [seq_es],
           f"index.{ix}.rows_es": [8], f"index.{ix}.table_row_stride": {"min": 1},
           "width": [v["WIDTH"]]}
    if tp_world:
        sup["tp_world"] = [int(tp_world)]
    spec = {"schema": DESC_ABI,
            "shim": {"framework": framework, "family": family, "file": shim_rel(framework, family)},
            "entry": entry, "build_params": {mod: bp}, "supports": sup,
            "defaults": {mod: {c: v[c] for c in bp}},
            "template_module": mod,
            "why": ("the layout constants of the decode_attention parameter block are build parameters read off the "
                    "live descriptor (mk_runtime/desc.py variant: one module instance + kernel name per layout); "
                    "defaults are the Contract's, as filled")}
    return spec, []


# ---------------------------------------------------------------------------
# numerics: the build's all-reduce rounding
# ---------------------------------------------------------------------------

_ROUNDING_KW = re.compile(r"""\brounding\s*=\s*['"](\w+)['"]""")
AR_ROUNDINGS = ("rne", "trunc")      # == mk_runtime.device.ROUNDINGS (what from_f32 / the AR builders accept)
_AR_CALL = re.compile(r"all_?reduce", re.I)


def _callee(node):
    f = node.func
    return f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""


def _rounding_names(tree, ar_module):
    """The NAMEs passed as ``rounding=NAME`` to an all-reduce call (callee name holding ``allreduce`` /
    ``all_reduce``: ``build_allreduce``, ``mk_ar.allreduce_sum``, ...) -- or to any call when ``ar_module`` (the
    module's ``AR`` literal is True). A non-AR store's ``rounding=NAME`` (``d.from_f32(v, "bf16",
    rounding=STORE_ROUND)``) is not an all-reduce site."""
    out = []
    for n in ast.walk(tree):
        if not isinstance(n, ast.Call) or not (ar_module or _AR_CALL.search(_callee(n) or "")):
            continue
        for k in n.keywords:
            if k.arg == "rounding" and isinstance(k.value, ast.Name) and k.value.id not in out:
                out.append(k.value.id)
    return out


def ar_sites(ks, entry=None):
    """``[(module, CONST, value)]``: the all-reduce rounding constants of kernel_src ``ks`` -- the entry's top-level
    ``AR_ROUND`` literal, every other user module's non-empty ``AR_ROUND`` literal whose ``AR`` literal is True (a
    stage template's all-reduce switch: ``AR = False`` / ``AR_ROUND = ''`` when the stage has none) and every
    top-level non-empty string literal NAME a module passes as ``rounding=NAME`` to an all-reduce call
    (``_rounding_names``)."""
    out = []
    for name, p in _user_modules(ks).items():
        try:
            lit = literals(p)
            with open(p) as fh:
                tree = ast.parse(fh.read(), filename=p)
        except (OSError, SyntaxError, ValueError):
            continue
        r = lit.get("AR_ROUND")
        if name == entry and isinstance(r, str):
            out.append((name, "AR_ROUND", r))
        elif name != entry and isinstance(r, str) and r and lit.get("AR") is True:
            out.append((name, "AR_ROUND", r))
        for c in _rounding_names(tree, lit.get("AR") is True):
            v = lit.get(c)
            if isinstance(v, str) and v and (name, c, v) not in out:
                out.append((name, c, v))
    return out


def contract_ar_round(contract):
    """``(round, sources, problems)``: the one ``allreduce.round`` of the Contract's (effective) stages; ``round`` None
    when no stage states one or they disagree (a problem)."""
    seen = {}
    if not contract or not os.path.isfile(os.path.join(contract, "stages.json")):
        return None, {}, [f"no Contract stages.json under {contract!r}"]
    try:
        import contract_stage as CS
        with open(os.path.join(contract, "stages.json")) as fh:
            stages = CS.effective_stages(json.load(fh))
    except (OSError, ValueError, ImportError) as e:
        return None, {}, [f"Contract stages.json unreadable ({type(e).__name__}: {e})"]
    for s in stages:
        r = (s.get("allreduce") or {}).get("round") if isinstance(s.get("allreduce"), dict) else None
        if r:
            seen.setdefault(r if isinstance(r, str) else repr(r), []).append(f"contract {s.get('id')}.allreduce.round")
    if len(seen) > 1:
        return None, seen, [f"the Contract's all-reduce stages disagree on allreduce.round: {seen}"]
    if not seen:
        return None, {}, ["no Contract stage states allreduce.round"]
    r = next(iter(seen))
    if r not in AR_ROUNDINGS:      # never spliced into source: an unknown / placeholder value is a problem
        return None, seen, [f"the Contract's allreduce.round {r!r} is not one of {AR_ROUNDINGS}"]
    return r, seen, []


def _set_literal(path, const, value):
    """Rewrite the VALUE of ``const``'s one top-level string-literal assignment in ``path`` (quote style and the rest
    of the file kept). Returns the old value; ValueError when there is not exactly one such single-line literal."""
    with open(path) as fh:
        src = fh.read()
    tree = ast.parse(src, filename=path)
    nodes = [n for n in tree.body if isinstance(n, ast.Assign) and len(n.targets) == 1
             and isinstance(n.targets[0], ast.Name) and n.targets[0].id == const]
    if len(nodes) != 1 or not isinstance(nodes[0].value, ast.Constant) or not isinstance(nodes[0].value.value, str) \
            or nodes[0].value.lineno != nodes[0].value.end_lineno:
        raise ValueError(f"{os.path.basename(path)}: {const} is not one top-level single-line string literal")
    v = nodes[0].value
    lines = src.splitlines(True)
    line = lines[v.lineno - 1]
    b = line.encode()
    seg = b[v.col_offset:v.end_col_offset].decode()
    q = seg[-1] if seg and seg[-1] in "'\"" else '"'
    lines[v.lineno - 1] = (b[:v.col_offset].decode() + q + value + q + b[v.end_col_offset:].decode())
    with open(path, "w") as fh:
        fh.write("".join(lines))
    return v.value


def set_ar_round(ks, contract, entry=None):
    """The build's all-reduce rounding as ONE constant driven by the Contract: write the Contract's
    ``allreduce.round`` (``contract_ar_round``) into every ``ar_sites`` constant of ``ks`` whose value differs.
    Returns ``(round, changes [{module, const, old, new}], problems)``; nothing written on a problem (no Contract
    round, disagreeing stages, no all-reduce constant in the kernel, a constant that is not a plain literal)."""
    r, _, probs = contract_ar_round(contract)
    if probs:
        return None, [], probs
    sites = ar_sites(ks, entry)
    if not sites:
        return r, [], [f"kernel_src has no all-reduce rounding constant ({entry}.AR_ROUND, a module AR_ROUND, a "
                       f"rounding=NAME literal) to set from the Contract's allreduce.round {r!r}"]
    users = _user_modules(ks)
    todo = [(m, c, v) for m, c, v in sites if v != r]
    for m, c, _ in todo:      # check every site first: all or nothing
        with open(users[m]) as fh:
            tree = ast.parse(fh.read(), filename=users[m])
        n = [x for x in tree.body if isinstance(x, ast.Assign) and len(x.targets) == 1
             and isinstance(x.targets[0], ast.Name) and x.targets[0].id == c]
        if len(n) != 1 or not isinstance(n[0].value, ast.Constant) or n[0].value.lineno != n[0].value.end_lineno:
            return r, [], [f"{m}.{c} is not one top-level single-line string literal: cannot set it from the Contract"]
    changes = []
    for m, c, v in todo:
        _set_literal(users[m], c, r)
        changes.append({"module": m, "const": c, "old": v, "new": r})
    return r, changes, []


def ar_numerics(ks, contract=None, entry=None):
    """``(numerics, sources, problems)``: ``{"ar_round": r}`` the build was made with -- the Contract stages'
    ``allreduce.round``, the entry module's ``AR_ROUND`` literal and every ``rounding="..."`` keyword literal of the
    kernel's user modules; all must agree (else a problem, no numerics). ``{}`` when none says."""
    seen = {}
    if contract and os.path.isfile(os.path.join(contract, "stages.json")):
        try:
            import contract_stage as CS
            with open(os.path.join(contract, "stages.json")) as fh:
                for s in CS.effective_stages(json.load(fh)):
                    r = (s.get("allreduce") or {}).get("round") if isinstance(s.get("allreduce"), dict) else None
                    if r:
                        seen.setdefault(r, []).append(f"contract {s.get('id')}.allreduce.round")
        except (OSError, ValueError, ImportError):
            pass
    users = _user_modules(ks)
    if entry in users:
        r = literals(users[entry]).get("AR_ROUND")
        if isinstance(r, str):
            seen.setdefault(r, []).append(f"{entry}.AR_ROUND")
    for name, p in users.items():
        try:
            with open(p) as fh:
                src = fh.read()
        except OSError:
            continue
        for m in _ROUNDING_KW.finditer(src):
            seen.setdefault(m.group(1), []).append(f"{name}.py rounding=")
    if len(seen) > 1:
        return {}, seen, [f"the build's all-reduce rounding is ambiguous: {seen}"]
    if not seen:
        return {}, {}, []
    r = next(iter(seen))
    return {"ar_round": r}, {r: sorted(set(seen[r]))}, []


INDEX_ES = {"slot_es": [8], "table_es": [4]}     # caches_spec: int64 slot mappings, int32 block tables


def caches_spec(ks, framework, family, entry, decl, doc, tp_world=None, widths=None, index_es=None,
                require_entry=True):
    """``(spec, problems)``: the ``mk_desc.json`` of a kernel_src built for the cache layouts of a shim's ``CACHES``
    (no decode_attention template; see the module doc): ``decl`` the shim's ``declared``, ``doc`` the build's
    mk_guard.json (its ``tensors`` keyed by the shim's ``TENSOR_KEYS``). No build parameters."""
    caches, keys = decl.get("CACHES"), decl.get("TENSOR_KEYS")
    if not isinstance(caches, dict) or not caches or not isinstance(keys, dict):
        return None, [f"desc shim {framework}/{family} declares no CACHES / TENSOR_KEYS literals"]
    users = _user_modules(ks)
    if not entry or (require_entry and entry not in users):
        return None, [f"entry {entry!r} is not a user module of kernel_src ({sorted(users)})"]
    tensors = (doc or {}).get("tensors") or {}
    problems, sup = [], {}
    ies = dict(INDEX_ES if index_es is None else index_es)
    for role, row in caches.items():
        fmt = row[1] if isinstance(row, (list, tuple)) and len(row) >= 2 else None
        key = keys.get(role)
        t = tensors.get(key) if key else None
        if not isinstance(t, dict):
            problems.append(f"cache role {role}: no mk_guard.json tensor spec {key!r} (the build's layout)")
            continue
        tail, es, bs = t.get("tail_shape"), t.get("elem_bytes"), t.get("block_size")
        if not (isinstance(tail, list) and len(tail) >= 1 and all(isinstance(x, int) for x in tail)) \
                or not isinstance(es, int) or not isinstance(bs, int) or not isinstance(fmt, str):
            problems.append(f"cache role {role} ({key}): tail_shape {tail!r} / elem_bytes {es!r} / block_size {bs!r} "
                            f"/ fmt {fmt!r} not literal")
            continue
        page = es
        for x in tail:
            page *= x
        sup.update({f"cache.{role}.fmt": [fmt], f"cache.{role}.tail_shape": [tail],
                    f"cache.{role}.entries_per_page": [tail[0]], f"cache.{role}.block_size": [bs],
                    f"cache.{role}.elem_bytes": [es]})
        pb = {"min": page}
        if isinstance(t.get("align"), int) and t["align"] > 1:
            pb["multiple_of"] = t["align"]
        sup[f"cache.{role}.page_bytes"] = pb
        for k, allowed in sorted(ies.items()):
            sup[f"index.{role}.{k}"] = list(allowed)
    if problems:
        return None, problems
    if widths:
        sup["width"] = sorted({int(w) for w in widths})
    if tp_world:
        sup["tp_world"] = [int(tp_world)]
    spec = {"schema": DESC_ABI,
            "shim": {"framework": framework, "family": family, "file": shim_rel(framework, family)},
            "entry": entry, "build_params": {}, "supports": sup, "defaults": {},
            "why": ("the kernel addresses every cache through a run-time page byte stride and the metadata through "
                    "run-time pointers: no layout value is a build constant (build_params {}; desc.variant builds "
                    "one instance per key tag of the unchanged source); supports pins the cache formats, record / "
                    "entry geometry and index element sizes the kernel was built for (the build's mk_guard.json "
                    "tensor specs under the shim's TENSOR_KEYS)")}
    return spec, []


def write_caches_desc(ks, framework, family, entry, decl, doc, tp_world=None, widths=None, numerics=None):
    """``caches_spec`` + vendor the shim + write ``ks/mk_desc.json`` (``numerics``: recorded under the spec's
    ``numerics`` key). Returns ``(spec, problems)``; nothing written on a problem."""
    spec, problems = caches_spec(ks, framework, family, entry, decl, doc, tp_world, widths)
    if spec is None:
        return None, problems
    if numerics:
        spec["numerics"] = numerics
    vendor(ks, framework, family)
    with open(os.path.join(ks, DESC_FILE), "w") as fh:
        json.dump(spec, fh, indent=1)
        fh.write("\n")
    return spec, []


def desc_guard(doc, spec, numerics):
    """``doc`` (a V3 ``guard_doc``) plus the desc key, ``numerics`` and the build-param table row strides freed
    (``stride[0] = null``). Returns a new dict; ``doc`` is not changed."""
    out = json.loads(json.dumps(doc))
    shim = spec["shim"]
    out["desc"] = {"abi": DESC_ABI, "spec": DESC_FILE,
                   "shim": {"framework": shim["framework"], "family": shim["family"], "file": shim["file"]}}
    if numerics:
        out["numerics"] = dict(numerics)
    freed = []
    paths = [p for consts in (spec.get("build_params") or {}).values() for p in consts.values()]
    if any(p.startswith("index.") and p.endswith(".table_row_stride") for p in paths):
        for name, t in sorted((out.get("tensors") or {}).items()):
            if isinstance(t, dict) and t.get("role") == "block_table" and isinstance(t.get("stride"), list) \
                    and t["stride"]:
                t["stride"][0] = None
                t["source"] = (t.get("source") or "") + "; stride[0] is a build parameter (mk_desc.json: " \
                    "desc.validate checks the live row stride, desc.variant builds for it)"
                freed.append(name)
    out["desc"]["build_param_dims"] = [f"{n}.stride[0]" for n in freed]
    return out


def write_desc(ks, framework, family, entry, decl=None, tp_world=None, require_entry=True):
    """Vendor the shim into ``ks`` and write ``ks/mk_desc.json``. Returns ``(spec, problems)`` (nothing written on a
    problem). ``require_entry``: as ``desc_spec``."""
    spec, problems = desc_spec(ks, framework, family, entry, decl, tp_world, require_entry=require_entry)
    if spec is None:
        return None, problems
    vendor(ks, framework, family)
    with open(os.path.join(ks, DESC_FILE), "w") as fh:
        json.dump(spec, fh, indent=1)
        fh.write("\n")
    return spec, []


# ---------------------------------------------------------------------------
# DESC_READS against a framework source tree (no import)
# ---------------------------------------------------------------------------

def _module_file(src_root, module):
    base = os.path.join(src_root, *module.split("."))
    for p in (base + ".py", os.path.join(base, "__init__.py")):
        if os.path.isfile(p):
            return p
    return None


def _class_attrs(cls):
    names = set()
    for n in cls.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(n.name)
        elif isinstance(n, ast.Assign):
            names |= {t.id for t in n.targets if isinstance(t, ast.Name)}
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            names.add(n.target.id)
    for n in ast.walk(cls):         # self.<attr> = ... in any method
        targets = n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(n, ast.AnnAssign) else []
        for t in targets:
            if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                names.add(t.attr)
    return names


def _top(tree):
    top = {}
    for n in tree.body:
        if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            top[n.name] = n
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    top[t.id] = n
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            top[n.target.id] = n
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                top[(a.asname or a.name).split(".")[0]] = n
    return top


def _has_attr(top, cls, attr, seen=()):
    """``attr`` on class ``cls`` of the module (its body, ``self.<attr>`` assignments, or a base class defined in
    the same module)."""
    if attr in _class_attrs(cls):
        return True
    for b in cls.bases:
        name = b.id if isinstance(b, ast.Name) else None
        if name and name not in seen and isinstance(top.get(name), ast.ClassDef):
            if _has_attr(top, top[name], attr, seen + (cls.name,)):
                return True
    return False


def resolve_source(reads, src_root):
    """Every ``DESC_READS`` entry missing from the source tree ``src_root`` (the dir holding the top-level package:
    ``<sglang>/python``, a vLLM checkout, a site-packages dir): ``Name`` = a top-level class / function / assignment
    / import of the module; ``Class.attr`` = a method / class-level name / ``self.attr`` assignment of that class or
    of a same-module base. Tuples are alternatives (one must resolve; a trailing None = optional)."""
    missing = []
    trees = {}
    for module, entries in sorted(reads.items()):
        if module not in trees:
            p = _module_file(src_root, module)
            try:
                with open(p) as fh:
                    trees[module] = _top(ast.parse(fh.read(), filename=p)) if p else None
            except (OSError, SyntaxError, TypeError):
                trees[module] = None
        top = trees[module]
        if top is None:
            missing.append(f"{module}: no source file under {src_root}")
            continue
        for e in entries:
            alts = list(e) if isinstance(e, tuple) else [e]
            optional = bool(alts) and alts[-1] is None
            alts = [a for a in alts if a is not None]

            def ok(name):
                parts = name.split("(")[0].split(".")
                node = top.get(parts[0])
                if node is None:
                    return False
                if len(parts) == 1:
                    return True
                return isinstance(node, ast.ClassDef) and len(parts) == 2 and _has_attr(top, node, parts[1])
            if not optional and not any(ok(a) for a in alts):
                missing.append(f"{module}:{' | '.join(alts)}")
    return missing
