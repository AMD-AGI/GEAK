#!/usr/bin/env python3
"""W2: knowledge-table recognition drift -- detection (``table_unresolved``) and run-local re-identification.

    contract_stage.py identify --task T --contract C [--framework-src DIR]

**Detection** (``contract_draft`` calls the helpers here; nothing in this module edits a draft file). A stage
whose recipe asks for a template / table and that ends without a usable one gets an entry

    {"stage", "op", "expected", "candidates", "why", "evidence"}

``expected`` is the table class the recipe asks for (a symbolic ``$..._backend_path`` with ``candidates`` the
tables it may resolve to, ``contract_draft._SYMBOLIC_BACKENDS``; or the one ``<fw>/<table>`` / ``<table>:<op>
native_sources``), ``why`` one of :data:`WHY`:

- ``log``: no recorded backend name at all (no ``meta.regime`` entry, no server.log line: a UT-lite task, or a
  log line the framework demoted below INFO);
- ``alias``: a backend name was recorded but maps to no table (``contract_aliases`` maps), or the mapped table
  file is missing;
- ``tensor``: the table reads weight tensors the Freeze weight index does not hold under the role (a renamed
  tensor: ``candidates`` are same-owner, same-form names ranked by name similarity);
- ``structure``: a structure fact selected the recipe variant whose table does not resolve, while the layer also
  carries the structure of the other variant (``candidates``: the selected and the alternative table);
- ``symbol``: a ``native_sources`` symbol does not occur in its (installed) file (``candidates``: the nearest
  def / class names of that file).

The entries go to ``C/table_unresolved.json`` (written only when there is one), one stderr line
``[contract_draft] TABLE_UNRESOLVED n=<n>: ...`` and the draft's stdout key ``table_unresolved`` (only when
non-empty); the six draft files are never touched by it. An attention table that a recipe pins in ``native``
(template null, e.g. ``attn_sparse_latent``) is not a request, so it is never reported.

**Re-identification** (:func:`identify`): deterministic, CPU-only evidence read from the frozen task (the Freeze
weight index, its ``attrs`` / ``tensor_attrs``) and the framework source (``--framework-src``, else the
installed package; never a version number):

1. MoE backend: the weight index's experts role holds the triton_kernels MXFP4 storage
   (:data:`MOE_STRUCTURE_SIGNATURES`); the candidate tables are the MoE tables whose experts op reads exactly such
   tensors (``deploy_map`` ``_weights``) and whose ``identify`` classes resolve in the framework source
   (capability probe); a trial draft with each candidate keeps those whose MoE template ops resolve without an
   ``out_of_scope`` reason. Exactly one left -> ``moe_raw`` (the token ``contract_aliases`` maps to it); then the
   experts op's log-only fact ``moe_prepare_finalize`` from the framework's INFO line of this contract's own draft
   --check-refs model load (``C/draft_run.err``, :func:`model_load_prepare_finalize`; one distinct name only).
2. Weight tensors: a table tensor suffix absent under its role -> the same-owner, same-form name with the
   unique best name similarity (``requalify.rename_candidates``' ranking without an old task: the table's
   expected suffix is the old name) -> ``weight_suffix {old: new}``.
3. Symbols: a ``native_sources`` name absent from its file -> the same file's def / class with the leading
   underscore stripped / added, else the unique difflib match -> ``symbol {<cited file>: {old: new}}`` (keyed by
   the file the table cites: a rename applies only to entries citing that file, never to the same name in
   another file or table).
4. Structure flips (:data:`STRUCTURE_PROBES`): e.g. ``shared_gate_up_repacked`` read False because the projection
   kept its own block scale, while the index flags the weight B-preshuffled (``tensor_attrs.is_shuffled``; an
   index without that attribute proves nothing) and holds exactly one scale tensor moved onto the shared-expert
   module (``attrs``) -> ``facts_override``. Applied ONLY for a fact the draft itself reported as a ``why:
   structure`` entry (the selected variant's table did not resolve and the alternative's template fills): a
   probe that fires while the selected variant resolves changes nothing (recorded under ``not_applied``).
5. Sparse alias drift (:data:`SPARSE_ALIAS_PROBES`): recorded in the report only (no table, no mapping).

``identify`` writes ONLY ``C/identify_report.json`` (always) and ``C/run_aliases.json`` (when at least one
consumable mapping was found), never anything under ``knowledge/``. When nothing consumable is found, an earlier
identify's ``C/run_aliases.json`` is renamed ``C/run_aliases.json.stale`` (the report's ``stale_run_aliases``): a
later draft must not keep applying a mapping this identify no longer finds.

Model source: the trial drafts read model-source facts (MoE scoring, ``routed_scaling_factor``, ...) from
``$MK_VLLM_SRC`` / ``$MK_SGLANG_SRC`` (contract_draft.collect_facts). With ``--framework-src`` and that variable
unset, identify sets it to the framework root for its own trials, so the capability probe and the trials read
the same tree; a set variable wins (and a different tree is a report problem). ``identify_report.model_source``
records the tree; the re-draft must see the same variable (layer_author exports it with ``framework_src``). A later ``draft`` / ``fit-params`` /
``finish`` reads ``C/run_aliases.json`` only when it exists (fit-params' candidate copies carry every top-level
contract file): ``parse_backends`` takes ``moe_raw`` when the regime / log name no table, ``role_tensor`` and the
MoE ref emitter try the ``weight_suffix`` alternative after the table's own suffix, ``native_sources`` names are
rewritten through ``symbol`` (and ``finish``'s symbol check reads it), and ``facts_override`` replaces the listed
structure facts (only :data:`FACT_OVERRIDE_KEYS`). Without the file every path is byte-identical to before.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import contract_aliases as CA  # noqa: E402

KNOWLEDGE = os.path.join(os.path.dirname(HERE), "knowledge")
SCHEMA = "mk.run_aliases/1"
REPORT_SCHEMA = "mk.identify_report/1"
RUN_ALIASES = "run_aliases.json"
IDENTIFY_REPORT = "identify_report.json"
TABLE_UNRESOLVED = "table_unresolved.json"
WHY = ("alias", "log", "symbol", "tensor", "structure")
# the collect_facts keys a run alias may override (each has a structure probe below that yields it)
FACT_OVERRIDE_KEYS = ("shared_gate_up_repacked", "shared_gate_up_scale")
# the MoE template ops whose stages need a resolved MoE backend table (contract_draft.build_stages)
MOE_TEMPLATE_OPS = ("router_topk", "moe_experts")
# a weight-tensor rename must be at least this similar to the name the table expects (difflib ratio of the leaf)
RENAME_MIN_SIMILARITY = 0.6
SYMBOL_MIN_SIMILARITY = 0.8

# Freeze weight-index structures that identify an MoE weight format by the tensors the experts role holds
# (contract_aliases.MOE_STRUCTURAL_BACKENDS is the model-source precedent). ``weights``: the packed expert
# matrices; ``scales``: their microscaling block scales. triton_kernels keeps both as Tensor objects whose
# ``.storage.data`` Freeze indexes as deep tensors (vLLM quantization/mxfp4.py: ``layer.w13_weight[_triton] =
# w13``, ``quant_config._w1.scale``); the attribute may carry a ``_triton`` suffix (vLLM oracle/mxfp4.py
# ``triton_weight``: ``getattr(layer, f"{name}_triton", getattr(layer, name))``).
MOE_STRUCTURE_SIGNATURES = (
    {"format": "triton_kernels_mxfp4",
     "weights": r"\|(?:w13|w2)_weight(?:_\w+)?\.storage\.data$",
     "scales": r"\|(?:.+\.)?b_mx_scale\.storage\.data$",
     "table_tensor": r"\.storage\.data$"},
)

# Sparse naming drift, recorded only (identify_report ``sparse``): ``knowledge`` names where the workflow cites the
# old name; ``pattern`` is searched in the framework source (every .py under the package); ``expect`` the file
# (relative to the package root) the citation points at.
SPARSE_ALIAS_PROBES = (
    {"framework": "vllm", "name": "wk_weights_proj assignment",
     "pattern": r"\b(?:self|indexer)\.wk_weights_proj\b\s*(?::[^=\n]*)?=(?!=)",
     "expect": "deepseek_v32/attention.py",
     "knowledge": "contract_aliases.WEIGHT_ALIASES['self_attn.index_k_proj'] (self_attn.indexer.wk_weights_proj)"},
    {"framework": "sglang", "name": "attention backend nsa",
     "pattern": r"register_attention_backend\(\s*[\"']nsa[\"']|[\"']nsa[\"']\s*:\s*[\"'](\w+)[\"']",
     "expect": "attention_registry.py",
     "knowledge": "contract_aliases.SGLANG_SPARSE_ATTN_ARGS {'nsa': 'dsa'}; knowledge/backends/sglang/sgl_dsa.json"},
)


# ---------------------------------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------------------------------

def _json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def _under_knowledge(path):
    k = os.path.realpath(KNOWLEDGE)
    p = os.path.realpath(path)
    return p == k or p.startswith(k + os.sep)


def guard_path(path):
    """``path``, refused (SystemExit) when it resolves under knowledge/ (a run never writes the tables)."""
    if _under_knowledge(path):
        raise SystemExit(f"identify refuses to write {path}: it is under {os.path.realpath(KNOWLEDGE)} "
                         f"(run aliases are run-local, C/{RUN_ALIASES})")
    return path


def _write_json(path, obj):
    guard_path(path)
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=2, default=str)
        fh.write("\n")
    os.replace(tmp, path)


def weight_index_sha(task):
    """sha256 of ``<task>/layer_weights/rank0.json`` (the Freeze weight index the aliases were read off; it does not
    change under calibrate, unlike meta.json). None when the file is missing."""
    try:
        with open(os.path.join(task, "layer_weights", "rank0.json"), "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()
    except OSError:
        return None


def entry(stage, op, expected, candidates, why, evidence):
    """One ``table_unresolved`` entry (``why`` in :data:`WHY`)."""
    assert why in WHY, why
    return {"stage": stage, "op": op, "expected": expected, "candidates": list(candidates or []), "why": why,
            "evidence": evidence}


def add_unresolved(report, e):
    """Append ``e`` to ``report['table_unresolved']`` (the key exists only once something is appended), once."""
    lst = report.setdefault("table_unresolved", [])
    if e not in lst:
        lst.append(e)


def summary_line(entries):
    """The draft's one stderr line."""
    return (f"[contract_draft] TABLE_UNRESOLVED n={len(entries)}: "
            + "; ".join(f"{e.get('stage')}:{e.get('op')} ({e.get('why')}, expected {e.get('expected')})"
                        for e in entries)
            + f" -- C/{TABLE_UNRESOLVED}; contract_stage.py identify writes run-local C/{RUN_ALIASES}")


# ---------------------------------------------------------------------------------------------------------------
# run aliases: loading and the consumers' helpers (every helper is the identity when no aliases are loaded)
# ---------------------------------------------------------------------------------------------------------------

def load_run_aliases(contract):
    """``(aliases, problem)`` of ``C/run_aliases.json``: ``(None, None)`` when the file does not exist (the old
    behaviour); ``(None, why)`` when it is not a ``mk.run_aliases/1`` object."""
    path = os.path.join(contract, RUN_ALIASES)
    if not os.path.isfile(path):
        return None, None
    ra = _json(path)
    if not isinstance(ra, dict) or ra.get("schema") != SCHEMA:
        return None, f"{path} is not a {SCHEMA} object (ignored)"
    return ra, None


def check_task(ra, task):
    """None when ``ra`` was identified on this task's weight index, else why it does not apply."""
    want = ra.get("task_weight_index_sha256")
    have = weight_index_sha(task)
    if want and have and want != have:
        return (f"C/{RUN_ALIASES} was identified on another weight index (sha256 {want[:12]} != {have[:12]}): not "
                f"applied; re-run contract_stage.py identify")
    return None


def suffix_alternatives(suffixes, ra):
    """``suffixes`` with every run-alias rename appended right after the suffix it renames (the table's own name
    first: a layer that still holds it resolves exactly as before)."""
    ws = (ra or {}).get("weight_suffix") or {}
    if not ws:
        return list(suffixes)
    out = []
    for s in suffixes:
        out.append(s)
        new = ws.get(s)
        if isinstance(new, str) and new and new not in out:
            out.append(new)
    return out


def _cited_path(cited):
    """The file path of a table citation: ``vllm/...py`` as is; ``"<pkg> <version>:<path>[:<lines>]"`` (an
    ``external`` citation) -> ``<path>``."""
    c = str(cited or "")
    return c.split(":")[1] if ":" in c else c


def symbol_source_matches(key, cited=None, file=None):
    """True when a run-alias symbol map keyed by the citation ``key`` applies to a native_sources entry citing
    ``cited`` (the same citation) or, for an entry without one (written by hand), whose absolute ``file`` ends
    with the cited path."""
    if cited:
        return str(cited) == str(key)
    path = _cited_path(key).strip("/")
    return bool(file and path and os.path.abspath(str(file)).endswith(os.sep + path.replace("/", os.sep)))


def alias_symbol(symbol, ra, cited=None, file=None):
    """``(symbol, applied)``: every name of a native_sources ``symbol`` string the run aliases rename for THIS
    entry's source (``symbol {<cited file>: {old: new}}``, :func:`symbol_source_matches`), rewritten (whole names
    only); ``applied`` ``{old: new}`` of the renames that occurred. A map of another file never applies."""
    sm = (ra or {}).get("symbol") or {}
    applied = {}
    for key, renames in sorted(sm.items()):
        if not isinstance(renames, dict) or not symbol_source_matches(key, cited, file):
            continue
        for old, new in sorted(renames.items()):
            if not isinstance(new, str) or not new:
                continue
            pat = re.compile(rf"(?<![\w]){re.escape(old)}(?!\w)")
            if pat.search(symbol):
                symbol = pat.sub(new, symbol)
                applied[old] = new
    return symbol, applied


def apply_fact_overrides(facts, ra):
    """``facts`` with the run aliases' ``facts_override`` keys (only :data:`FACT_OVERRIDE_KEYS`) replaced; returns
    ``(facts, applied, ignored)``."""
    fo = (ra or {}).get("facts_override") or {}
    applied, ignored = {}, []
    for k, v in sorted(fo.items()):
        if k in FACT_OVERRIDE_KEYS:
            applied[k] = {"was": facts.get(k), "now": v}
            facts[k] = v
        else:
            ignored.append(k)
    return facts, applied, ignored


# ---------------------------------------------------------------------------------------------------------------
# symbols
# ---------------------------------------------------------------------------------------------------------------

def symbol_names(symbol):
    """The names a native_sources ``symbol`` string lists, each by its last dotted part (contract_stage.symbol_in_source)."""
    s = re.sub(r"\([^()]*\)", " ", str(symbol))
    names = [n.strip().strip("()") for n in re.split(r"[,/;]|\s+or\s+|\s+", s) if n.strip().strip("()")]
    return [n.rsplit(".", 1)[-1] for n in names if n]


def missing_symbol_names(symbol, text):
    """The names of ``symbol`` that do not occur in ``text`` ([] when the symbol is found, as
    contract_stage.symbol_in_source decides it)."""
    if symbol in text:
        return []
    names = symbol_names(symbol)
    return [n for n in names if n not in text] if names else [symbol]


_DEF_RE = re.compile(r"^[ \t]*(?:async[ \t]+)?(?:def|class)[ \t]+(\w+)", re.M)


def nearest_defs(name, text):
    """The def / class names of ``text`` closest to ``name``, best first: the name with its leading underscore
    stripped or added (exact), else difflib matches at :data:`SYMBOL_MIN_SIMILARITY`."""
    defs = sorted(set(_DEF_RE.findall(text)))
    exact = [d for d in (name.lstrip("_"), "_" + name) if d != name and d in defs]
    if exact:
        return exact
    return difflib.get_close_matches(name, defs, n=3, cutoff=SYMBOL_MIN_SIMILARITY)


def symbol_entry(stage, table_op, src_entry, text):
    """A ``why: symbol`` entry for one resolved native_sources entry whose symbol is not in its file, else None."""
    miss = missing_symbol_names(src_entry.get("symbol") or "", text)
    if not miss:
        return None
    cands = {m: nearest_defs(m, text) for m in miss}
    return entry(stage, table_op.split(":", 1)[-1], f"{table_op} native_sources",
                 sorted({c for v in cands.values() for c in v}), "symbol",
                 {"file": src_entry.get("file"), "symbol": src_entry.get("symbol"), "missing": miss,
                  "nearest": cands, "cited": src_entry.get("cited")})


# ---------------------------------------------------------------------------------------------------------------
# weight tensors
# ---------------------------------------------------------------------------------------------------------------

def _names(facts):
    return sorted(set(facts.get("weight_index") or {}) | set(facts.get("all_names") or []))


def _split_suffix(suffix):
    """``w13_weight.storage.data`` -> (``w13_weight``, ``.storage.data``)."""
    leaf, dot, tail = str(suffix).partition(".")
    return leaf, (dot + tail) if dot else ""


def tensor_candidates(facts, role, suffix, exclude=()):
    """Rename candidates of the table tensor ``<role>`` + ``suffix`` the weight index does not hold: names under
    the role (contract_aliases.weight_hits) of the same form (a ``mod|attr`` deep tensor or a ``mod.leaf`` dotted
    one) and the same tail after the leaf (``.storage.data``), whose leaf is one identifier, not in ``exclude`` (the
    tensors the table's other suffixes already name). Best first by leaf similarity (difflib, as
    requalify.rename_candidates ranks); each row ``{path, leaf, similarity, spec, own_param}`` where ``own_param``
    is the role's dotted parameter named like the expected leaf with the same [shape, dtype, stride] (a sibling the
    framework keeps under the old name: evidence, not a requirement)."""
    leaf, tail = _split_suffix(suffix)
    index = facts.get("weight_index") or {}
    rows = []
    for n in CA.weight_hits(role, _names(facts)):
        if n in exclude:
            continue
        sep = "|" if "|" in n else "."
        rest = n.split("|", 1)[1] if sep == "|" else n.rsplit(".", 1)[1] if not tail else None
        if rest is None or (tail and not rest.endswith(tail)):
            continue
        l2 = rest[: len(rest) - len(tail)] if tail else rest
        if not l2 or "." in l2 or l2 == leaf:
            continue
        base = n.split("|", 1)[0] if sep == "|" else n.rsplit(".", 1)[0]
        own = f"{base}.{leaf}"
        spec = index.get(n)
        rows.append({"path": n, "leaf": l2, "similarity": round(difflib.SequenceMatcher(None, leaf, l2).ratio(), 4),
                     "spec": spec, "own_param": own if own in index and spec is not None
                     and list(index.get(own) or []) == list(spec) else None})
    rows.sort(key=lambda r: (-r["similarity"], r["path"]))
    return rows


def best_rename(rows):
    """The unique best candidate (similarity >= :data:`RENAME_MIN_SIMILARITY`, strictly above the next), else None."""
    if not rows or rows[0]["similarity"] < RENAME_MIN_SIMILARITY:
        return None
    if len(rows) > 1 and rows[1]["similarity"] >= rows[0]["similarity"]:
        return None
    return rows[0]


# ---------------------------------------------------------------------------------------------------------------
# structure probes
# ---------------------------------------------------------------------------------------------------------------

def _attrs_names(facts):
    """Index names that are neither params, buffers nor deep tensors (the weight index's ``attrs``)."""
    have = set(facts.get("all_names") or [])
    return sorted(n for n in (facts.get("weight_index") or {}) if n not in have and "|" not in n)


def probe_shared_gate_up(facts):
    """``(override, evidence)`` when ``shared_gate_up_repacked`` was read False only because the projection kept
    its own block scale, while the index also shows the repack: the weight flagged B-preshuffled
    (``tensor_attrs.is_shuffled[<weight>] is True``: an index without that attribute, or without the weight in it,
    proves nothing -> None) and exactly one scale tensor directly on the shared-expert module among the ``attrs``
    (the repack's copy of the scale). Else None."""
    if facts.get("shared_gate_up_repacked") is not False:
        return None
    names = facts.get("all_names") or []
    gu = CA.resolve_weight("mlp.shared_experts.gate_up_proj", names)
    if not gu:
        return None
    gu_mod = gu[:-7] if gu.endswith(".weight") else gu
    parent = gu_mod.rsplit(".", 1)[0] if "." in gu_mod else None
    if not parent:
        return None
    moved = [n for n in _attrs_names(facts) if n.startswith(parent + ".") and "." not in n[len(parent) + 1:]
             and "scale" in n[len(parent) + 1:]]
    shuffled = ((facts.get("tensor_attrs") or {}).get("is_shuffled") or {})
    flag = shuffled.get(gu) if isinstance(shuffled, dict) else None
    if len(moved) != 1 or flag is not True:
        return None
    index = facts.get("weight_index") or {}
    own = next((f"{gu_mod}.{s}" for s in ("weight_scale_inv", "weight_scale") if f"{gu_mod}.{s}" in index), None)
    return ({"shared_gate_up_repacked": True, "shared_gate_up_scale": moved[0]},
            {"weight": gu, "is_shuffled": flag, "moved_scale": moved[0], "moved_scale_spec": index.get(moved[0]),
             "own_scale": own, "own_scale_spec": index.get(own) if own else None,
             "same_spec": bool(own) and list(index.get(own) or []) == list(index.get(moved[0]) or []),
             "rule": "weight B-preshuffled and its block scale copied onto the shared-expert module (weight index "
                     "attrs), while the projection also keeps its own scale parameter"})


# fact key -> probe(facts) -> (override dict, evidence) | None
STRUCTURE_PROBES = {"shared_gate_up_repacked": probe_shared_gate_up}


def when_keys(when):
    """The fact keys of a recipe ``when`` (``"!k"`` -> ``k``)."""
    ws = when if isinstance(when, list) else [when] if when else []
    return [w[1:] if isinstance(w, str) and w.startswith("!") else w for w in ws if isinstance(w, str)]


def moe_structure(facts):
    """``{format, weights, scales}`` of the first :data:`MOE_STRUCTURE_SIGNATURES` whose weights and scales the
    experts role holds in the weight index, else None."""
    under = CA.weight_hits("mlp.experts", _names(facts))
    for sig in MOE_STRUCTURE_SIGNATURES:
        w = [n for n in under if re.search(sig["weights"], n)]
        s = [n for n in under if re.search(sig["scales"], n)]
        if w and s:
            return {"format": sig["format"], "weights": w, "scales": s, "table_tensor": sig["table_tensor"]}
    return None


# ---------------------------------------------------------------------------------------------------------------
# framework source (capability probes: a class / name exists, never a version number)
# ---------------------------------------------------------------------------------------------------------------

MODEL_LOAD_LOGS = ("draft_run.err",)   # C/ files holding the draft's own --check-refs model load (layer_author.js)
_PF_RE = re.compile(r"Using\s+(\w*PrepareAndFinalize\w*)")


def model_load_prepare_finalize(contract):
    """``(name, evidence)`` of the modular MoE prepare / finalize class the framework logged (INFO, still on vLLM
    0.34: ``Using MoEPrepareAndFinalizeNoDPEPModular``) while THIS contract's draft --check-refs loaded the model
    (``C/draft_run.err``): the same image, task and model load the Contract checks. Exactly one distinct name ->
    that name; several -> ``(None, {"ambiguous": [...]})`` (never guessed); no log / no line -> ``(None, None)``."""
    for name in MODEL_LOAD_LOGS:
        path = os.path.join(contract, name)
        if not os.path.isfile(path):
            continue
        hits = []
        with open(path, errors="ignore") as fh:
            for i, ln in enumerate(fh, 1):
                m = _PF_RE.search(ln)
                if m:
                    hits.append((i, m.group(1), ln.strip()[-240:]))
        names = sorted({h[1] for h in hits})
        if len(names) == 1:
            return names[0], {"file": path, "lines": [h[0] for h in hits][:8], "line": hits[0][2],
                              "rule": "the framework's own INFO line of this contract's draft --check-refs model load"}
        if len(names) > 1:
            return None, {"file": path, "ambiguous": names}
    return None, None


def framework_root(framework, framework_src=None):
    """``(root, how)``: the directory that holds the ``<framework>`` package -- from ``framework_src`` (the package
    dir itself, a checkout holding it, or a checkout's ``python/`` dir), else the installed package's parent;
    ``(None, why)`` when there is none (the capability probes then cannot run: nothing is identified by them)."""
    if framework_src:
        src = os.path.abspath(framework_src)
        if os.path.basename(src) == framework and os.path.isfile(os.path.join(src, "__init__.py")):
            return os.path.dirname(src), f"--framework-src {framework_src}"
        for cand in (src, os.path.join(src, "python")):
            if os.path.isfile(os.path.join(cand, framework, "__init__.py")):
                return cand, f"--framework-src {framework_src}"
        return None, f"--framework-src {framework_src} holds no {framework} package"
    import importlib.util as U
    try:
        spec = U.find_spec(framework)
    except (ImportError, ValueError):
        spec = None
    if spec is not None and spec.submodule_search_locations:
        return os.path.dirname(list(spec.submodule_search_locations)[0]), "installed package"
    return None, f"{framework} is not installed and no --framework-src was given"


_CLASS_RE = re.compile(r"\b((?:vllm|sglang|aiter)(?:\.\w+)+)\.([A-Z]\w*)\b")


def identify_classes(table):
    """Dotted ``module.Class`` names a backend table's ``identify`` block cites."""
    out = []
    for v in (table.get("identify") or {}).values():
        for m in _CLASS_RE.finditer(str(v)):
            if (m.group(1), m.group(2)) not in out:
                out.append((m.group(1), m.group(2)))
    return out


def class_in_source(root, module, cls):
    """(found, file): ``class <cls>`` defined in ``<root>/<module as path>.py`` (or its package ``__init__``)."""
    rel = module.replace(".", os.sep)
    for f in (os.path.join(root, rel + ".py"), os.path.join(root, rel, "__init__.py")):
        if os.path.isfile(f):
            with open(f, errors="replace") as fh:
                return bool(re.search(rf"^[ \t]*class[ \t]+{re.escape(cls)}\b", fh.read(), re.M)), f
    return False, None


def _py_files(pkg_dir):
    for d, dirs, files in os.walk(pkg_dir):
        dirs[:] = sorted(x for x in dirs if not x.startswith((".", "__pycache__")))
        for f in sorted(files):
            if f.endswith(".py"):
                yield os.path.join(d, f)


def sparse_alias_records(framework, root):
    """Record-only sparse naming drift (:data:`SPARSE_ALIAS_PROBES`) found in the framework source."""
    out = {}
    if not root:
        return out
    pkg = os.path.join(root, framework)
    probes = [p for p in SPARSE_ALIAS_PROBES if p["framework"] == framework]
    if not probes or not os.path.isdir(pkg):
        return out
    hits = {p["name"]: [] for p in probes}
    pats = [(p, re.compile(p["pattern"])) for p in probes]
    for f in _py_files(pkg):
        try:
            with open(f, errors="replace") as fh:
                text = fh.read()
        except OSError:
            continue
        for p, rx in pats:
            for m in rx.finditer(text):
                line = text.count("\n", 0, m.start()) + 1
                hits[p["name"]].append({"file": os.path.relpath(f, pkg), "line": line, "text": m.group(0)[:120],
                                        "maps_to": next((g for g in m.groups() if g), None) if m.groups() else None})
    for p in probes:
        h = hits[p["name"]]
        out[p["name"]] = {"found": h[:20], "at_expected_file": any(x["file"].endswith(p["expect"]) for x in h),
                          "expected_file": p["expect"], "knowledge": p["knowledge"], "record_only": True}
    return out


# ---------------------------------------------------------------------------------------------------------------
# identify
# ---------------------------------------------------------------------------------------------------------------

def _raw_for_table(table):
    """The backend token contract_aliases maps to ``table``: one with a knowledge table (the recipes' native_fallback)
    first, then an upper-case log token, then any."""
    keys = sorted(k for k, v in CA.MOE_BACKEND_TO_TABLE.items() if v == table)
    for pick in (lambda k: k in CA.MOE_BACKEND_TO_KNOWLEDGE_TABLE, lambda k: k.isupper(), lambda k: True):
        hit = [k for k in keys if pick(k)]
        if hit:
            return hit[0]
    return None


def _moe_rules(dmap, table):
    return ((dmap.get("tables") or {}).get(table) or {}).get("moe_experts") or {}


def _tensor_specs(rules):
    """[(role, [suffix alternatives])] a deploy_map op reads as weight tensors: its ``_weights`` list and every
    non-optional shape / stride rule (the specs contract_draft._absent_weight_tensors checks)."""
    import contract_draft as CD
    wl = rules.get("_weights") or {}
    out = [(wl.get("role", ""), list(alts)) for alts in wl.get("tensors") or []]
    out += [(r.get("role", ""), list(r.get("tensor") or ["weight"])) for n, r in rules.items()
            if not n.startswith("_") and isinstance(r, dict) and r.get("from") in CD._TENSOR_RULES
            and not r.get("optional") and not r.get("name_fact")]
    return out


def _resolve_role(role, tmpl_roles):
    return tmpl_roles.get(role[1:], "") if str(role).startswith("$") else role


def _suffix_renames(CD, facts, specs, tmpl_roles, ra_ws, evidence):
    """Fill ``ra_ws`` {old suffix: new} for the specs whose tensors are absent under their role; ``evidence``
    gets the ranking per suffix. Conflicting renames of one suffix are dropped (and recorded)."""
    for role, alts in specs:
        role = _resolve_role(role, tmpl_roles)
        if not role or not CA.has_weight(role, _names(facts)) or CD.role_tensor(facts, role, alts) is not None:
            continue
        old = alts[0]
        if old in ra_ws or old in evidence:
            continue
        have = {CD.role_tensor(facts, role, a2) for r2, a2 in specs if _resolve_role(r2, tmpl_roles) == role}
        rows = tensor_candidates(facts, role, old, exclude={h for h in have if h})
        best = best_rename(rows)
        evidence[old] = {"role": role, "candidates": rows[:5], "picked": best["path"] if best else None,
                         "why": None if best else "no unique candidate at the similarity floor"}
        if best:
            new = best["path"].split("|", 1)[1] if "|" in best["path"] else best["path"].rsplit(".", 1)[1]
            ra_ws[old] = new


def _trial(CD, task, framework, aliases):
    facts = CD.collect_facts(task, run_aliases=aliases) if framework in (None, "", "vllm") else \
        CD.collect_facts(task, framework=framework, run_aliases=aliases)
    stages, _checks, report = CD.build_stages(facts)
    return facts, stages, report


def _moe_verdict(stages, report):
    """Per MoE template stage: template backend / resolve_ok / out_of_scope / missing (the trial draft's)."""
    out = {}
    for s in stages:
        t = s.get("template") or {}
        rn = [n for n in report.get("resolve_notes") or [] if n.get("stage") == s.get("id")]
        ops = {t.get("op")} | {n.get("op") for n in rn}
        if not ops & set(MOE_TEMPLATE_OPS):
            continue
        out[s["id"]] = {"backend": t.get("backend"), "resolve_ok": t.get("resolve_ok"),
                        "out_of_scope": sorted({x for n in rn for x in (n.get("out_of_scope") or [])}),
                        "missing": sorted({str(x) for n in rn for x in (n.get("missing") or [])})}
    return out


# the environment variable contract_draft.collect_facts reads the model source tree from, per framework
MODEL_SRC_ENV = {"vllm": "MK_VLLM_SRC", "sglang": "MK_SGLANG_SRC"}


def model_source(fw, root, framework_src):
    """``(record, set_env)``: the tree the trial drafts read the model-source facts from. With ``--framework-src``
    (a framework ``root`` found) and :data:`MODEL_SRC_ENV` unset, ``set_env`` ``{var: root}`` makes the trials read
    the probed tree; a set variable wins (a different tree than ``root`` is a ``problem``)."""
    import backend_table as BT
    var = MODEL_SRC_ENV.get(fw)
    have = os.environ.get(var) if var else None
    rec = {"env": var, "path": have, "how": f"${var}" if have else None, "problem": None}
    if var and not have and framework_src and root:
        rec.update(path=root, how=f"--framework-src (${var} unset: set to the framework root for the trials; "
                                  f"the re-draft needs {var}={root})")
        return rec, {var: root}
    if var and have and framework_src and root and os.path.realpath(have) != os.path.realpath(root):
        rec["problem"] = (f"${var}={have} is not the --framework-src root {root}: the trial drafts read the model "
                          f"source from ${var}, the capability probe from --framework-src")
    if not have:
        rec.update(path=BT.SRC_DEFAULT if fw == "vllm" else BT.src_for(fw), how="the workflow default "
                   "(backend_table.SRC_DEFAULT / SGLANG_SRC_DEFAULT): no usable --framework-src and no " + str(var))
    return rec, {}


def identify(task, contract, framework_src=None, framework=None):
    """Re-identify what the draft could not map (module docstring). Writes ``C/identify_report.json`` and, when a
    consumable mapping was found, ``C/run_aliases.json`` (else an earlier one is renamed ``*.stale``); returns
    the report. The trial drafts read the model source as :func:`model_source` says (the environment is restored
    afterwards)."""
    import frameworks as FW
    task, contract = os.path.abspath(task), os.path.abspath(contract)
    guard_path(contract)
    os.makedirs(contract, exist_ok=True)
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    fw = FW.get(framework or FW.name_of(meta)).name
    root, root_how = framework_root(fw, framework_src)
    msrc, set_env = model_source(fw, root, framework_src)
    saved = {k: os.environ.get(k) for k in set_env}
    os.environ.update(set_env)
    try:
        return _identify(task, contract, fw, meta, root, root_how, msrc)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _identify(task, contract, fw, meta, root, root_how, msrc):
    import backend_table as BT
    import contract_draft as CD
    facts, stages, report = _trial(CD, task, fw, None)
    detected = list(report.get("table_unresolved") or [])
    recipe_stages = {s["id"]: s for s in stages}
    dmap = CD.load_deploy_map()
    rep = {"schema": REPORT_SCHEMA, "task": task, "contract": contract, "framework": fw,
           "framework_root": root, "framework_root_how": root_how,
           "input_table_unresolved": _json(os.path.join(contract, TABLE_UNRESOLVED)),
           "detected": detected, "moe": None, "weight_suffix": {}, "symbol": {}, "facts_override": {},
           "model_source": msrc, "sparse": {}, "run_aliases": None, "stale_run_aliases": None,
           "problems": [msrc["problem"]] if msrc.get("problem") else []}
    ra = {"schema": SCHEMA, "note": ("run-local re-identification (contract_stage.py identify); read by draft / "
                                     "fit-params / finish of THIS contract only; knowledge/ is never edited"),
          "task": task, "task_weight_index_sha256": weight_index_sha(task),
          "framework": {k: (meta.get("framework") or {}).get(k) for k in ("name", "version", "image_digest")},
          "framework_root": root, "model_source": msrc.get("path"), "evidence": {}}
    ws, ws_ev = {}, {}

    # 2 (first: the MoE candidates are judged with the renames): tensor drift of every stage the draft reported
    for e in detected:
        if e.get("why") != "tensor":
            continue
        be = str(e.get("expected") or "").split("/", 1)[-1]
        st = recipe_stages.get(e.get("stage")) or {}
        tmpl = st.get("template") or {}
        roles = {k: v for k, v in tmpl.items() if isinstance(v, str)}
        roles.update((e.get("evidence") or {}).get("roles") or {})
        _suffix_renames(CD, facts, _tensor_specs(((dmap.get("tables") or {}).get(be) or {}).get(e.get("op")) or {}),
                        roles, ws, ws_ev)

    # 1 MoE backend: structure -> candidate tables -> capability probe -> trial resolve
    moe_unres = [e for e in detected if e.get("expected") == "$moe_backend_path"]
    if moe_unres:
        struct = moe_structure(facts)
        moe = {"structure": struct, "candidates": {}, "picked": None}
        if struct is None:
            moe["why"] = "the experts role holds no known MoE weight-format structure (MOE_STRUCTURE_SIGNATURES)"
        else:
            for table in sorted(set(CA.MOE_BACKEND_TO_TABLE.values())):
                if not CA.table_exists(fw, table, CD.TABLES_ROOT):
                    continue
                rules = _moe_rules(dmap, table)
                wl = (rules.get("_weights") or {}).get("tensors") or []
                if not wl or not all(any(re.search(struct["table_tensor"], a) for a in alts) for alts in wl):
                    continue
                row = {"raw": _raw_for_table(table)}
                cand_ws, cand_ev = dict(ws), {}
                _suffix_renames(CD, facts, _tensor_specs(rules), {"experts": "mlp.experts"}, cand_ws, cand_ev)
                row["weight_suffix"] = {k: v for k, v in cand_ws.items() if k not in ws}
                row["weight_suffix_evidence"] = cand_ev
                names = [CD.role_tensor(facts, "mlp.experts", suffix_alternatives(alts, {"weight_suffix": cand_ws}))
                         for alts in wl]
                row["tensors"] = names
                if not all(names):
                    row["verdict"] = "the experts op's tensors do not all resolve under the role"
                    moe["candidates"][table] = row
                    continue
                try:
                    table_doc = BT.load(table, fw)
                except Exception as ex:  # a table that cannot be read is not a candidate
                    row["verdict"] = f"table unreadable: {ex}"
                    moe["candidates"][table] = row
                    continue
                classes = identify_classes(table_doc)
                probe = [{"class": f"{m}.{c}", "found": class_in_source(root, m, c)[0] if root else None,
                          "file": class_in_source(root, m, c)[1] if root else None} for m, c in classes]
                row["capability"] = probe
                if not root or not probe or not all(p["found"] for p in probe):
                    row["verdict"] = ("no framework source to probe" if not root else
                                      "identify classes not all defined in the framework source")
                    moe["candidates"][table] = row
                    continue
                _f, t_stages, t_report = _trial(CD, task, fw, {"moe_raw": row["raw"], "weight_suffix": cand_ws})
                row["trial"] = _moe_verdict(t_stages, t_report)
                bad = {s: v for s, v in row["trial"].items() if v["backend"] is None or v["out_of_scope"]}
                row["verdict"] = ("eligible" if row["trial"] and not bad else
                                  f"trial draft: {sorted(bad) or 'no MoE template stage'} dropped or out of scope")
                moe["candidates"][table] = row
            ok = [t for t, r in moe["candidates"].items() if r.get("verdict") == "eligible"]
            if len(ok) == 1:
                t = ok[0]
                moe["picked"] = {"table": t, "raw": moe["candidates"][t]["raw"]}
                ra["moe_raw"] = moe["candidates"][t]["raw"]
                ws.update(moe["candidates"][t]["weight_suffix"])
                ws_ev.update(moe["candidates"][t]["weight_suffix_evidence"])
                pf, pf_ev = model_load_prepare_finalize(contract)
                moe["prepare_finalize"] = {"name": pf, "evidence": pf_ev}
                if pf:      # the experts op's log-only fact (moe_prepare_finalize), from this run's model load
                    ra["moe_prepare_finalize"] = pf
                    ra["evidence"]["moe_prepare_finalize"] = pf_ev
                ra["evidence"]["moe_raw"] = {
                    "rule": "Freeze weight-index structure + identify classes in the framework source + the only "
                            "candidate whose MoE template ops resolve without out_of_scope",
                    "structure": struct["format"], "weights": struct["weights"], "scales": struct["scales"],
                    "capability": moe["candidates"][t]["capability"], "eligible": ok,
                    "rejected": {k: v.get("verdict") for k, v in moe["candidates"].items() if k != t}}
            else:
                moe["why"] = f"{len(ok)} eligible candidate tables {ok}: not identified (never guessed)"
        rep["moe"] = moe

    if ws:
        ra["weight_suffix"] = dict(sorted(ws.items()))
        ra["evidence"]["weight_suffix"] = {k: ws_ev.get(k) for k in sorted(ws)}
    rep["weight_suffix"] = {"map": dict(sorted(ws.items())), "evidence": ws_ev}

    # 3 symbols: every native_sources entry of the draft's stages, files resolved against the framework root
    roots = CD.source_roots()
    if root:
        roots = dict(roots, **{fw: os.path.join(root, fw)})
    sym, sym_ev, seen = {}, {}, set()
    for s in stages:
        recipe = s.get("id")
        rs = (report.get("ref_specs") or {}).get(recipe) or {}
        for be, op in rs.get("native") or []:
            try:
                fw_t, be_t = CD._table_key(be, fw)
                srcs = BT.native_sources(BT.load(be_t, fw_t), op)
            except Exception:
                continue
            for e in srcs:
                got, _why = CD.native_source_entry(e, roots)
                if got is None or (got["file"], got["symbol"]) in seen:
                    continue
                seen.add((got["file"], got["symbol"]))
                with open(got["file"], errors="replace") as fh:
                    text = fh.read()
                se = symbol_entry(recipe, f"{fw_t}/{be_t}:{op}", got, text)
                if se is None:
                    continue
                if se not in detected:
                    detected.append(se)
                cited = got.get("cited") or got["file"]
                for m, near in (se["evidence"]["nearest"] or {}).items():
                    if len(near) == 1:
                        sym.setdefault(cited, {})[m] = near[0]
                    sym_ev.setdefault(cited, {})[m] = {"file": got["file"], "nearest": near,
                                                       "table": f"{fw_t}/{be_t}:{op}",
                                                       "picked": near[0] if len(near) == 1 else None}
    sym = {k: dict(sorted(v.items())) for k, v in sorted(sym.items())}
    if sym:
        ra["symbol"] = sym
        ra["evidence"]["symbol"] = sym_ev
    rep["symbol"] = {"map": sym, "evidence": sym_ev}

    # 4 structure flips: only for a fact the draft reported (why structure: the selected variant's table does
    # not resolve and the alternative's template fills, contract_draft._template_unresolved)
    reported = {(e.get("evidence") or {}).get("fact"): e for e in detected if e.get("why") == "structure"}
    fo, fo_ev, fo_skip = {}, {}, {}
    for key, probe in sorted(STRUCTURE_PROBES.items()):
        got = probe(facts)
        if not got:
            continue
        if key not in reported:
            fo_skip[key] = {"probe": got[1], "why": "the draft reported no why: structure entry for this fact (the "
                                                    "selected variant resolved, or the alternative does not fill)"}
            continue
        fo.update(got[0])
        fo_ev[key] = dict(got[1], stage=reported[key].get("stage"),
                          alternative=(reported[key].get("evidence") or {}).get("alternative"))
    if fo:
        ra["facts_override"] = fo
        ra["evidence"]["facts_override"] = fo_ev
    rep["facts_override"] = {"map": fo, "evidence": fo_ev, "not_applied": fo_skip}

    # 5 sparse alias drift (record only)
    rep["sparse"] = sparse_alias_records(fw, root)

    consumable = any(ra.get(k) for k in ("moe_raw", "weight_suffix", "symbol", "facts_override"))
    if consumable:
        ra["sparse"] = rep["sparse"]
        _write_json(os.path.join(contract, RUN_ALIASES), ra)
        rep["run_aliases"] = os.path.join(contract, RUN_ALIASES)
        # what the draft still could not map with the aliases (the next draft reports it the same way)
        _f, _s, after = _trial(CD, task, fw, ra)
        rep["unresolved_after"] = list(after.get("table_unresolved") or [])
    else:
        rep["unresolved_after"] = detected
        old = os.path.join(contract, RUN_ALIASES)
        if os.path.isfile(old):
            # an earlier identify's mapping this one no longer finds: a later draft must not keep applying it
            stale = guard_path(old + ".stale")
            os.replace(old, stale)
            rep["stale_run_aliases"] = stale
    _write_json(os.path.join(contract, IDENTIFY_REPORT), rep)
    return rep


def brief(rep):
    """The CLI summary of an identify report."""
    ra = _json(rep["run_aliases"]) if rep.get("run_aliases") else None
    return {"ok": True, "run_aliases": rep.get("run_aliases"),
            "identify_report": os.path.join(rep["contract"], IDENTIFY_REPORT),
            "detected": len(rep.get("detected") or []),
            "moe_raw": (ra or {}).get("moe_raw"), "weight_suffix": (ra or {}).get("weight_suffix") or {},
            "symbol": (ra or {}).get("symbol") or {}, "facts_override": (ra or {}).get("facts_override") or {},
            "unresolved_after": [{k: e.get(k) for k in ("stage", "op", "why", "expected")}
                                 for e in rep.get("unresolved_after") or []],
            "stale_run_aliases": rep.get("stale_run_aliases"),
            "model_source": {k: (rep.get("model_source") or {}).get(k) for k in ("env", "path")},
            "problems": rep.get("problems") or []}
