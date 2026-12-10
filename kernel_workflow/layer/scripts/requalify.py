#!/usr/bin/env python3
"""requalify (fw_port D, DESIGN.md §4): an installed layer kernel + a task refrozen on a new framework image.

  requalify.py precheck --old-kernel-src K --old-task OT --new-task NT [--old-contract C] [--out J]
  requalify.py contract-copy --old-contract C --contract D
  requalify.py seed --new-task NT --old-kernel-src K --workspace WS [--force]
  requalify.py classify --gate G [--evidence E] [--agent-class C] [--out J]

precheck (CPU, seconds; never writes K, OT, NT or C) compares what the old kernel was built against with the new task:
  framework  OT vs NT ``meta.framework`` (name, version, commit, src_commit, image_digest, packages);
  layout     the KV tensor specs ``fuse_gate.guard_doc`` derives for OT and NT (with C, and from facts/kv.json alone):
             role / dtype / tail_shape / stride / min_stride0 / block_size / kv_split; SGLang's req_to_token row
             stride (facts/sglang_capture.json ``extra.req_to_token_stride``) old vs new and vs C's
             ``template.deploy.block_table_stride``. Without fuse_gate: a facts/kv.json structural comparison;
  weights    every layer weight path K's python sources name as a string literal (a key of OT's
             ``layer_weights/rank0.json``) plus C's ``stages.json`` ``weights``: present in NT's rank0.json or not;
             for a missing one, rename candidates among NT's new keys (same owner path, same shape / dtype / stride);
  bind       meta ``candidate_bind`` / ``target_callable`` / layer class / layer_kind / tp, old vs new, and the bind
             target present in K (``candidate_bind.file`` defines class ``impl_attr``; else repair_needed);
  probe      NT/probe/probe.json verdict when present.
  Prints ``{schema: mk.requalify_precheck/1, ok, framework, layout, weights, bind, probe, verdict, reasons}``;
  verdict = requalify (only the framework stamp moved) | repair_needed (weights / layout moved: the Contract or the
  kernel needs a repair) | refuse (another layer / framework / bind target, or the probe blocks). ok false = inputs
  missing; never raises. Exit 0 on ok.

contract-copy copies C into D (``cp -a`` semantics; C and D must not overlap) unless D/stages.json exists (then D is
kept when its stage ids equal C's, else refused), and moves C's run verdicts
(ref_check.json, calibration.json, finish.json) into D/requalify_old/: check-refs / calibrate / finish run again on the
new task under the unchanged rules.

seed turns WS, a ``fuse_gate prepare --direct`` workspace of NT, into the requalify seed: WS/kernel_src becomes K's
files except ``mk_guard.json`` (prepare's: NT's framework stamp), ``mk_runtime/`` (prepare's: the current shared
runtime) and ``mk_kv_layout.json`` (prepare's: from the repaired Contract, the layout mk_guard.json records; the guard
refuses every call when the two disagree), committed in WS's git as ``requalify seed from <K tree sha>``. W1: when
prepare wrote mk_guard.json in desc mode (mk.desc/1) and K has no mk_desc.json, the kept mk_guard.json is put back to
its V3 form (``non_desc_guard``; ``guard_desc_dropped``) and prepare's mk_desc.json / mk_shims/ go with the other files
K lacks: an old kernel is requalified as the V3 kernel it is; K WITH mk_desc.json while prepare wrote no desc key (the
shim's VERSIONS does not cover NT's framework version: prepare.json desc.skipped) is a ``warnings`` entry and
``desc_uncovered`` (the seeded kernel refuses every guarded call). A KV layout
the old kernel was built against that differs from prepare's is a ``warnings`` entry (``kv_layout.diffs``): the
kernel's addressing is what a repair turn changes. Without WS it prints the prepare command. Refuses a WS with commits
or edits after prepare unless --force. Prints ``{ok, workspace, seed_commit, old_tree_sha, kept, overlaid, removed,
kv_layout, warnings, guard, problems}``.

classify (W6) names the class of the failure a repair round is left with, from the round's gate JSON G (its category,
problems, guard refusals), the repair turn's own failure_class C and its numerics evidence E (schema
mk.requalify_numerics/1: the new native source read, the captured native outputs, the old kernel's and the candidate
orders / roundings with their bit-exact counts, verdict matched | not_matched, the kernel change). failure_class
``numerics`` (gate error_accumulation, or a value-mismatch category + C numerics + valid E) carries the recommendation
"regenerate from scratch" when no repair round matches native; a structural gate class (weights / layout / guard /
compile ...) always comes first. Prints ``{schema: mk.requalify_classify/1, gate_class, agent_class, evidence,
failure_class, recommendation, reasons}``.

Stdlib at import; fuse_gate is loaded on use. Records, refuses or routes only: no tolerance, case or verdict here.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import importlib
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PRECHECK_SCHEMA = "mk.requalify_precheck/1"
STAMP_KEYS = ("name", "version", "commit", "src_commit", "image_digest")
WEIGHT_SECTIONS = ("params", "buffers", "attrs", "deep")
SPEC_FIELDS = ("role", "dtype", "elem_bytes", "tail_shape", "stride", "min_stride0", "page_stride", "block_size",
               "tokens_per_entry", "dim")
KV_FACT_FIELDS = ("page_shape", "page_dtype", "block_size", "tokens_per_entry", "value_format", "kv_cache_dtype")
# prepare derives all three from the NEW task + the (repaired) Contract; the guard refuses every call when
# mk_kv_layout.json and mk_guard.json kv_layout_record disagree, so they are never mixed with the old kernel's
KEEP = ("mk_guard.json", "mk_runtime", "mk_kv_layout.json")
KV_LAYOUT_FILE = "mk_kv_layout.json"
KV_RECORD_KEYS = ("kv_strides", "v_strides", "block_size", "kv_fmt")   # mk_runtime.guard KV_RECORD_KEYS
OLD_VERDICTS = ("ref_check.json", "calibration.json", "finish.json")
SKIP_DIRS = {"__pycache__", "mk_runtime", ".git"}


def _json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def _fuse_gate():
    """fuse_gate of this scripts dir (None when it cannot be imported here)."""
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    try:
        return importlib.import_module("fuse_gate")
    except Exception:  # noqa: BLE001 -- the caller falls back and says so
        return None


# ---------------------------------------------------------------------------
# framework stamp
# ---------------------------------------------------------------------------

def stamp(meta):
    fw = (meta or {}).get("framework") or {}
    if not isinstance(fw, dict):
        fw = {"name": fw}
    out = {k: fw.get(k) for k in STAMP_KEYS}
    out["packages"] = fw.get("packages") if isinstance(fw.get("packages"), dict) else {}
    return out


def framework_diff(old_meta, new_meta):
    o, n = stamp(old_meta), stamp(new_meta)
    diffs = [{"key": k, "old": o[k], "new": n[k]} for k in STAMP_KEYS if o[k] != n[k]]
    for p in sorted(set(o["packages"]) | set(n["packages"])):
        a, b = o["packages"].get(p), n["packages"].get(p)
        if a != b:
            diffs.append({"key": f"packages.{p}", "old": a, "new": b})
    return {"same": not diffs, "old": {k: o[k] for k in STAMP_KEYS}, "new": {k: n[k] for k in STAMP_KEYS},
            "diffs": diffs}


# ---------------------------------------------------------------------------
# layout
# ---------------------------------------------------------------------------

def _spec_diffs(old, new, source):
    """Per tensor / field differences of two mk_guard docs (``tensors`` + ``kv_split``)."""
    out = []
    ot, nt = (old or {}).get("tensors") or {}, (new or {}).get("tensors") or {}
    for name in sorted(set(ot) | set(nt)):
        a, b = ot.get(name), nt.get(name)
        if a is None or b is None:
            out.append({"source": source, "tensor": name, "field": "present", "old": a is not None, "new": b is not None})
            continue
        for f in SPEC_FIELDS:
            if a.get(f) != b.get(f):
                out.append({"source": source, "tensor": name, "field": f, "old": a.get(f), "new": b.get(f)})
    if bool((old or {}).get("kv_split")) != bool((new or {}).get("kv_split")):
        out.append({"source": source, "tensor": "*", "field": "kv_split", "old": (old or {}).get("kv_split"),
                    "new": (new or {}).get("kv_split")})
    return out


def _kv_facts_diffs(old_task, new_task):
    """facts/kv.json caches compared by path (the fallback without fuse_gate)."""
    def caches(t):
        doc = _json(os.path.join(t, "facts", "kv.json"), {}) or {}
        return {str(c.get("path") or c.get("key")): c for c in doc.get("caches") or [] if isinstance(c, dict)}
    o, n = caches(old_task), caches(new_task)
    out = []
    for name in sorted(set(o) | set(n)):
        a, b = o.get(name), n.get(name)
        if a is None or b is None:
            out.append({"source": "facts/kv.json", "tensor": name, "field": "present", "old": a is not None,
                        "new": b is not None})
            continue
        for f in KV_FACT_FIELDS:
            if a.get(f) != b.get(f):
                out.append({"source": "facts/kv.json", "tensor": name, "field": f, "old": a.get(f), "new": b.get(f)})
    return out


def _r2t_stride(task):
    ex = (_json(os.path.join(task, "facts", "sglang_capture.json"), {}) or {}).get("extra") or {}
    v = ex.get("req_to_token_stride")
    return int(v) if isinstance(v, int) else None


def _contract_bt_stride(doc):
    """The block-table / req_to_token row stride a guard doc took from the Contract's template.deploy."""
    for name in ("req_to_token", "block_table"):
        t = ((doc or {}).get("tensors") or {}).get(name)
        if isinstance(t, dict) and "contract" in str(t.get("source")) and isinstance(t.get("stride"), list):
            return name, t["stride"][0]
    return None, None


def layout_diff(old_task, new_task, contract=None):
    notes, diffs, method = [], [], "guard_doc"
    FG = _fuse_gate()
    docs = {}
    if FG is None:
        method = "facts_kv"
        notes.append("fuse_gate could not be imported here: facts/kv.json structural comparison only (no Contract "
                     "layout, no guard_doc tensor specs)")
        diffs += _kv_facts_diffs(old_task, new_task)
    else:
        pairs = [("facts", None)] + ([("contract", contract)] if contract else [])
        for label, c in pairs:
            try:
                docs[label] = (FG.guard_doc(old_task, c), FG.guard_doc(new_task, c))
            except Exception as e:  # noqa: BLE001 -- recorded, then the facts fallback
                notes.append(f"guard_doc ({label}) failed: {type(e).__name__}: {e}")
        if "facts" not in docs:
            method = "facts_kv"
            diffs += _kv_facts_diffs(old_task, new_task)
        for label, (a, b) in docs.items():
            diffs += _spec_diffs(a, b, f"guard_doc {'with the old Contract' if label == 'contract' else 'facts/kv.json'}")
        if not contract:
            notes.append("no old Contract: tensor specs from facts/kv.json only (the Contract's kv_write layout and "
                         "template.deploy strides not compared)")
    ro, rn = _r2t_stride(old_task), _r2t_stride(new_task)
    extra = {"req_to_token_stride": {"old": ro, "new": rn}}
    if ro != rn and (ro is not None or rn is not None):
        diffs.append({"source": "facts/sglang_capture.json extra.req_to_token_stride", "tensor": "req_to_token",
                      "field": "stride[0]", "old": ro, "new": rn})
    if "contract" in docs:
        name, bts = _contract_bt_stride(docs["contract"][1])
        extra["contract_block_table_stride"] = bts
        engine = rn if name == "req_to_token" else None
        if bts is not None and engine is not None and bts != engine:
            diffs.append({"source": "old Contract template.deploy.block_table_stride vs the new engine",
                          "tensor": name, "field": "stride[0]", "old": bts, "new": engine})
    return {"same": not diffs, "method": method, "diffs": diffs, "extra": extra, "notes": notes}


# ---------------------------------------------------------------------------
# weights
# ---------------------------------------------------------------------------

def weight_index(task):
    """``{path: spec or None}`` of a task's layer_weights/rank0.json (params, buffers, attrs, deep, aliases -> the
    target's spec, tensor_attrs paths), plus the section of each path. None when the file is missing."""
    doc = _json(os.path.join(task, "layer_weights", "rank0.json"))
    if not isinstance(doc, dict):
        return None, None
    spec, sec = {}, {}
    for s in WEIGHT_SECTIONS:
        for k, v in (doc.get(s) or {}).items():
            spec[k], sec[k] = v, s
    for k, v in (doc.get("aliases") or {}).items():
        if k not in spec:
            spec[k], sec[k] = spec.get(v), "aliases"
    for attrs in (doc.get("tensor_attrs") or {}).values():
        for k in (attrs or {}) if isinstance(attrs, dict) else ():
            if k not in spec:
                spec[k], sec[k] = None, "tensor_attrs"
    return spec, sec


def _literals(path):
    """(string, line) of every string literal of a python file (regex fallback on a syntax error)."""
    try:
        with open(path, errors="replace") as fh:
            text = fh.read()
    except OSError:
        return []
    try:
        return [(n.value, n.lineno) for n in ast.walk(ast.parse(text))
                if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    except (SyntaxError, ValueError):
        return [(m.group(2), text.count("\n", 0, m.start()) + 1) for m in re.finditer(r"(['\"])([^'\"\n]+)\1", text)]


def kernel_weight_refs(kernel_src, known):
    """``{path: [file:line, ...]}``: string literals of K's python files (mk_runtime/ excluded) that are keys of
    ``known`` (the OLD task's weight index)."""
    out = {}
    for d, dirs, files in os.walk(kernel_src):
        dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS)
        for f in sorted(files):
            if not f.endswith(".py"):
                continue
            p = os.path.join(d, f)
            for s, line in _literals(p):
                if s in known:
                    out.setdefault(s, []).append(f"{os.path.relpath(p, kernel_src)}:{line}")
    return out


def contract_weight_refs(contract):
    doc = _json(os.path.join(contract, "stages.json"), {}) if contract else {}
    out = {}
    for s in (doc or {}).get("stages") or []:
        for w in s.get("weights") or [] if isinstance(s, dict) else []:
            if isinstance(w, str) and w:
                out.setdefault(w, []).append(f"stages.json {s.get('id')}.weights")
    return out


def _split(path):
    """(owner, leaf, suffix, form): ``mod|attr.chain`` -> (mod, attr, .chain, deep); ``a.b.c`` -> (a.b, c, '', dotted)."""
    if "|" in path:
        mod, rest = path.split("|", 1)
        leaf, _, tail = rest.partition(".")
        return mod, leaf, ("." + tail) if tail else "", "deep"
    owner, _, leaf = path.rpartition(".")
    return owner, leaf, "", "dotted"


def rename_candidates(path, old_spec, new_index, old_index):
    """New-task keys that may be ``path`` renamed: not an old key, same owner path, same [shape, dtype, stride] when
    both are known. Best first: same form (deep / dotted) and suffix, then name similarity."""
    owner, leaf, suffix, form = _split(path)
    rows = []
    for k, sp in new_index.items():
        if k in old_index:
            continue
        o2, l2, s2, f2 = _split(k)
        if o2 != owner:
            continue
        if old_spec is not None and sp is not None and list(sp) != list(old_spec):
            continue
        score = (int(f2 == form and s2 == suffix), int(old_spec is not None and sp is not None),
                 round(difflib.SequenceMatcher(None, leaf, l2).ratio(), 4))
        rows.append({"path": k, "same_form": bool(score[0]), "spec_match": bool(score[1]), "similarity": score[2],
                     "spec": sp, "_k": score})
    rows.sort(key=lambda r: (r["_k"], r["path"]), reverse=True)
    for r in rows:
        r.pop("_k")
    return rows


def weights_check(kernel_src, old_task, new_task, contract=None):
    res = {"read": {}, "missing": [], "renames": {}, "rename_details": {}, "notes": []}
    old_index, old_sec = weight_index(old_task)
    new_index, new_sec = weight_index(new_task)
    checked = True
    if old_index is None:
        res["notes"].append(f"{old_task}/layer_weights/rank0.json missing: the kernel's literals cannot be matched "
                            f"(kernel weight paths not checked; the Contract's are)")
        old_index, old_sec = {}, {}
        checked = False
    if new_index is None:
        res["notes"].append(f"{new_task}/layer_weights/rank0.json missing: weight presence not checked")
        return res, False
    refs = kernel_weight_refs(kernel_src, old_index) if os.path.isdir(kernel_src) else {}
    for k, v in contract_weight_refs(contract).items():
        refs.setdefault(k, []).extend(v)
    for p in sorted(refs):
        present = p in new_index
        res["read"][p] = {"where": refs[p], "old_section": old_sec.get(p), "new_section": new_sec.get(p),
                          "present": present}
        if present:
            continue
        res["missing"].append(p)
        cands = rename_candidates(p, old_index.get(p), new_index, old_index)
        res["renames"][p] = [c["path"] for c in cands]
        res["rename_details"][p] = {"old_spec": old_index.get(p), "candidates": cands}
    return res, checked


# ---------------------------------------------------------------------------
# bind / probe
# ---------------------------------------------------------------------------

def bind_diff(old_meta, new_meta, old_task, new_task):
    def layer_class(t):
        return (_json(os.path.join(t, "layer_weights", "rank0.json"), {}) or {}).get("layer_class")
    items = {
        "candidate_bind": ((old_meta or {}).get("candidate_bind"), (new_meta or {}).get("candidate_bind")),
        "target_callable": ((old_meta or {}).get("target_callable"), (new_meta or {}).get("target_callable")),
        "layer_class": (layer_class(old_task), layer_class(new_task)),
        "layer_kind": ((old_meta or {}).get("layer_kind"), (new_meta or {}).get("layer_kind")),
        "tp": ((old_meta or {}).get("tp"), (new_meta or {}).get("tp")),
    }
    # a layer class no rank0.json records (one index missing) is unknown, not changed: weights_check reports that
    unknown = [k for k in ("layer_class",) if None in items[k]]
    diffs = [{"key": k, "old": a, "new": b} for k, (a, b) in items.items() if a != b and k not in unknown]
    return {"same": not diffs, "diffs": diffs, "unknown": unknown, "new": {k: b for k, (_, b) in items.items()}}


def adapter_check(kernel_src, bind):
    """Does K provide the bind target the gate loads: ``candidate_bind.file`` (``kernel_src/...``) exists in K and
    defines class ``impl_attr`` (the check fuse_gate's shape step makes)."""
    bind = bind if isinstance(bind, dict) else {}
    f, attr = str(bind.get("file") or ""), str(bind.get("impl_attr") or "")
    res = {"file": f, "impl_attr": attr, "exists": False, "defines": False, "problem": None}
    if not f or not attr:
        res["problem"] = "the new task's meta.candidate_bind has no file / impl_attr"
        return res
    rel = f[len("kernel_src/"):] if f.startswith("kernel_src/") else f
    path = os.path.join(kernel_src, rel)
    res["path"] = path
    res["exists"] = os.path.isfile(path)
    if not res["exists"]:
        res["problem"] = f"the old kernel_src has no {rel} (candidate_bind.file {f})"
        return res
    try:
        with open(path, errors="replace") as fh:
            tree = ast.parse(fh.read())
    except (OSError, SyntaxError, ValueError) as e:
        res["problem"] = f"{rel} does not parse: {type(e).__name__}: {e}"
        return res
    res["defines"] = any(isinstance(n, ast.ClassDef) and n.name == attr for n in ast.walk(tree))
    if not res["defines"]:
        res["problem"] = f"{rel} defines no class {attr} (candidate_bind.impl_attr)"
    return res


def probe_status(new_task):
    p = os.path.join(new_task, "probe", "probe.json")
    doc = _json(p)
    if not isinstance(doc, dict):
        return {"present": False, "path": p}
    v = doc.get("verdict") or {}
    return {"present": True, "path": p, "level": doc.get("level"), "status": v.get("status"),
            "missing": list(v.get("missing") or [])[:20], "unknown_interfaces": list(v.get("unknown_interfaces") or [])[:20],
            "hazards": list(v.get("hazards") or [])[:20]}


# ---------------------------------------------------------------------------
# precheck
# ---------------------------------------------------------------------------

def precheck(kernel_src, old_task, new_task, contract=None):
    kernel_src, old_task, new_task = (os.path.abspath(p) for p in (kernel_src, old_task, new_task))
    contract = os.path.abspath(contract) if contract else None
    res = {"schema": PRECHECK_SCHEMA, "ok": False, "old_kernel_src": kernel_src, "old_task": old_task,
           "new_task": new_task, "old_contract": contract, "framework": None, "layout": None,
           "weights": None, "bind": None, "probe": None, "verdict": "refuse", "reasons": [], "problems": []}
    try:
        for what, p in (("old kernel_src", kernel_src), ("old task", old_task), ("new task", new_task)):
            if not os.path.isdir(p):
                res["problems"].append(f"{what} {p} is not a directory")
        if contract and not os.path.isfile(os.path.join(contract, "stages.json")):
            res["problems"].append(f"old Contract {contract}/stages.json missing")
        om, nm = (_json(os.path.join(t, "meta.json")) for t in (old_task, new_task))
        if os.path.isdir(old_task) and not isinstance(om, dict):
            res["problems"].append(f"{old_task}/meta.json missing or not JSON")
        if os.path.isdir(new_task) and not isinstance(nm, dict):
            res["problems"].append(f"{new_task}/meta.json missing or not JSON")
        if res["problems"]:
            res["reasons"] = list(res["problems"])
            return res
        res["framework"] = framework_diff(om, nm)
        res["layout"] = layout_diff(old_task, new_task, contract)
        w, checked = weights_check(kernel_src, old_task, new_task, contract)
        res["weights"] = w
        res["bind"] = bind_diff(om, nm, old_task, new_task)
        res["bind"]["adapter"] = adapter_check(kernel_src, nm.get("candidate_bind"))
        res["probe"] = probe_status(new_task)
        res["ok"] = True
        res["verdict"], res["reasons"] = verdict(res, checked)
    except Exception as e:  # noqa: BLE001 -- ok false, never a traceback to the caller
        res["ok"] = False
        res["verdict"] = "refuse"
        res["problems"].append(f"precheck failed: {type(e).__name__}: {e}")
        res["reasons"] = list(res["problems"])
    return res


def verdict(res, weights_checked=True):
    refuse, repair, info = [], [], []
    fw, lay, w, b, pr = res["framework"], res["layout"], res["weights"], res["bind"], res["probe"]
    names = {d["key"]: d for d in fw["diffs"]}
    if "name" in names:
        refuse.append(f"framework changed: {names['name']['old']} -> {names['name']['new']}")
    elif not fw["same"]:
        info.append("framework stamp moved: " + ", ".join(f"{d['key']} {d['old']} -> {d['new']}"
                                                         for d in fw["diffs"] if not d["key"].startswith("packages."))
                    + (" (+ packages)" if any(d["key"].startswith("packages.") for d in fw["diffs"]) else ""))
    for d in b["diffs"]:
        refuse.append(f"{d['key']} changed: {d['old']} -> {d['new']}")
    ad = b.get("adapter") or {}
    if ad.get("problem"):
        # no bind in the new task: not a layer task; else the old kernel lacks the target (a repair turn can add it)
        (refuse if not (ad.get("file") and ad.get("impl_attr")) else repair).append(f"bind target: {ad['problem']}")
    if pr.get("present") and pr.get("status") == "block":
        refuse.append(f"the new task's probe blocks ({pr.get('path')}): the harness does not match the framework "
                      f"(framework_port first)")
    if not weights_checked:
        repair.append("weight paths not checked: " + ("; ".join(w.get("notes") or [])
                                                      or "a layer_weights/rank0.json is missing"))
    for p in w.get("missing") or []:
        c = w["renames"].get(p) or []
        repair.append(f"weight path {p} is not in the new task" + (f" (rename candidates: {', '.join(c[:3])})" if c
                                                                   else " (no rename candidate)"))
    for d in lay["diffs"]:
        repair.append(f"layout: {d['tensor']} {d['field']} {d['old']} -> {d['new']} ({d['source']})")
    if refuse:
        return "refuse", refuse + repair + info
    if repair:
        return "repair_needed", repair + info
    return "requalify", info or ["nothing moved but the framework stamp"]


# ---------------------------------------------------------------------------
# contract-copy
# ---------------------------------------------------------------------------

def _stage_ids(contract):
    doc = _json(os.path.join(contract, "stages.json"), {}) or {}
    return [s.get("id") for s in doc.get("stages") or [] if isinstance(s, dict)]


def contract_copy(old_contract, contract):
    """Copy C into D unless D/stages.json exists. A kept D (a resumed requalify) must carry C's stage ids in C's order
    (the old kernel has one stage_<id> per stage): another Contract there is refused, never silently used."""
    old_contract, contract = os.path.abspath(old_contract), os.path.abspath(contract)
    res = {"ok": False, "old_contract": old_contract, "contract": contract, "copied": False, "kept": False,
           "moved": [], "problems": []}
    if (contract == old_contract or contract.startswith(old_contract + os.sep)
            or old_contract.startswith(contract + os.sep)):
        res["problems"].append(f"the destination {contract} and the old Contract {old_contract} overlap: the old "
                               f"Contract is read only, requalify works on a copy in the new eval dir")
        return res
    if not os.path.isfile(os.path.join(old_contract, "stages.json")):
        res["problems"].append(f"{old_contract}/stages.json missing: not a Contract dir")
        return res
    if os.path.isfile(os.path.join(contract, "stages.json")):
        old_ids, ids = _stage_ids(old_contract), _stage_ids(contract)
        res["stage_ids"] = ids
        if ids != old_ids:
            res["problems"].append(f"{contract}/stages.json exists with stage ids {ids}, the old Contract has {old_ids}: "
                                   f"not a copy of the old Contract (retire it: fresh_contract=true)")
            return res
        res.update(ok=True, kept=True, skipped=f"{contract}/stages.json exists with the old Contract's stage ids: "
                                               f"the Contract there (a resumed requalify) is kept, not re-copied")
        return res
    os.makedirs(contract, exist_ok=True)
    p = subprocess.run(["cp", "-a", old_contract + "/.", contract + "/"], capture_output=True, text=True)
    if p.returncode != 0:
        res["problems"].append(f"cp -a failed: {(p.stdout + p.stderr).strip()[-800:]}")
        return res
    keep = os.path.join(contract, "requalify_old")
    for f in OLD_VERDICTS:
        src = os.path.join(contract, f)
        if os.path.isfile(src):
            os.makedirs(keep, exist_ok=True)
            os.replace(src, os.path.join(keep, f))
            res["moved"].append(f)
    res.update(ok=True, copied=True)
    return res


# ---------------------------------------------------------------------------
# seed
# ---------------------------------------------------------------------------

def _git(ws, *args):
    return subprocess.run(["git", "-C", ws, "-c", "user.name=requalify", "-c", "user.email=requalify@localhost",
                           "-c", "commit.gpgsign=false", *args], capture_output=True, text=True)


def _prepare_cmd(new_task, ws):
    meta = _json(os.path.join(new_task, "meta.json"), {}) or {}
    kind = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(meta.get("layer_kind") or "<kind>"))
    ev = os.path.dirname(os.path.dirname(new_task))
    return (f"python3 {os.path.join(HERE, 'fuse_gate.py')} prepare --task {new_task} --out {os.path.dirname(ws)} "
            f"--force --direct --contract {os.path.join(ev, 'contracts', kind)} "
            f"--stage-root {os.path.join(ev, 'stage_tasks', kind)}")


def _rm(path):
    if os.path.isdir(path) and not os.path.islink(path):
        shutil.rmtree(path)
    else:
        os.remove(path)


def kv_layout_diff(old_doc, new_doc):
    """KV_RECORD_KEYS of the old kernel's mk_kv_layout.json vs prepare's (from the new task's Contract): the layout the
    old kernel was built against vs the one the guard and the candidate legs now use."""
    if not isinstance(old_doc, dict):
        return {"old_present": False, "same": None, "diffs": [],
                "note": "the old kernel_src has no mk_kv_layout.json (built before R5): it addresses the KV cache the "
                        "way the task's replay hands it; prepare's file now gives the candidate legs the Contract's "
                        "layout"}
    new_doc = new_doc if isinstance(new_doc, dict) else {}
    diffs = []
    for k in KV_RECORD_KEYS:
        a, b = old_doc.get(k), new_doc.get(k)
        if a == b:
            continue
        if isinstance(a, dict) and isinstance(b, dict):
            diffs += [{"key": f"{k}.{f}", "old": a.get(f), "new": b.get(f)} for f in sorted(set(a) | set(b))
                      if a.get(f) != b.get(f)]
        else:
            diffs.append({"key": k, "old": a, "new": b})
    return {"old_present": True, "same": not diffs, "diffs": diffs}


DESC_FILE = "mk_desc.json"      # W1 (== desc_shims.DESC_FILE): a desc kernel's build spec


def non_desc_guard(FG, ws, contract):
    """W1: prepare wrote WS/kernel_src/mk_guard.json in desc mode (``desc`` / ``numerics`` keys, build-param dims
    null: fuse_gate.write_desc) but the old kernel_src has no mk_desc.json -- its adapter predates mk.desc/1, so the
    seed keeps the V3 (stamp) form prepare would have written without desc. Regenerated with ``fuse_gate.guard_doc``
    of WS against prepare's Contract (what prepare's write_guard did, before write_desc) when re-applying the desc
    additions to it gives back the kept file exactly; else the desc additions are undone on the kept file (``desc`` /
    ``numerics`` dropped, each ``build_param_dims`` stride restored from the regenerated doc). Call it before the
    overlay (WS/kernel_src is still prepare's). Returns None when the kept file has no ``desc`` (nothing written),
    else ``{how, build_param_dims}``."""
    gpath = os.path.join(ws, "kernel_src", "mk_guard.json")
    doc = _json(gpath)
    if not isinstance(doc, dict) or "desc" not in doc:
        return None
    ks = os.path.dirname(gpath)
    regen = FG.guard_doc(ws, contract, ks)
    dims = list((doc.get("desc") or {}).get("build_param_dims") or []) if isinstance(doc.get("desc"), dict) else []
    spec = _json(os.path.join(ks, DESC_FILE))
    DS = FG._here("desc_shims")
    if isinstance(spec, dict) and isinstance(spec.get("shim"), dict) and \
            DS.desc_guard(regen, spec, doc.get("numerics")) == doc:
        new, how = regen, "regenerated"
    else:
        new, how = {k: v for k, v in doc.items() if k not in ("desc", "numerics")}, "stripped"
        for d in dims:
            name = d.split(".stride[", 1)[0]
            t, r = (new.get("tensors") or {}).get(name), (regen.get("tensors") or {}).get(name)
            if isinstance(t, dict) and isinstance(r, dict):
                new["tensors"][name] = r
    FG.SS._write_json(gpath, new)
    return {"how": how, "build_param_dims": dims}


def seed(new_task, kernel_src, ws, force=False):
    new_task, kernel_src, ws = (os.path.abspath(p) for p in (new_task, kernel_src, ws))
    res = {"ok": False, "workspace": ws, "new_task": new_task, "old_kernel_src": kernel_src, "seed_commit": None,
           "old_tree_sha": None, "kept": [], "overlaid": [], "removed": [], "kv_layout": None, "warnings": [],
           "problems": []}
    if not os.path.isdir(kernel_src):
        res["problems"].append(f"old kernel_src {kernel_src} is not a directory")
        return res
    for a, b in ((ws, kernel_src), (ws, new_task), (kernel_src, ws)):
        if a == b or a.startswith(b + os.sep):
            res["problems"].append(f"{a} lies inside {b}: the workspace, the old kernel_src and the new task must be apart")
            return res
    if not os.path.isdir(ws):
        res["prepare_command"] = _prepare_cmd(new_task, ws)
        res["problems"].append(f"{ws} does not exist: run fuse_gate prepare --direct on the new task first: "
                               f"{res['prepare_command']}")
        return res
    prep = _json(os.path.join(os.path.dirname(ws), "prepare.json"), {}) or {}
    if not (prep.get("ok") and prep.get("direct") and os.path.abspath(str(prep.get("workspace") or "")) == ws
            and os.path.abspath(str(prep.get("task_dir") or "")) == new_task and prep.get("commit")):
        res["prepare_command"] = _prepare_cmd(new_task, ws)
        res["problems"].append(f"{ws} is not a fuse_gate prepare --direct workspace of {new_task} "
                               f"({os.path.dirname(ws)}/prepare.json: ok / direct / workspace / task_dir / commit)")
        return res
    head = _git(ws, "rev-parse", "HEAD").stdout.strip()
    dirty = _git(ws, "status", "--porcelain").stdout.strip()
    if (head != prep["commit"] or dirty) and not force:
        res["problems"].append(f"{ws} moved since prepare (HEAD {head[:12]} vs prepare {str(prep['commit'])[:12]}"
                               f"{', uncommitted changes' if dirty else ''}): pass --force to seed it anyway")
        return res
    FG = _fuse_gate()
    if FG is None:
        res["problems"].append("fuse_gate could not be imported (tree_sha / guard record)")
        return res
    ks = os.path.join(ws, "kernel_src")
    for k in KEEP:
        if not os.path.exists(os.path.join(ks, k)):
            res["problems"].append(f"kernel_src/{k} missing in the workspace: prepare writes it (run prepare again)")
    if res["problems"]:
        return res
    res["old_tree_sha"] = FG.tree_sha(kernel_src)
    kvd = res["kv_layout"] = kv_layout_diff(_json(os.path.join(kernel_src, KV_LAYOUT_FILE)),
                                            _json(os.path.join(ks, KV_LAYOUT_FILE)))
    if kvd["old_present"] and not kvd["same"]:
        res["warnings"].append(
            "kv_layout: the Contract's KV layout moved since the old kernel was built ("
            + ", ".join(f"{d['key']} {d['old']} -> {d['new']}" for d in kvd["diffs"][:8])
            + f"): {KV_LAYOUT_FILE} and mk_guard.json are prepare's (the new layout); the old kernel's addressing "
              f"must follow it (a repair turn), never the other way round")
    elif not kvd["old_present"]:
        res["warnings"].append(f"kv_layout: {kvd['note']}")
    if not os.path.isfile(os.path.join(kernel_src, DESC_FILE)):
        nd = non_desc_guard(FG, ws, prep.get("contract"))
        if nd is not None:          # W1: prepare's desc mode is not the old kernel's (its adapter predates mk.desc/1)
            res["guard_desc_dropped"] = nd
    elif "desc" not in (_json(os.path.join(ks, "mk_guard.json")) or {}):
        why = (prep.get("desc") or {}).get("skipped") if isinstance(prep.get("desc"), dict) else None
        res["desc_uncovered"] = why or "prepare wrote mk_guard.json without desc"
        res["warnings"].append(           # W1 review: fails closed anyway, but only at the GPU legs -- say it here
            f"desc: the old kernel is a desc kernel ({DESC_FILE}) but prepare wrote mk_guard.json without a desc key "
            f"({res['desc_uncovered']}): every guarded call of the seeded kernel refuses ('has no desc key') until "
            f"the shim's VERSIONS covers the task's framework version (docs/desc.md 'Adding a framework version')")
    for name in sorted(os.listdir(ks)):
        if name in KEEP:
            res["kept"].append(name)
        elif not os.path.lexists(os.path.join(kernel_src, name)):
            res["removed"].append(name)
            _rm(os.path.join(ks, name))
    for name in sorted(os.listdir(kernel_src)):
        if name in KEEP or name in SKIP_DIRS or name.endswith(".pyc"):
            continue
        src, dst = os.path.join(kernel_src, name), os.path.join(ks, name)
        if os.path.lexists(dst):
            _rm(dst)
        if os.path.isdir(src) and not os.path.islink(src):
            shutil.copytree(src, dst, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        else:
            shutil.copy2(src, dst, follow_symlinks=False)
        res["overlaid"].append(name)
    if FG.tree_sha(kernel_src) != res["old_tree_sha"]:
        res["problems"].append("the old kernel_src changed while it was copied")
        return res
    meta = _json(os.path.join(new_task, "meta.json"), {}) or {}
    bind = dict(meta.get("candidate_bind") or {"file": "kernel_src/mk_adapter.py"})
    try:
        res["guard"], res["guard_warnings"] = FG.guard_record(ws, bind)
    except Exception as e:  # noqa: BLE001 -- record only
        res["guard"], res["guard_warnings"] = None, [f"guard record failed: {type(e).__name__}: {e}"]
    _git(ws, "add", "-A")
    c = _git(ws, "commit", "-q", "--allow-empty", "-m", f"requalify seed from {res['old_tree_sha']}")
    if c.returncode != 0:
        res["problems"].append(f"git commit failed: {(c.stdout + c.stderr).strip()[-800:]}")
        return res
    res["seed_commit"] = _git(ws, "rev-parse", "HEAD").stdout.strip()
    res["kernel_src_sha"] = FG.tree_sha(ks)
    res["ok"] = True
    return res


# ---------------------------------------------------------------------------
# classify (W6): what kind of failure is left after a repair turn
# ---------------------------------------------------------------------------
CLASSIFY_SCHEMA = "mk.requalify_classify/1"
NUMERICS_SCHEMA = "mk.requalify_numerics/1"
RECOMMEND_REGENERATE = "regenerate from scratch"
# gate categories whose failure is a value mismatch of a kernel that builds, runs and is admitted by the guard: a
# changed native numerics path is one possible cause (others: a race, a kernel bug, a layout the precheck cannot see)
VALUE_CATEGORIES = ("handoff_race", "state_write", "stage_numerics")
# a gate category that already names changed numerics (every stage within tol, the chain grows past the layer tol)
NUMERICS_CATEGORIES = ("error_accumulation",)
STRUCTURAL = {"compile": "compile", "oracle": "compile", "resources": "resources", "hang": "hang",
              "probe_ports": "probe_ports", "census": "census", "hollow": "hollow"}
_WEIGHT_RX = re.compile(r"the layer has no |no layer tensor|weight path|has no attribute|KeyError|layer_weights", re.I)
_LAYOUT_RX = re.compile(r"\blayout\b|kv_layout|stride|block_size|kv_fmt|desc:", re.I)
AGENT_CLASSES = ("numerics", "weights", "layout", "harness", "kernel", "guard", "other")


def _gate_text(gate):
    parts = []
    for k in ("problems", "feedback"):
        parts += [str(x) for x in (gate.get(k) or [])]
    for x in (((gate.get("guard") or {}).get("runtime")) or []):
        if isinstance(x, dict) and x.get("admitted") is False:
            parts += [str(p) for p in (x.get("problems") or [])]
    return "\n".join(parts)


def gate_class(gate):
    """(class, reasons) of a fuse_gate check JSON. Records only: the gate's verdict and category are never changed."""
    if not isinstance(gate, dict):
        return "unknown", ["no gate JSON"]
    refused = [x for x in (((gate.get("guard") or {}).get("runtime")) or []) if isinstance(x, dict)
               and x.get("admitted") is False]
    # a PASS where any rank's guard refused is not a pass (the layer ran native there; layer_author's guard_refused)
    if gate.get("ok") is True and not refused:
        return "pass", []
    nv = gate.get("no_verdict") is True or any(str(p).startswith("no_verdict:") for p in (gate.get("problems") or []))
    if nv:
        return "no_verdict", ["the gate never judged the kernel (GPU lock / IPC fault)"]
    cat = str(gate.get("category") or "")
    text = _gate_text(gate)
    if cat == "guard_refused" or refused:
        if _LAYOUT_RX.search(text):
            return "layout", [f"the guard refused a call on a KV layout check (category {cat or 'none'})"]
        if _WEIGHT_RX.search(text):
            return "weights", [f"the guard refused a call on a weight check (category {cat or 'none'})"]
        return "guard", [f"the guard refused {len(refused)} call(s) (category {cat or 'none'})"]
    if cat in STRUCTURAL:
        if STRUCTURAL[cat] == "compile" and _WEIGHT_RX.search(text):
            return "weights", [f"category {cat}: a layer weight path the kernel reads is missing"]
        return STRUCTURAL[cat], [f"category {cat}"]
    if cat in NUMERICS_CATEGORIES:
        return "numerics", [f"category {cat}: every stage within its tol, the chain grows past the layer tol "
                            "(the numerics path differs from the deployed one)"]
    if cat in VALUE_CATEGORIES:
        return "numerics_suspect", [f"category {cat}: a value mismatch of a kernel that builds, runs and is admitted; "
                                    "changed native numerics is one candidate cause, the evidence decides"]
    return "other", [f"category {cat or 'none'}"]


def _int(v):
    return isinstance(v, int) and not isinstance(v, bool)


CAPTURED_EXPANSION_CAP = 4096      # brace-expanded patterns per captured.path (a typo must not hang classify)


def _split_top(spec):
    """``spec`` split at commas outside (), {} and [] (a note or a brace list may contain commas)."""
    out, cur, depth = [], [], 0
    for ch in str(spec):
        if ch in "({[":
            depth += 1
        elif ch in ")}]" and depth:
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur))
    return out


def captured_missing(spec):
    """The entries of an evidence file's ``captured.path`` that match no existing FILE: a path, a glob (``*``, ``?``,
    ``[..]``), a shell brace list (``a.rank{0..3}.pt``, ``x_{a, b}.pt``), several of them separated by commas (outside
    braces / parentheses), or a JSON list of those; a trailing ``(note)`` is ignored. Every entry must match at least
    one existing regular file (the native outputs the hypotheses were compared with are part of the evidence); a bare
    root, a pure wildcard, a relative entry with no absolute entry before it, or a brace expansion beyond
    CAPTURED_EXPANSION_CAP patterns is reported as missing."""
    import glob as _glob
    import re as _re
    items = spec if isinstance(spec, list) else _split_top(spec)
    out, base, budget = [], None, CAPTURED_EXPANSION_CAP
    for raw in items:
        item = str(raw).strip()
        item = _re.sub(r"\s*\([^()]*\)\s*$", "", item).strip()    # a trailing '(how it was made)' note
        if not item:
            continue
        if os.path.isabs(item):                                 # a relative entry is next to the last absolute one
            base = os.path.dirname(item)
        elif base is None:
            out.append(f"{item} (relative, no absolute entry before it)")
            continue
        if _re.fullmatch(r"[/*?.\s]*", item):
            out.append(f"{item} (names no file)")
            continue
        pats, too_big = [item], False
        for _ in range(4):                                      # expand {a..b} / {x,y} braces (nested up to 4)
            nxt = []
            for p in pats:
                m = _re.search(r"\{(\d+)\.\.(\d+)\}", p) or _re.search(r"\{([^{}]*,[^{}]*)\}", p)
                if not m:
                    nxt.append(p)
                    continue
                if ".." in m.group(0):
                    a, b = int(m.group(1)), int(m.group(2))
                    alts = [str(k) for k in range(min(a, b), max(a, b) + 1)] if abs(b - a) < budget else None
                else:
                    alts = [x.strip() for x in m.group(1).split(",")]
                if alts is None or len(nxt) + len(alts) > budget:
                    too_big = True
                    break
                nxt += [p[:m.start()] + alt + p[m.end():] for alt in alts]
            if too_big:
                break
            pats = nxt
        if too_big:
            out.append(f"{item} (brace expansion beyond {CAPTURED_EXPANSION_CAP} patterns)")
            continue
        budget -= len(pats)
        for p in pats:
            q = p if os.path.isabs(p) else os.path.join(base, p)
            hits = _glob.glob(q) if _glob.has_magic(q) else [q]
            if not any(os.path.isfile(h) for h in hits):
                out.append(p)
                if len(out) >= 8:
                    return out
    return out


def check_evidence(path):
    """Validate a W6 numerics evidence file (schema mk.requalify_numerics/1, roles/fusion_engineer.md "Framework
    numerics changed"). Returns {path, present, ok, verdict, chosen, best, hypotheses, problems}."""
    res = {"path": os.path.abspath(path) if path else None, "present": False, "ok": False, "verdict": None,
           "chosen": None, "best": None, "min_total": None, "hypotheses": [], "problems": []}
    if not path:
        res["problems"].append("no evidence path")
        return res
    if not os.path.isfile(path):
        res["problems"].append(f"{path} does not exist")
        return res
    res["present"] = True
    doc = _json(path)
    if not isinstance(doc, dict):
        res["problems"].append(f"{path} is not a JSON object")
        return res
    P = res["problems"]
    if doc.get("schema") != NUMERICS_SCHEMA:
        P.append(f"schema is {doc.get('schema')!r}, not {NUMERICS_SCHEMA}")
    src = doc.get("native_source")
    if not (isinstance(src, list) and src and all(isinstance(s, dict) and s.get("file") and s.get("what") for s in src)):
        P.append("native_source: a non-empty list of {file, lines, what} (the new framework / library source read)")
    cap = doc.get("captured")
    if not (isinstance(cap, dict) and cap.get("path") and cap.get("what")):
        P.append("captured: {path, what} (the native outputs the hypotheses were compared with)")
    else:
        missing = captured_missing(cap["path"])
        if missing:
            P.append(f"captured.path: {', '.join(missing[:4])} match(es) no existing file")
    hyps = doc.get("hypotheses")
    good = []
    if not isinstance(hyps, list):
        hyps = []
    for i, h in enumerate(hyps):
        if not isinstance(h, dict) or not h.get("name") or h.get("role") not in ("old_kernel", "candidate", "native_model"):
            P.append(f"hypotheses[{i}]: needs name and role old_kernel | candidate | native_model")
            continue
        be, tot = h.get("bit_exact"), h.get("total")
        if not (_int(be) and _int(tot) and tot > 0 and 0 <= be <= tot):
            P.append(f"hypotheses[{i}] {h['name']}: bit_exact / total must be integers with 0 <= bit_exact <= total, total > 0")
            continue
        good.append({"name": h["name"], "role": h["role"], "bit_exact": be, "total": tot,
                     "frac": round(be / tot, 6)})
    res["hypotheses"] = good
    if not any(h["role"] == "old_kernel" for h in good):
        P.append("hypotheses: none with role old_kernel (the old kernel's order / rounding, compared the same way)")
    cands = [h for h in good if h["role"] == "candidate"]
    if not cands:
        P.append("hypotheses: none with role candidate (a kernel order / rounding that follows the new native code)")
    if cands:
        res["best"] = max(cands, key=lambda h: (h["frac"], h["bit_exact"]))["name"]
    # the number of compared elements is reported with every verdict (no minimum is imposed: the failing check may
    # be small, e.g. 64 rope entries); the reporter quotes it, so thin evidence is visible as such
    res["min_total"] = min((h["total"] for h in good), default=None)
    verdict = doc.get("verdict")
    res["verdict"] = verdict
    res["chosen"] = doc.get("chosen")
    if verdict not in ("matched", "not_matched"):
        P.append("verdict: matched | not_matched")
    elif verdict == "matched":
        hit = [h for h in cands if h["name"] == doc.get("chosen")]
        if not hit or hit[0]["bit_exact"] != hit[0]["total"]:
            P.append("verdict matched: chosen must name a candidate hypothesis that is bit-exact on every compared element")
        kc = doc.get("kernel_change")
        if not (isinstance(kc, dict) and kc.get("commit") and kc.get("files")):
            P.append("verdict matched: kernel_change {commit, files} (the repair is the kernel)")
    res["ok"] = not P
    return res


def classify(gate_path, evidence=None, agent_class=None):
    """The class of the failure a requalify repair round is left with (W6, docs/requalify.md "Framework numerics").

    failure_class: numerics (the gate says error_accumulation, or a value-mismatch category plus the agent's numerics
    claim backed by valid evidence) | numerics_unproven (a numerics claim without valid evidence) | weights | layout |
    guard | compile | ... (the gate's structural class; an agent claim never overrides it) | the agent's own class on a
    value mismatch (harness / kernel / layout ...) | numerics_suspect (value mismatch, no claim). recommendation
    "regenerate from scratch" only for numerics. Records only: no verdict, tolerance or case is read or changed."""
    gate = _json(gate_path) if gate_path else None
    res = {"schema": CLASSIFY_SCHEMA, "ok": True, "gate": os.path.abspath(gate_path) if gate_path else None,
           "gate_ok": bool(isinstance(gate, dict) and gate.get("ok") is True),
           "gate_category": (gate or {}).get("category") if isinstance(gate, dict) else None,
           "gate_class": None, "agent_class": None, "evidence": None, "failure_class": None,
           "recommendation": None, "reasons": [], "problems": []}
    if gate_path and not isinstance(gate, dict):
        res["problems"].append(f"{gate_path}: no gate JSON")
    gc, why = gate_class(gate)
    res["gate_class"] = gc
    res["reasons"] += why
    ac = str(agent_class or "").strip().lower() or None
    if ac and ac not in AGENT_CLASSES:
        res["reasons"].append(f"agent class {ac!r} is not one of {', '.join(AGENT_CLASSES)}: read as other")
        ac = "other"
    res["agent_class"] = ac
    if evidence:
        res["evidence"] = check_evidence(evidence)
    ev = res["evidence"] or {}
    if gc == "numerics":
        fc = "numerics"
    elif gc == "numerics_suspect":
        if not ac and ev.get("ok"):
            # a valid evidence file is itself the numerics claim (e.g. a fused:true turn whose own gate passed and
            # left failure_class empty, then failed the workflow gate)
            ac = "numerics"
            res["reasons"].append("no agent class, but the round's evidence is valid: read as the numerics claim")
        if ac == "numerics":
            fc = "numerics" if ev.get("ok") else "numerics_unproven"
            if not ev.get("ok"):
                res["reasons"].append("the numerics claim has no valid evidence: " +
                                      "; ".join((ev.get("problems") or ["no evidence file"])[:6]))
        else:
            fc = ac or "numerics_suspect"
    else:
        fc = gc
        if ac == "numerics" and gc not in ("pass", "unknown"):
            res["reasons"].append(f"the agent says numerics, but the gate's class is {gc}: that comes first")
    res["failure_class"] = fc
    if ev.get("ok"):
        hy = {h["name"]: h for h in ev.get("hypotheses") or []}
        pick = hy.get(ev.get("chosen")) or hy.get(ev.get("best"))
        res["reasons"].append(f"evidence {ev.get('verdict')}: " + ", ".join(
            f"{h['name']} ({h['role']}) {h['bit_exact']}/{h['total']} bit-exact" for h in (ev.get("hypotheses") or [])[:6])
            + (f"; smallest comparison {ev.get('min_total')} elements" if ev.get("min_total") is not None else "")
            + (f"; chosen / best {pick['name']}" if pick else ""))
    if fc == "numerics":
        res["recommendation"] = RECOMMEND_REGENERATE
        res["reasons"].append("framework numerics changed: the repair rounds change the kernel to follow the new native "
                              "order / rounding; if they cannot match it, regenerate the kernel from scratch on the new task")
    res["ok"] = not res["problems"]
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("precheck")
    p.add_argument("--old-kernel-src", required=True)
    p.add_argument("--old-task", required=True)
    p.add_argument("--new-task", required=True)
    p.add_argument("--old-contract")
    p.add_argument("--out", help="also write the JSON here")
    c = sub.add_parser("contract-copy")
    c.add_argument("--old-contract", required=True)
    c.add_argument("--contract", required=True)
    s = sub.add_parser("seed")
    s.add_argument("--new-task", required=True)
    s.add_argument("--old-kernel-src", required=True)
    s.add_argument("--workspace", required=True)
    s.add_argument("--force", action="store_true")
    k = sub.add_parser("classify")
    k.add_argument("--gate", required=True, help="the fuse_gate check JSON of the round")
    k.add_argument("--evidence", help="the round's numerics evidence (mk.requalify_numerics/1), when one was written")
    k.add_argument("--agent-class", help="the repair turn's failure_class")
    k.add_argument("--out", help="also write the JSON here")
    a = ap.parse_args(argv)
    if a.cmd == "precheck":
        r = precheck(a.old_kernel_src, a.old_task, a.new_task, a.old_contract)
        if a.out:
            try:
                os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
                with open(a.out, "w") as fh:
                    json.dump(r, fh, indent=1, default=str)
                r["out"] = os.path.abspath(a.out)
            except OSError as e:
                r.setdefault("problems", []).append(f"--out {a.out}: {e}")
    elif a.cmd == "contract-copy":
        r = contract_copy(a.old_contract, a.contract)
    elif a.cmd == "classify":
        r = classify(a.gate, a.evidence, a.agent_class)
        if a.out:
            try:
                os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
                with open(a.out, "w") as fh:
                    json.dump(r, fh, indent=1, default=str)
                r["out"] = os.path.abspath(a.out)
            except OSError as e:
                r.setdefault("problems", []).append(f"--out {a.out}: {e}")
                r["ok"] = False
    else:
        r = seed(a.new_task, a.old_kernel_src, a.workspace, a.force)
    print(json.dumps(r, default=str))
    return 0 if r.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
