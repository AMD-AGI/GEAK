#!/usr/bin/env python3
"""Which frozen tasks / prepared workspaces still need the DEPRECATED legacy field names (MKSLIM4-C).

``knowledge/op_templates/legacy_fields.json`` (the names the op template launchers tried before ``kv.mk_fields`` was
mandatory, MKSLIM3-T1) may be deleted -- with ``prepare_direct --legacy-fields`` / ``MK_LEGACY_FIELDS`` and the
launchers' legacy branch -- exactly when this tool exits 0 over the roots of ``legacy_fields.json``
``retire_when.roots`` (DECISIONS MKSLIM4-C):

  (1) no frozen task under the roots has a KV handle class in its ``hooks/`` that declares no ``mk_fields``
      (neither in the class / a base class in hooks/, nor by class name in ``hooks/mk_fields.json`` ``classes``), and
      no task's hooks/ is unreadable;
  (2) no prepared Direct workspace under the roots was prepared with the legacy names (``prepare.json``
      ``fields.legacy`` true).

A frozen task = a directory with ``meta.json`` (schema ``mk.layer_task/1``); archival subtrees (``--exclude``,
default: ``verdict/`` snapshots, ``superseded/``, ``archive/``, ``logs/``) are listed as excluded, not judged. KV
handle classes = the classes named in kernel-ut ``layer/examples/proven_mk_fields.json`` (every handle the example /
proven hooks ever defined), every hooks class that declares ``mk_fields``, and their subclasses in hooks/.

    python3 -B legacy_fields_report.py [--roots DIR ...] [--exclude GLOB ...] [--json]
exit 0: the retirement condition holds; 1: it does not (the report names every task / workspace); 2: bad input.
Read-only: never writes under the roots.
"""
import argparse
import ast
import fnmatch
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LA = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
REPO = os.path.dirname(os.path.dirname(LA))
LEGACY = os.path.join(LA, "knowledge", "op_templates", "legacy_fields.json")
PROVEN = os.path.join(REPO, "e2e_workflow", "knowledge", "kernel_extraction_skills", "kernel-ut", "layer", "examples",
                      "proven_mk_fields.json")
TASK_SCHEMA = "mk.layer_task/1"
EXCLUDE = ("*/verdict/*", "*/superseded/*", "*.snapshot/*", "*/archive/*", "*/logs/*")
PRUNE = {".git", "__pycache__", "cache", "layer_weights", "reference_io", "node_modules"}


def _json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def known_handles():
    """Every KV handle class name of proven_mk_fields.json (all frameworks)."""
    doc = _json(PROVEN, {}) or {}
    return sorted({c for fw in (doc.get("frameworks") or {}).values() for c in (fw.get("classes") or {})})


def hooks_classes(hooks):
    """``{class: (bases, declares mk_fields)}`` over ``hooks/*.py`` (ast; a file that does not parse raises)."""
    out = {}
    for f in sorted(os.listdir(hooks)):
        if not f.endswith(".py"):
            continue
        with open(os.path.join(hooks, f)) as fh:
            tree = ast.parse(fh.read(), filename=f)
        for n in ast.walk(tree):
            if isinstance(n, ast.ClassDef):
                bases = [b.attr if isinstance(b, ast.Attribute) else getattr(b, "id", "") for b in n.bases]
                decl = any(isinstance(s, (ast.Assign, ast.AnnAssign)) and any(
                    getattr(t, "id", None) == "mk_fields" for t in (s.targets if isinstance(s, ast.Assign)
                                                                    else [s.target])) for s in n.body)
                b0, d0 = out.get(n.name, ([], False))
                out[n.name] = (sorted(set(b0) | set(bases)), d0 or decl)
    return out


def task_status(task, known):
    """``(status, detail)``: ``declared`` / ``no_handles`` (no KV handle class in hooks/: no launcher role can come
    from it) / ``needs_legacy`` (the undeclared handle classes) / ``unknown`` (no hooks/, unreadable)."""
    hooks = os.path.join(task, "hooks")
    if not os.path.isdir(hooks):
        return "unknown", "no hooks/ (cannot tell which KV handles it builds)"
    try:
        cls = hooks_classes(hooks)
    except (OSError, SyntaxError, ValueError) as e:
        return "unknown", f"hooks/ unreadable: {type(e).__name__}: {e}"
    overlay = (_json(os.path.join(hooks, "mk_fields.json"), {}) or {}).get("classes") or {}
    handles = {c for c in cls if c in known or cls[c][1]}
    grew = True
    while grew:         # subclasses of a handle class are handles
        new = {c for c, (bases, _d) in cls.items() if c not in handles and any(b in handles for b in bases)}
        grew = bool(new)
        handles |= new

    def declared(c, seen=()):
        if c in overlay or (c in cls and cls[c][1]):
            return True
        return c in cls and any(declared(b, seen + (c,)) for b in cls[c][0] if b in cls and b not in seen)
    if not handles:
        return "no_handles", ""
    missing = sorted(c for c in handles if not declared(c))
    return ("needs_legacy", missing) if missing else ("declared", sorted(handles))


def scan(roots, exclude=EXCLUDE):
    rep = {"roots": [], "tasks": {}, "workspaces": {}, "excluded": []}
    known = known_handles()
    for root in roots:
        root = os.path.abspath(root)
        rep["roots"].append(root)
        if not os.path.isdir(root):
            rep["tasks"][root] = ("unknown", "root missing")
            continue
        for dp, ds, fs in os.walk(root):
            ds[:] = sorted(d for d in ds if d not in PRUNE)
            rel = dp + "/"
            if any(fnmatch.fnmatch(rel, g) for g in exclude):
                rep["excluded"].append(dp)      # an archival subtree: not judged, listed
                ds[:] = []
                continue
            if "meta.json" in fs:
                meta = _json(os.path.join(dp, "meta.json"), {})
                if isinstance(meta, dict) and meta.get("schema") == TASK_SCHEMA:
                    rep["tasks"][dp] = task_status(dp, known)
            if "prepare.json" in fs:
                prep = _json(os.path.join(dp, "prepare.json"), {})
                if isinstance(prep, dict):
                    f = prep.get("fields") if isinstance(prep.get("fields"), dict) else {}
                    rep["workspaces"][dp] = bool(f.get("legacy"))
    blocking = sorted(t for t, (s, _d) in rep["tasks"].items() if s in ("needs_legacy", "unknown"))
    legacy_ws = sorted(w for w, v in rep["workspaces"].items() if v)
    rep["blocking_tasks"], rep["legacy_workspaces"] = blocking, legacy_ws
    rep["retire"] = not blocking and not legacy_ws
    return rep


def default_roots():
    blk = (_json(LEGACY, {}) or {}).get("retire_when") or {}
    return [os.path.normpath(os.path.join(REPO, r)) for r in blk.get("roots") or []]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roots", nargs="+", help="default: legacy_fields.json retire_when.roots (repo-relative)")
    ap.add_argument("--exclude", nargs="*", default=list(EXCLUDE))
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    roots = a.roots or default_roots()
    if not roots:
        print("legacy_fields_report: no roots (legacy_fields.json retire_when.roots or --roots)", file=sys.stderr)
        return 2
    rep = scan(roots, tuple(a.exclude))
    if a.json:
        print(json.dumps(rep, indent=1, sort_keys=True, default=list))
    else:
        from collections import Counter
        c = Counter(s for s, _d in rep["tasks"].values())
        print(f"roots: {rep['roots']}")
        print(f"tasks: {len(rep['tasks'])} {dict(sorted(c.items()))}; workspaces: {len(rep['workspaces'])} "
              f"(prepared with --legacy-fields: {len(rep['legacy_workspaces'])}); excluded: {len(rep['excluded'])}")
        for t in rep["blocking_tasks"]:
            s, d = rep["tasks"][t]
            print(f"  NEEDS {s}: {t}: {d}")
        for w in rep["legacy_workspaces"]:
            print(f"  LEGACY WORKSPACE: {w}")
        print(f"LEGACY_FIELDS_RETIRE: {'yes' if rep['retire'] else 'no'}")
    return 0 if rep["retire"] else 1


if __name__ == "__main__":
    sys.exit(main())
