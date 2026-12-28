#!/usr/bin/env python3
"""Recheck of the version-bound knowledge next to the backend tables (MKSLIM3-T3): read only unless ``evidence --write``.

The backend tables (``backend_table.py recheck``) are a cache of one framework commit; so is what is derived from
them. This tool reports, against a framework source checkout, whether that knowledge still holds:

  deploy-map  ``knowledge/contract_recipes/deploy_map.json`` ``tables.<BACKEND>``: the rules that feed a backend
              table's inputs. Evidence per table (``provenance.tables.<BACKEND>``): the table commit the rules
              were written against and, per env switch a rule reads, ``<file>:<line>@<commit>`` where the framework
              reads it (or ``unverified: ...`` with how to obtain it); plus every rule's ``absent_source`` (the
              framework default a missing keyword takes). Verdict per table: ``current`` (the backend table is
              current, the evidence commit is the table's, every citation ok), ``needs_rederive`` (the table needs
              it, or an env name / default citation moved, changed or went stale), ``unverified`` (nothing failed
              but some evidence is missing).
  recipes     ``knowledge/contract_recipes/*.json``: a recipe that names backend tables (``backend``) inherits
              their verdicts; one with ``written_for`` (a version-labelled recipe) is ``needs_rederive`` at
              another commit; a recipe naming neither is ``neutral`` (weight roles / boundaries only).
  reference-sources  ``knowledge/reference_sources.json``: per source whose root is given (``--root NAME=PATH``),
              every path exists and a recorded ``commit`` equals the root's git HEAD -> ``current``; a missing path
              or another commit -> ``needs_rederive``; no recorded commit -> ``unverified``.
  evidence    (maintenance) the env citations of the deploy_map tables whose table commit IS the checkout's
              commit; ``--write`` stores them in ``provenance.tables`` (never in a run; never for another commit).

    knowledge_recheck.py deploy-map --framework F --src <checkout> [--src-commit C] [--old-src D] [--json]
    knowledge_recheck.py recipes    --framework F --src <checkout> [--src-commit C] [--old-src D] [--json]
    knowledge_recheck.py reference-sources --root NAME=PATH [...] [--framework F] [--sources FILE] [--json]
    knowledge_recheck.py evidence   --framework F --src <checkout> [--src-commit C] [--write]

Exit 1 when anything is ``needs_rederive``. How to re-derive: ``references/backend_tables.md``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import backend_table as BT  # noqa: E402

RECIPES = os.path.join(BT.WF, "knowledge", "contract_recipes")
DEPLOY_MAP = os.path.join(RECIPES, "deploy_map.json")
REFERENCE_SOURCES = os.path.join(BT.WF, "knowledge", "reference_sources.json")
# where a framework registers its env switches: preferred over any other file that names the switch
ENV_REGISTRY = {"vllm": ("vllm/envs.py",), "sglang": ("sglang/srt/environ.py",)}
_CITE_RE = re.compile(r"^(?P<file>[\w./-]+\.py):(?P<a>\d+)(?:-(?P<b>\d+))?(?:@(?P<commit>[0-9a-fA-F]{7,40}))?")
_SKIP_DIRS = {".git", "__pycache__", "build", "dist", "node_modules"}


def _json(p):
    with open(p) as fh:
        return json.load(fh)


def _table_index():
    """``{backend: framework}`` of every backend table."""
    return {be: fw for fw, be in BT._all_tables()}


def env_rules(rules):
    """The env names the rules of one ``tables.<BACKEND>`` entry read (``from: env``, also inside ``bind``)."""
    out = set()

    def walk(o):
        if isinstance(o, dict):
            if o.get("from") == "env" and isinstance(o.get("key"), str):
                out.add(o["key"])
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(rules)
    return sorted(out)


def absent_sources(rules):
    """``[(where, absent_source, kw)]`` of every rule with a framework-default citation."""
    out = []

    def walk(o, where):
        if isinstance(o, dict):
            if isinstance(o.get("absent_source"), str):
                out.append((where, o["absent_source"], o.get("kw")))
            for k, v in o.items():
                walk(v, f"{where}.{k}")
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, f"{where}[{i}]")
    walk(rules, "")
    return out


class SrcIndex:
    """Where each env name is written as a string literal in the checkout's ``*.py`` files (one pass)."""

    def __init__(self, src, framework, names):
        self.src, self.hits = src, {n: [] for n in names}
        pats = {n: re.compile(r"""["']%s["']""" % re.escape(n)) for n in names}
        for d, ds, fs in os.walk(src):
            ds[:] = sorted(x for x in ds if x not in _SKIP_DIRS)
            for f in sorted(fs):
                if not f.endswith(".py"):
                    continue
                p = os.path.join(d, f)
                try:
                    with open(p, errors="replace") as fh:
                        lines = fh.read().splitlines()
                except OSError:
                    continue
                rel = os.path.relpath(p, src)
                for n, rx in pats.items():
                    for i, line in enumerate(lines, 1):
                        if rx.search(line):
                            self.hits[n].append(f"{rel}:{i}")
                            break
        self.registry = ENV_REGISTRY.get(framework, ())

    def locate(self, name):
        """The citation of ``name``: its line in the env registry, else the first non-test file naming it."""
        hits = self.hits.get(name) or []
        for h in hits:
            if h.rpartition(":")[0] in self.registry:
                return h
        rest = [h for h in hits if not re.search(r"(^|/)tests?/", h)]
        return (rest or hits or [None])[0]


def _cite_state(cite, src, old):
    m = _CITE_RE.match(cite or "")
    if not m:
        return "unverified", cite
    ref = f"{m['file']}:{m['a']}" + (f"-{m['b']}" if m["b"] else "")
    return BT.recheck_citation(ref, src, old)


def recheck_deploy_map(framework, src, src_commit=None, old_src=None, dmap=None):
    dmap = dmap if dmap is not None else _json(DEPLOY_MAP)
    commit, how = BT.checkout_commit(src, framework, src_commit)
    index = _table_index()
    tables = {be: r for be, r in (dmap.get("tables") or {}).items() if index.get(be) == framework}
    prov = ((dmap.get("provenance") or {}).get("tables") or {})
    srcidx = SrcIndex(src, framework, sorted({n for r in tables.values() for n in env_rules(r)}))
    rows = []
    for be in sorted(tables):
        table = BT.load(be, framework)
        trep = BT.recheck_table(table, src, commit, old_src)
        tc = trep["version"]["table_commit"]
        p = prov.get(be) or {}
        fail, unver, env_rep, dflt_rep = [], [], {}, []
        if trep["verdict"] != "current":
            fail.append("backend table: " + "; ".join(trep["reasons"]))
        if not p:
            unver.append("no provenance.tables entry (obtain: `evidence --write` at a checkout of the table commit)")
        elif not BT.same_commit(p.get("commit"), tc):
            fail.append(f"rules written for table commit {p.get('commit')}, the table is now at {tc}")
        old = BT._Old(src, tc, old_src)
        for name in env_rules(tables[be]):
            ev = (p.get("env") or {}).get(name)
            now = srcidx.locate(name)
            if not ev or str(ev).startswith("unverified"):
                env_rep[name] = {"state": "unverified", "evidence": ev, "now": now}
                unver.append(f"env {name}: no file:line evidence")
                continue
            state, detail = _cite_state(ev, src, old)
            if state == "unverifiable":
                state, detail = ("ok", detail) if now else ("stale", f"{name} is named nowhere in {src}")
            env_rep[name] = {"state": state, "evidence": ev, "now": detail if state != "ok" else now}
            if state in ("moved", "changed", "stale"):
                fail.append(f"env {name} {state}: {ev} -> {detail}")
        for where, cite, kw in absent_sources(tables[be]):
            m = _CITE_RE.match(cite)
            if m:
                state, detail = _cite_state(cite.split(" ", 1)[0], src, old)
            else:
                f = cite.split(" ", 1)[0]
                fp = os.path.join(src, f)
                if not os.path.isfile(fp):
                    state, detail = "stale", f"{f} missing"
                else:
                    with open(fp, errors="replace") as fh:
                        has = bool(kw) and kw in fh.read()
                    state, detail = ("unverified", f"no line cited; {kw!r} is in {f}") if has \
                        else ("stale", f"{kw!r} not in {f}")
            dflt_rep.append({"rule": where.lstrip("."), "absent_source": cite, "state": state, "now": detail})
            if state in ("moved", "changed", "stale"):
                fail.append(f"default {where.lstrip('.')} {state}: {detail}")
            elif state in ("unverified", "unverifiable"):
                unver.append(f"default {where.lstrip('.')}: {detail}")
        verdict = "needs_rederive" if fail else "unverified" if unver else "current"
        rows.append({"table": f"{framework}/{be}", "verdict": verdict, "table_commit": tc,
                     "evidence_commit": p.get("commit"), "reasons": fail, "unverified": unver,
                     "env": env_rep, "defaults": dflt_rep})
    return _report(framework, src, commit, how, rows)


def _report(framework, src, commit, how, rows, key="tables"):
    summary = {v: sum(r["verdict"] == v for r in rows) for v in ("current", "needs_rederive", "unverified", "neutral")}
    return {"framework": framework, "src": src, "src_commit": commit, "how": how, key: rows, "summary": summary}


def list_recipes():
    """Every recipe (``*.json`` of the recipe dir except deploy_map.json), like contract_draft.list_recipes."""
    return [_json(os.path.join(RECIPES, n)) for n in sorted(os.listdir(RECIPES))
            if n.endswith(".json") and n != os.path.basename(DEPLOY_MAP)]


def recipe_tables(recipe, framework):
    """The literal backend tables a recipe names (``backend`` values; ``$`` symbols are resolved per task)."""
    out = set()

    def walk(o):
        if isinstance(o, dict):
            b = o.get("backend")
            if isinstance(b, str) and b and not b.startswith("$"):
                fw, _, name = b.rpartition("/")
                if not fw or fw == framework:
                    out.add(name)
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(recipe.get("stages") or [])
    return sorted(out)


def recheck_recipes(framework, src, src_commit=None, old_src=None):
    commit, how = BT.checkout_commit(src, framework, src_commit)
    index, cache, rows = _table_index(), {}, []
    for r in list_recipes():
        fws = r.get("frameworks")
        if fws and framework not in fws:
            continue
        fail, unver = [], []
        names = recipe_tables(r, framework)
        for be in names:
            if index.get(be) != framework:
                fail.append(f"table {be}: no {framework} backend table")
                continue
            if be not in cache:
                cache[be] = BT.recheck_table(BT.load(be, framework), src, commit, old_src)
            if cache[be]["verdict"] != "current":
                fail.append(f"table {be}: {cache[be]['verdict']}")
        wf = r.get("written_for") or {}
        if wf:
            if not wf.get("commit"):
                unver.append("written_for names no commit")
            elif not BT.same_commit(wf["commit"], commit):
                fail.append(f"written for {wf.get('framework')} {wf['commit']}, checkout at {commit[:12] or '?'}")
        verdict = ("needs_rederive" if fail else "unverified" if unver else
                   "current" if (names or wf) else "neutral")
        rows.append({"recipe": r.get("id"), "verdict": verdict, "tables": names, "written_for": wf or None,
                     "reasons": fail, "unverified": unver})
    return _report(framework, src, commit, how, rows, key="recipes")


def recheck_reference_sources(roots, sources=None, framework=None):
    table = _json(sources or REFERENCE_SOURCES)
    heads, rows = {}, []
    for s in table.get("sources") or []:
        base = roots.get(s.get("root"))
        if framework and s.get("framework") and s["framework"] != framework:
            rows.append({"id": s.get("id"), "verdict": "not_checked", "reasons": [f"framework {s['framework']}"]})
            continue
        if not base:
            rows.append({"id": s.get("id"), "verdict": "not_checked", "reasons": [f"no --root {s.get('root')}"]})
            continue
        fail, unver = [], []
        missing = [p for p in s.get("paths") or [] if not os.path.exists(os.path.join(base, p))]
        if missing:
            fail.append(f"missing under {s['root']}: {missing}")
        if s.get("commit"):
            if base not in heads:
                heads[base] = (BT._git(base, "rev-parse", "HEAD") or b"").decode().strip()
            if not BT.same_commit(s["commit"], heads[base]):
                fail.append(f"listed at {s['commit']}, {s['root']} is at {heads[base] or 'unknown (no git)'}")
        else:
            unver.append("no commit recorded: the paths were checked, the version was not"
                         + (f" (evidence: {s['evidence']})" if s.get("evidence") else ""))
        verdict = "needs_rederive" if fail else "unverified" if unver else "current"
        rows.append({"id": s.get("id"), "root": s.get("root"), "verdict": verdict, "reasons": fail,
                     "unverified": unver})
    summary = {v: sum(r["verdict"] == v for r in rows)
               for v in ("current", "needs_rederive", "unverified", "not_checked")}
    return {"roots": roots, "sources": rows, "summary": summary}


def evidence(framework, src, src_commit=None, dmap=None):
    """``({backend: {"framework", "commit", "env"}}, skipped)`` for the deploy_map tables of ``framework`` whose
    table commit is the checkout's (evidence is only ever read at the table's own commit)."""
    dmap = dmap if dmap is not None else _json(DEPLOY_MAP)
    commit, _ = BT.checkout_commit(src, framework, src_commit)
    index = _table_index()
    tables = {be: r for be, r in (dmap.get("tables") or {}).items() if index.get(be) == framework}
    srcidx = SrcIndex(src, framework, sorted({n for r in tables.values() for n in env_rules(r)}))
    out, skipped = {}, {}
    for be in sorted(tables):
        tc = str((BT.load(be, framework).get("source") or {}).get("commit") or "")
        if not BT.same_commit(tc, commit):
            skipped[be] = f"table commit {tc or '?'} != checkout {commit[:12] or '?'}"
            continue
        env = {}
        for n in env_rules(tables[be]):
            at = srcidx.locate(n)
            env[n] = (f"{at}@{tc}" if at else
                      f"unverified: {n} is not named in the {framework} source at {tc} (read by another package, "
                      "e.g. aiter / torch: cite it from that package's source)")
        out[be] = {"framework": framework, "commit": tc, "env": env}
    return out, skipped


def _print_rows(rep, key, label):
    print(f"{rep.get('framework', '')} checkout {rep.get('src', '')} at {rep.get('src_commit') or '?'} "
          f"({rep.get('how', '')})" if "framework" in rep else f"roots {rep['roots']}")
    for r in rep[key]:
        print(f"{r.get(label)}: {r['verdict']}")
        for why in r.get("reasons") or []:
            print(f"  {why}")
        for why in r.get("unverified") or []:
            print(f"  unverified: {why}")
    print(f"summary: {rep['summary']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("deploy-map", "recipes", "evidence"):
        p = sub.add_parser(name)
        p.add_argument("--framework", required=True, choices=BT.FRAMEWORK_NAMES)
        p.add_argument("--src", default="", help="the checkout (vLLM: repo root; SGLang: its python/ root)")
        p.add_argument("--src-commit", default="")
        if name == "evidence":
            p.add_argument("--write", action="store_true", help="store in deploy_map.json provenance (maintenance)")
        else:
            p.add_argument("--old-src", default="")
            p.add_argument("--json", action="store_true")
    p = sub.add_parser("reference-sources")
    p.add_argument("--root", action="append", default=[], help="NAME=PATH (repeat)")
    p.add_argument("--sources", default=REFERENCE_SOURCES)
    p.add_argument("--framework", default="", help="skip the sources of another framework")
    p.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "reference-sources":
        roots = dict(x.split("=", 1) for x in a.root if "=" in x)
        rep = recheck_reference_sources(roots, a.sources, a.framework or None)
        print(json.dumps(rep, indent=1)) if a.json else _print_rows(rep, "sources", "id")
        return 1 if rep["summary"]["needs_rederive"] else 0
    src = a.src or BT.src_for(a.framework) or ""
    if not os.path.isdir(src):
        print(f"{a.cmd}: no {a.framework} source checkout at {src!r} (--src)", file=sys.stderr)
        return 2
    if a.cmd == "evidence":
        dmap = _json(DEPLOY_MAP)
        got, skipped = evidence(a.framework, src, a.src_commit or None, dmap)
        print(json.dumps({"evidence": got, "skipped": skipped}, indent=1))
        if a.write and got:
            prov = dmap.setdefault("provenance", {}).setdefault("tables", {})
            prov.update(got)
            dmap["provenance"]["tables"] = dict(sorted(prov.items()))
            with open(DEPLOY_MAP, "w") as fh:
                json.dump(dmap, fh, indent=1)
                fh.write("\n")
        return 0
    if a.cmd == "deploy-map":
        rep = recheck_deploy_map(a.framework, src, a.src_commit or None, a.old_src or None)
        key, label = "tables", "table"
    else:
        rep = recheck_recipes(a.framework, src, a.src_commit or None, a.old_src or None)
        key, label = "recipes", "recipe"
    print(json.dumps(rep, indent=1)) if a.json else _print_rows(rep, key, label)
    return 1 if rep["summary"]["needs_rederive"] else 0


if __name__ == "__main__":
    sys.exit(main())
