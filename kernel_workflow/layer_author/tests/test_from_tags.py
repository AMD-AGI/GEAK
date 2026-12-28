"""Extraction drift (S3.1, layer_author judge): every top-level def / class in judge/*.py carries ``# from:`` or ``# new:``; a ``# from:``
tag without ``cut:`` must be AST-identical to the OLD body (044c6464); tags with ``cut:`` are listed in a diff report
for review. The report goes to $MK_FROM_TAGS_REPORT (default: a tmp file)."""
import ast
import difflib
import os
import re

import pytest

LA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JUDGE = os.path.join(LA, "judge")
TAG = re.compile(r"#\s*from:\s*(?P<path>[\w./-]+):(?P<fn>[\w.]+):(?P<line>\d+)\s*@044c6464(?P<rest>.*)$")
NEW = re.compile(r"#\s*new:\s*(?P<id>\S.*)$")


def _tags_above(lines, lineno):
    """Comment lines directly above line ``lineno`` (1-based), decorators skipped."""
    out, i = [], lineno - 2
    while i >= 0 and (lines[i].lstrip().startswith("#") or lines[i].lstrip().startswith("@")):
        out.append(lines[i].strip())
        i -= 1
    return out


def _old_node(old_tree, path, fn, cache={}):
    p = os.path.join(old_tree, path)
    if p not in cache:
        with open(p) as fh:
            src = fh.read()
        cache[p] = ast.parse(src)
    for node in cache[p].body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == fn:
            return node
    return None


def _norm(node, rename=None):
    src = ast.unparse(node)
    for a, b in (rename or {}).items():
        src = re.sub(rf"\b{re.escape(b)}\b", a, src)
    return src


def _entries():
    out = []
    for name in sorted(os.listdir(JUDGE)):
        if not name.endswith(".py"):
            continue
        path = os.path.join(JUDGE, name)
        with open(path) as fh:
            src = fh.read()
        lines = src.splitlines()
        for node in ast.parse(src).body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                first = min([node.lineno] + [d.lineno for d in node.decorator_list])
                out.append((name, node, _tags_above(lines, first)))
    return out


def test_every_def_is_tagged():
    missing = [f"{f}:{n.name}:{n.lineno}" for f, n, tags in _entries()
               if not any(TAG.search(t) or NEW.search(t) for t in tags)]
    assert not missing, f"untagged defs (need # from: or # new:): {missing}"


def test_moved_bodies_equal_old(old_tree, tmp_path):
    report = os.environ.get("MK_FROM_TAGS_REPORT") or str(tmp_path / "from_tags_report.md")
    bad, cuts, seen = [], [], 0
    for fname, node, tags in _entries():
        for t in tags:
            m = TAG.search(t)
            if not m:
                continue
            seen += 1
            rest = m.group("rest")
            rename = {}
            rm = re.search(r"rename:\s*([\w>,\- ]+?)(?:\s+cut:|$)", rest)
            if rm:
                for pair in rm.group(1).split(","):
                    if "->" in pair:
                        a, b = (x.strip() for x in pair.split("->"))
                        rename[a] = b
            old = _old_node(old_tree, m.group("path"), m.group("fn"))
            where = f"{fname}:{node.name} <- {m.group('path')}:{m.group('fn')}:{m.group('line')}"
            if old is None:
                bad.append(f"{where}: OLD def not found")
                continue
            if old.lineno != int(m.group("line")):
                bad.append(f"{where}: OLD def is at line {old.lineno}")
            a, b = _norm(old), _norm(node, rename)
            if "cut:" in rest:
                diff = list(difflib.unified_diff(a.splitlines(), b.splitlines(), "OLD", "new", lineterm="", n=1))
                cuts.append((where, rest.split("cut:", 1)[1].strip(), diff))
            elif a != b:
                bad.append(f"{where}: body differs from OLD but the tag lists no cut")
    with open(report, "w") as fh:
        fh.write(f"# from-tag report: {seen} tags, {len(cuts)} with cuts, {len(bad)} problems\n\n")
        for where, why, diff in cuts:
            fh.write(f"## {where}\ncut: {why}\n\n```diff\n" + "\n".join(diff[:400]) + "\n```\n\n")
    assert seen > 0, "no # from: tags found"
    assert not bad, "\n".join(bad[:60])


def test_new_ids_named():
    ids = [NEW.search(t).group("id") for _, _, tags in _entries() for t in tags if NEW.search(t)]
    assert all(i.strip() for i in ids)
