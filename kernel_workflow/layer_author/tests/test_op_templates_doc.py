"""skills/layer-direct/references/op_templates.md §1 (the library table) is the op template library as it is: the
templates ``stage_templates.available()`` finds, their ``provenance.json`` version and the backend tables whose ops
name them. Adding / bumping a template or a table op without updating the row fails here (WP-D2a)."""
import glob
import importlib.util
import json
import os
import re

LA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOC = os.path.join(LA, "skills", "layer-direct", "references", "op_templates.md")
KNOW = os.path.join(LA, "knowledge")


def _stage_templates():
    p = os.path.join(LA, "skills", "layer-contract", "tools", "stage_templates.py")
    spec = importlib.util.spec_from_file_location("_doc_stage_templates", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def library():
    """``{op: (version, sorted tables)}`` from the tree."""
    tables = {}
    for p in sorted(glob.glob(os.path.join(KNOW, "backends", "*", "*.json"))):
        with open(p) as fh:
            t = json.load(fh)
        fw = os.path.basename(os.path.dirname(p))
        for o in (t.get("ops") or {}).values():
            if o.get("template"):
                tables.setdefault(o["template"], set()).add(f"{fw}/{t['backend']}")
    out = {}
    for op in _stage_templates().available():
        with open(os.path.join(KNOW, "op_templates", op, "provenance.json")) as fh:
            out[op] = (json.load(fh).get("version"), sorted(tables.get(op, ())))
    return out, tables


def documented():
    """``{op: (version, sorted tables)}`` from the §1 table of op_templates.md."""
    with open(DOC) as fh:
        sec = fh.read().split("## 1. Library", 1)[1].split("\n## ", 1)[0]
    out = {}
    for ln in sec.splitlines():
        m = re.match(r"\| `(\w+)` \| (\d+) \| ([^|]*) \|", ln)
        if m:
            out[m.group(1)] = (int(m.group(2)), sorted(x.strip() for x in m.group(3).split(",") if x.strip()))
    return out


def test_library_table_matches_the_templates():
    lib, _ = library()
    doc = documented()
    assert lib, "no op template found"
    assert sorted(doc) == sorted(lib), f"documented {sorted(doc)} != library {sorted(lib)}"
    bad = {op: {"doc": doc[op], "tree": lib[op]} for op in lib if doc[op] != lib[op]}
    assert not bad, bad


def test_every_table_template_exists():
    lib, tables = library()
    assert not set(tables) - set(lib), f"backend tables name templates not in the library: {set(tables) - set(lib)}"


def test_skills_link_the_reference():
    with open(os.path.join(LA, "skills", "layer-direct", "SKILL.md")) as fh:
        assert "references/op_templates.md" in fh.read()
    with open(os.path.join(LA, "skills", "layer-contract", "SKILL.md")) as fh:
        assert "skills/layer-direct/references/op_templates.md" in fh.read()
