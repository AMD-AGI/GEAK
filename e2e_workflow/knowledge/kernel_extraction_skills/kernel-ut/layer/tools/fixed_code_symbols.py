"""Inventory of framework symbols in FIXED code (MKSLIM): the two judges, mk_runtime, op_templates device code,
prepare_direct. Fixed code must not depend on a vLLM / SGLang version's internals; every framework name still in its
CODE (imports, string constants, attribute / variable / function names -- comments and docstrings excluded) is
listed with a class and a reason in ``layer/interface/fixed_code_symbols.json``.

    python3 -B layer/tools/fixed_code_symbols.py check [--repo R]     exit 1: an unlisted / unclassified / stale entry
    python3 -B layer/tools/fixed_code_symbols.py write [--repo R]     refresh the list (keeps classes / reasons;
                                                                       new entries get class UNCLASSIFIED)
Classes: see ``CLASSES``. Method code (examples, tools, skills text) is not scanned: that is where framework
internals belong; except the tools an agent runs as-is without editing (``FIXED_TOOLS``, MKSLIM4-A: plan_controls,
whose framework control bodies are examples, ``layer/examples/<fw>/control_bodies_<fw>.py``). An op template launcher (``op_templates/<op>/mk_stage.py``) reads what is not a port by role, as the
step's KV handle declares it (``kv.mk_fields``, interface README §6); it names no framework field. The DEPRECATED names
tried in a workspace prepared with --legacy-fields are one data file, ``op_templates/legacy_fields.json``: each name is
listed (kind ``fallback_field``, value ``<op> <role>: <dotted path>``), whether or not it matches PAT; so is a literal
``FALLBACK_FIELDS`` table in a launcher (value ``<role>: <dotted path>``), should one come back.
"""
import argparse
import ast
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *[os.pardir] * 6))
KUT = "e2e_workflow/knowledge/kernel_extraction_skills/kernel-ut/layer"
LA = "kernel_workflow/layer_author"
LIST = os.path.join(HERE, os.pardir, "interface", "fixed_code_symbols.json")
PAT = re.compile(r"vllm|sglang|aiter|flashinfer|forward_batch|ForwardBatch|attn_metadata|forward_context|"
                 r"__version__|deepseek|minimax|qwen|glm", re.I)
IMPORT_FORBIDDEN = re.compile(r"^(vllm|sglang|aiter|flashinfer)(\.|$)")
CLASSES = {
    "text": "a problem / hint / log string or a numerics-case description naming a framework: text only, no "
            "behaviour depends on the framework's code",
    "harness_label": "the label of a task-owned harness (meta.layer_harness, hook file names) recorded in frozen "
                     "tasks: a label of method code, not a framework internal; version-independent",
    "framework_name": "a framework NAME (vllm / sglang) keying a neutral rule (meta.framework.name, regime "
                      "framework); version-independent; an unknown name takes the stated fallback",
    "env_name": "a deployment env / flag name recorded in the frozen task (meta.regime.env, serve flags): the judge "
                "compares recorded values; an unknown / absent name has no effect beyond the recorded value",
    "numerics_label": "the name of a numeric order / layout / case the device code implements itself (named after "
                      "where it was observed); no framework code is imported or called",
    "version_internal": "a framework internal (module path, attribute, message text of a framework error) with a "
                        "neutral fallback when absent; the reason says which and the test that shows it",
    "data_default": "the DEFAULT value of a task-data field (mk_guard.json / meta.framework, MKSLIM4-B): fixed code "
                    "reads the name from the task's data and uses this literal only when the data has none (tasks "
                    "frozen before the field); a framework version with other names is handled by recording the "
                    "field, never by editing the code; an absent / renamed name reads as missing (fail closed); "
                    "the reason names the field and the test",
}


# tools agents run as-is (not adapted per framework version): scanned like fixed code (MKSLIM4-A)
FIXED_TOOLS = (f"{KUT}/tools/plan_controls.py",)


def fixed_files(repo):
    out = []
    for d in (f"{KUT}/judge", f"{LA}/judge", f"{LA}/runtime/mk_runtime"):
        out += [f"{d}/{f}" for f in sorted(os.listdir(os.path.join(repo, d))) if f.endswith(".py")]
    out += [f"{KUT}/mkut.py", f"{LA}/skills/layer-direct/tools/prepare_direct.py"] + list(FIXED_TOOLS)
    root = os.path.join(repo, LA, "knowledge", "op_templates")
    for dp, ds, fs in os.walk(root):
        ds[:] = sorted(x for x in ds if x not in ("tests", "__pycache__"))
        out += [os.path.relpath(os.path.join(dp, f), repo) for f in sorted(fs)
                if f.endswith(".py") or (dp == root and f == LEGACY_FIELDS)]
    return out


LEGACY_FIELDS = "legacy_fields.json"


def legacy_fields(path):
    """``[(op, role, name)]`` of ``op_templates/legacy_fields.json`` (``{"ops": {op: {role: [names]}}}``)."""
    with open(path) as fh:
        ops = json.load(fh).get("ops") or {}
    return [(op, role, x) for op, roles in ops.items() for role, names in roles.items() for x in names]


def fallback_fields(tree):
    """``[(role, name)]`` of a module-level literal ``FALLBACK_FIELDS = {role: (names...)}`` (op template launchers)."""
    out = []
    for n in tree.body:
        if isinstance(n, ast.Assign) and [t.id for t in n.targets if isinstance(t, ast.Name)] == ["FALLBACK_FIELDS"]:
            for role, names in ast.literal_eval(n.value).items():
                out += [(role, x) for x in names]
    return out


def scan_file(path):
    if os.path.basename(path) == LEGACY_FIELDS:
        return [("fallback_field", f"{op} {role}: {name}") for op, role, name in legacy_fields(path)]
    tree = ast.parse(open(path).read())
    docs = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.body and \
                isinstance(n.body[0], ast.Expr) and isinstance(getattr(n.body[0], "value", None), ast.Constant):
            docs.add(id(n.body[0].value))
    found = []
    if "/op_templates/" in path.replace(os.sep, "/") and os.path.basename(path) == "mk_stage.py":
        found += [("fallback_field", f"{role}: {name}") for role, name in fallback_fields(tree)]
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in n.names] + ([n.module] if isinstance(n, ast.ImportFrom) and n.module else [])
            for x in names:
                if x and PAT.search(x):
                    found.append(("import", x))
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs and PAT.search(n.value):
            found.append(("str", n.value.strip()[:100]))
        elif isinstance(n, ast.Attribute) and PAT.search(n.attr):
            found.append(("attr", n.attr))
        elif isinstance(n, ast.Name) and PAT.search(n.id):
            found.append(("name", n.id))
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and PAT.search(n.name):
            found.append(("def", n.name))
    return found


def scan(repo):
    out = {}
    for rel in fixed_files(repo):
        items = {}
        for k, v in scan_file(os.path.join(repo, rel)):
            items[(k, v)] = items.get((k, v), 0) + 1
        if items:
            out[rel] = items
    return out


def load(path=LIST):
    if not os.path.isfile(path):
        return {"schema": "mk.fixed_code_symbols/1", "classes": CLASSES, "files": {}}
    with open(path) as fh:
        return json.load(fh)


def problems(repo, doc):
    got, out = scan(repo), []
    listed = {(f, e["kind"], e["value"]): e for f, es in doc.get("files", {}).items() for e in es}
    for f, items in got.items():
        for (k, v), n in items.items():
            if k == "import" and IMPORT_FORBIDDEN.match(v):
                out.append(f"{f}: imports {v} (fixed code never imports a framework)")
            e = listed.get((f, k, v))
            if e is None:
                out.append(f"{f}: {k} {v!r} not listed in interface/fixed_code_symbols.json")
            elif e.get("class") not in CLASSES or not str(e.get("reason") or "").strip():
                out.append(f"{f}: {k} {v!r} has no class / reason")
            elif e.get("count") != n:
                out.append(f"{f}: {k} {v!r} count {n} != listed {e.get('count')}")
    for (f, k, v) in listed:
        if (k, v) not in got.get(f, {}):
            out.append(f"{f}: {k} {v!r} listed but no longer in the code (stale: run write)")
    return out


def write(repo, doc):
    got = scan(repo)
    old = {(f, e["kind"], e["value"]): e for f, es in doc.get("files", {}).items() for e in es}
    files = {}
    for f in sorted(got):
        es = []
        for (k, v), n in sorted(got[f].items()):
            e = old.get((f, k, v), {})
            es.append({"kind": k, "value": v, "count": n, "class": e.get("class", "UNCLASSIFIED"),
                       "reason": e.get("reason", "")})
        files[f] = es
    doc = {"schema": "mk.fixed_code_symbols/1", "classes": CLASSES, "files": files}
    with open(LIST, "w") as fh:
        json.dump(doc, fh, indent=1, sort_keys=False)
        fh.write("\n")
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "write", "summary"])
    ap.add_argument("--repo", default=REPO)
    a = ap.parse_args(argv)
    doc = load()
    if a.cmd == "write":
        doc = write(a.repo, doc)
        print(f"FIXED_CODE_SYMBOLS: {sum(len(v) for v in doc['files'].values())} entries -> {LIST}")
        return 0
    if a.cmd == "summary":
        from collections import Counter
        c = Counter(e["class"] for es in doc["files"].values() for e in es)
        print(json.dumps(dict(c), indent=1))
        return 0
    p = problems(a.repo, doc)
    for x in p:
        print(x)
    print(f"FIXED_CODE_SYMBOLS: {'OK' if not p else f'{len(p)} problem(s)'}")
    return 1 if p else 0


if __name__ == "__main__":
    sys.exit(main())
