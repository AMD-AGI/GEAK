"""MKSLIM3-T1: the example hooks' KV handle classes declare ``mk_fields`` (interface README §6 "KV handle fields"): the
op template launchers (``layer_author/knowledge/op_templates/<op>/mk_stage.py``) refuse a role the handle does not
declare, so a task frozen from the current examples needs no opt-in. ``examples/proven_mk_fields.json`` (written by
``vendor_hooks.py --proven``) declares the proven package's classes with the same paths."""
import ast
import json
import os
import subprocess
import sys

import pytest

import example_hooks

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.abspath(os.path.join(LAYER, *[os.pardir] * 5))
TEMPLATES = os.path.join(REPO, "kernel_workflow", "layer_author", "knowledge", "op_templates")
PROVEN = os.path.join(LAYER, "examples", "proven_mk_fields.json")
CLASSES = {"vllm": {"cases_vllm": ("DecodeKV", "MultiKV")},
           "sglang": {"cases_sglang_mt": ("VerifyKV",), "cases_sglang": ("DecodeKV",)}}
DUMP = r"""
import importlib.util, json, os, sys
d, spec = sys.argv[1], json.loads(sys.argv[2])
sys.path.insert(0, d)
out = {}
for mod, classes in spec.items():
    s = importlib.util.spec_from_file_location(mod, os.path.join(d, mod + ".py"))
    m = importlib.util.module_from_spec(s); sys.modules[mod] = m; s.loader.exec_module(m)
    for c in classes:
        out[c] = getattr(m, c).mk_fields
print(json.dumps(out))
"""


def _declared(fw):
    """{class: mk_fields} of the tree package's classes (a subprocess: the hook modules load their siblings)."""
    r = subprocess.run([sys.executable, "-B", "-c", DUMP, example_hooks.hooks_dir(fw), json.dumps(CLASSES[fw])],
                       capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout)


def _launcher_roles():
    out = set()
    for op in sorted(os.listdir(TEMPLATES)):
        p = os.path.join(TEMPLATES, op, "mk_stage.py")
        if os.path.isfile(p):
            for n in ast.parse(open(p).read()).body:
                if isinstance(n, ast.Assign) and [t.id for t in n.targets if isinstance(t, ast.Name)] == ["ROLES"]:
                    out |= set(ast.literal_eval(n.value))
    return out


def _paths_ok(decl):
    return all(v is None or (isinstance(v, str) and v) or
               (isinstance(v, list) and v and all(isinstance(x, str) and x for x in v)) for v in decl.values())


@pytest.mark.parametrize("fw", ["vllm", "sglang"])
def test_tree_kv_classes_declare_launcher_roles(fw):
    roles = _launcher_roles()
    assert roles, "no ROLES in the op template launchers"
    for cls, decl in _declared(fw).items():
        assert isinstance(decl, dict) and decl, cls
        assert set(decl) <= roles, (cls, sorted(set(decl) - roles))
        assert _paths_ok(decl), cls
    got = _declared(fw)
    if fw == "sglang":       # verify = the decode handle + Q and the prefix-lengths marker
        assert got["VerifyKV"] == dict(got["DecodeKV"], q_per_req="q_per_req", verify_seq_lens="verify_seq_lens")
        for role in ("k_cache", "v_cache", "token_table", "table_rows", "seq_lens_i32", "slot_mapping"):
            assert role in got["DecodeKV"], role
    else:
        for role in ("cache", "block_table", "seq_lens", "slot_mapping", "k_scale", "v_scale", "cos_sin_cache"):
            assert role in got["DecodeKV"], role
        for role in ("cache_bufs", "cache_tables", "cache_slots", "cache_seq_lens", "module_cache", "module_name"):
            assert role in got["MultiKV"], role


@pytest.mark.parametrize("fw", ["vllm", "sglang"])
def test_proven_declaration_is_the_tree_one(fw):
    """The proven classes are the tree's (byte-identical but for mk_fields) + subclasses declaring what their bases do."""
    proven = json.load(open(PROVEN))["frameworks"][fw]["classes"]
    got = _declared(fw)
    for cls, decl in got.items():
        assert proven[cls] == decl, cls
    alias = {"vllm": {"VerifyKV": "DecodeKV", "VerifyMultiKV": "MultiKV"},
             "sglang": {"Dsv4KV": "DecodeKV", "Dsv4VerifyKV": "VerifyKV"}}[fw]
    assert set(proven) == set(got) | set(alias)
    for cls, base in alias.items():
        assert proven[cls] == proven[base], cls


def test_r1_knows_the_tree_sglang_bytes():
    """cases_sglang_r1 patches only modules whose sha256 it knows: the tree's mk_fields-declaring cases_sglang.py /
    cases_sglang_mt.py must be listed (beside the proven bytes)."""
    import hashlib
    d = example_hooks.hooks_dir("sglang")
    src = open(os.path.join(d, "cases_sglang_r1.py")).read()
    for f in ("cases_sglang.py", "cases_sglang_mt.py"):
        with open(os.path.join(d, f), "rb") as fh:
            assert hashlib.sha256(fh.read()).hexdigest() in src, f
