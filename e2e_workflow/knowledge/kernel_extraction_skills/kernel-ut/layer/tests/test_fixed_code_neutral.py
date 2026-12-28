"""MKSLIM: fixed code (both judges, mk_runtime, op_templates device code, prepare_direct) does not depend on a
framework version's internals. (1) Every framework name left in fixed CODE is listed with a class and a reason
(layer/interface/fixed_code_symbols.json, tools/fixed_code_symbols.py); none is a framework import. (2) Every fixed
module imports with vllm / sglang / aiter unimportable. (3) Version drift on CPU: a fake framework whose module
layout / attribute names / version string changed leaves fixed code working (the version-internal entries take
their stated fallback); only examples (method) need adapting."""
import importlib.util
import json
import os
import subprocess
import sys
import types

import pytest

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.abspath(os.path.join(LAYER, *[os.pardir] * 5))
LA = os.path.join(REPO, "kernel_workflow", "layer_author")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


FCS = _load(os.path.join(LAYER, "tools", "fixed_code_symbols.py"), "_t_fcs")


def test_inventory_is_current_and_classified():
    doc = FCS.load()
    assert FCS.problems(REPO, doc) == []
    classes = {e["class"] for es in doc["files"].values() for e in es}
    assert classes <= set(FCS.CLASSES)
    assert all(e["reason"].strip() for es in doc["files"].values() for e in es)


def test_inventory_catches_a_new_framework_dependency(tmp_path):
    """A version branch / framework attribute added to fixed code is reported until it is classified."""
    import shutil
    rels = FCS.fixed_files(REPO)
    for rel in rels:
        os.makedirs(tmp_path / os.path.dirname(rel), exist_ok=True)
        shutil.copy2(os.path.join(REPO, rel), tmp_path / rel)
    # op_templates dirs must exist for fixed_files(); copied above. Inject a framework version branch:
    p = tmp_path / "kernel_workflow/layer_author/runtime/mk_runtime/scratch.py"
    p.write_text(p.read_text() + "\nimport vllm\nif vllm.__version__ >= '0.33':\n    LAYOUT = vllm.v2_layout\n")
    probs = FCS.problems(str(tmp_path), FCS.load())
    assert any("imports vllm" in x for x in probs)
    assert any("'__version__'" in x and "scratch.py" in x for x in probs)
    assert any("'v2_layout'" not in x for x in probs)


def test_inventory_lists_a_new_launcher_fallback_name(tmp_path):
    """WP-T / MKSLIM3-T1: a framework name added to the deprecated legacy table (op_templates/legacy_fields.json), or a
    literal FALLBACK_FIELDS table put back into a launcher, is reported until it is listed, although no PAT matches it
    (the launchers read non-port arguments by role, as the KV handle's mk_fields declares them)."""
    import json
    import shutil
    rels = FCS.fixed_files(REPO)
    assert "kernel_workflow/layer_author/knowledge/op_templates/legacy_fields.json" in rels
    for rel in rels:
        os.makedirs(tmp_path / os.path.dirname(rel), exist_ok=True)
        shutil.copy2(os.path.join(REPO, rel), tmp_path / rel)
    p = tmp_path / "kernel_workflow/layer_author/knowledge/op_templates/legacy_fields.json"
    doc = json.loads(p.read_text())
    doc["ops"]["decode_attention"]["block_table"].append("blk_tbl_new")
    p.write_text(json.dumps(doc))
    p = tmp_path / "kernel_workflow/layer_author/knowledge/op_templates/decode_attention/mk_stage.py"
    src = p.read_text()
    assert "FALLBACK_FIELDS" not in src
    p.write_text(src + '\nFALLBACK_FIELDS = {"block_table_v2": ("blk_tbl_v2",)}\n')
    probs = FCS.problems(str(tmp_path), FCS.load())
    assert any("fallback_field 'decode_attention block_table: blk_tbl_new' not listed" in x for x in probs), probs
    assert any("fallback_field 'block_table_v2: blk_tbl_v2' not listed" in x for x in probs), probs


BLOCKER = r"""
import sys, importlib.abc
class _Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in ('vllm', 'sglang', 'aiter', 'flashinfer'):
            raise ImportError('framework import blocked: ' + name)
        return None
sys.meta_path.insert(0, _Block())
"""


def _fixed_modules():
    out = []
    for rel in FCS.fixed_files(REPO):
        if "/op_templates/" in rel and not os.path.basename(rel).startswith(("params", "op_model")):
            continue        # FlyDSL device code: needs flydsl (GPU builds); scanned by the inventory instead
        out.append(rel)
    return out


@pytest.mark.parametrize("rel", _fixed_modules())
def test_fixed_module_imports_without_any_framework(rel):
    path = os.path.join(REPO, rel)
    if "/runtime/mk_runtime/" in rel:       # a package (relative imports): import it as mk_runtime.<name>
        mod = "mk_runtime." + os.path.basename(rel)[:-3]
        code = BLOCKER + (f"import importlib, sys\nsys.path.insert(0, {os.path.join(LA, 'runtime')!r})\n"
                          f"try:\n    importlib.import_module({mod!r})\nexcept ImportError as e:\n"
                          "    if 'framework import blocked' in str(e): raise\n    print('SKIP-DEP', e)\n")
    else:
        code = None
    code = code or BLOCKER + (f"import importlib.util, sys\nsys.path.insert(0, {os.path.dirname(path)!r})\n"
                      f"sys.path.insert(0, {os.path.join(LA, 'runtime')!r})\n"
                      f"s = importlib.util.spec_from_file_location('_fx', {path!r})\nm = importlib.util.module_from_spec(s)\nsys.modules['_fx'] = m\n"
                      "try:\n    s.loader.exec_module(m)\nexcept ImportError as e:\n"
                      "    if 'framework import blocked' in str(e): raise\n    print('SKIP-DEP', e)\n")
    r = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=120,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), cwd=str(os.path.dirname(path)))
    assert "framework import blocked" not in r.stderr, r.stderr[-1500:]
    assert r.returncode == 0 or "SKIP-DEP" in r.stdout, r.stderr[-1500:]


# -- version drift on the version-internal entries of mk_runtime/guard.py ----------------------------------------

@pytest.fixture()
def guard():
    sys.path.insert(0, os.path.join(LA, "runtime"))
    try:
        yield _load(os.path.join(LA, "runtime", "mk_runtime", "guard.py"), "_t_guard_drift")
    finally:
        sys.path.remove(os.path.join(LA, "runtime"))


@pytest.fixture()
def fake_framework(monkeypatch):
    """A fake 'vllm' whose version moved and whose MoE router module moved (module path renamed)."""
    pkg = types.ModuleType("vllm")
    pkg.__version__ = "0.99.0+gdeadbee"
    monkeypatch.setitem(sys.modules, "vllm", pkg)
    moved = types.ModuleType("vllm.moe.routing.grouped_topk")          # the router moved in this version
    moved.envs = types.SimpleNamespace(VLLM_BATCH_INVARIANT=True)
    monkeypatch.setitem(sys.modules, moved.__name__, moved)
    monkeypatch.delitem(sys.modules, "vllm.model_executor.layers.fused_moe.router.grouped_topk_router",
                        raising=False)
    return pkg


def test_drift_version_string_is_compared_not_branched(guard, fake_framework):
    inst = guard.installed_framework("vllm")
    assert inst["version"] in ("0.99.0+gdeadbee",) or inst["how"] == "importlib.metadata"
    st = guard.check_framework({"name": "vllm", "version": "0.32.1rc1"},
                               {"name": "vllm", "version": "0.99.0+gdeadbee", "commit": "deadbee", "how": "x"})
    assert st["status"] == "mismatch" and st["problems"]          # a moved version is refused, never reinterpreted
    st = guard.check_framework({"name": "vllm", "version": "0.99.0+gdeadbee"},
                               {"name": "vllm", "version": "0.99.0+gdeadbee", "commit": "deadbee", "how": "x"})
    assert st["status"] == "match"


def test_drift_router_moved_fails_closed_unless_declared(guard, fake_framework):
    class Adapter:
        pass
    state, problem = guard.moe_topk_order(Adapter())
    assert state == "refused" and "MK_TOPK_ORDER_INDEPENDENT" in problem     # stricter, never a silent pass

    class Declared:
        MK_TOPK_ORDER_INDEPENDENT = True
    assert guard.moe_topk_order(Declared()) == ("declared", None)          # the neutral declaration


def test_drift_backend_probes_are_data_not_code(guard):
    """A version that renamed the backend attribute: the probe set recorded with the facts (mk_guard.json
    backends_probes) names the new attribute; guard.py is not edited."""
    class QM:
        moe_backend_v2 = "TRITON"                    # new attribute name, old one (fp8_backend) absent

    class Mod:
        quant_method = QM()
    probes = {"quant_method": ["moe_backend_v2"], "module": [], "tensor": []}
    assert guard.probes_problems(probes) == []
    rec = {"experts": guard.backend_facts(Mod(), probes)}
    assert rec["experts"] == {"quant_method": "QM", "quant_method.moe_backend_v2": "TRITON"}

    class Owner:
        experts = Mod()
    assert guard.check_backends(Owner(), rec, probes) == []
    Owner.experts.quant_method.moe_backend_v2 = "AITER"    # the server picked another backend: refused
    assert guard.check_backends(Owner(), rec, probes)
    Owner.experts.quant_method.moe_backend_v2 = "TRITON"


def test_inventory_doc_lists_every_class():
    with open(FCS.LIST) as fh:
        doc = json.load(fh)
    assert doc["classes"] == FCS.CLASSES
