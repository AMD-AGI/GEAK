"""MKSLIM2 WP-D1: framework version drift breaks at most the labelled example, never fixed code; the skill text says
how to adapt.

A fake vLLM / SGLang whose version string changed and whose internals moved (renamed attributes, a moved class) is put
first on ``sys.path``. Then (1) every fixed module (the inventory's ``fixed_files``: both judges, mk_runtime, mkut,
prepare_direct, op_templates params) imports exactly as without it, and ``check_interface.py`` gives the same report
on a fixture task; (2) the vendored example shims (``fw_vllm.py``, ``fw_sglang.py``) refuse the moved interface
loudly (``UNKNOWN_INTERFACE <cap>``) instead of guessing; (3) references/layer-framework.md holds the version labels,
the adaptation steps and the touch points of every example file, and every in-tree shim carries a WRITTEN FOR label.
"""
import importlib.util
import json
import os
import re
import subprocess
import sys

import pytest

import example_hooks

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KUT = os.path.dirname(LAYER)
REPO = os.path.abspath(os.path.join(LAYER, *[os.pardir] * 5))
EX = os.path.join(LAYER, "examples")
REF = os.path.join(KUT, "references", "layer-framework.md")
FIX_TASK = os.path.join(LAYER, "tests", "fixtures", "old_tasks", "T13")

FAKE = {
    # vLLM 0.99: the KV-cache layer-config API renamed again, Attention's KV accessor renamed
    "vllm/__init__.py": "__version__ = '0.99.0+gdeadbee'\n",
    "vllm/v1/__init__.py": "", "vllm/v1/worker/__init__.py": "", "vllm/v1/worker/gpu/__init__.py": "",
    "vllm/v1/worker/gpu/attn_utils.py": "def get_kv_cache_layout_plan(*a, **k):\n    return {}\n",
    "vllm/model_executor/__init__.py": "", "vllm/model_executor/layers/__init__.py": "",
    "vllm/model_executor/layers/attention.py": "class Attention:\n    def kv_cache_plan(self):\n        return None\n",
    # SGLang 0.9: OwedOutput renamed, ServerArgs' graph switches renamed
    "sglang/__init__.py": "__version__ = '0.9.0'\n",
    "sglang/srt/__init__.py": "", "sglang/srt/layers/__init__.py": "", "sglang/srt/layers/layer_boundary/__init__.py": "",
    "sglang/srt/layers/layer_boundary/residual/__init__.py": "",
    "sglang/srt/layers/layer_boundary/residual/stream.py": "class ResidualStream:\n    pass\n\n\nclass DeferredOutput:\n    pass\n",
}


@pytest.fixture(scope="module")
def fake_fw(tmp_path_factory):
    root = tmp_path_factory.mktemp("fake_fw")
    for rel, body in FAKE.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body)
    return str(root)


def _py(code, path_first=None, cwd=None):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    if path_first:
        env["PYTHONPATH"] = path_first + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=300, env=env,
                          cwd=cwd or LAYER)


def _fcs():
    spec = importlib.util.spec_from_file_location("_t_fcs_drift", os.path.join(LAYER, "tools", "fixed_code_symbols.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


IMPORT_ALL = r"""
import importlib, importlib.util, json, os, sys
repo, rels = sys.argv_repo, sys.argv_rels
vers = []
for fw in ("vllm", "sglang"):          # imported FIRST: the fake (moved) one when it is first on the path
    try:
        vers.append(getattr(importlib.import_module(fw), "__version__", None))
    except ImportError:
        vers.append(None)
out = {}
for rel in rels:
    path = os.path.join(repo, rel)
    if "/runtime/mk_runtime/" in rel:
        rt = os.path.join(repo, "kernel_workflow/layer_author/runtime")
        sys.path.insert(0, rt)
        name = "mk_runtime." + os.path.basename(rel)[:-3]
        try:
            importlib.import_module(name); out[rel] = "ok"
        except ImportError as e:
            out[rel] = "dep:" + type(e).__name__
        except Exception as e:
            out[rel] = "ERR:" + type(e).__name__ + ":" + str(e)[:200]
        sys.path.remove(rt)
        continue
    sys.path.insert(0, os.path.dirname(path))
    name = "_fx_" + str(len(out))
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s); sys.modules[name] = m
    try:
        s.loader.exec_module(m); out[rel] = "ok"
    except ImportError as e:
        out[rel] = "dep:" + type(e).__name__
    except Exception as e:
        out[rel] = "ERR:" + type(e).__name__ + ":" + str(e)[:200]
    sys.path.pop(0)
out["_versions"] = vers
print(json.dumps(out))
"""


def _fixed_rels():
    rels = []
    for rel in _fcs().fixed_files(REPO):
        if "/op_templates/" in rel and not os.path.basename(rel).startswith(("params", "op_model")):
            continue        # FlyDSL device code: needs flydsl; the inventory scans it instead
        rels.append(rel)
    return rels


def _import_all(path_first):
    code = ("import sys\nsys.argv_repo = %r\nsys.argv_rels = %r\n" % (REPO, _fixed_rels())) + IMPORT_ALL
    r = _py(code, path_first=path_first)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_fixed_code_imports_the_same_under_a_moved_framework(fake_fw):
    """Fixed code does not touch the framework at import: same outcome per module with the fake (moved) framework
    first on sys.path as with whatever the test environment has (usually none)."""
    base = _import_all(None)
    drift = _import_all(fake_fw)
    assert drift.pop("_versions") == ["0.99.0+gdeadbee", "0.9.0"]          # the fake one was importable
    base.pop("_versions", None)
    assert drift == base
    assert not [r for r, v in drift.items() if v.startswith("ERR")], drift


def test_check_interface_report_unchanged_under_a_moved_framework(fake_fw):
    tool = os.path.join(LAYER, "tools", "check_interface.py")
    code = ("import runpy, sys\nsys.argv = [%r, '--task', %r, '--json']\n"
            "try:\n    runpy.run_path(%r, run_name='__main__')\nexcept SystemExit as e:\n    print('EXIT', e.code)\n"
            % (tool, FIX_TASK, tool))
    a, b = _py(code), _py(code, path_first=fake_fw)
    assert a.stdout and a.stdout == b.stdout, (a.stdout[-800:], b.stdout[-800:], b.stderr[-800:])


SHIM_DRIFT = r"""
import importlib.util, json, sys
hooks, shim, caps = sys.argv_hooks
sys.path.insert(0, hooks)
def load(name):
    s = importlib.util.spec_from_file_location(name, hooks + "/" + name + ".py")
    m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
out = {}
if True:
    m = load(shim)
    for cap in caps:
        try:
            out[shim + ":" + cap] = "value:" + str(m.UC.variant(m.SHIM, m.CAPS, cap))
        except m.UC.UnknownInterface as e:
            out[shim + ":" + cap] = str(e)
print(json.dumps(out))
"""


@pytest.mark.parametrize("fw", ["vllm", "sglang"])
def test_the_labelled_example_refuses_the_moved_interface(fake_fw, fw):
    """The example (the task's vendored copy) is where a release shows: its capability detectors find none of the
    variants they implement and stop with UNKNOWN_INTERFACE naming the capability (never a silent guess)."""
    hooks = example_hooks.hooks_dir(fw)
    shim, caps = {"vllm": ("fw_vllm", ("kv_api", "module_kv")), "sglang": ("fw_sglang", ("owed_all_reduce",))}[fw]
    r = _py("import sys\nsys.argv_hooks = %r\n" % ((hooks, shim, caps),) + SHIM_DRIFT, path_first=fake_fw, cwd=hooks)
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert len(out) == len(caps)
    for key, msg in out.items():
        assert msg.startswith("UNKNOWN_INTERFACE ") and key.split(":")[1] in msg, (key, msg)


# -- the skill text: labels, steps, touch points ------------------------------------------------------------------

STEPS = ("Identify the build", "Vendor the nearest example", "Find what moved", "Edit one task-local helper per interface",
         "Re-stamp what pins bytes", "Capture, then validate the interface", "Let the unchanged judges decide",
         "Record it")


def _ref():
    with open(REF) as fh:
        return fh.read()


def _section(text, n):
    m = re.search(rf"^## {n}\. .*?(?=^## {n + 1}\. |\Z)", text, re.S | re.M)
    assert m, f"no section {n}"
    return m.group(0)


def test_reference_names_the_adaptation_steps():
    s3 = _section(_ref(), 3)
    got = re.findall(r"^\d+\. \*\*(.+?)\.\*\*", s3, re.M)
    assert tuple(got) == STEPS, got
    for must in ("vendor_hooks.py", "--proven", "check_interface.py", "UNKNOWN_INTERFACE", "KNOWN_SHA",
                 "meta.framework", "variants_ran", "Never edit `layer/judge/`"):
        assert must in s3, must
    with open(os.path.join(KUT, "references", "layer-ut.md")) as fh:
        assert "references/layer-framework.md" in fh.read()


def test_every_in_tree_shim_is_labelled_and_listed():
    s1 = _section(_ref(), 1)
    shims = sorted(os.path.relpath(os.path.join(d, f), EX) for d, _, fs in os.walk(EX) for f in fs
                   if f == "layer_hooks.py")
    assert shims
    for rel in shims:
        with open(os.path.join(EX, rel)) as fh:
            head = " ".join(fh.read(3000).split())
        m = re.search(r"WRITTEN FOR (vLLM|SGLang) (\S+) \(commit ([0-9a-f]+)", head)
        assert m and "EXAMPLE, NOT A DEPENDENCY" in head, rel
        assert m.group(2) in s1 and m.group(3) in s1, (rel, m.groups())
        assert os.path.dirname(rel).replace(os.sep, "/") in s1, rel


def test_every_example_file_has_its_touch_points():
    text = _ref()
    s4, s5, s6 = _section(text, 4), _section(text, 5), _section(text, 6)
    vh = example_hooks.vh()
    for fw in ("vllm", "sglang"):
        for f in vh.sources(fw):
            if f in ("__init__.py", "probe_seq.py", "facts_writer.py", "mt_cases.py", "ut_contract.py"):
                continue                     # the neutral half: §2
            assert re.search(rf"`{re.escape(f[:-3])}(\.py)?`", s4), f"{fw}: {f} has no touch-point row in §4"
        for f in vh.RETIRED[fw]:
            assert f"`{f[:-3]}`" in s5 and f[:-3] in s6, f
    s2 = _section(text, 2)
    for f in ("facts_writer.py", "probe_seq.py", "mt_cases.py", "ut_contract.py", "generate_meta.py"):
        assert f in s2, f
    for shim in vh.RETIRED_SHIMS:
        assert shim in s6, shim
