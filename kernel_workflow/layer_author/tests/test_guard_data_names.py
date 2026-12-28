"""MKSLIM4-B: the framework-specific names mk_runtime/guard.py reads are DATA (mk_guard.json, from meta.framework via
prepare_direct), the current literals are inventoried defaults (VERSION_ATTRS, MOE_TOPK_ROUTER, MOE_TOPK_SORTED_FLAGS,
BACKEND_PROBES*):

* data absent -> byte-for-byte the decisions of guard.py before the change (git object d677b07b; skipped without git
  history) -- the real-row harness is scratch/mkslim4/eq/guard_eq.py (129 real mk_guard.json, 0 diffs);
* data present -> the named module / flag / attribute chain / probe set is used;
* a renamed / missing framework attribute or module: reported (refused / unknown), never a crash;
* malformed data: a spec problem (refuses), never a silent default.
"""
import importlib.util
import json
import os
import subprocess
import sys
import types

import pytest

import direct_fakes as F

RT = os.path.join(F.LA, "runtime")
GUARD = os.path.join(RT, "mk_runtime", "guard.py")
BASE_REV = "d677b07b"


def _load(path, name):
    if RT not in sys.path:
        sys.path.insert(0, RT)
    spec = importlib.util.spec_from_file_location(f"mk_runtime.{name}", path)
    m = importlib.util.module_from_spec(spec)
    m.__package__ = "mk_runtime"
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


@pytest.fixture()
def G():
    return _load(GUARD, "_t4_guard")


@pytest.fixture()
def O(tmp_path):
    try:
        r = subprocess.run(["git", "-C", F.LA, "show", f"{BASE_REV}:./runtime/mk_runtime/guard.py"],
                           capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        r = None
    if r is None or r.returncode:
        pytest.skip(f"no git object {BASE_REV}")
    p = tmp_path / "guard_base.py"
    p.write_bytes(r.stdout)
    return _load(str(p), "_t4_guard_base")


ROUTER = "vllm.model_executor.layers.fused_moe.router.grouped_topk_router"


def _router(monkeypatch, name=ROUTER, **attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    monkeypatch.setitem(sys.modules, name, m)
    return m


class Plain:
    pass


class Declared:
    MK_TOPK_ORDER_INDEPENDENT = True


@pytest.mark.parametrize("state", ["absent", "mark", "mark1", "env", "env1", "env0", "envs_none"])
def test_defaults_decide_as_before(G, O, monkeypatch, state):
    monkeypatch.delitem(sys.modules, ROUTER, raising=False)
    attrs = {"mark": {"_mk_sorted_topk": True}, "mark1": {"_mk_sorted_topk": 1},
             "env": {"envs": types.SimpleNamespace(VLLM_BATCH_INVARIANT=True)},
             "env1": {"envs": types.SimpleNamespace(VLLM_BATCH_INVARIANT=1)},
             "env0": {"envs": types.SimpleNamespace(VLLM_BATCH_INVARIANT=0)}, "envs_none": {"envs": None}}
    if state != "absent":
        _router(monkeypatch, **attrs[state])
    for owner in (Plain(), Declared()):
        for rec in (None, {}, {"validated_on": "sorted", "env": "MK_SORTED_MOE_TOPK=1", "why": "x"}):
            assert G.moe_topk_order(owner, rec) == O.moe_topk_order(owner), (state, rec)
    assert G.MOE_TOPK_ROUTER == O.MOE_TOPK_ROUTER
    assert G.BACKEND_PROBES == O.BACKEND_PROBES and G.BACKEND_PROBES_V1 == O.BACKEND_PROBES_V1


@pytest.mark.parametrize("setup", [None, {"__version__": "1.2+gabcdef1"}, {"__version__": (0, 1)}, {},
                                   {"version": types.SimpleNamespace(__version__="3.4")},
                                   {"__version__": "", "version": types.SimpleNamespace(__version__="7")}])
def test_version_defaults_as_before(G, O, monkeypatch, setup):
    name = "mkslim4_fake_framework"
    monkeypatch.delitem(sys.modules, name, raising=False)
    if setup is not None:
        m = types.ModuleType(name)
        for k, v in setup.items():
            setattr(m, k, v)
        monkeypatch.setitem(sys.modules, name, m)
    assert G.installed_framework(name) == O.installed_framework(name)
    st = {"name": name, "version": "1.2+gabcdef1"}
    assert G.check_framework(st) == O.check_framework(st)


def test_backend_record_default_as_before(G, O):
    class QM:
        fp8_backend = "AITER"

    class Mod:
        quant_method = QM()
        aiter_bpreshuffled = True
    assert G.backend_record(Mod()) == O.backend_record(Mod())


def test_router_moved_named_by_data_is_sorted(G, monkeypatch):
    monkeypatch.delitem(sys.modules, ROUTER, raising=False)
    _router(monkeypatch, "fw.moe.routing.v2", config=types.SimpleNamespace(sort_topk=True))
    rec = {"validated_on": "sorted", "router_modules": ["fw.moe.routing.v2"], "sorted_flags": ["config.sort_topk"]}
    assert G.moe_topk_order(Plain(), rec) == ("sorted", None)
    assert G.moe_topk_order(Plain(), None)[0] == "refused"          # defaults: the old module is gone
    # the flag renamed again in the live build: read as not sorted -> refused (fail closed), never a crash
    sys.modules["fw.moe.routing.v2"].config = types.SimpleNamespace(sort_topk_v3=True)
    st, why = G.moe_topk_order(Plain(), rec)
    assert st == "refused" and "MK_TOPK_ORDER_INDEPENDENT" in why

    class Raises:
        @property
        def sort_topk(self):
            raise RuntimeError("boom")
    sys.modules["fw.moe.routing.v2"].config = Raises()
    assert G.moe_topk_order(Plain(), rec)[0] == "refused"
    assert G.moe_topk_order(Declared(), rec) == ("declared", None)


def test_version_attrs_named_by_data(G, monkeypatch):
    name = "mkslim4_fake_framework2"
    m = types.ModuleType(name)
    m.build_info = types.SimpleNamespace(version="9.9+gabcdef12")
    monkeypatch.setitem(sys.modules, name, m)
    assert G.installed_framework(name)["version"] is None                 # defaults: not found -> unknown
    got = G.installed_framework(name, ["__version__", "build_info.version"])
    assert got["version"] == "9.9+gabcdef12" and got["how"] == f"{name}.build_info.version"
    assert got["commit"] == "abcdef12"
    st = {"name": name, "version": "9.9+gabcdef12", "version_attrs": ["build_info.version"]}
    assert G.check_framework(st)["status"] == "match"
    del m.build_info                                                     # renamed in the live build: unknown
    assert G.check_framework(st)["status"] == "unknown"


def test_backend_record_with_a_recorded_probe_set(G):
    class QM:
        moe_backend_v2 = "TRITON"

    class Mod:
        quant_method = QM()
    probes = {"quant_method": ["moe_backend_v2"], "module": [], "tensor": []}
    rec = G.backend_record(Mod(), probes)
    assert rec["probes"] == probes and rec["backends"] == {"": {"quant_method": "QM",
                                                                "quant_method.moe_backend_v2": "TRITON"}}
    with pytest.raises(ValueError):
        G.backend_record(Mod(), {"quant_method": "fp8_backend"})


def _ks(tmp_path, G, **extra):
    ks = tmp_path / f"ks{len(list(tmp_path.iterdir()))}" / "kernel_src"
    ks.mkdir(parents=True)
    doc = {"schema": G.SCHEMA, "framework": {"name": "vllm", "version": "0.32"},
           "tensors": {"x": {"dtype": "torch.bfloat16", "rank": 1}}}
    for k, v in extra.items():
        doc[k] = dict(doc.get(k) or {}, **v) if isinstance(v, dict) else v
    (ks / G.GUARD_FILE).write_text(json.dumps(doc))
    return str(ks)


def test_malformed_data_is_a_spec_problem(G, tmp_path):
    base = set(G.load_spec(_ks(tmp_path, G, moe_topk_order={"validated_on": "sorted"}))["problems"])
    good = G.load_spec(_ks(tmp_path, G, moe_topk_order={"validated_on": "sorted", "router_modules": ["a.b"],
                                                        "sorted_flags": ["c"]},
                           framework={"version_attrs": ["v"]}))
    assert set(good["problems"]) == base
    bad = G.load_spec(_ks(tmp_path, G, moe_topk_order={"validated_on": "sorted", "router_modules": "a.b",
                                                       "sorted_flags": []}, framework={"version_attrs": [1]}))
    new = set(bad["problems"]) - base
    assert any("moe_topk_order.router_modules" in p for p in new)
    assert any("moe_topk_order.sorted_flags" in p for p in new)
    assert any("framework.version_attrs" in p for p in new)


def _pd():
    p = os.path.join(F.LA, "skills", "layer-direct", "tools", "prepare_direct.py")
    spec = importlib.util.spec_from_file_location("_t4_prepare_direct", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_prepare_direct_copies_the_task_data(tmp_path):
    pd = _pd()
    meta = {"framework": {"name": "vllm", "version": "0.32", "commit": "abc"}}
    assert pd.framework_stamp(meta) == {"name": "vllm", "version": "0.32", "commit": "abc"}     # absent: unchanged
    meta["framework"]["version_attrs"] = ["build_info.version"]
    assert pd.framework_stamp(meta)["version_attrs"] == ["build_info.version"]
    task = F.make_task(str(tmp_path))
    mp = os.path.join(task, "meta.json")
    m = json.load(open(mp))
    m.setdefault("regime", {}).setdefault("env", {})["MK_SORTED_MOE_TOPK"] = "1"
    json.dump(m, open(mp, "w"))
    before = pd.guard_doc(task)["moe_topk_order"]
    assert set(before) == {"validated_on", "env", "why"}                 # absent: as before
    m["framework"] = dict(m.get("framework") or {"name": "vllm"},
                          moe_topk_order={"router_modules": ["fw.r"], "sorted_flags": ["envs.SORT"]})
    json.dump(m, open(mp, "w"))
    after = pd.guard_doc(task)["moe_topk_order"]
    assert after == dict(before, router_modules=["fw.r"], sorted_flags=["envs.SORT"])
