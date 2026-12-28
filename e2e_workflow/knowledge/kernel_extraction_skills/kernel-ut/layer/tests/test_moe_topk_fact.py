"""MKCA4-T16: facts/moe_topk.json, the freeze's positive evidence that the sorted-top-k patch (cases_vllm.
sorted_moe_topk, MK_SORTED_MOE_TOPK=1) never changed the target layer's native forward (CPU; fake router module).

* the patch counts every read of the flag it changes (VLLM_BATCH_INVARIANT) and says it counts;
* an older (non-counting) patch already installed in the process: not "patched" (the reads cannot be known);
* prefix_live's watch counts the target layer's forward calls and the flag reads inside them only, and lists the
  target layer's modules from vLLM's fused_moe package (a router / FusedMoE);
* facts_writer.moe_topk_fact writes one entry per rank from the live references' stamps (missing stamp: null).
"""
import importlib.util
import os
import sys
import types

import pytest

import example_hooks

torch = pytest.importorskip("torch")

ROUTER = "vllm.model_executor.layers.fused_moe.router.grouped_topk_router"
ENV = {"MK_SORTED_MOE_TOPK": "1"}


def _hook(name):
    spec = importlib.util.spec_from_file_location(f"_t_moe_{name}", os.path.join(example_hooks.hooks_dir("vllm"),
                                                                                  f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


@pytest.fixture()
def router(monkeypatch):
    """A fake vLLM router module (the patch's target) in sys.modules; grouped_topk reads envs.VLLM_BATCH_INVARIANT."""
    real = types.SimpleNamespace(VLLM_BATCH_INVARIANT=False, OTHER=7)
    names = ROUTER.split(".")
    for i in range(1, len(names)):
        mod = types.ModuleType(".".join(names[:i]))
        mod.__path__ = []
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
    G = types.ModuleType(ROUTER)
    G.envs = real
    monkeypatch.setitem(sys.modules, ROUTER, G)
    parent = sys.modules[".".join(names[:-1])]
    setattr(parent, names[-1], G)
    for i in range(1, len(names) - 1):
        setattr(sys.modules[".".join(names[:i])], names[i], sys.modules[".".join(names[:i + 1])])
    return G


def _grouped_topk(G):
    return bool(G.envs.VLLM_BATCH_INVARIANT)     # what vLLM 0.32 grouped_topk reads on every call


def test_patch_counts_the_flag_reads(router):
    cv = _hook("cases_vllm")
    assert cv.sorted_moe_topk_state() == {"patched": False, "counting": False, "reads": 0}
    assert cv.sorted_moe_topk(ENV) is True
    st = cv.sorted_moe_topk_state()
    assert st == {"patched": True, "counting": True, "reads": 0}
    assert router.envs.OTHER == 7                       # other names: not counted, forwarded
    assert cv.sorted_moe_topk_state()["reads"] == 0
    assert _grouped_topk(router) is True and _grouped_topk(router) is True
    assert cv.sorted_moe_topk_state()["reads"] == 2
    assert cv.sorted_moe_topk(ENV) is True               # idempotent: one proxy, the count goes on
    _grouped_topk(router)
    assert cv.sorted_moe_topk_state()["reads"] == 3


def test_older_patch_is_not_patched(router):
    """A non-counting proxy installed first (an older hooks copy): reads unknown -> patched False (fail closed)."""
    cv = _hook("cases_vllm")

    class _Old:
        def __getattr__(self, name):
            return True
    router.envs = _Old()
    router._mk_sorted_topk = True
    assert cv.sorted_moe_topk(ENV) is True
    st = cv.sorted_moe_topk_state()
    assert st["patched"] is False and st["counting"] is False


def test_no_env_no_patch(router):
    cv = _hook("cases_vllm")
    assert cv.sorted_moe_topk({}) is False
    assert cv.sorted_moe_topk_state()["patched"] is False



class _Dense(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = torch.nn.Linear(4, 4)

    def forward(self, x):
        return self.gate_up_proj(x)


def _fused_moe_class():
    """A class whose defining module is vLLM's fused_moe package (as FusedMoE / its routers are)."""
    return type("FusedMoE", (torch.nn.Module,), {"__module__": "vllm.model_executor.layers.fused_moe.layer",
                                                  "forward": lambda self, x: x})


class _Moe(torch.nn.Module):
    def __init__(self, G):
        super().__init__()
        self.G = G
        self.experts = _fused_moe_class()()

    def forward(self, x):
        _grouped_topk(self.G)
        return self.experts(x)


def test_watch_dense_layer_reads_zero(router, monkeypatch):
    monkeypatch.setenv("MK_SORTED_MOE_TOPK", "1")
    cv, pl = _hook("cases_vllm"), _hook("prefix_live")
    cv.sorted_moe_topk(ENV)
    other, lay = _Moe(router), _Dense()
    w = pl.moe_topk_watch(lay, cv)
    for _ in range(3):
        other(torch.zeros(1, 4))      # a router in ANOTHER layer (a prefix layer): outside the target's calls
        lay(torch.zeros(1, 4))
    st = w.close()
    assert st["patched"] is True and st["counting"] is True
    assert st["target_calls"] == 3 and st["flag_reads"] == 0 and st["flag_reads_process"] == 3
    assert st["moe_modules"] == [] and st["incomplete"] is False and st["env"] == "MK_SORTED_MOE_TOPK=1"
    lay(torch.zeros(1, 4))
    assert w.close()["target_calls"] == 3              # hooks removed


def test_watch_router_layer_reads(router, monkeypatch):
    monkeypatch.setenv("MK_SORTED_MOE_TOPK", "1")
    cv, pl = _hook("cases_vllm"), _hook("prefix_live")
    cv.sorted_moe_topk(ENV)
    lay = _Moe(router)
    w = pl.moe_topk_watch(lay, cv)
    lay(torch.zeros(1, 4))
    lay(torch.zeros(1, 4))
    st = w.close()
    assert st["target_calls"] == 2 and st["flag_reads"] == 2
    assert st["moe_modules"] == ["experts"]


def test_watch_unfinished_call_is_incomplete(router, monkeypatch):
    monkeypatch.setenv("MK_SORTED_MOE_TOPK", "1")
    cv, pl = _hook("cases_vllm"), _hook("prefix_live")
    cv.sorted_moe_topk(ENV)

    class _Boom(torch.nn.Module):
        def forward(self, x):
            raise RuntimeError("boom")
    lay = _Boom()
    w = pl.moe_topk_watch(lay, cv)
    with pytest.raises(RuntimeError):
        lay(torch.zeros(1))
    st = w.close()
    assert st["incomplete"] is True and st["target_calls"] == 0


def test_watch_without_patch(router, monkeypatch):
    monkeypatch.setenv("MK_SORTED_MOE_TOPK", "1")
    cv, pl = _hook("cases_vllm"), _hook("prefix_live")
    lay = _Dense()
    w = pl.moe_topk_watch(lay, cv)
    lay(torch.zeros(1, 4))
    st = w.close()
    assert st["patched"] is False and st["target_calls"] == 1


def test_fact_from_refs(monkeypatch):
    fw = _hook("facts_writer")
    meta = {"tp": 2, "regime": {"env": {"MK_SORTED_MOE_TOPK": "1"}}}
    st = {"env": "MK_SORTED_MOE_TOPK=1", "patched": True, "counting": True, "target_calls": 4, "flag_reads": 0,
          "flag_reads_process": 0, "moe_modules": [], "incomplete": False, "layer": "X"}
    f = fw.moe_topk_fact(meta, [{"mk_moe_topk": st}, {"mk_moe_topk": dict(st, target_calls=5)}])
    assert f["schema"] == fw.MOE_TOPK_SCHEMA == "mk.moe_topk_fact/1"
    assert f["env"] == "MK_SORTED_MOE_TOPK=1"
    assert f["ranks"] == {"0": st, "1": dict(st, target_calls=5)}
    g = fw.moe_topk_fact(meta, [{"mk_moe_topk": st}, {}])
    assert g["ranks"]["1"] is None
    assert fw.moe_topk_fact({"tp": 2, "regime": {"env": {}}}, [{}, {}]) is None
    assert fw.moe_topk_fact({"tp": 1, "regime": {"env": {"MK_SORTED_MOE_TOPK": "0"}}}, [{}]) is None
    assert fw.MOE_TOPK_FACT == "moe_topk"


def test_generate_for_stamps_the_reference():
    """prefix_live.generate_for runs generate() under the watch of veh.layer and stamps ref['mk_moe_topk']; the
    capture's facts writer turns the stamps into facts/moe_topk.json."""
    import inspect
    pl, fw = _hook("prefix_live"), _hook("facts_writer")
    src = inspect.getsource(pl.generate_for)
    assert "moe_topk_watch(veh.layer" in src and '"mk_moe_topk"' in src
    wsrc = inspect.getsource(fw.write_capture_facts)
    assert "moe_topk_fact(meta, refs)" in wsrc
