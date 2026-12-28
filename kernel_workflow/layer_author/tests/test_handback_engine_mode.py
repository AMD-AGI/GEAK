"""MKCA4 engine mode: the engine mode the gates judged the kernel in == the deployed one (CPU; hb_fixture's toy task).

"Mode" = whether the adapter's python runs per call. The layer harness calls the layer itself (eager engine: vLLM
``enforce_eager`` / -O0, SGLang no CUDA graph) and captures its OWN CUDA graphs (the census, DG-8, fails a step that was
not captured), so plain graph capture is judged. Not judged: a deployment that torch.compiles the layer's model
(vLLM ``@support_torch_compile`` with a compiling mode, or STOCK_TORCH_COMPILE; SGLang ``--enable-torch-compile``):
Dynamo traces the adapter once and the server never runs it again (T16: 0 guard decisions). The model-build recipe
resolves both sides with the framework's own config code (``build["engine_mode"]``); a mismatch fails unless a
deployed-mode GPU leg shows the kernel runs there -- MKFIX7: that leg runs only in check --gpu (tests/
test_deployed_leg.py), so without --gpu a mismatch always fails; an unknown side fails (fail closed)."""
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "fixtures", "handback"))
TOOLS = os.path.join(os.path.dirname(HERE), "skills", "layer-optimize", "tools")
sys.path.insert(0, TOOLS)
FV = os.path.join(os.path.dirname(HERE), "knowledge", "framework_views")

import hb_fixture as FX  # noqa: E402
import handback_check as HC  # noqa: E402
import pack_handback as PK  # noqa: E402

EAGER_JUDGED = {"source": "meta.regime.engine", "compiled": False, "compilation_mode": "NONE"}
T16_DEPLOYED = {"source": "meta.regime.serve_flags", "compiled": True, "compilation_mode": "VLLM_COMPILE",
                "cudagraph_mode": "FULL_AND_PIECEWISE", "whole_model_compile": False,
                "traced_by": [{"path": "model", "cls": "vllm.model_executor.models.qwen3_5.Qwen3_5Model"}],
                "unknown": [], "opaque_op_split": False}
# T03 / T11 / T19: the serve flags compile (mode 3) but the layer's model class is not @support_torch_compile
NOT_TRACED_DEPLOYED = dict(T16_DEPLOYED, compiled=False, traced_by=[], cudagraph_mode="FULL_DECODE_ONLY")
EAGER_DEPLOYED = {"source": "meta.regime.serve_flags", "compiled": False, "compilation_mode": "NONE",
                  "cudagraph_mode": "NONE", "whole_model_compile": False, "traced_by": [], "unknown": []}


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(HC, "run_model_build", FX.fake_build)
    monkeypatch.setattr(HC, "reference_reader", lambda fw: FX.READER)
    try:
        import contract_finish  # noqa: F401
        has_cf = hasattr(contract_finish, "load_refusals")
    except ImportError:
        has_cf = False
    if not has_cf:
        monkeypatch.setattr(HC, "_load_refusals", FX.load_refusals)
    task = FX.make_task(str(tmp_path))
    work, sha = FX.make_work(str(tmp_path), task, tree_sha=HC.FG.tree_sha)
    return {"task": task, "work": work, "sha": sha, "out": os.path.join(work, "handback"),
            "contract": os.path.join(work, "contract")}


def _packed_check(e, **kw):
    r = PK.pack(e["task"], e["work"], e["out"])
    assert r["ok"], r["problems"]
    p = os.path.join(e["work"], "verdict", "direct.json")
    return HC.check(e["out"], e["task"], contract=e["contract"], accepting=FX.r(p), accepting_sha=HC._sha(p), **kw)


def _with_mode(judged, deployed, drop=False):
    def b(h, m):
        r = FX.fake_build(h, m)
        if drop:
            r.pop("engine_mode", None)
        else:
            r["engine_mode"] = {"judged": judged, "deployed": deployed}
        return r
    return b


def _has(c, text):
    return any(text in p for p in c["problems"])


def test_fixture_build_reports_agreeing_eager_modes():
    em = FX.fake_build("/x", FX.meta())["engine_mode"]
    assert em["judged"]["compiled"] is False and em["deployed"]["compiled"] is False


def test_t16_like_mismatch_fails(env):
    """T16: judged with enforce_eager, deployed compiled (Qwen3_5Model @support_torch_compile, mode 3): FAIL."""
    c = _packed_check(env, build=_with_mode(EAGER_JUDGED, T16_DEPLOYED))
    assert not c["ok"]
    assert _has(c, "engine mode: the gates judged the kernel with the layer's python run per call")
    assert _has(c, "Qwen3_5Model")
    assert _has(c, "deployed-mode leg not run")


def test_t16_like_mismatch_fails_even_with_the_opaque_op_split(env):
    """mkctx1's ``mk::layer_call`` in the splitting ops makes a per-call run POSSIBLE; only the GPU leg shows it."""
    c = _packed_check(env, build=_with_mode(EAGER_JUDGED, dict(T16_DEPLOYED, opaque_op_split=True)))
    assert not c["ok"] and _has(c, "deployed-mode leg not run")


def test_whole_model_compile_fails(env):
    d = dict(T16_DEPLOYED, compilation_mode="STOCK_TORCH_COMPILE", whole_model_compile=True, traced_by=[])
    assert _has(_packed_check(env, build=_with_mode(EAGER_JUDGED, d)), "deployed-mode leg not run")


def test_agreeing_modes_compile_config_but_layer_not_traced(env):
    """T03 / T11 / T19: mode 3 in the serve flags, but no module above the layer is compiled: the python runs."""
    c = _packed_check(env, build=_with_mode(EAGER_JUDGED, NOT_TRACED_DEPLOYED))
    assert c["ok"], c["problems"]


def test_eager_deployment(env):
    c = _packed_check(env, build=_with_mode(EAGER_JUDGED, EAGER_DEPLOYED))
    assert c["ok"], c["problems"]


@pytest.mark.parametrize("judged,deployed,drop,text", [
    (None, None, True, "the model build reports no engine mode"),
    (EAGER_JUDGED, dict(T16_DEPLOYED, compiled=None, traced_by=[], unknown=[{"path": "model", "cls": "x.M"}]), False,
     "the deployed engine mode is unknown"),
    (EAGER_JUDGED, {"error": "VllmConfig: boom"}, False, "the deployed engine mode is unknown"),
    (EAGER_JUDGED, None, False, "the deployed engine mode is unknown"),
    (dict(EAGER_JUDGED, compiled=None), EAGER_DEPLOYED, False, "the judged engine mode is unknown"),
    ({"error": "EngineArgs: boom"}, EAGER_DEPLOYED, False, "the judged engine mode is unknown"),
    (dict(EAGER_JUDGED, compiled="false"), EAGER_DEPLOYED, False, "the judged engine mode is unknown"),
    (EAGER_JUDGED, dict(EAGER_DEPLOYED, compiled=0), False, "the deployed engine mode is unknown"),
])
def test_unknown_mode_fails_closed(env, judged, deployed, drop, text):
    c = _packed_check(env, build=_with_mode(judged, deployed, drop=drop))
    assert not c["ok"] and _has(c, text), c["problems"]


def test_build_error_fails_engine_mode_too():
    p = HC.engine_mode_problems({"error": "no recipe"})
    assert p and "engine mode" in p[0]


def test_judged_compiled_is_not_certified():
    """The harness never runs the layer inside a compiled model (fw_vllm.runtime forces enforce_eager / -O0): a
    compiling judged engine is not a judged compiled mode, even when the deployment compiles too."""
    p = HC.engine_mode_problems({"engine_mode": {"judged": dict(EAGER_JUDGED, compiled=True), "deployed": T16_DEPLOYED}})
    assert p and any("the judged engine compiles" in x for x in p)


def test_problem_free_only_when_both_eager():
    assert HC.engine_mode_problems({"engine_mode": {"judged": EAGER_JUDGED, "deployed": EAGER_DEPLOYED}}) == []
    assert HC.engine_mode_problems({"engine_mode": {"judged": EAGER_JUDGED, "deployed": NOT_TRACED_DEPLOYED}}) == []


def test_deployed_mode_leg_refuses():
    r = HC.deployed_mode_leg("/hb", {"engine_mode": {"judged": EAGER_JUDGED, "deployed": T16_DEPLOYED}})
    assert r["problems"] and "deployed-mode leg not run" in r["problems"][0]
    assert r.get("evidence") is None


def test_run_model_build_passes_the_judged_engine(monkeypatch, tmp_path):
    """The recipe gets meta.regime.engine (the judged side) next to the serve flags (the deployed side)."""
    seen = {}

    def run(cmd, **kw):
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0, stdout=HC.MODEL_BUILD_TAG + json.dumps({"layers": []}) + "\n",
                                           stderr="")
    monkeypatch.setattr(HC, "model_build_recipe", lambda fw: str(tmp_path / "model_build.py"))
    monkeypatch.setattr(HC.subprocess, "run", run)
    m = dict(FX.meta(), model_path="/m")
    m["regime"] = dict(m["regime"], engine={"enforce_eager": True, "max_model_len": 2051})
    HC.run_model_build("/hb", m)
    cmd = seen["cmd"]
    assert "--judged-engine" in cmd
    assert json.loads(cmd[cmd.index("--judged-engine") + 1]) == {"enforce_eager": True, "max_model_len": 2051}


# --- the recipe side (framework-free part, model_build_lib) ---------------------------------------------------------

def _lib():
    sys.path.insert(0, FV)
    import model_build_lib as L
    return L


def test_recipe_parser_takes_the_judged_engine():
    a = _lib().parser("x").parse_args(["--model", "m", "--ks", "k", "--target", "a:B", "--judged-engine", '{"a": 1}'])
    assert json.loads(a.judged_engine) == {"a": 1}


def test_traced_by_walks_every_ancestor():
    torch = pytest.importorskip("torch")

    class Wrapped(torch.nn.Module):          # stands in for a @support_torch_compile class
        def __init__(self, n, compile_):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Linear(1, 1) for _ in range(n)])
            if compile_ is not None:
                self.do_not_compile = not compile_

    class Top(torch.nn.Module):
        def __init__(self, compile_):
            super().__init__()
            self.model = Wrapped(2, compile_)

    def decide(m):
        if not isinstance(m, Wrapped):
            return False
        v = m.__dict__.get("do_not_compile")
        return None if not isinstance(v, bool) else not v

    L = _lib()
    paths = ["model.layers.0", "model.layers.1"]
    tr, unk = L.traced_by(Top(True), paths, decide)
    assert [x["path"] for x in tr] == ["model"] and unk == []
    tr, unk = L.traced_by(Top(False), paths, decide)
    assert tr == [] and unk == []
    tr, unk = L.traced_by(Top(None), paths, decide)     # a compile wrapper that does not say: unknown
    assert tr == [] and [x["path"] for x in unk] == ["model"]
    tr, unk = L.traced_by(Top(False), ["model.layers.5"], decide)     # a path the model does not have: unknown
    assert [x["path"] for x in unk] == ["model.layers.5"]
    tr, unk = L.traced_by(Top(False), [], decide)       # no layer at all: nothing is shown
    assert [x["path"] for x in unk] == ["<no layer>"]


def test_traced_by_sees_a_torch_compiled_module(monkeypatch, tmp_path):
    monkeypatch.setenv("USER", "mk_test")                       # torch._inductor's cache dir asks for a user name
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "compile"):
        pytest.skip("no torch.compile")

    class Top(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.compile(torch.nn.Sequential(torch.nn.Linear(1, 1)))
    L = _lib()
    tr, unk = L.traced_by(Top(), ["model._orig_mod.0"], lambda m: False)
    assert "model" in [x["path"] for x in tr], (tr, unk)


def test_deployed_record_rules():
    L = _lib()
    assert L.mode_record("s", whole_model=False, traced=[], unknown=[])["compiled"] is False
    assert L.mode_record("s", whole_model=True, traced=[], unknown=[])["compiled"] is True
    assert L.mode_record("s", whole_model=False, traced=[{"path": "model"}], unknown=[])["compiled"] is True
    assert L.mode_record("s", whole_model=False, traced=[], unknown=[{"path": "model"}])["compiled"] is None
    assert L.mode_record("s", whole_model=None, traced=[], unknown=[])["compiled"] is None
