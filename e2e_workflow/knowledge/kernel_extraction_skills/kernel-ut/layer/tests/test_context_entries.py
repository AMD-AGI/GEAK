"""MKFIX7: the vLLM layer harness publishes the deployment's context-carrying attention metadata next to a layer's own
entry when that entry has no context (a GDN / linear-attention entry: no sequence length; a DeepSeek-V4 SWA entry: the
lengths only on the device), so the hand-back's reference reader (framework_views/vllm_*/step_view.py ``context_of``)
reads the TRUE context of the step in the harness as it does in the deployment (CPU; fake vLLM metadata classes).

* ``fw_vllm.has_context``: an int ``max_seq_len`` (never a bool) in one entry or a dict;
* ``fw_vllm.context_metadata``: built by each group's own builder from the step's CommonAttentionMetadata (exact
  post-step seq_lens, positions, Q); an entry whose ``max_seq_len`` is not the step's context (a window, a capacity) is
  never published (RuntimeError); exact at N and N + 1;
* the reference readers of vLLM 0.32 / 0.34 + ``mk_runtime.claims.context_problem`` on the dict the harness publishes:
  context N admitted, N + 1 refused, no context entry (the old harness) refused -- never "unknown means allowed";
* ``LayerEnv.context_entries``: nothing added (and no group built) when the own entry has the context; built once per
  leg otherwise; a deployed model without such a group adds nothing (refused).
"""
import dataclasses
import importlib.util
import os
import sys
import types

import pytest

import example_hooks

torch = pytest.importorskip("torch")

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 6))
LA = os.path.join(REPO, "kernel_workflow", "layer_author")
N = 8192


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def _hook(name):
    return _load(os.path.join(example_hooks.hooks_dir("vllm"), f"{name}.py"), f"_t_ctxe_{name}")


@dataclasses.dataclass
class FakeCommon:
    query_start_loc: object
    query_start_loc_cpu: object
    seq_lens: object
    seq_lens_cpu_upper_bound: object
    num_reqs: int
    num_actual_tokens: int
    max_query_len: int
    max_seq_len: int
    block_table_tensor: object
    slot_mapping: object
    causal: bool
    positions: object
    is_prefilling: object
    req_idx: object
    _token_to_req_indices_cache: object = None


@pytest.fixture()
def fake_backend(monkeypatch):
    for n in ("vllm", "vllm.v1", "vllm.v1.attention"):
        m = types.ModuleType(n)
        m.__path__ = []
        monkeypatch.setitem(sys.modules, n, m)
    b = types.ModuleType("vllm.v1.attention.backend")
    b.CommonAttentionMetadata = FakeCommon
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backend", b)
    return b


class FullAttnMD:           # what a full-attention / sparse-MLA builder publishes: max_seq_len = cm.max_seq_len
    def __init__(self, cm):
        self.max_seq_len, self.cm = cm.max_seq_len, cm


class CapacityMD:           # a builder that reports a capacity, not the step's context
    def __init__(self, cm):
        self.max_seq_len = 1 << 20


class GDNMD:                # vLLM 0.32 GDNAttentionMetadata: counts only, no sequence length
    num_prefills = num_prefill_tokens = 0
    num_decodes = num_decode_tokens = 1


class _Group:
    def __init__(self, cls):
        self.cls, self.graph_calls = cls, 0

    def build_metadata(self, cm):
        return self.cls(cm)

    def build_metadata_for_cudagraph_capture(self, cm):
        self.graph_calls += 1
        return self.cls(cm)


def _groups(*classes, bs=16):
    return [types.SimpleNamespace(name=f"model.layers.{3 + i}.self_attn.attn", layer=3 + i, group=_Group(c), bs=bs)
            for i, c in enumerate(classes)]


def test_has_context():
    fw = _hook("fw_vllm")
    assert fw.has_context(types.SimpleNamespace(max_seq_len=5))
    assert not fw.has_context(types.SimpleNamespace(max_seq_len=True))
    assert not fw.has_context(GDNMD())
    assert not fw.has_context({"a": GDNMD(), "b": types.SimpleNamespace(max_seq_len=None)})
    assert fw.has_context({"a": GDNMD(), "b": types.SimpleNamespace(max_seq_len=9)})


@pytest.mark.parametrize("ctx", [N, N + 1])
def test_context_metadata_is_the_step_context(fake_backend, ctx):
    fw = _hook("fw_vllm")
    md = fw.context_metadata(_groups(FullAttnMD, FullAttnMD), [ctx - 5, ctx], 1, "cpu")
    assert sorted(md) == ["model.layers.3.self_attn.attn", "model.layers.4.self_attn.attn"]
    for v in md.values():
        assert v.max_seq_len == ctx
        assert v.cm.seq_lens_cpu_upper_bound.tolist() == [ctx - 5, ctx]
        assert v.cm.positions.tolist() == [ctx - 6, ctx - 1]           # decode: the new token at seq_len - 1
        assert v.cm.num_reqs == 2 and v.cm.max_query_len == 1
        assert (v.cm.slot_mapping == fw.PAD_SLOT).all()


def test_context_metadata_verify_q(fake_backend):
    fw = _hook("fw_vllm")
    v = fw.context_metadata(_groups(FullAttnMD), [100, 90], 4, "cpu")["model.layers.3.self_attn.attn"]
    assert v.max_seq_len == 100 and v.cm.num_actual_tokens == 8 and v.cm.max_query_len == 4
    assert v.cm.query_start_loc_cpu.tolist() == [0, 4, 8]
    assert v.cm.positions.tolist() == [96, 97, 98, 99, 86, 87, 88, 89]


def test_context_metadata_never_publishes_a_wrong_context(fake_backend):
    fw = _hook("fw_vllm")
    with pytest.raises(RuntimeError, match="not published"):
        fw.context_metadata(_groups(CapacityMD), [N], 1, "cpu")
    with pytest.raises(RuntimeError, match="not published"):
        fw.context_metadata(_groups(lambda cm: GDNMD()), [N], 1, "cpu")
    with pytest.raises(ValueError):
        fw.context_metadata(_groups(FullAttnMD), [3], 4, "cpu")
    # a graph (capture) build is the worker's capture metadata: not checked against the eager context
    g = _groups(CapacityMD)
    fw.context_metadata(g, [N], 1, "cpu", graph=True)
    assert g[0].group.graph_calls == 1


def _reader(ver):
    """The reference reader the version's model-build recipe names (``READER``, as handback_check.reference_reader)."""
    import re
    d = os.path.join(LA, "knowledge", "framework_views", ver)
    m = re.search(r'^READER = "([^"]+)"', open(os.path.join(d, "model_build.py")).read(), re.M)
    p = os.path.normpath(os.path.join(d, m.group(1))) if m else os.path.join(d, "step_view.py")
    return _load(p, f"_t_ctxe_sv_{ver}")


def _claims():
    rt = os.path.join(LA, "runtime")
    if rt not in sys.path:
        sys.path.insert(0, rt)
    from mk_runtime import claims
    return claims


CLAIMS = {"schema": "mk.claims/1", "layers": [1], "max_context": N, "layer_prefix": "model.layers.",
          "num_hidden_layers": 4, "identity": {"ints": [], "paths": ["_mk_prefix"]}}


@pytest.mark.parametrize("ver", ["vllm_v0_32", "vllm_v0_34"])
def test_reference_reader_on_what_the_harness_publishes(fake_backend, ver):
    fw, sv, cl = _hook("fw_vllm"), _reader(ver), _claims()
    own = {"model.layers.1.linear_attn": GDNMD()}
    for ctx, want in ((N, None), (N + 1, f"context {N + 1} > max_context {N}")):
        published = {**own, **fw.context_metadata(_groups(FullAttnMD), [ctx], 1, "cpu")}
        cv = sv.context_of(published, N + 1)
        assert cv["ctx"] == ctx and cv["problem"] is None and cv["ctx_bound"] == N
        assert cl.context_problem(CLAIMS, cv, under_capture=False) == want
    # the old harness (own entry only): unknown -> refused, eager and under capture
    cv = sv.context_of(own, N + 1)
    assert cv["ctx"] is None and cv["problem"]
    for cap in (False, True):
        assert cl.context_problem(CLAIMS, cv, under_capture=cap).startswith("context unknown")


class _Env:
    """The LayerEnv attributes ``context_entries`` uses."""

    def __init__(self, cv, groups):
        self.task, self.device, self._ctx_meta, self._ctx_groups = "/nonexistent", "cpu", {"m": 1}, None
        self.calls, self._groups = 0, groups


@pytest.fixture()
def env_cls(fake_backend, monkeypatch):
    cv = _hook("cases_vllm")
    fw = _hook("fw_vllm")
    monkeypatch.setattr(cv, "_fw", lambda: fw)

    def make(groups):
        env = _Env(cv, groups)

        def fake_load(task, name):
            assert name == "prefix_live"

            def context_groups(meta, device, task=None):
                env.calls += 1
                return groups, [{"name": g.name, "context": True} for g in groups], object()
            return types.SimpleNamespace(context_groups=context_groups)
        monkeypatch.setattr(cv, "_load", fake_load)
        env.context_entries = types.MethodType(cv.LayerEnv.context_entries, env)
        return env
    return make


def test_layer_env_context_entries(env_cls, capsys):
    env = env_cls(_groups(FullAttnMD))
    assert env.context_entries(types.SimpleNamespace(max_seq_len=N), [N]) == {}      # own entry has it
    assert env.calls == 0
    got = env.context_entries(GDNMD(), [N])
    assert list(got) == ["model.layers.3.self_attn.attn"] and got["model.layers.3.self_attn.attn"].max_seq_len == N
    env.context_entries(GDNMD(), [N - 1])
    assert env.calls == 1                                 # the groups are built once per leg
    assert "[mk_harness]" in capsys.readouterr().err


def test_layer_env_no_context_group_adds_nothing(env_cls):
    env = env_cls([])
    assert env.context_entries(GDNMD(), [N]) == {}
    assert env.calls == 1


# ---- review m8 / m9 (fix7/REVIEW_fix7.md) ------------------------------------------------------------------------

def test_own_entry_trusted_only_when_it_is_the_context(env_cls):
    """m8: an own entry whose max_seq_len is not the step's context (a window, a capacity) is refused, never trusted;
    a capture build (check_own False) carries the worker's capture value and suppresses nothing it should not."""
    env = env_cls(_groups(FullAttnMD))
    assert env.context_entries(types.SimpleNamespace(max_seq_len=N), [N - 3, N]) == {}
    with pytest.raises(RuntimeError, match="wrong context"):
        env.context_entries(types.SimpleNamespace(max_seq_len=4096), [N])
    with pytest.raises(RuntimeError, match="wrong context"):
        env.context_entries({"a": types.SimpleNamespace(max_seq_len=N + 7), "b": GDNMD()}, [N])
    assert env.context_entries(types.SimpleNamespace(max_seq_len=N + 1), [N], check_own=False) == {}
    assert env.calls == 0


class WindowMD:             # a builder reporting min(seq_len, window): right at short lengths, wrong above the window
    def __init__(self, cm):
        self.max_seq_len = min(cm.max_seq_len, 4096)


def _fake_vllm_for_groups(monkeypatch, layers):
    """Fake vLLM modules ``prefix_live.context_groups`` imports; ``layers``: [(name, metadata class, block size)]."""
    import contextlib
    mods = {}
    for n in ("vllm", "vllm.config", "vllm.platforms", "vllm.v1", "vllm.v1.worker", "vllm.v1.worker.utils",
              "vllm.v1.kv_cache_interface"):
        m = sys.modules.get(n) if n in ("vllm", "vllm.v1") else None
        m = m or types.ModuleType(n)
        m.__path__ = []
        mods[n] = m
        monkeypatch.setitem(sys.modules, n, m)
    mods["vllm.config"].set_current_vllm_config = lambda cfg: contextlib.nullcontext()
    mods["vllm.platforms"].current_platform = types.SimpleNamespace()

    class AttentionSpec:
        def __init__(self, bs):
            self.block_size = bs
    mods["vllm.v1.kv_cache_interface"].AttentionSpec = AttentionSpec

    class AttentionGroup:
        def __init__(self, backend, names, spec, gid):
            self.backend, self.names, self.spec = backend, names, spec
            self.metadata_builders = []

        def build_metadata(self, cm):
            return self.backend(cm)

        def build_metadata_for_cudagraph_capture(self, cm):
            return self.backend(cm)
    mods["vllm.v1.worker.utils"].AttentionGroup = AttentionGroup
    specs = {n: AttentionSpec(bs) for n, _c, bs in layers}
    found = [(n, n, types.SimpleNamespace(get_attn_backend=(lambda c=c: c))) for n, c, _bs in layers]
    return specs, found


def test_context_groups_selection(fake_backend, monkeypatch):
    """m9: context_groups keeps exactly the candidates whose built max_seq_len equals BOTH probes (short and the
    harness maximum), skips layer L, records every candidate; none -> empty (fail closed)."""
    pl = _hook("prefix_live")
    fw = _hook("fw_vllm")
    layers = [("model.layers.0.linear_attn", lambda cm: GDNMD(), 64),
              ("model.layers.1.linear_attn", FullAttnMD, 64),            # layer L itself: never a context group
              ("model.layers.2.window_attn", WindowMD, 64),             # right at 129, wrong at N
              ("model.layers.3.self_attn.attn", FullAttnMD, 784),
              ("model.layers.3.cap", CapacityMD, 16)]
    specs, found = _fake_vllm_for_groups(monkeypatch, layers)
    veh = types.SimpleNamespace(L=1, model=object(), vcfg=types.SimpleNamespace(
        model_config=types.SimpleNamespace(max_model_len=N + 1),
        compilation_config=types.SimpleNamespace(static_forward_context={})))
    lc = types.SimpleNamespace(vllm_kv_layer_configs=lambda v: (specs, None),
                               kv_cache_layers=lambda model, reg, names=None: found,
                               vllm_resolve_kv_layout=lambda *a, **k: None,
                               create_group_builders=lambda *a, **k: None)
    monkeypatch.setattr(pl, "_load", lambda n: {"layer_capture": lc, "fw_vllm": fw}[n])
    monkeypatch.setattr(pl, "_pinned_model", lambda meta, task: ("/m", 4))
    monkeypatch.setattr(pl, "build_vehicle", lambda meta, **k: veh)
    monkeypatch.setattr(pl, "served_specs", lambda vcfg, raw, configs, groups=None: raw)
    groups, seen, keep = pl.context_groups({}, "cpu")
    assert [g.name for g in groups] == ["model.layers.3.self_attn.attn"]
    by = {r["name"]: r for r in seen}
    assert "model.layers.1.linear_attn" not in by
    assert by["model.layers.2.window_attn"]["max_seq_lens"] == [129, 4096] and not by["model.layers.2.window_attn"]["context"]
    assert by["model.layers.3.self_attn.attn"]["probe_seq_lens"] == [1569, N]
    assert not by["model.layers.0.linear_attn"]["context"] and not by["model.layers.3.cap"]["context"]
    specs, found = _fake_vllm_for_groups(monkeypatch, layers[:3])
    assert pl.context_groups({}, "cpu")[0] == []


def test_fresh_kv_and_multikv_carry_the_entries(env_cls, monkeypatch):
    """m9: fresh_kv's DecodeKV and build_metadata's MultiKV both carry the context entries (built outside capture,
    once per kv), and the published dict of a MultiKV merges them; a capture build does not re-check the own entry."""
    cv = sys.modules["_t_ctxe_cases_vllm"]
    env = env_cls(_groups(FullAttnMD))
    env.planned_kv, env.metadata = False, lambda sl, bt, slots: GDNMD()
    kv = cv.LayerEnv.fresh_kv(env, [N - 1, N], 16, [1, 4], 2)
    assert list(kv.ctx_md) == ["model.layers.3.self_attn.attn"] and kv.ctx_md["model.layers.3.self_attn.attn"].max_seq_len == N
    fw = _hook("fw_vllm")
    fw.decode_group_metadata = lambda caches, kv, device, graph=False: {"own": GDNMD()}
    monkeypatch.setattr(cv, "_fw", lambda: fw)
    env.caches = []
    mkv = cv.MultiKV({}, {}, {}, torch.tensor([N, 5], dtype=torch.int32), None)
    md = cv.LayerEnv.build_metadata(env, mkv, graph=True)
    assert sorted(md) == ["model.layers.3.self_attn.attn", "own"] and md["model.layers.3.self_attn.attn"].max_seq_len == N
    first = mkv.ctx_md
    cv.LayerEnv.build_metadata(env, mkv)
    assert mkv.ctx_md is first and env.calls == 1
