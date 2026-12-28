"""MKTV-2: with MTP on, vLLM's MTP draft block is the SAME class as the target layer (DeepseekV32DecoderLayer,
layer_idx = num_hidden_layers). The vLLM adapter example (knowledge/handback_template/examples/vllm_dsv32_5d35ce393)
must run the kernel only on the target layers in MK_LAYERS and leave the draft block native.

A fake model (a fake ``vllm.models.deepseek_v32.amd.model`` / ``vllm.forward_context``) holds target layers 0..3
(num_hidden_layers 4) and an MTP block ``model.layers.4`` of the same class, built both ways vLLM can end up with it:
the native class (a sitecustomize rebind after amd.mtp was imported) and the Mk class (a forward patch / class swap).
The real shared ``mk_runtime/step.py`` and the vLLM 0.32 step view decide the step; ``_monokernel_forward`` is a
marker. The same calls with the identity gate taken out (the rule of the existing examples / every accepted vLLM
adapter: no draft flag in the vLLM step view, no index check) admit the draft block: the tests fail on that rule.
"""
import ast
import importlib.util
import os
import shutil
import sys
import types

import pytest

LA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EX = os.path.join(LA, "knowledge", "handback_template", "examples")
VLLM_EX = os.path.join(EX, "vllm_dsv32_5d35ce393")
SGL_ADAPTER = os.path.join(EX, "sglang_dsv4_5d9c956f8e", "kernel_src", "mk_adapter.py")
RUNTIME = os.path.join(LA, "runtime", "mk_runtime")
VIEW = os.path.join(LA, "knowledge", "framework_views", "vllm_v0_32", "step_view.py")
N_LAYERS = 4
CASES = (("decode", 1, 1), ("decode", 4, 1), ("target_verify", 4, 4), ("target_verify", 16, 4))


class FakeDecoderLayer:
    """vLLM 0.32 DeepseekV32DecoderLayer as far as admission sees it: layer_idx from the prefix, self_attn.layer_name."""

    def __init__(self, prefix):
        self.layer_idx = int(prefix.split(".")[-1])
        self.self_attn = types.SimpleNamespace(layer_name=f"{prefix}.self_attn.attn")

    def forward(self, positions, hidden_states, residual):
        return ("native", self.layer_idx)

    __call__ = forward


class FC:
    attn_metadata = None


def _md(R, Q, prefill=0):
    return types.SimpleNamespace(num_decodes=R, num_decode_tokens=R * Q, num_prefills=prefill,
                                 num_prefill_tokens=prefill * 8, max_query_len=Q if not prefill else 8)


@pytest.fixture
def rig(tmp_path, monkeypatch):
    before = dict(sys.modules)
    ks = tmp_path / "kernel_src"
    shutil.copytree(os.path.join(VLLM_EX, "kernel_src"), ks)
    shutil.copytree(RUNTIME, ks / "mk_runtime", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(VIEW, ks / "mk_step_view.py")
    pkgs = ["vllm", "vllm.models", "vllm.models.deepseek_v32", "vllm.models.deepseek_v32.amd"]
    for p in pkgs:
        monkeypatch.setitem(sys.modules, p, types.ModuleType(p))
    model = types.ModuleType("vllm.models.deepseek_v32.amd.model")
    model.DeepseekV32DecoderLayer = FakeDecoderLayer
    monkeypatch.setitem(sys.modules, model.__name__, model)
    fc = types.ModuleType("vllm.forward_context")
    fc.get_forward_context = lambda: FC
    monkeypatch.setitem(sys.modules, fc.__name__, fc)
    for k in ("mk_runtime", "mk_runtime.step", "mk_runtime.abi", "mk_step_view"):
        sys.modules.pop(k, None)
    spec = importlib.util.spec_from_file_location("_t_mktv_vllm_adapter", str(ks / "mk_adapter.py"))
    ad = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ad)
    ad.MK_CASES, ad.MK_LAYERS, ad.MK_NUM_HIDDEN_LAYERS = CASES, (1,), N_LAYERS
    ad._monokernel_forward = lambda layer, st, *a: ("kernel", layer.layer_idx, tuple(st))
    Mk = ad.MkDeepseekV32DecoderLayer
    m = types.SimpleNamespace(
        ad=ad,
        layers=[Mk(f"model.layers.{i}") for i in range(N_LAYERS)],
        mtp_native=FakeDecoderLayer(f"model.layers.{N_LAYERS}"),       # rebind after amd.mtp was imported
        mtp_mk=Mk(f"model.layers.{N_LAYERS}"))                          # forward patch / class swap
    yield m
    sys.path[:] = [p for p in sys.path if p != str(ks)]
    for k in set(sys.modules) - set(before):
        sys.modules.pop(k, None)


def _step(layer, R, Q, prefill=0):
    """One forward of ``layer`` in a forward context whose metadata (for every layer name, target and draft) is a
    batch of R requests x Q tokens."""
    names = [f"model.layers.{i}.self_attn.attn" for i in range(N_LAYERS + 1)]
    FC.attn_metadata = {n: _md(R, Q, prefill) for n in names}
    return layer.forward(None, None, object())       # residual set: today's MTP passes None, a future one may not


@pytest.mark.parametrize("R,Q", [(1, 1), (4, 1), (1, 4), (4, 4)])
def test_target_layer_runs_the_kernel(rig, R, Q):
    out = _step(rig.layers[1], R, Q)
    assert out[0] == "kernel" and out[1] == 1 and out[2][0] == ("decode" if Q == 1 else "target_verify")


@pytest.mark.parametrize("R,Q", [(1, 1), (4, 1), (1, 4), (4, 4)])
def test_mtp_block_of_the_same_class_stays_native(rig, R, Q):
    """The draft block (layer_idx = num_hidden_layers) on a decode-shaped and a verify-shaped step: native."""
    assert _step(rig.mtp_mk, R, Q) == ("native", N_LAYERS)
    assert _step(rig.mtp_native, R, Q) == ("native", N_LAYERS)
    assert rig.mtp_mk.__dict__["_mk_target"][1].startswith(f"layer {N_LAYERS} >= num_hidden_layers {N_LAYERS}")


def test_index_at_or_above_num_hidden_layers_is_native_even_if_listed(rig):
    """A support.json layers list that wrongly names the draft index does not let it in (both conditions)."""
    rig.ad.MK_LAYERS = (1, N_LAYERS)
    assert _step(rig.mtp_mk, 1, 1) == ("native", N_LAYERS)


def test_other_target_layers_and_unknown_index_are_native(rig):
    assert _step(rig.layers[2], 1, 1) == ("native", 2)
    odd = rig.ad.MkDeepseekV32DecoderLayer("model.layers.1")
    odd.layer_idx = None
    odd.prefix = "model.mtp.block"
    odd.self_attn = types.SimpleNamespace(layer_name="model.layers.1.self_attn.attn")
    odd.self_attn.layer_name = "mtp.self_attn.attn"          # no index anywhere: native
    assert _step(odd, 1, 1)[0] == "native"
    bad = rig.ad.MkDeepseekV32DecoderLayer("model.layers.1")
    bad.prefix = "model.layers.4"                    # layer_idx and prefix disagree: refused
    assert _step(bad, 1, 1)[0] == "native"


def test_unset_num_hidden_layers_is_native(rig):
    rig.ad.MK_NUM_HIDDEN_LAYERS = None
    assert _step(rig.layers[1], 1, 1) == ("native", 1)


def test_prefill_and_unsupported_steps_stay_native(rig):
    assert _step(rig.layers[1], 1, 1, prefill=1) == ("native", 1)
    assert _step(rig.layers[1], 2, 4) == ("native", 1)          # verify T 8 not frozen


def test_skip_line_names_the_draft_index(rig, capsys):
    _step(rig.mtp_mk, 1, 1)
    err = capsys.readouterr().err
    assert '[mk_step] {"event": "skipped"' in err and f"layer {N_LAYERS} >= num_hidden_layers" in err


# -- the rule without the identity gate (current examples / accepted vLLM adapters) admits the draft block ------------

def test_without_the_identity_gate_the_mtp_block_reaches_the_kernel(rig):
    """The tests above fail on an adapter without the gate: the same decode-shaped draft call is admitted."""
    rig.ad._target_layer = lambda layer: (True, "")
    out = _step(rig.mtp_mk, 1, 1)
    assert out[0] == "kernel" and out[1] == N_LAYERS


def test_the_is_nextn_rule_of_the_sglang_example_does_not_see_the_vllm_mtp_block(rig):
    """The existing example's draft rule (``_draft_layer``: ``is_nextn`` on the layer / mlp / self_attn) is False for
    the vLLM MTP block (vLLM sets no ``is_nextn``), and the vLLM step view has no draft flag: a decode-shaped draft
    step is admitted by ``mk_step`` -- only an identity check keeps it native."""
    tree = ast.parse(open(SGL_ADAPTER).read())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_draft_layer")
    ns = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), SGL_ADAPTER, "exec"), ns)
    assert ns["_draft_layer"](rig.mtp_mk) is False
    from mk_runtime import step as mk_step
    from mk_step_view import view_of
    view = view_of(_md(1, 1))
    assert view["draft"] is None and mk_step.draft_step(view) is None
    assert mk_step.admit(CASES, mk_step.step_of(view)) == (True, "")


def test_index_cross_checked_with_the_attention_layer_name(rig):
    """layer_idx and self_attn.layer_name (the forward-context key) must name the same layer, else native."""
    odd = rig.ad.MkDeepseekV32DecoderLayer("model.layers.1")
    odd.self_attn.layer_name = "model.layers.78.self_attn.attn"
    assert _step(odd, 1, 1)[0] == "native"
    by_name = rig.ad.MkDeepseekV32DecoderLayer("model.layers.1")
    by_name.layer_idx = None                         # no layer_idx: the attention layer name gives the index
    assert _step(by_name, 1, 1)[0] == "kernel"


def test_example_support_json_cases_match_the_handback_format():
    import json
    sj = json.load(open(os.path.join(VLLM_EX, "support.json")))
    assert sj["layers"] == [1, 2]
    assert {(c["phase"], c["width"], c["q_per_req"]) for c in sj["cases"]} == set(CASES)
