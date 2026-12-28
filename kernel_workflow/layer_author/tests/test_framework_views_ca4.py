"""MKCA4: the hand-back gate has a model-build recipe and a reference reader for SGLang ca4bedfffa (T07V, T07M).

Before: no ``knowledge/framework_views/*/model_build.py`` matched ``sglang 0.0.0+gca4bedfffa``, so ``verify final`` of
every ca4 row failed ("no ... model_build.py matches", "no reference step view reader"). The recipe must build the
REAL ca4 model class on the meta device on the CPU through the declared bind and also the MTP / NextN draft model the
deployment's EAGLE worker builds from the same checkpoint (``is_draft_model``), so the gate can show that exactly the
claimed layers are the Mk class and the draft layer is not.

The real build runs only where SGLang ca4bedfffa is importable (container w3-glm53) and the GLM-5.3 checkpoint config
is readable; elsewhere it is skipped (the matching tests always run)."""
import json
import os
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
LA = os.path.dirname(HERE)
FV = os.path.join(LA, "knowledge", "framework_views")
sys.path.insert(0, os.path.join(LA, "judge"))
import handback_check as HC  # noqa: E402

CA4 = {"name": "sglang", "version": "0.0.0+gca4bedfffa"}
S26 = {"name": "sglang", "version": "0.5.23.dev20261126+g512127045d"}
GLM53 = "/nfs/data/GLM-5.3-Quark-MXFP4-AttnFP8"
T07_FLAGS = ["--trust-remote-code", "--kv-cache-dtype", "fp8_e4m3", "--dsa-prefill-backend", "triton",
             "--dsa-decode-backend", "triton", "--tensor-parallel-size", "2", "--expert-parallel-size", "1",
             "--max-running-requests", "8", "--cuda-graph-max-bs-decode", "8", "--speculative-algorithm", "EAGLE",
             "--speculative-num-steps", "5", "--speculative-eagle-topk", "1", "--speculative-num-draft-tokens", "6",
             "--context-length", "8117"]


def test_ca4_recipe_and_reader_are_found():
    r = HC.model_build_recipe(CA4)
    assert r is not None and r.endswith(os.path.join("sglang_ca4bedfffa", "model_build.py")), r
    rd = HC.reference_reader(CA4)
    assert rd is not None and rd.endswith(os.path.join("sglang_ca4bedfffa", "step_view.py")), rd


def test_versions_do_not_cross():
    assert HC.model_build_recipe(S26).endswith(os.path.join("sglang_v0_5_23", "model_build.py"))
    assert HC.model_build_recipe({"name": "sglang", "version": "0.0.0+g5d9c956f8e"}) is None   # untested: no recipe


def test_ca4_reader_functions_are_compared():
    # every context function of the ca4 reader (and what it calls) is in the gate's AST comparison
    import ast
    fns = {n.name for n in ast.parse(open(os.path.join(FV, "sglang_ca4bedfffa", "step_view.py")).read()).body
           if isinstance(n, ast.FunctionDef)}
    assert {"context_of", "context_len_of"} <= fns
    assert {"context_of", "context_len_of"} <= set(HC.READER_FUNCS)


TOY_ADAPTER = '''import os
import sys
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from sglang.srt.models.deepseek_v2 import DeepseekV2DecoderLayer as _Base

MK_CASES = (("decode", 1, 1),)
MK_CLAIMS = {"schema": "mk.claims/1", "layers": [2, 5], "max_context": 8192, "layer_prefix": "model.layers.",
             "num_hidden_layers": 78, "identity": {"ints": ["layer_id", "self_attn.attn_mqa.layer_id"],
                                                    "paths": ["_mk_prefix"]}}


class MkDeepseekV2DecoderLayer(_Base):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from mk_runtime import claims as _mk_claims
        from mk_step_view import context_len_of
        self._mk_prefix = _mk_claims.ctor_arg(_Base.__init__, args, kwargs, "prefix")
        self._mk_deploy_max = context_len_of(_mk_claims.ctor_arg(_Base.__init__, args, kwargs, "config"))
        _mk_claims.bind_layer(self, _Base, MK_CLAIMS)
'''


def _ca4_importable():
    try:
        from importlib.metadata import version
        return version("sglang") == CA4["version"] and os.path.isfile(os.path.join(GLM53, "config.json"))
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(not _ca4_importable(), reason="SGLang ca4bedfffa + the GLM-5.3 config only in w3-glm53")
def test_real_ca4_build_target_and_nextn_draft(tmp_path):
    ks = tmp_path / "kernel_src"
    (ks / "mk_runtime").mkdir(parents=True)
    rt = os.path.join(LA, "runtime", "mk_runtime")
    for f in os.listdir(rt):                      # the full shared runtime, as a hand-back carries it
        if f.endswith(".py"):
            shutil.copy2(os.path.join(rt, f), ks / "mk_runtime" / f)
    shutil.copy2(os.path.join(FV, "sglang_ca4bedfffa", "step_view.py"), ks / "mk_step_view.py")
    (ks / "mk_adapter.py").write_text(TOY_ADAPTER)
    (ks / "mk_bind.json").write_text(json.dumps({
        "schema": "mk.bind/1", "target": "sglang.srt.models.deepseek_v2:DeepseekV2DecoderLayer",
        "impl": "mk_adapter:MkDeepseekV2DecoderLayer",
        "sites": [{"kind": "module_attr", "at": "sglang.srt.models.deepseek_v2:DeepseekV2DecoderLayer"}]}))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="",
               PYTHONDONTWRITEBYTECODE="1", MK_BUILD_SCRATCH=str(tmp_path / "scratch"))
    cmd = [sys.executable, "-B", os.path.join(FV, "sglang_ca4bedfffa", "model_build.py"), "--model", GLM53,
           "--ks", str(ks), "--target", "sglang.srt.models.deepseek_v2:DeepseekV2DecoderLayer",
           "--impl", "mk_adapter:MkDeepseekV2DecoderLayer", "--serve-flags", json.dumps(T07_FLAGS), "--draft",
           "--num-layers", "8", "--judged-engine", json.dumps({"context_length": 8117, "disable_cuda_graph": True,
                                                                "speculative_algorithm": "EAGLE", "tp_size": 2})]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, env=env, cwd=str(tmp_path))
    line = next((x for x in reversed(p.stdout.splitlines()) if x.startswith("MK_MODEL_BUILD ")), None)
    assert line, (p.returncode, (p.stdout + p.stderr)[-3000:])
    b = json.loads(line[len("MK_MODEL_BUILD "):])
    assert not b.get("error"), b.get("error")
    assert b["context_len"] == 8117 and b["deploy_max"] == 8117
    assert b.get("verify_row_width") == 8192, b.get("verify_row_width")      # 8117 + the EAGLE page-64 headroom 75
    mk = sorted(x["index"] for x in b["layers"] if x["is_impl"])
    assert mk == [2, 5], ([(x["index"], x["is_impl"], x["decision"]) for x in b["layers"]], b.get("bind"))
    assert all(x["deploy_max"] == 8117 for x in b["layers"] if x["is_impl"])
    d = b["draft"]
    assert d.get("layers"), d
    assert not any(x["is_impl"] for x in d["layers"]), d["layers"]
    assert "NextN" in d.get("model_class", ""), d
    # review MAJOR-1: the MoE runtime flags come from the serve flags (initialize_moe_config, as the scheduler does) and
    # the draft is built inside the EAGLE worker's MoE backend contexts (eagle_worker_v2.py:215-231)
    assert b.get("moe_config", {}).get("initialized") is True, b.get("moe_config")
    assert {"speculative_moe_backend_context", "speculative_moe_a2a_backend_context",
            "draft_model_build_scope"} <= set(d.get("build_contexts") or []), d.get("build_contexts")
    assert HC.model_build_problems(b, {"layers": [2, 5]}) == []
    em = b.get("engine_mode") or {}                       # MKCA4 item 4: both sides resolved by the ca4 recipe
    assert (em.get("judged") or {}).get("compiled") is False, em
    assert (em.get("deployed") or {}).get("compiled") is False, em
    assert HC.model_build_problems(b, {"layers": [2]})                       # the gate still sees a wider reach


def test_row_width_above_max_context_is_reported():
    """With speculative decoding the ca4 reader bounds every step (verify, and decode under spec) by the req_to_token
    row width: a width above max_context means every such graph captures NATIVE. The m-4 warning (deploy_max - 1 >
    max_context) does not see it (M = N + 1 gives deploy_max - 1 = N, but the width is N + 1 + headroom)."""
    w = HC.model_build_warnings({"deploy_max": 8193, "verify_row_width": 8268}, {"max_context": 8192})
    assert any("row width 8268" in x for x in w), w
    assert not HC.model_build_warnings({"deploy_max": 8117, "verify_row_width": 8192}, {"max_context": 8192})
    assert not HC.model_build_warnings({"deploy_max": 8117}, {"max_context": 8192})      # no spec: no width reported


def test_row_width_warning_only_with_speculative_decoding():
    """Review MINOR-2: without speculative decoding the ca4 decode bound is context_len - 1, not the row width
    (context length + 4): a correct --context-length N + 1 deployment must not be warned. Unknown spec: warned."""
    ok = {"deploy_max": 8193, "verify_row_width": 8197, "speculative_algorithm": "None"}
    assert not any("row width" in x for x in HC.model_build_warnings(ok, {"max_context": 8192}))
    unk = {"deploy_max": 8193, "verify_row_width": 8197}
    assert any("row width" in x for x in HC.model_build_warnings(unk, {"max_context": 8192}))


@pytest.mark.parametrize("tail", ["\n_row_width = lambda: 1\n", "\ndef _no_spec(fb):\n    return True\n",
                                  "\nfrom os import path as _no_spec\n", "\nclass context_of:\n    pass\n"])
def test_reader_helpers_cannot_be_rebound(tmp_path, monkeypatch, tail):
    """Review MINOR-4: the AST comparison sees the first top-level def only; a later module-level rebinding of a
    compared name (assignment, a second def, an import, a class) would replace the checked reader at run time."""
    ref = os.path.join(FV, "sglang_ca4bedfffa", "step_view.py")
    monkeypatch.setattr(HC, "reference_reader", lambda fw: ref)
    ks = tmp_path / "ks"
    ks.mkdir()
    (ks / "mk_step_view.py").write_text(open(ref).read())
    assert HC.reader_problems(str(ks), {"framework": CA4}) == []
    (ks / "mk_step_view.py").write_text(open(ref).read() + tail)
    assert HC.reader_problems(str(ks), {"framework": CA4}), tail
