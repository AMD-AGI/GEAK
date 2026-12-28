"""layer/tools/plan_controls.py --ref + layer/tools/ref_summary.py (unpinned). MKUT8 T13 / T16: without --ref the
q / k norm controls were dropped silently; now the tool names them and says how to supply --ref, and ref_summary
writes the --ref input."""
import importlib.util
import json
import os
import sys

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = os.path.join(LAYER, "tests", "fixtures", "controls", "vllm_dense")


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(LAYER, rel))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _gen(tmp_path, ref):
    P = _load("_t_plan_ref_pc", os.path.join("tools", "plan_controls.py"))
    with open(os.path.join(FIX, "meta.json")) as fh:
        meta = json.load(fh)
    with open(os.path.join(FIX, "layer_weights_rank0.json")) as fh:
        loaded = json.load(fh)
    task = tmp_path / "task"
    task.mkdir(exist_ok=True)
    (task / "meta.json").write_text(json.dumps(meta))
    cfg = {"num_attention_heads": 64, "num_key_value_heads": 8}
    return P.generate(str(task), framework="vllm", target=meta["candidate_bind"]["target"], tp=meta["tp"],
                      graph=True, kv_cache_dtype="auto", loaded=loaded, ref=ref, model_cfg=cfg, meta=meta)


def test_no_ref_warns_with_the_dropped_norm_controls(tmp_path):
    written, _, notes = _gen(tmp_path, {})
    assert "negate_self_attn_q_norm" not in written
    warn = [n for n in notes if n.startswith("WARNING")]
    assert warn and "negate_self_attn_k_norm" in warn[0] and "negate_self_attn_q_norm" in warn[0]
    assert "ref_summary.py" in warn[0]


def test_ref_with_boundaries_plans_them(tmp_path):
    steps = [{"boundaries": {"self_attn": [{}], "mlp": [{}]}, "extra": {}} for _ in range(3)]
    written, _, notes = _gen(tmp_path, {"steps": steps, "call_names": [], "framework": {}})
    assert {"negate_self_attn_q_norm", "negate_self_attn_k_norm"} <= set(written)
    assert not [n for n in notes if n.startswith("WARNING")]


def test_ref_summary_shape():
    import torch
    R = _load("_t_plan_ref_rs", os.path.join("tools", "ref_summary.py"))
    ref = {"call_names": ["positions", "hidden_states"], "framework": {"layer_flags": {"x": True}},
           "steps": [{"boundaries": {"self_attn": [{"args": [torch.zeros(2, 3)]}]},
                      "extra": {"v_aliases_k": False, "t": torch.ones(4, dtype=torch.int32), "o": object()}}]}
    s = R.summarize(ref)
    json.dumps(s)
    st = s["steps"][0]
    assert st["boundaries"]["self_attn"][0]["args"][0] == {"shape": [2, 3], "dtype": "float32"}
    assert st["extra"]["v_aliases_k"] is False and st["extra"]["t"]["dtype"] == "int32" and st["extra"]["o"] == "object"
    assert s["framework"]["layer_flags"] == {"x": True}
