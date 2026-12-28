"""MKSYNC: the hybrid verify generation through the branch tools (CPU), on OLD T26's task inputs.

* tools/deploy_meta.py writes ``meta.vllm_tv.hybrid`` == OLD efb9aa57 ``cases_vllm_tv.hybrid_block`` (freeze_layer
  Driver._base_meta) for a hybrid model frozen ``--phases target_verify`` alone; a hybrid model with decode stays
  refused (HYBRID_DECODE_TEXT); a non-hybrid model gets no hybrid key (its meta unchanged);
* tools/plan_controls.py plans / renders the state controls tv_state_accepted / tv_state_columns (category
  ``tv_state``, OLD STATE_CONTROL_CHECKS) when facts/kv.json holds a state cache, and records them not applicable on a
  hybrid task without one (a full-attention layer), as OLD's registry;
* facts_writer marks a captured state cache ``state: true`` (OLD facts.py:kv_facts efb9aa57).
"""
import importlib.util
import json
import os
import sys

import pytest

import example_hooks

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("_t_vtv_tools_base", os.path.join(LAYER, "tests", "test_tools_vllm_tv.py"))
B = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = B
_spec.loader.exec_module(B)
DM = B.DM               # the deploy_meta fixture (re-exported for pytest)

HYBRID_CFG = {"model_type": "qwen3_5_moe", "text_config": {"model_type": "qwen3_5_moe_text",
                                                           "layer_types": ["linear_attention", "full_attention"]}}


def _hyb_task(tmp_path, phases=("target_verify",)):
    mt = dict(B._old_meta()["mt"], phases=list(phases))
    return B._dm_task(tmp_path, model_cfg=HYBRID_CFG, mt=mt)


def test_deploy_meta_writes_the_hybrid_block(tmp_path, DM):
    task = _hyb_task(tmp_path)
    meta, _ = DM.build(str(task))
    R = B._load("_t_hyb_reg", os.path.join(task, "hooks", "cases_vllm_tv.py"))
    want = R.hybrid_block(meta["model_path"])
    assert want is not None and meta["vllm_tv"]["hybrid"] == want
    assert want["schema"] == "mk.vllm_tv.hybrid/1" and want["phases"] == ["target_verify"]
    assert want["state_builders"] == ["GDNAttentionMetadataBuilder"] and want["model_type"] == "qwen3_5_moe"
    assert R.problems(meta, str(task)) == []


def test_deploy_meta_hybrid_with_decode_refused(tmp_path, DM):
    task = _hyb_task(tmp_path, phases=("decode", "target_verify"))
    with pytest.raises(SystemExit, match="every decode row of a speculative-decode deployment of a hybrid model"):
        DM.build(str(task))


def test_deploy_meta_non_hybrid_has_no_hybrid_key(tmp_path, DM):
    meta, _ = DM.build(str(B._dm_task(tmp_path)))
    assert "hybrid" not in meta["vllm_tv"]


def _plan(task, meta):
    P = B._load("_t_hyb_plan_controls", os.path.join(LAYER, "tools", "plan_controls.py"))
    return P.generate(str(task), framework="vllm", target=meta["candidate_bind"]["target"], tp=2, graph=True,
                      kv_cache_dtype="auto", loaded=B._j(B.FIX, "layer_weights_rank0.json"),
                      ref=B._j(B.FIX, "ref_summary_rank0.json"), model_cfg=B._j(B.FIX, "model_config.json"), meta=meta)


def _hyb_plan_task(tmp_path, state):
    task = B.make_task(tmp_path, meta_keys=("tp", "mt", "layer_harness", "framework", "regime", "vllm_tv",
                                            "candidate_bind"))
    meta = B._j(task, "meta.json")
    meta["mt"] = dict(meta["mt"], phases=["target_verify"])
    meta["vllm_tv"]["hybrid"] = {"schema": "mk.vllm_tv.hybrid/1", "model_type": "qwen3_5_moe", "evidence": "x",
                                 "phases": ["target_verify"], "state_builders": ["GDNAttentionMetadataBuilder"]}
    (task / "meta.json").write_text(json.dumps(meta))
    if state:
        kv = B._j(task, "facts", "kv.json")
        st = dict(kv["caches"][0], key="model.layers.1.linear_attn", path="model.layers.1.linear_attn", state=True,
                  value_format="bytes", tokens_per_entry=None)
        kv["caches"] = kv["caches"] + [st]
        (task / "facts" / "kv.json").write_text(json.dumps(kv))
    return task, meta


def test_plan_controls_state_controls(tmp_path):
    task, meta = _hyb_plan_task(tmp_path, state=True)
    written, _, _ = _plan(task, meta)
    specs = B._j(task, "controls", "controls.json")
    for n in ("tv_state_accepted", "tv_state_columns"):
        assert n in written
        assert specs[n]["checks"] == ["eager", "random", "sequence"] and specs[n]["category"] == "tv_state"
        with open(task / "controls" / n / "mk_adapter.py") as fh:
            src = fh.read()
        assert f"_g.{n.replace('tv_', '')}(layer)" in src
    na = B._j(task, "meta.json")["vllm_tv"].get("controls_not_applicable") or {}
    assert "tv_state_accepted" not in na


def test_plan_controls_hybrid_without_state_cache(tmp_path):
    task, meta = _hyb_plan_task(tmp_path / "x", state=False)
    written, _, notes = _plan(task, meta)
    assert "tv_state_accepted" not in written
    na = B._j(task, "meta.json")["vllm_tv"]["controls_not_applicable"]
    assert "no Mamba-style state cache" in na["tv_state_accepted"] and "tv_state_columns" in na


def test_plan_controls_non_hybrid_unchanged(tmp_path):
    task = B.make_task(tmp_path, meta_keys=("tp", "mt", "layer_harness", "framework", "regime", "vllm_tv",
                                            "candidate_bind"))
    written, _, _ = _plan(task, B._j(task, "meta.json"))
    assert not {"tv_state_accepted", "tv_state_columns"} & set(written)
    assert not {"tv_state_accepted", "tv_state_columns"} & set(B._j(task, "meta.json")["vllm_tv"]
                                                              .get("controls_not_applicable") or {})


def test_facts_writer_marks_state_cache():
    with open(os.path.join(example_hooks.hooks_dir("vllm"), "facts_writer.py")) as fh:
        src = fh.read()
    i = src.index("def kv_facts(")
    body = src[i:src.index("\ndef ", i + 10)]
    assert 'if e.get("state_cache"):' in body and 'rec["state"] = True' in body
