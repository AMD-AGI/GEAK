"""examples/tools/generate_meta.py CLI (CPU, synthetic live reference): meta.compare decoder_residual + router tie
(gate weight from the pinned checkpoint, cast to the rebuilt dtype) + facts/router_tie.json the judge's S11t accepts,
stage_boundaries_captured / loaded_formats / index_sets from the capture, hidden_partial recorded (MKUT8 T15n / T19
wrapped the helpers in row scripts; OLD read the gate through contract_stage.Session, not ported)."""
import importlib.util
import json
import os
import shutil

import pytest

torch = pytest.importorskip("torch")
LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
E, H, K = 8, 16, 2


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def make_task(tmp_path, tp=2, partial=True):
    task = tmp_path / "task"
    (task / "mk_ut").mkdir(parents=True)
    for f in ("synth_ref.py", "compare.py", "CONSTANTS.json", "integrity.py"):
        shutil.copyfile(os.path.join(LAYER, "judge", f), task / "mk_ut" / f)
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"text_config": {"num_experts_per_tok": K}, "hidden_size": H}))
    (task / "cases.json").write_text(json.dumps({"schema": "mk.ut_manifest/1", "input_source": "prefix", "seed": 0,
                                                 "layer_cases": [], "weights_source": "checkpoint"}))
    meta = {"model_path": str(model), "tp": tp, "representative_index": 1, "framework": {"name": "sglang"},
            "target_callable": "nowhere.mod:Layer.forward", "regime": {"framework": "sglang", "env": {}},
            "compare": {"judge_fix": 1}, "agent": {}}
    (task / "meta.json").write_text(json.dumps(meta))
    (task / "layer_weights").mkdir()
    (task / "layer_weights" / "rank0.json").write_text(json.dumps(
        {"params": {"mlp.gate.weight": [[E, H], "float32"], "mlp.experts.w13": [[E, 4, H], "bfloat16"]}}))
    (task / "facts").mkdir()
    (task / "facts" / "index_sets.json").write_text(json.dumps({"declaration": {}}))
    SR = _load("_t_gm_sr", str(task / "mk_ut" / "synth_ref.py"))
    key, _ = SR.cache_key(str(task))
    g = torch.Generator().manual_seed(1)
    res = torch.randn(3, 4, H, generator=g).to(torch.bfloat16)
    for r in range(tp):
        steps = []
        for i in range(3):
            h = torch.randn(4, H, generator=g).to(torch.bfloat16) if (partial or r == 0) else steps_r0[i]["args"][1]
            x = torch.randn(4, H, generator=g).to(torch.bfloat16)
            steps.append({"args": [torch.arange(4), h, res[i]], "out": (h.clone(), res[i].clone()),
                          "boundaries": {"mlp": [{"args": [x]}], "self_attn": [{"args": [x]}]}})
        if r == 0:
            steps_r0 = steps
        p = SR.cache_path(str(task), r, key)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        torch.save({"steps": steps, "boundaries": ["self_attn", "mlp"],
                    "call_names": ["positions", "hidden_states", "residual"]}, p)
    return task


def test_cli_writes_compare_tie_and_records(tmp_path, monkeypatch):
    task = make_task(tmp_path)
    GM = _load("_t_gm", os.path.join(LAYER, "examples", "tools", "generate_meta.py"))
    w = torch.randn(E, H, generator=torch.Generator().manual_seed(2), dtype=torch.bfloat16)
    reads = []

    def read(rel):
        reads.append(rel)
        return w
    monkeypatch.setattr(GM, "checkpoint_reader", lambda task, meta: read)
    meta, fact, summary = GM.generate(str(task))
    cmp = meta["compare"]
    assert (cmp["form"], cmp["hidden_arg"], cmp["residual_arg"], cmp["unit"]) == ("decoder_residual", 1, 2, 2 ** -8)
    assert cmp["judge_fix"] == 1 and summary["kept_compare_keys"] == ["judge_fix"]
    r = cmp["router"]
    assert (r["module"], r["input_boundary"], r["topk"], r["bias"]) == ("mlp.gate", "mlp", K, None)
    assert reads == ["mlp.gate.weight"] and r["tie_rel"] == fact["tie_rel"] > 0
    assert len(fact["steps"]) == 3 and fact["draws"] == GM.TIE_DRAWS
    # the judge's S11t recompute accepts the samples
    UG = pytest.importorskip("ut_gates")
    assert not UG.tie_rel_problems(fact, r)
    assert meta["stage_boundaries_captured"] == ["self_attn", "mlp"]
    assert set(meta["loaded_formats"]["params"]) == {"mlp.gate.weight", "mlp.experts.w13"}
    assert "index_sets" not in meta
    assert meta["agent"]["hidden_partial_detection"]["detected"] is True
    assert GM.main(["--task", str(task), "--print"]) == 0 and not (task / "facts" / "router_tie.json").exists()


def test_replicated_hidden_and_sharded_gate(tmp_path, monkeypatch):
    task = make_task(tmp_path, partial=False)
    GM = _load("_t_gm2", os.path.join(LAYER, "examples", "tools", "generate_meta.py"))
    monkeypatch.setattr(GM, "checkpoint_reader", lambda task, meta: (lambda rel: torch.zeros(E // 2, H)))
    with pytest.raises(SystemExit, match="sharded gate"):
        GM.generate(str(task))
    monkeypatch.setattr(GM, "checkpoint_reader", lambda task, meta: (lambda rel: torch.ones(E, H)))
    meta, _, _ = GM.generate(str(task))
    assert meta["agent"]["hidden_partial_detection"]["detected"] is False
