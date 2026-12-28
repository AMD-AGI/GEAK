"""layer/tools/act_qdq_fact.py (CPU): facts/layer.json.act_qdq_inside_layer derived from the rebuilt layer's tensor
formats + the config's activation scheme (MKUT8 T03 true / T19n false by hand), refused for weight-only formats."""
import importlib.util
import json
import os

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _tool():
    spec = importlib.util.spec_from_file_location("_t_aq", os.path.join(LAYER, "tools", "act_qdq_fact.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _task(tmp_path, params, qcfg):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"quantization_config": qcfg} if qcfg else {}))
    task = tmp_path / "task"
    (task / "facts").mkdir(parents=True)
    (task / "layer_weights").mkdir()
    (task / "meta.json").write_text(json.dumps({"model_path": str(model)}))
    (task / "layer_weights" / "rank0.json").write_text(json.dumps({"params": params}))
    (task / "facts" / "layer.json").write_text(json.dumps({"schema": "mk.facts/1"}))
    return task


FP8 = {"attn.wq.weight": [[16, 8], "float8_e4m3fnuz"], "attn.wq.weight_scale_inv": [[1, 1], "float32"],
       "mlp.experts.w13_weight": [[4, 8, 8], "uint8"], "mlp.experts.w13_weight_scale": [[4, 8, 1], "uint8"],
       "mlp.gate.tid2eid": [[100, 2], "int32"], "norm.weight": [[8], "bfloat16"]}


def test_quantised_weights_dynamic_true(tmp_path):
    A = _tool()
    task = _task(tmp_path, FP8, {"quant_method": "fp8", "activation_scheme": "dynamic"})
    assert A.main(["--task", str(task)]) == 0
    rec = json.load(open(task / "facts" / "layer.json"))["act_qdq_inside_layer"]
    assert rec["value"] is True and rec["quantised_weights"] == ["attn.wq.weight float8_e4m3fnuz",
                                                                 "mlp.experts.w13_weight uint8"]
    # an existing different record is kept unless --force
    assert A.main(["--task", str(task), "--value", "false", "--evidence", "read the kernels"]) == 2
    assert A.main(["--task", str(task), "--value", "false", "--evidence", "read the kernels", "--force"]) == 0
    assert json.load(open(task / "facts" / "layer.json"))["act_qdq_inside_layer"]["value"] is False


def test_float_weights_false_and_quark_scheme(tmp_path):
    A = _tool()
    task = _task(tmp_path, {"mlp.w.weight": [[8, 8], "bfloat16"]}, {"quant_method": "mxfp8",
                                                                     "activation_scheme": "dynamic"})
    rec, why = A.derive(str(task))
    assert rec["value"] is False and why is None
    assert A.activation_scheme({"quant_method": "quark", "global_quant_config": {"input_tensors": {"is_dynamic": True}}}) \
        == "dynamic"
    assert A.activation_scheme({"quant_method": "awq"}) == "none"


def test_weight_only_refused(tmp_path):
    A = _tool()
    task = _task(tmp_path, FP8, {"quant_method": "gptq"})
    rec, why = A.derive(str(task))
    assert rec is None and "weight-only or unknown" in why
    assert A.main(["--task", str(task), "--print"]) == 2
    assert A.main(["--task", str(task), "--value", "true"]) == 2          # --value needs --evidence
