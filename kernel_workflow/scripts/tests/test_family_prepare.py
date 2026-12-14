"""Automatic family preparation, pinned inventory and registry defaults without a GPU."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import family_search as fs


def task(tmp_path, **fields):
    root = tmp_path / "task"
    root.mkdir()
    meta = {"op_kind": "gemm", "backend": "triton", "target_callable": "pkg:run",
            "dtype": "bf16", "layout": "row_major", "cuda_graph_safe": True, **fields}
    (root / "meta.json").write_text(json.dumps(meta))
    return {"family_dir": str(tmp_path / "out"), "prepare": {"kernel_path": root.as_posix()}}


def prepared(state):
    answer = fs.step(state)
    assert "prepared" in answer, answer
    path = Path(state["family_dir"]) / "family_spec.json"
    spec = json.loads(path.read_text())
    assert fs.digest(spec) == answer["prepared"]["digest"]
    return spec, {"family_dir": state["family_dir"], "prepared_digest": answer["prepared"]["digest"],
                  "results": {"plan:plan": None}}


def test_named_task_keeps_cases_weights_and_defaults(tmp_path):
    cases = [{"name": "a", "M": 48, "N": 32, "K": 16, "count": 2},
             {"name": "b", "M": 48, "N": 32, "K": 16, "count": 9},
             {"name": "c", "M": 256, "N": 32, "K": 16, "count": 5}]
    state = task(tmp_path, cases=cases, math_contract="relu(A@B)")
    state["prepare"].update(budget=5, gpu_mode="pin", warm_start="off", task="Avoid allocation")
    spec, run = prepared(state)
    assert spec["deployment"]["signature_axes"] == ["M", "N", "K"]
    ctx, errors = fs.validate({"spec": spec})
    assert not errors
    assert [c["workload_weight"] for c in ctx["configs"]] == [11, 5]
    assert ctx["configs"][0]["contract"]["semantics"]["math_contract"] == "relu(A@B)"
    lanes = fs.step(run)["actions"]
    assert len(lanes) == 2
    representative = next(a["args"] for a in lanes if a["role"] == "representative")
    assert representative["family_config"]["signature"] == [48, 32, 16]
    assert [c["case_id"] for c in representative["family_config"]["cases"]] == ["a", "b"]
    assert representative["warm_start"] == "off" and representative["gpu_mode"] == "pin"
    assert representative["budget"] == 5 and "Avoid allocation" in representative["task"]
    assert list((tmp_path / "task").iterdir()) == [tmp_path / "task/meta.json"]


def test_signature_identity_survives_reordering_and_inventory_edits(tmp_path):
    state = task(tmp_path, op_kind="reduction", signature_axes=["rows", "cols"])
    table = tmp_path / "task/cases.jsonl"
    table.write_text('{"signature":[8,16]}\n{"signature":[4,16]}')
    old, pinned = prepared(state)
    table.write_text('{"signature":[4,16]}\n{"signature":[8,16]}\n{"signature":[32,16]}')
    assert len(fs.step(pinned)["actions"]) == 2
    new, _ = prepared({**state, "family_dir": str(tmp_path / "second")})
    assert new["workload_id"] == old["workload_id"]
    ids = lambda s: [c["id"] for c in fs.validate({"spec": s})[0]["configs"]]
    assert ids(old) == ids(new)[1::-1]
    (tmp_path / "out/family_spec.json").write_text(json.dumps(new))
    result = fs.step(pinned)
    assert not result["actions"] and "changed during the run" in result["errors"][0]


def test_discovery_is_bounded_by_task_and_original_table(tmp_path):
    state = task(tmp_path, workload={"cases": [{"name": "one", "dims": [[4, 8], [8, 16]]},
                                             {"name": "two", "dims": [[6, 8], [8, 16]]}]})
    assert fs.step(state)["discovery"]
    found = {"source": "test.py:inputs", "signature_axes": ["M", "N", "K"],
             "cases": [{"case_id": "one", "signature": [4, 16, 8]}, {"case_id": "two", "signature": [6, 16, 8]}],
             "op_spec": {"dtype": "fp32", "abi": "wrong", "graph": {"capture_safe": False}}}
    spec, _ = prepared({**state, "discovered": found})
    ctx, errors = fs.validate({"spec": spec})
    assert not errors
    assert [c["signature"] for c in ctx["configs"]] == [[4, 16, 8], [6, 16, 8]]
    assert ctx["configs"][0]["contract"]["abi"] == "pkg:run"
    assert ctx["configs"][0]["contract"]["dtype"] == "bf16"
    assert ctx["configs"][0]["contract"]["graph"] == {"capture_safe": True}
    found["cases"].reverse()
    assert "order" in fs.step({**state, "discovered": found})["errors"][0]
    found["cases"].pop()
    assert "every original case" in fs.step({**state, "discovered": found})["errors"][0]


def test_missing_contract_gives_discovery_one_chance_then_isolates(tmp_path):
    state = task(tmp_path, cuda_graph_safe=None, shapes={"M": 4, "N": 8, "K": 16})
    assert "graph" in fs.step(state)["discovery"]["reason"]
    spec, _ = prepared({**state, "discovered": {"source": "test.py"}})
    assert fs.validate({"spec": spec})[0]["configs"][0]["unresolved"] == ["graph"]
    _, run = prepared({**state, "discovered": {"source": "test.py", "op_spec": {"graph": {"execution": "eager"}}}})
    assert fs.step(run)["actions"][0]["args"]["family_config"]["signature"] == [4, 8, 16]


def test_sidecar_pins_external_inventory(tmp_path):
    state = task(tmp_path)
    root = tmp_path / "task"
    cases = root / "input.json"
    cases.write_text('[{"id":"m2","M":2}]')
    sidecar = {"family_id": "family", "workload_id": "A", "operator": "gemm",
               "defaults": {"target_language": "python"}, "deployment": {"signature_axes": ["M"]},
               "inventory": {"path": str(cases), "config": {"kernel_path": str(root), "op_spec": {}}}}
    (root / "family_spec.json").write_text(json.dumps(sidecar))
    spec, pinned = prepared(state)
    assert spec["workload_id"] == "A" and "path" not in spec["inventory"]
    cases.write_text("[]")
    assert fs.step(pinned)["actions"][0]["id"] == "m2"


@pytest.mark.parametrize("cases, reason", [([], "non-empty"), ([{"M": "m", "N": 8, "K": 8}], "concrete"),
                                           ([{"signature": [3, 4]}], "rank")])
def test_invalid_task_stops_before_lanes_or_registry(tmp_path, cases, reason):
    state = task(tmp_path, cases=cases, signature_axes=["M", "N", "K"])
    result = fs.step(state)
    assert not result["actions"] and reason in result["errors"][0]
    assert not (tmp_path / "out").exists()


def test_registry_default_is_independent_of_eval_and_can_be_overridden(tmp_path, monkeypatch):
    _, run = prepared(task(tmp_path, shapes={"M": 1, "N": 2, "K": 3}))
    monkeypatch.delenv("GEAK_STRATEGY_REGISTRY_DIR", raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    run["strategy_registry_dir"] = "default"
    assert fs.step(run)["actions"]
    assert (tmp_path / "data/geak/strategy_registry/registry.sqlite3").exists()
    monkeypatch.setenv("GEAK_STRATEGY_REGISTRY_DIR", str(tmp_path / "custom"))
    assert fs.step({**run, "strategy_registry_dir": None})["actions"]
    assert not (tmp_path / "custom").exists()
    assert fs.step(run)["actions"]
    assert (tmp_path / "custom/registry.sqlite3").exists()
    monkeypatch.setenv("GEAK_STRATEGY_REGISTRY_DIR", "relative")
    assert "absolute path" in fs.step(run)["errors"][0]
    assert fs.step({**run, "strategy_registry_dir": str(tmp_path / "explicit")})["actions"]
    assert (tmp_path / "explicit/registry.sqlite3").exists()
