"""Config ingestion and deterministic contract partitions for shared search."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import family_search as fs


def state(tmp_path, **changes):
    return {"spec": {"family_id": "gemm", "operator": "gemm", "defaults": {"target_language": "triton"},
                     "deployment": {"signature_axes": ["M", "algo"], "categorical_axes": ["algo"]},
                     **changes}, "family_dir": tmp_path.as_posix(), "results": {"plan:plan": None}}


def base(tmp_path):
    return {"kernel_path": tmp_path.as_posix(), "op_spec": {"op_kind": "gemm", "abi": "run(A,B)", "dtype": "bf16",
            "layout": "row_major"}, "contract": {"graph": {"capture_safe": True}}}


def family(st):
    ctx, errors = fs.validate(st)
    assert not errors
    result = fs.Family(st, ctx)
    result.groups()
    return result


@pytest.mark.parametrize("fmt", ["records", "json", "jsonl"])
def test_inventory_equivalence(tmp_path, fmt):
    rows = [{"M": 4, "algo": "A", "workload_weight": 5, "weight_source": "counts", "signature_ranges": {"M": [2, 8]}},
            {"id": "caller", "signature": {"algo": "B", "M": 4}, "priority": 1}]
    inventory = {"config": base(tmp_path), "records": rows, "source": "serving", "scope": "trace 1"}
    if fmt != "records":
        src = tmp_path / f"inventory.{fmt}"
        src.write_text(json.dumps({"invocations": rows}) if fmt == "json" else "\n".join(map(json.dumps, rows)))
        inventory.pop("records")
        inventory["path"] = str(src)
    f = family(state(tmp_path, inventory=inventory))
    assert len(f.parts) == 1 and f.shared(f.parts[0])
    assert f.parts[0]["features"] == [{"axis": 1, "transform": "categorical"}]
    assert f.parts[0]["distance"](f.configs[0]["id"], "caller") == 1
    assert f.plan()["inventory"] == {"source": "serving", "scope": "trace 1"}
    row = f.plan()["configs"][0]
    assert row["id"].startswith("cfg-") and row["signature_ranges"] == {"M": [2, 8]} and row["weight_source"] == "counts"
    reversed_spec = state(tmp_path, configs=[{**base(tmp_path), **r, "signature": {"algo": "A", "M": 4}
                        if "signature" not in r else r["signature"]} for r in reversed(rows)])
    reversed_spec["spec"]["deployment"]["signature_axes"].reverse()
    assert family(reversed_spec).configs[-1]["id"] == row["id"]


def test_contract_metadata_and_isolation(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"op_kind": "gemm", "target_callable": "pkg:run", "inputs":
        [{"name": "a", "dtype": "bf16", "layout": "row_major"}], "output_dtype": "bf16", "cuda_graph_safe": True}))
    record = {"kernel_path": tmp_path.as_posix(), "op_spec": {}, "signature": [4, "A"]}
    entries = [{**record, "id": "a"}, {**record, "id": "b", "op_spec": {"inputs": [
        {"name": "a", "dtype": "bf16", "layout": "column_major"}]}},
        {**record, "id": "c", "kernel_path": str(tmp_path / "absent")}, {**record, "id": "d", "kernel_path": str(tmp_path / "absent")}]
    f = family(state(tmp_path, configs=entries))
    assert len(f.parts) == 4
    assert f.contract_of(f.configs[0])["abi"] == "pkg:run" and f.contract_of(f.configs[0])["layout"] == ["row_major"]
    assert f.shared(f.parts[0]) and f.shared(f.parts[1])
    assert all(not f.shared(p) for p in f.parts[2:])
    assert {"layout", "abi", "precision", "graph"} == set(f.configs[-1]["unresolved"])


def test_symbolic_sizes_and_duplicate_derived_ids(tmp_path):
    row = {**base(tmp_path), "signature": [4, "A"]}
    assert "duplicate config id" in fs.validate(state(tmp_path, configs=[row, row]))[1][0]
    assert "concrete values" in fs.validate(state(tmp_path, configs=[{**row, "signature": ["x", "A"]}]))[1][0]
    assert fs.precondition_failure([{"axis": "algo", "multiple_of": 2}], [4, "A"], ["M", "algo"])


def test_generation_constraints_bound_sibling_replay(tmp_path):
    rows = [{**base(tmp_path), "id": "large", "signature": [16, "A"]},
            {**base(tmp_path), "id": "small", "signature": [4, "A"], "overrides": {"task": "Use no temporary buffers"}}]
    run = family(state(tmp_path, configs=rows))
    assert len(run.parts) == 2
    assert all(not run.siblings(config) for config in run.configs)


def test_reduction_adapter_cases_and_final_ranges(tmp_path):
    case = {"name": "contiguous", "weight": 1}
    record = {**base(tmp_path), "id": "rows8", "signature": [8], "signature_ranges": {"rows": [4, 16]},
              "cases": [case]}
    record["op_spec"].update(op_kind="reduction", abi="sum_rows(x)")
    st = state(tmp_path, operator="row_sum", deployment={"signature_axes": ["rows"]}, configs=[record])
    f = family(st)
    assert f.parts[0]["adapter"] == "python_reduction"
    assert f.step()[0]["args"]["family_config"]["cases"] == [case]
    st["lanes"] = [{"role": "representative", "config_id": "rows8", "error": "simulated failed lane"}]
    assert fs.step(st, tmp_path)["final"]["validation_status"] == "no_selected_config"
    for file, key in (("dispatch_manifest.json", "inventory"), ("family_results.json", "configs")):
        saved = json.loads((tmp_path / file).read_text())
        assert saved[key][0]["signature_ranges"] == {"rows": [4, 16]}
    record["cases"] = ["duplicate", {"id": "duplicate"}]
    assert "distinct named cases" in fs.validate(st)[1][0]
